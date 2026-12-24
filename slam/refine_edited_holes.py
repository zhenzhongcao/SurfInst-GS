"""3DGS-Native Arbitrary-Plane Multi-View LaMa Inpainting & Local Photometric Refinement.

Implements a 3-stage pipeline for seamless object removal/relocation in instance-level 3DGS maps
across arbitrary supporting planes (floors, vertical walls, ceilings, tabletops, tilted planes):
  1. Arbitrary 3D Support-Plane Detection & Shadow/Rim Erosion: extracts dominant local planes via
     multi-hypothesis RANSAC + PCA, orients normals toward the room interior (using trajectory
     cameras / object offset), selects the true supporting plane by contact + surrounding ring
     coverage, builds an orthonormal local frame (u, v, n), and erodes trapped contact-shadow and
     residual splats inside the object's (u, v) footprint.
  2. Support-Slab Isolated 3DGS Rendering + Frontal LaMa + Homography Transfer: isolates the thin
     support-plane slab (-0.25m <= w <= +0.14m) so foreground clutter (vases, sofas, opposite walls)
     and behind-wall rooms never occlude or bleed into the hole; renders a frontal normal view with
     dual-background alpha extraction, runs `big-lama.pt`, and warps the consistent inpainting to
     4 oblique surround views via exact ray-plane homography.
  3. Frozen-Scene Local 3DGS Refinement: initializes plane-aligned flat disc Gaussians in the hole,
     freezes all original scene Gaussians, and optimizes only the new hole Gaussians across all
     5 views (L1 + SSIM + planar depth + flat-disc & anisotropy regularization), then losslessly
     restores all hidden off-slab scene Gaussians.

Usage (in `gsicpslam` conda env):
  python refine_edited_holes.py \
    --in_ply scene_pre_refine.ply \
    --holes_json holes.json \
    --out_ply scene_refined.ply \
    --lama_path /home/czl/Code/DualMap/model/big-lama.pt \
    [--traj_path traj_est.npy]
"""

import argparse
import json
import os
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from plyfile import PlyData
from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_renderer import render
from scene.gaussian_model import GaussianModel
from scene.shared_objs import SharedCam
from utils.general_utils import inverse_sigmoid
from utils.graphics_utils import focal2fov
from utils.loss_utils import ssim
from utils.sh_utils import RGB2SH

SH_C0 = 0.28209479177387814


class SimplePipe:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False


def load_ply_with_obj_id(ply_path: str) -> GaussianModel:
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)[:, :, None]
    op = np.asarray(v["opacity"], dtype=np.float32)[:, None]
    sc = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    oid = np.asarray(v["obj_id"], dtype=np.int32) if "obj_id" in v.dtype.names else np.zeros(len(xyz), dtype=np.int32)

    rest_names = sorted(
        [p for p in v.dtype.names if p.startswith("f_rest_")],
        key=lambda s: int(s.split("_")[-1]),
    )
    if len(rest_names) > 0:
        n_rest_per_ch = len(rest_names) // 3
        sh_degree = int(round(np.sqrt(n_rest_per_ch + 1))) - 1
        f_rest_flat = np.stack([v[name] for name in rest_names], axis=1).astype(np.float32)
        f_rest = f_rest_flat.reshape(len(xyz), 3, n_rest_per_ch).transpose(0, 2, 1).copy()
    else:
        sh_degree = 0
        f_rest = np.zeros((len(xyz), 0, 3), dtype=np.float32)

    gm = GaussianModel(sh_degree=sh_degree)
    gm.active_sh_degree = sh_degree
    gm._xyz = torch.nn.Parameter(torch.from_numpy(xyz).cuda(), requires_grad=True)
    gm._features_dc = torch.nn.Parameter(torch.from_numpy(f_dc).transpose(1, 2).contiguous().cuda(), requires_grad=True)
    gm._features_rest = torch.nn.Parameter(torch.from_numpy(f_rest).contiguous().cuda(), requires_grad=True)
    gm._opacity = torch.nn.Parameter(torch.from_numpy(op).cuda(), requires_grad=True)
    gm._scaling = torch.nn.Parameter(torch.from_numpy(sc).cuda(), requires_grad=True)
    gm._rotation = torch.nn.Parameter(torch.from_numpy(rot).cuda(), requires_grad=True)
    gm._obj_id = torch.from_numpy(oid).cuda()
    gm._obj_votes = torch.ones((len(xyz),), dtype=torch.float32, device="cuda")
    gm._sec_id = torch.zeros((len(xyz),), dtype=torch.int32, device="cuda")
    gm._sec_votes = torch.zeros((len(xyz),), dtype=torch.float32, device="cuda")
    gm._free_space_hits = torch.zeros((len(xyz),), dtype=torch.int16, device="cuda")
    gm.xyz_gradient_accum = torch.zeros((len(xyz), 1), device="cuda")
    gm.denom = torch.zeros((len(xyz), 1), device="cuda")
    gm.max_radii2D = torch.zeros((len(xyz),), device="cuda")
    gm.trackable_mask = torch.ones((len(xyz),), dtype=torch.bool, device="cuda")
    return gm


def make_lookat_cam(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray, W: int = 512, H: int = 512, f: float = 460.0):
    """Create a SharedCam on CUDA following OpenCV convention (+X right, +Y down, +Z forward)."""
    z_cam = target - eye
    z_cam = z_cam / max(float(np.linalg.norm(z_cam)), 1e-8)
    x_cam = np.cross(z_cam, up_hint)
    if np.linalg.norm(x_cam) < 1e-5:
        alt = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(z_cam, alt))) > 0.9:
            alt = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        x_cam = np.cross(z_cam, alt)
    x_cam = x_cam / max(float(np.linalg.norm(x_cam)), 1e-8)
    y_cam = np.cross(z_cam, x_cam)
    y_cam = y_cam / max(float(np.linalg.norm(y_cam)), 1e-8)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = x_cam
    c2w[:3, 1] = y_cam
    c2w[:3, 2] = z_cam
    c2w[:3, 3] = eye
    w2c = np.linalg.inv(c2w)

    dummy_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    dummy_d = np.zeros((H, W), dtype=np.float32)
    cam = SharedCam(
        FoVx=focal2fov(f, W), FoVy=focal2fov(f, H),
        image=dummy_rgb, depth_image=dummy_d,
        cx=W * 0.5, cy=H * 0.5, fx=f, fy=f,
    )
    cam.on_cuda()
    cam.R[:, :] = torch.from_numpy(w2c[:3, :3].T)
    cam.t[:] = torch.from_numpy(w2c[:3, 3])
    cam.update_matrix()
    cam.world_view_transform = cam.world_view_transform.cuda()
    cam.full_proj_transform = cam.full_proj_transform.cuda()
    cam.camera_center = cam.camera_center.cuda()
    return cam, c2w, w2c


def build_plane_frame(n_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an orthonormal right-handed frame (u, v, n) for an arbitrary plane normal n.

    For vertical/tilted walls (|n.z| < 0.90), v is aligned toward world +Z so walls render upright.
    For horizontal floors/ceilings (|n.z| >= 0.90), u is aligned with +X and v = n x u.
    """
    n = np.asarray(n_vec, dtype=np.float32)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    world_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(n, world_z))) < 0.90:
        u = np.cross(world_z, n)
        u = u / max(float(np.linalg.norm(u)), 1e-8)
        v = np.cross(n, u)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
    else:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = ref - float(np.dot(ref, n)) * n
        u = u / max(float(np.linalg.norm(u)), 1e-8)
        v = np.cross(n, u)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
    return u.astype(np.float32), v.astype(np.float32), n.astype(np.float32)


def normal_to_quat_wxyz(n_vec: np.ndarray) -> np.ndarray:
    """Return unit quaternion (w, x, y, z) rotating local +Z (thin disc axis) to arbitrary normal n_vec."""
    n = np.asarray(n_vec, dtype=np.float32)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    dot = float(np.clip(np.dot(z_axis, n), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    cross = np.cross(z_axis, n)
    q = np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float32)
    return (q / max(float(np.linalg.norm(q)), 1e-8)).astype(np.float32)


def ray_plane_intersect_grid(
    c2w: np.ndarray,
    W: int,
    H: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    plane_n: np.ndarray,
    plane_p0: np.ndarray,
):
    """Intersect every camera ray with arbitrary plane n . (p - p0) = 0 -> world pts & camera Z depth."""
    n_p = np.asarray(plane_n, dtype=np.float32)
    n_p = n_p / max(float(np.linalg.norm(n_p)), 1e-8)
    p0 = np.asarray(plane_p0, dtype=np.float32)

    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
    dirs_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)  # (H, W, 3)
    R = c2w[:3, :3]
    eye = c2w[:3, 3]
    dirs_w = dirs_cam @ R.T
    denom = dirs_w @ n_p
    num = float(np.dot(p0 - eye, n_p))
    t = num / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    pts_w = eye[None, None, :] + t[:, :, None] * dirs_w
    valid = (t > 0.05) & (t < 25.0)
    return pts_w.astype(np.float32), t.astype(np.float32), valid


def fit_plane_svd(pts: np.ndarray, ref_normal: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Fit plane (unit_normal, mean_point) to 3D points via SVD with optional sign alignment."""
    p0 = pts.mean(axis=0).astype(np.float32)
    centered = pts - p0[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    n = vt[-1].astype(np.float32)
    n = n / max(float(np.linalg.norm(n)), 1e-8)
    if ref_normal is not None and float(np.dot(n, ref_normal)) < 0.0:
        n = -n
    return n, p0


def classify_plane_type(n_vec: np.ndarray) -> str:
    nz = float(n_vec[2])
    if nz > 0.85:
        return "floor/horizontal"
    if nz < -0.85:
        return "ceiling"
    if abs(nz) < 0.30:
        return "wall/vertical"
    return "tilted"


def detect_support_planes(
    xyz_np: np.ndarray,
    op_np: np.ndarray,
    pts_obj: np.ndarray,
    interior_pt: np.ndarray,
    max_planes: int = 3,
    min_rel_score: float = 0.52,
):
    """Detect up to `max_planes` nearly-orthogonal 3D supporting planes touching the removed object
    (e.g., floor + back wall + side wall for corner sofas/cabinets, or single plane for isolated objects).
    Returns a list of (unit_normal, plane_origin_p0, plane_type_str) sorted by descending support score.
    """
    p_min = np.percentile(pts_obj, 2, axis=0).astype(np.float32)
    p_max = np.percentile(pts_obj, 98, axis=0).astype(np.float32)
    p_center = 0.5 * (p_min + p_max)
    ext = np.maximum(p_max - p_min, 0.02)

    # Collect surrounding 3D shell excluding tight object AABB interior
    shell_pad = np.clip(0.55 * ext + 0.38, 0.45, 0.95).astype(np.float32)
    in_shell = (
        (xyz_np[:, 0] >= p_min[0] - shell_pad[0]) & (xyz_np[:, 0] <= p_max[0] + shell_pad[0])
        & (xyz_np[:, 1] >= p_min[1] - shell_pad[1]) & (xyz_np[:, 1] <= p_max[1] + shell_pad[1])
        & (xyz_np[:, 2] >= p_min[2] - shell_pad[2]) & (xyz_np[:, 2] <= p_max[2] + shell_pad[2])
        & (op_np >= 0.05)
    )
    if int(in_shell.sum()) < 30:
        return None

    in_obj_box = (
        (xyz_np[:, 0] >= p_min[0] - 0.02) & (xyz_np[:, 0] <= p_max[0] + 0.02)
        & (xyz_np[:, 1] >= p_min[1] - 0.02) & (xyz_np[:, 1] <= p_max[1] + 0.02)
        & (xyz_np[:, 2] >= p_min[2] - 0.02) & (xyz_np[:, 2] <= p_max[2] + 0.02)
    )
    outer_shell = in_shell & (~in_obj_box)
    shell_pts = xyz_np[outer_shell] if int(outer_shell.sum()) >= 40 else xyz_np[in_shell]

    # Deterministic subsample for fast multi-plane RANSAC
    rng = np.random.default_rng(42)
    if len(shell_pts) > 8000:
        sub_idx = rng.choice(len(shell_pts), size=8000, replace=False)
        pts_ransac = shell_pts[sub_idx]
    else:
        pts_ransac = shell_pts

    candidates = []  # list of (n, p0)

    def add_candidate(n_c: np.ndarray, p0_c: np.ndarray):
        n_c = n_c / max(float(np.linalg.norm(n_c)), 1e-8)
        # Deduplicate nearly identical planes
        for n_e, p0_e in candidates:
            if abs(float(np.dot(n_c, n_e))) > 0.97:
                d_diff = abs(float(np.dot(p0_c - p0_e, n_e)))
                if d_diff < 0.06:
                    return
        candidates.append((n_c.astype(np.float32), p0_c.astype(np.float32)))

    # 1) Multi-plane iterative RANSAC (up to 4 dominant planes in local shell)
    rem = pts_ransac.copy()
    for _ in range(4):
        if len(rem) < 35:
            break
        n_rem = len(rem)
        tri = rng.integers(0, n_rem, size=(280, 3))
        p1, p2, p3 = rem[tri[:, 0]], rem[tri[:, 1]], rem[tri[:, 2]]
        normals = np.cross(p2 - p1, p3 - p1)
        norms = np.linalg.norm(normals, axis=1)
        valid_tri = norms > 1e-4
        if not np.any(valid_tri):
            break
        normals = normals[valid_tri] / norms[valid_tri, None]
        p1 = p1[valid_tri]
        d_vals = -np.sum(normals * p1, axis=1)  # (K,)

        # Evaluate inlier counts on a 2500-pt probe for speed
        probe = rem if len(rem) <= 2500 else rem[rng.choice(len(rem), size=2500, replace=False)]
        dists = np.abs(normals @ probe.T + d_vals[:, None])
        counts = (dists < 0.032).sum(axis=1)
        best_i = int(np.argmax(counts))
        if int(counts[best_i]) < 20:
            break
        n_best = normals[best_i]
        d_best = float(d_vals[best_i])
        inl_full = np.abs(rem @ n_best + d_best) < 0.032
        if int(inl_full.sum()) < 25:
            break
        n_ref, p0_ref = fit_plane_svd(rem[inl_full], ref_normal=n_best)
        add_candidate(n_ref, p0_ref)
        rem = rem[np.abs((rem - p0_ref[None, :]) @ n_ref) >= 0.055]

    # 2) Explicit horizontal floor/tabletop candidate under object base (protects small objects near walls)
    z_obj_min = float(p_min[2])
    horiz_mask = (
        (shell_pts[:, 2] >= z_obj_min - 0.24) & (shell_pts[:, 2] <= z_obj_min + 0.14)
    )
    if int(horiz_mask.sum()) >= 25:
        h_pts = shell_pts[horiz_mask]
        z_med = float(np.percentile(h_pts[:, 2], 35))
        h_inl = np.abs(h_pts[:, 2] - z_med) < 0.045
        if int(h_inl.sum()) >= 20:
            n_h, p0_h = fit_plane_svd(h_pts[h_inl], ref_normal=np.array([0.0, 0.0, 1.0], dtype=np.float32))
            if abs(float(n_h[2])) > 0.80:
                add_candidate(n_h, p0_h)

    # 3) Explicit thin-object PCA candidate (protects flush wall frames, clocks, blinds, ceiling lights)
    obj_mean = pts_obj.mean(axis=0).astype(np.float32)
    _, obj_sv, obj_vt = np.linalg.svd(pts_obj - obj_mean[None, :], full_matrices=False)
    obj_std = obj_sv / max(np.sqrt(len(pts_obj)), 1.0)
    if obj_std[2] < 0.08 and (obj_std[2] / max(obj_std[1], 1e-4)) < 0.25:
        n_pca = obj_vt[2].astype(np.float32)
        near_pca = np.abs((shell_pts - obj_mean[None, :]) @ n_pca) < 0.065
        if int(near_pca.sum()) >= 25:
            n_p, p0_p = fit_plane_svd(shell_pts[near_pca], ref_normal=n_pca)
            add_candidate(n_p, p0_p)

    if not candidates:
        return []

    # Score every valid candidate plane
    scored_planes = []  # list of (score, contact_gap, n_k, p0_k, plane_type)

    for n_raw, p0_raw in candidates:
        # Refine on full shell_pts within 3.5cm
        inl_s = np.abs((shell_pts - p0_raw[None, :]) @ n_raw) < 0.035
        if int(inl_s.sum()) < 25:
            continue
        n_k, p0_k = fit_plane_svd(shell_pts[inl_s], ref_normal=n_raw)

        # Orient normal strictly toward the room interior / camera trajectory:
        # Every physically visible supporting surface (floor, wall, ceiling, tabletop)
        # MUST face the room interior (signed_int > 0); only fall back to object offset
        # if the plane passes right through interior_pt.
        signed_obj = float(np.dot(p_center - p0_k, n_k))
        signed_int = float(np.dot(interior_pt - p0_k, n_k))
        if abs(signed_int) > 0.08:
            if signed_int < 0.0:
                n_k = -n_k
        elif abs(signed_obj) > 0.04:
            if signed_obj < 0.0:
                n_k = -n_k

        w_obj = (pts_obj - p0_k[None, :]) @ n_k
        w_min = float(np.percentile(w_obj, 2))
        w_max = float(np.percentile(w_obj, 98))
        behind_frac = float(np.mean(w_obj < -0.065))
        is_horiz_up = float(n_k[2]) > 0.85

        # Furniture on floors/rugs can have legs/skirts lifting visible Gaussians 10-22cm above the floor;
        # wall/ceiling attachments must sit closer to the plane.
        max_gap = 0.30 if is_horiz_up else 0.18
        contact_gap = abs(w_min)

        # Reject planes that slice through the object, sit behind the camera-facing side, or are too far
        if behind_frac > 0.25 or w_min < -0.10 or contact_gap > max_gap:
            continue

        contact_hi = 0.22 if is_horiz_up else 0.14
        contact_frac = float(np.mean((w_obj >= -0.05) & (w_obj <= contact_hi)))
        is_flush = ((w_max - w_min) < 0.22) and (contact_gap < 0.065)

        # Measure 4-side surrounding plane ring coverage in candidate's (u, v) frame
        u_k, v_k, _ = build_plane_frame(n_k)
        rel_obj = pts_obj - p0_k[None, :]
        u_o = rel_obj @ u_k
        v_o = rel_obj @ v_k
        u0_o, u1_o = float(np.percentile(u_o, 2)), float(np.percentile(u_o, 98))
        v0_o, v1_o = float(np.percentile(v_o, 2)), float(np.percentile(v_o, 98))

        plane_pts = shell_pts[np.abs((shell_pts - p0_k[None, :]) @ n_k) < 0.045]
        if len(plane_pts) < 25:
            continue
        rel_p = plane_pts - p0_k[None, :]
        u_p = rel_p @ u_k
        v_p = rel_p @ v_k

        ring_w = 0.60
        in_v_band = (v_p >= v0_o - 0.12) & (v_p <= v1_o + 0.12)
        in_u_band = (u_p >= u0_o - 0.12) & (u_p <= u1_o + 0.12)
        s_left = int(np.sum(in_v_band & (u_p >= u0_o - ring_w) & (u_p < u0_o - 0.02))) >= 10
        s_right = int(np.sum(in_v_band & (u_p > u1_o + 0.02) & (u_p <= u1_o + ring_w))) >= 10
        s_bot = int(np.sum(in_u_band & (v_p >= v0_o - ring_w) & (v_p < v0_o - 0.02))) >= 10
        s_top = int(np.sum(in_u_band & (v_p > v1_o + 0.02) & (v_p <= v1_o + ring_w))) >= 10
        ring_cov = 0.25 * (int(s_left) + int(s_right) + int(s_bot) + int(s_top))

        gap_sigma = 0.16 if is_horiz_up else 0.08
        s_gap = float(np.exp(-((contact_gap / gap_sigma) ** 2)))
        s_contact = min(1.0, contact_frac / 0.30)
        s_flush = 0.65 if is_flush else 0.0
        # Dominant architectural surface density (suppresses tiny stray clutter clusters)
        s_inlier = min(1.0, len(plane_pts) / max(0.18 * len(shell_pts), 120.0))
        # Gravity support prior for non-flush 3D objects standing on floors/tabletops next to walls
        s_gravity = 0.65 if (is_horiz_up and not is_flush) else 0.0
        s_behind = -2.0 * behind_frac
        # Strong bonus only for genuine object-plane contact (e.g. flat wall-mounted
        # panels/doors), avoiding promoting distant walls for floor-standing chairs.
        s_contact_hi = float(np.clip((contact_frac - 0.40) / 0.30, 0.0, 1.0))
        score = 1.1 * s_gap + 0.6 * s_contact + 1.2 * s_contact_hi + s_flush + 0.9 * ring_cov + 0.8 * s_inlier + s_gravity + s_behind
        scored_planes.append((float(score), float(contact_gap), bool(is_flush), n_k.astype(np.float32), p0_k.astype(np.float32), classify_plane_type(n_k)))

    if not scored_planes:
        return []

    scored_planes.sort(key=lambda x: x[0], reverse=True)
    best_score = scored_planes[0][0]
    best_is_flush = scored_planes[0][2]
    selected = [(scored_planes[0][3], scored_planes[0][4], scored_planes[0][5])]

    # Greedily add up to max_planes-1 nearly-orthogonal secondary support planes (e.g. wall behind floor sofa,
    # or floor under a flush door). For flush wall objects (paintings/screens), require tight <5cm contact
    # so nearby furniture (e.g. a sofa below a painting) is never falsely treated as a 2nd support plane.
    sec_gap_max = 0.085 if best_is_flush else 0.16
    for sc, c_gap, _, n_k, p0_k, p_type in scored_planes[1:]:
        if len(selected) >= max_planes:
            break
        if sc < best_score * min_rel_score or c_gap > sec_gap_max:
            continue
        if all(abs(float(np.dot(n_k, n_prev))) < 0.35 for n_prev, _, _ in selected):
            selected.append((n_k, p0_k, p_type))

    return selected


def detect_support_plane(
    xyz_np: np.ndarray,
    op_np: np.ndarray,
    pts_obj: np.ndarray,
    interior_pt: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """Backward-compatible wrapper returning the single highest-scoring support plane."""
    planes = detect_support_planes(xyz_np, op_np, pts_obj, interior_pt, max_planes=1)
    return planes[0] if planes else None


def refine_single_hole(
    gm: GaussianModel,
    hole: dict,
    lama,
    pipe: SimplePipe,
    interior_pt: np.ndarray,
    iters: int = 240,
    plane_override: Optional[Tuple[np.ndarray, np.ndarray, str]] = None,
    clip_planes: Optional[list] = None,
    protect_from_idx: Optional[int] = None,
):
    """Execute 3-stage arbitrary-plane 3DGS-native LaMa inpainting + 5-view local optimization.
    Supports half-space `clip_planes` so multi-plane intersections (e.g., floor + wall) meet cleanly without bleed.
    """
    pts_obj = np.asarray(hole["footprint_xyz"], dtype=np.float32)
    if len(pts_obj) < 10:
        return 0

    # ------------------------------------------------------------------
    # Stage 1: Arbitrary 3D support-plane detection + shadow/rim erosion
    # ------------------------------------------------------------------
    with torch.no_grad():
        xyz_np = gm._xyz.detach().cpu().numpy()
        rgb_np = np.clip(gm._features_dc.detach().squeeze(1).cpu().numpy() * SH_C0 + 0.5, 0.0, 1.0)
        op_np = gm.get_opacity.detach().squeeze(-1).cpu().numpy()

    det = plane_override if plane_override is not None else detect_support_plane(xyz_np, op_np, pts_obj, interior_pt)
    if det is None:
        print(f"[Refine] Hole #{hole.get('obj_id')}: could not detect supporting plane, skipping.")
        return 0
    n_vec, p0, plane_type = det
    u_vec, v_vec, n_vec = build_plane_frame(n_vec)

    # Project removed object into local (u, v, w) frame
    rel_obj = pts_obj - p0[None, :]
    u_obj = rel_obj @ u_vec
    v_obj = rel_obj @ v_vec
    umin, umax = float(np.percentile(u_obj, 2)), float(np.percentile(u_obj, 98))
    vmin, vmax = float(np.percentile(v_obj, 2)), float(np.percentile(v_obj, 98))
    cu, cv_c = 0.5 * (umin + umax), 0.5 * (vmin + vmax)
    span_u = max(umax - umin, 0.15)
    span_v = max(vmax - vmin, 0.15)
    span = max(span_u, span_v, 0.35)

    # Project scene Gaussians into local (u, v, w) frame
    rel_all = xyz_np - p0[None, :]
    u_all = rel_all @ u_vec
    v_all = rel_all @ v_vec
    w_all = rel_all @ n_vec

    margin = float(np.clip(span * 0.70, 0.55, 1.25))
    in_win = (
        (u_all >= umin - margin) & (u_all <= umax + margin)
        & (v_all >= vmin - margin) & (v_all <= vmax + margin)
        & (w_all >= -0.25) & (w_all <= 0.16)
        & (op_np >= 0.05)
    )
    if int(in_win.sum()) < 30:
        print(f"[Refine] Hole #{hole.get('obj_id')}: insufficient surrounding {plane_type} splats, skipping.")
        return 0

    # Build 2D solid footprint mask in local (u, v) coordinates
    step_g = max(0.012, span / 240.0)
    gu0, gv0 = umin - 0.15, vmin - 0.15
    nu = max(16, int(np.ceil((umax - umin + 0.30) / step_g)))
    nv = max(16, int(np.ceil((vmax - vmin + 0.30) / step_g)))
    o_iu = np.clip(((u_obj - gu0) / step_g).astype(np.int32), 0, nu - 1)
    o_iv = np.clip(((v_obj - gv0) / step_g).astype(np.int32), 0, nv - 1)
    occ = np.zeros((nv, nu), dtype=bool)
    occ[o_iv, o_iu] = True
    occ_solid = binary_fill_holes(binary_dilation(occ, iterations=1))
    occ_rim = binary_dilation(occ_solid, iterations=3)

    s_iu = np.floor((u_all - gu0) / step_g).astype(np.int32)
    s_iv = np.floor((v_all - gv0) / step_g).astype(np.int32)
    in_grid = (s_iu >= 0) & (s_iu < nu) & (s_iv >= 0) & (s_iv < nv)
    in_solid = np.zeros(len(xyz_np), dtype=bool)
    in_solid[in_grid] = occ_solid[s_iv[in_grid], s_iu[in_grid]]
    in_rim = np.zeros(len(xyz_np), dtype=bool)
    in_rim[in_grid] = occ_rim[s_iv[in_grid], s_iu[in_grid]]

    # Refine plane (n_vec, p0) strictly from clean outer support splats
    outer = in_win & (~in_rim)
    if int(outer.sum()) < 25:
        outer = in_win
    w_surf = float(np.percentile(w_all[outer], 35))
    fit_m = outer & (np.abs(w_all - w_surf) < 0.045)
    if int(fit_m.sum()) < 20:
        fit_m = outer
    fit_pts = xyz_np[fit_m]
    n_vec, p0 = fit_plane_svd(fit_pts, ref_normal=n_vec)
    res = np.abs((fit_pts - p0[None, :]) @ n_vec)
    inl = res < 0.025
    if int(inl.sum()) >= 15:
        n_vec, p0 = fit_plane_svd(fit_pts[inl], ref_normal=n_vec)
    u_vec, v_vec, n_vec = build_plane_frame(n_vec)
    plane_type = classify_plane_type(n_vec)

    # Recompute exact signed normal offset w_all after plane refinement
    rel_all = xyz_np - p0[None, :]
    w_all = rel_all @ n_vec
    luma_all = 0.299 * rgb_np[:, 0] + 0.587 * rgb_np[:, 1] + 0.114 * rgb_np[:, 2]

    # Erode trapped shadows, dark contact rim, and low/flush remnants inside the (u, v) footprint
    # Adaptive shadow threshold relative to surrounding clean surface luminance (handles bright walls & ceilings)
    surf_luma = float(np.median(luma_all[fit_m])) if int(fit_m.sum()) > 0 else 0.40
    shadow_luma_thr = float(np.clip(surf_luma * 0.75, 0.26, 0.62))
    erode_inner = in_solid & (w_all > -0.04) & (w_all < 0.16)
    erode_rim = (in_rim & (~in_solid)) & (
        ((w_all > 0.020) & (w_all < 0.14))
        | ((w_all > -0.03) & (w_all <= 0.025) & (luma_all < shadow_luma_thr))
    )
    erode_mask = erode_inner | erode_rim
    if protect_from_idx is not None and protect_from_idx < len(erode_mask):
        erode_mask[protect_from_idx:] = False
    n_eroded = int(erode_mask.sum())
    if n_eroded > 0:
        keep_t = torch.from_numpy(~erode_mask).cuda()
        with torch.no_grad():
            gm._xyz = torch.nn.Parameter(gm._xyz.detach()[keep_t], requires_grad=True)
            gm._features_dc = torch.nn.Parameter(gm._features_dc.detach()[keep_t], requires_grad=True)
            gm._features_rest = torch.nn.Parameter(gm._features_rest.detach()[keep_t], requires_grad=True)
            gm._opacity = torch.nn.Parameter(gm._opacity.detach()[keep_t], requires_grad=True)
            gm._scaling = torch.nn.Parameter(gm._scaling.detach()[keep_t], requires_grad=True)
            gm._rotation = torch.nn.Parameter(gm._rotation.detach()[keep_t], requires_grad=True)
            gm._obj_id = gm._obj_id[keep_t]

    # ------------------------------------------------------------------
    # Stage 2: Support-Slab Isolated 3DGS Rendering + Frontal LaMa + Homography Transfer
    # Temporarily hide Gaussians outside the thin support slab (-0.25 <= w <= +0.14m):
    #  - w > +0.14m: hides foreground clutter (vases/sofas/opposite walls) in front of the plane
    #  - w < -0.25m: hides adjacent rooms / back geometry behind walls or below floors
    # ------------------------------------------------------------------
    with torch.no_grad():
        xyz_cur = gm._xyz.detach().cpu().numpy()
        w_cur = (xyz_cur - p0[None, :]) @ n_vec
        outside_slab = torch.from_numpy((w_cur > 0.14) | (w_cur < -0.25)).cuda()
        saved_off_op = gm._opacity.detach()[outside_slab].clone() if torch.any(outside_slab) else None
        if saved_off_op is not None:
            gm._opacity.data[outside_slab] = -20.0

    # Recompute exact plane-projected target center in refined (u, v, n) frame
    rel_obj_ref = pts_obj - p0[None, :]
    u_o_ref = rel_obj_ref @ u_vec
    v_o_ref = rel_obj_ref @ v_vec
    cu = 0.5 * (float(np.percentile(u_o_ref, 2)) + float(np.percentile(u_o_ref, 98)))
    cv_c = 0.5 * (float(np.percentile(v_o_ref, 2)) + float(np.percentile(v_o_ref, 98)))
    span = max(
        float(np.percentile(u_o_ref, 98) - np.percentile(u_o_ref, 2)),
        float(np.percentile(v_o_ref, 98) - np.percentile(v_o_ref, 2)),
        0.35,
    )
    target_pt = (p0 + cu * u_vec + cv_c * v_vec).astype(np.float32)

    W, H, f_cam = 512, 512, 460.0
    # Dynamic camera standoff: preserves exact 1.25-2.05m for normal furniture, scales up for wide wall windows/paintings
    if span <= 1.05:
        cam_h = float(np.clip(span * 2.25, 1.25, 2.05))
        dist_obl = float(np.clip(span * 2.10, 1.25, 1.95))
    else:
        cam_h = float(np.clip(span * 1.65, 1.85, 5.80))
        dist_obl = float(np.clip(span * 1.55, 1.75, 5.40))

    eye_frontal = target_pt + cam_h * n_vec
    cam0, c2w0, w2c0 = make_lookat_cam(eye_frontal, target_pt, v_vec, W, H, f_cam)

    # Cams 1..4: 4 oblique surround cameras at 52 deg elevation off the support plane
    oblique_cams = []
    elev = np.deg2rad(52.0)
    for az_deg in (20.0, 110.0, 200.0, 290.0):
        az = np.deg2rad(az_deg)
        eye_o = (
            target_pt
            + dist_obl * np.cos(elev) * (np.cos(az) * u_vec + np.sin(az) * v_vec)
            + dist_obl * np.sin(elev) * n_vec
        ).astype(np.float32)
        oblique_cams.append(make_lookat_cam(eye_o, target_pt, n_vec, W, H, f_cam))

    bg_zero = torch.zeros(3, dtype=torch.float32, device="cuda")
    bg_one = torch.ones(3, dtype=torch.float32, device="cuda")

    @torch.no_grad()
    def render_rgb_alpha(cam_obj):
        p_0 = render(cam_obj, gm, pipe, bg_zero)
        p_1 = render(cam_obj, gm, pipe, bg_one)
        rgb0 = torch.clamp(p_0["render"], 0.0, 1.0)
        rgb1 = torch.clamp(p_1["render"], 0.0, 1.0)
        trans = torch.clamp((rgb1 - rgb0).mean(dim=0), 0.0, 1.0)
        alpha = 1.0 - trans
        return rgb0, alpha

    # Render Cam 0 true 3DGS frontal view + exact alpha hole mask
    rgb0_t, alpha0_t = render_rgb_alpha(cam0)
    rgb0_np = rgb0_t.permute(1, 2, 0).cpu().numpy()
    alpha0_np = alpha0_t.cpu().numpy()

    # Project removed object footprint into Cam 0 to seed connected hole mask
    pts_c0 = (pts_obj @ w2c0[:3, :3].T) + w2c0[:3, 3]
    u0 = np.clip(np.round(f_cam * pts_c0[:, 0] / np.maximum(pts_c0[:, 2], 1e-4) + W * 0.5).astype(np.int32), 0, W - 1)
    v0 = np.clip(np.round(f_cam * pts_c0[:, 1] / np.maximum(pts_c0[:, 2], 1e-4) + H * 0.5).astype(np.int32), 0, H - 1)
    foot0 = np.zeros((H, W), dtype=bool)
    foot0[v0, u0] = True
    foot0 = binary_fill_holes(binary_dilation(foot0, iterations=3))

    # Exact empty-alpha pixels connected to the removed object
    empty0 = binary_dilation(alpha0_np < 0.92, iterations=2)
    comp_lbl, n_comp = label(empty0)
    conn_empty0 = np.zeros((H, W), dtype=bool)
    if n_comp > 0:
        seed0 = binary_dilation(foot0, iterations=14)
        touching = np.unique(comp_lbl[seed0 & (comp_lbl > 0)])
        if len(touching) > 0:
            near0 = distance_transform_edt(~foot0) <= 155
            conn_empty0 = np.isin(comp_lbl, touching) & near0

    inpaint_mask0 = binary_dilation(foot0 | conn_empty0, iterations=6)
    inpaint_mask0[:10, :] = False
    inpaint_mask0[-10:, :] = False
    inpaint_mask0[:, :10] = False
    inpaint_mask0[:, -10:] = False

    if int(inpaint_mask0.sum()) < 20:
        if saved_off_op is not None:
            with torch.no_grad():
                gm._opacity.data[outside_slab] = saved_off_op
        return 0

    # Fill any unrelated low-alpha voids outside inpaint_mask0 (e.g. beyond room borders) so LaMa sees pristine context
    lama_in0 = rgb0_np.copy()
    out_low = (alpha0_np < 0.75) & (~inpaint_mask0)
    valid_ctx = (alpha0_np >= 0.85) & (~inpaint_mask0)
    if np.any(out_low) and np.any(valid_ctx):
        _, nidx = distance_transform_edt(~valid_ctx, return_indices=True)
        lama_in0[out_low] = lama_in0[nidx[0][out_low], nidx[1][out_low]]

    with torch.no_grad():
        img_t = torch.from_numpy(lama_in0).permute(2, 0, 1).unsqueeze(0).cuda()
        msk_t = torch.from_numpy(inpaint_mask0.astype(np.float32)).unsqueeze(0).unsqueeze(0).cuda()
        pred0 = lama(img_t, msk_t)
        if isinstance(pred0, (tuple, list)):
            pred0 = pred0[0]
        pred0_np = pred0.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)
        if float(np.percentile(pred0_np, 99)) > 10.0:
            pred0_np = pred0_np / 255.0
        pred0_np = np.clip(pred0_np, 0.0, 1.0)
        target0_np = np.where(inpaint_mask0[:, :, None], pred0_np, rgb0_np).astype(np.float32)

    # Precompute 3D plane intersection for Cam 0
    pts_w0, depth_p0, valid_p0 = ray_plane_intersect_grid(c2w0, W, H, f_cam, f_cam, W * 0.5, H * 0.5, n_vec, p0)

    # Build multi-view consistent targets for Cams 1..4 via exact ray-plane reprojection from Cam 0
    train_views = []
    sup0 = binary_dilation(inpaint_mask0, iterations=18)
    train_views.append(
        (
            cam0,
            torch.from_numpy(target0_np).permute(2, 0, 1).cuda(),
            torch.from_numpy(depth_p0).cuda(),
            torch.from_numpy(inpaint_mask0).cuda(),
            torch.from_numpy(sup0).cuda(),
            1.0,
        )
    )

    for cam_o, c2w_o, _ in oblique_cams:
        rgb_o_t, _ = render_rgb_alpha(cam_o)
        rgb_o_np = rgb_o_t.permute(1, 2, 0).cpu().numpy()
        pts_wo, depth_po, valid_po = ray_plane_intersect_grid(c2w_o, W, H, f_cam, f_cam, W * 0.5, H * 0.5, n_vec, p0)
        pts_in_c0 = (pts_wo.reshape(-1, 3) @ w2c0[:3, :3].T) + w2c0[:3, 3]
        z_c0 = pts_in_c0[:, 2].reshape(H, W)
        u_map = (f_cam * (pts_in_c0[:, 0].reshape(H, W) / np.maximum(z_c0, 1e-4)) + W * 0.5).astype(np.float32)
        v_map = (f_cam * (pts_in_c0[:, 1].reshape(H, W) / np.maximum(z_c0, 1e-4)) + H * 0.5).astype(np.float32)

        warped_rgb = cv2.remap(pred0_np, u_map, v_map, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = (
            cv2.remap(inpaint_mask0.astype(np.float32), u_map, v_map, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            > 0.5
        )
        warped_mask &= valid_po & (z_c0 > 0.1)
        if int(warped_mask.sum()) < 20:
            continue
        target_o_np = np.where(warped_mask[:, :, None], warped_rgb, rgb_o_np).astype(np.float32)
        sup_o = binary_dilation(warped_mask, iterations=14)
        train_views.append(
            (
                cam_o,
                torch.from_numpy(target_o_np).permute(2, 0, 1).cuda(),
                torch.from_numpy(depth_po).cuda(),
                torch.from_numpy(warped_mask).cuda(),
                torch.from_numpy(sup_o).cuda(),
                0.55,
            )
        )

    # ------------------------------------------------------------------
    # Stage 3: Initialize Plane-Aligned Hole Gaussians & 5-View Local Optimization
    # ------------------------------------------------------------------
    stride = 2
    sub_m = np.zeros_like(inpaint_mask0)
    sub_m[::stride, ::stride] = inpaint_mask0[::stride, ::stride] & valid_p0[::stride, ::stride]
    sy, sx = np.where(sub_m)
    if len(sy) < 10:
        if saved_off_op is not None:
            with torch.no_grad():
                gm._opacity.data[outside_slab] = saved_off_op
        return 0

    new_xyz_np = pts_w0[sy, sx].astype(np.float32)
    new_rgb_np = pred0_np[sy, sx].astype(np.float32)
    # Half-space plane clipping at multi-plane intersections (small 3.5cm overlap seals corner seam cleanly)
    if clip_planes:
        keep_clip = np.ones(len(new_xyz_np), dtype=bool)
        for n_c, p0_c in clip_planes:
            keep_clip &= ((new_xyz_np - p0_c[None, :]) @ n_c) >= -0.035
        new_xyz_np = new_xyz_np[keep_clip]
        new_rgb_np = new_rgb_np[keep_clip]
        if len(new_xyz_np) < 10:
            if saved_off_op is not None:
                with torch.no_grad():
                    gm._opacity.data[outside_slab] = saved_off_op
            return 0
    n_new = len(new_xyz_np)

    px_world = cam_h / f_cam
    disc_r = max(px_world * stride * 0.85, 0.0065)
    max_reg_scale = max(0.045, disc_r * 3.5)
    max_prune_scale = max(0.060, disc_r * 5.0)
    q_plane = normal_to_quat_wxyz(n_vec)

    new_xyz = torch.from_numpy(new_xyz_np).cuda()
    new_fdc = RGB2SH(torch.from_numpy(new_rgb_np).cuda()).unsqueeze(1)
    n_rest = gm._features_rest.shape[1]
    new_frest = torch.zeros((n_new, n_rest, 3), dtype=torch.float32, device="cuda")
    new_op = inverse_sigmoid(torch.full((n_new, 1), 0.85, dtype=torch.float32, device="cuda"))
    new_sc = torch.log(torch.tensor([[disc_r, disc_r, 0.0018]], dtype=torch.float32, device="cuda").repeat(n_new, 1))
    new_rot = torch.from_numpy(np.tile(q_plane, (n_new, 1))).cuda()

    n_orig = gm._xyz.shape[0]
    with torch.no_grad():
        gm._xyz = torch.nn.Parameter(torch.cat([gm._xyz.detach(), new_xyz], dim=0), requires_grad=True)
        gm._features_dc = torch.nn.Parameter(torch.cat([gm._features_dc.detach(), new_fdc], dim=0), requires_grad=True)
        gm._features_rest = torch.nn.Parameter(torch.cat([gm._features_rest.detach(), new_frest], dim=0), requires_grad=True)
        gm._opacity = torch.nn.Parameter(torch.cat([gm._opacity.detach(), new_op], dim=0), requires_grad=True)
        gm._scaling = torch.nn.Parameter(torch.cat([gm._scaling.detach(), new_sc], dim=0), requires_grad=True)
        gm._rotation = torch.nn.Parameter(torch.cat([gm._rotation.detach(), new_rot], dim=0), requires_grad=True)
        gm._obj_id = torch.cat([gm._obj_id, torch.zeros((n_new,), dtype=torch.int32, device="cuda")], dim=0)

    # Freeze all original scene Gaussians via zero-gradient hooks on [:n_orig]
    hooks = []

    def make_freeze_hook(n_keep):
        def _hook(grad):
            if grad is not None:
                grad[:n_keep] = 0.0
            return grad
        return _hook

    for p in (gm._xyz, gm._features_dc, gm._features_rest, gm._opacity, gm._scaling, gm._rotation):
        hooks.append(p.register_hook(make_freeze_hook(n_orig)))

    opt = torch.optim.Adam(
        [
            {"params": [gm._xyz], "lr": 0.00025},
            {"params": [gm._features_dc], "lr": 0.008},
            {"params": [gm._features_rest], "lr": 0.0005},
            {"params": [gm._opacity], "lr": 0.04},
            {"params": [gm._scaling], "lr": 0.005},
            {"params": [gm._rotation], "lr": 0.002},
        ]
    )

    n_views = len(train_views)
    for it in range(iters):
        prog = it / max(iters - 1, 1)
        lrf = 0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * prog))
        for pg, base_lr in zip(opt.param_groups, (0.00025, 0.008, 0.0005, 0.04, 0.005, 0.002)):
            pg["lr"] = base_lr * lrf

        v_idx = 0 if (it % 2 == 0) else (1 + (it // 2) % max(n_views - 1, 1)) if n_views > 1 else 0
        cam_v, tgt_rgb, tgt_depth, hole_m, sup_m, v_w = train_views[v_idx]

        pkg = render(cam_v, gm, pipe, bg_zero)
        pred_rgb = pkg["render"]
        pred_depth = pkg["render_depth"].squeeze(0)

        m3 = sup_m.unsqueeze(0).float()
        pred_m = pred_rgb * m3
        tgt_m = tgt_rgb * m3
        l_l1 = torch.abs(pred_m - tgt_m).sum() / (m3.sum() * 3.0 + 1e-6)
        _, ssim_val = ssim(pred_m, tgt_m)
        l_ssim = 1.0 - ssim_val

        l_depth = torch.abs(pred_depth[hole_m] - tgt_depth[hole_m]).mean() if torch.any(hole_m) else 0.0

        new_sc_lin = gm.get_scaling[n_orig:]
        s_sorted, _ = torch.sort(new_sc_lin, dim=1)
        l_flat = torch.relu(s_sorted[:, 0] - 0.002).mean()
        l_needle = torch.relu(s_sorted[:, 2] / (s_sorted[:, 1] + 1e-5) - 3.5).mean()
        l_size = torch.relu(s_sorted[:, 2] - max_reg_scale).mean()

        loss = v_w * (0.8 * l_l1 + 0.2 * l_ssim + 0.25 * l_depth) + 0.05 * l_flat + 0.01 * l_needle + 0.05 * l_size
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    for h in hooks:
        h.remove()

    # Restore all temporarily hidden off-slab scene Gaussians losslessly before final pruning
    with torch.no_grad():
        if saved_off_op is not None:
            gm._opacity.data[:n_orig][outside_slab] = saved_off_op
        new_op_lin = gm.get_opacity[n_orig:].squeeze(-1)
        new_sc_lin = gm.get_scaling[n_orig:]
        s_sorted, _ = torch.sort(new_sc_lin, dim=1)
        bad_new = (new_op_lin < 0.04) | (s_sorted[:, 2] > max_prune_scale) | ((s_sorted[:, 2] / (s_sorted[:, 1] + 1e-5)) > 7.0)
        if clip_planes:
            new_xyz_cur = gm._xyz.detach()[n_orig:]
            for n_c, p0_c in clip_planes:
                nc_t = torch.from_numpy(n_c).cuda()
                p0c_t = torch.from_numpy(p0_c).cuda()
                bad_new = bad_new | (((new_xyz_cur - p0c_t[None, :]) @ nc_t) < -0.040)
        if torch.any(bad_new):
            keep_all = torch.ones(gm._xyz.shape[0], dtype=torch.bool, device="cuda")
            keep_all[n_orig:] = ~bad_new
            gm._xyz = torch.nn.Parameter(gm._xyz.detach()[keep_all], requires_grad=True)
            gm._features_dc = torch.nn.Parameter(gm._features_dc.detach()[keep_all], requires_grad=True)
            gm._features_rest = torch.nn.Parameter(gm._features_rest.detach()[keep_all], requires_grad=True)
            gm._opacity = torch.nn.Parameter(gm._opacity.detach()[keep_all], requires_grad=True)
            gm._scaling = torch.nn.Parameter(gm._scaling.detach()[keep_all], requires_grad=True)
            gm._rotation = torch.nn.Parameter(gm._rotation.detach()[keep_all], requires_grad=True)
            gm._obj_id = gm._obj_id[keep_all]
        n_added_final = gm._xyz.shape[0] - n_orig

    print(
        f"[Refine] Hole #{hole.get('obj_id')} ({hole.get('class_name', '')}) [{plane_type}, n={np.round(n_vec, 2).tolist()}]: "
        f"eroded -{n_eroded:,} shadow/rim splats, refined +{n_added_final:,} 3DGS splats "
        f"across {n_views} views ({iters} iters).",
        flush=True,
    )
    return n_added_final


def refine_multi_plane_hole(
    gm: GaussianModel,
    hole: dict,
    lama,
    pipe: SimplePipe,
    interior_pt: np.ndarray,
    iters: int = 200,
    max_planes: int = 3,
):
    """Multi-Plane Support Decomposition + Half-Space Clipped 3DGS Local Inpainting.
    Automatically decomposes corner/wall-adjacent holes into 1..3 orthogonal support planes
    (e.g., floor + back wall + side wall) and inpaints each plane cleanly with intersection clipping.
    """
    pts_obj = np.asarray(hole["footprint_xyz"], dtype=np.float32)
    if len(pts_obj) < 10:
        return 0, []
    with torch.no_grad():
        xyz_np = gm._xyz.detach().cpu().numpy()
        op_np = gm.get_opacity.detach().squeeze(-1).cpu().numpy()
    planes = detect_support_planes(xyz_np, op_np, pts_obj, interior_pt, max_planes=max_planes)
    if not planes:
        return 0, []
    print(
        f"[MultiPlane] Hole #{hole.get('obj_id')} ({hole.get('class_name', '')}): "
        f"decomposed into {len(planes)} support plane(s): {[p[2] for p in planes]}",
        flush=True,
    )
    total_added = 0
    n_scene_orig = gm._xyz.shape[0]
    for i, p_i in enumerate(planes):
        others = [(planes[j][0], planes[j][1]) for j in range(len(planes)) if j != i]
        total_added += refine_single_hole(
            gm, hole, lama, pipe, interior_pt=interior_pt, iters=iters,
            plane_override=p_i, clip_planes=others if others else None,
            protect_from_idx=n_scene_orig if i > 0 else None,
        )
    return total_added, planes


def resolve_interior_point(gm: GaussianModel, traj_path: Optional[str], in_ply: str) -> np.ndarray:
    """Resolve room-interior reference point from trajectory cameras (preferred) or scene median."""
    candidates = []
    if traj_path:
        candidates.append(traj_path)
    ply_dir = os.path.dirname(os.path.abspath(in_ply))
    candidates.append(os.path.join(ply_dir, "traj_est.npy"))
    candidates.append(os.path.join(os.path.dirname(ply_dir), "traj_est.npy"))

    for cand in candidates:
        if cand and os.path.isfile(cand):
            try:
                traj = np.load(cand)
                if traj.ndim == 3 and traj.shape[1:] == (4, 4) and len(traj) > 0:
                    cam_mean = traj[:, :3, 3].mean(axis=0).astype(np.float32)
                    print(f"[Refine] Using trajectory interior reference from {cand}: {np.round(cam_mean, 3).tolist()}", flush=True)
                    return cam_mean
            except Exception:
                pass
    with torch.no_grad():
        med = np.median(gm._xyz.detach().cpu().numpy(), axis=0).astype(np.float32)
    return med


def main():
    parser = argparse.ArgumentParser(description="3DGS-Native Arbitrary-Plane Multi-View LaMa Inpainting & Local Refinement")
    parser.add_argument("--in_ply", required=True)
    parser.add_argument("--holes_json", required=True)
    parser.add_argument("--out_ply", required=True)
    parser.add_argument("--lama_path", default="/home/czl/Code/DualMap/model/big-lama.pt")
    parser.add_argument("--traj_path", default="", help="Optional traj_est.npy for room-interior normal orientation")
    parser.add_argument("--iters", type=int, default=240, help="Local 3DGS refinement iterations per hole")
    parser.add_argument("--multi_plane", action="store_true", default=False, help="Enable multi-plane support decomposition with half-space intersection clipping")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[Refine] Loading 3DGS PLY: {args.in_ply}", flush=True)
    gm = load_ply_with_obj_id(args.in_ply)
    interior_pt = resolve_interior_point(gm, args.traj_path or None, args.in_ply)
    print(f"[Refine] Loading LaMa: {args.lama_path}", flush=True)
    lama = torch.jit.load(args.lama_path, map_location="cuda").eval()
    pipe = SimplePipe()

    with open(args.holes_json, "r", encoding="utf-8") as f:
        holes = json.load(f)

    total_added = 0
    for hole in holes:
        if args.multi_plane:
            n_add, _ = refine_multi_plane_hole(gm, hole, lama, pipe, interior_pt=interior_pt, iters=args.iters)
            total_added += n_add
        else:
            total_added += refine_single_hole(gm, hole, lama, pipe, interior_pt=interior_pt, iters=args.iters)

    gm.save_ply_with_obj_id(args.out_ply)
    print(
        f"[Refine] Done in {time.time() - t0:.2f}s | {len(holes)} hole(s) refined (+{total_added:,} splats) -> {args.out_ply}",
        flush=True,
    )


if __name__ == "__main__":
    main()
