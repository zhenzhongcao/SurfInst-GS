#!/usr/bin/env python3
"""Plug-in Embodied Mobile Manipulation Module for SurfInst-GS Studio.
Adds a single toggleable section ('5. Embodied Robot Mode') to GSInstanceStudio:
  - Disabled by default: ZERO startup latency, ZERO extra VRAM, 100% original SurfInst-GS UX.
  - Enabled on demand (lazy-loaded in ~1.5s):
      * Local Qwen3-VL-2B-Instruct 3-way task planner (pick_place / fetch / navigate, 中/EN)
      * Reuses SurfInst-GS SigLIP2-SO400M + live ObjectSplatState instances (zero duplicate VRAM!)
      * Exact 2.5D Splat-Nav corridor planning directly on the LIVE edited 3DGS scene
        (delete/move an obstacle chair in Section 3 -> robot automatically navigates through!)
      * Compiled C++ GPD Top-8 6-DoF grasp synthesis + live candidate switcher + 4-DOF IK arm
      * 6-DoF Surface-Conformal placement writes directly back into SurfInst-GS ObjectSplatState,
        so native Geo-IDW / HQ LaMa Inpaint / Gizmo / Undo / Export PLY all work seamlessly!
      * Floating Two-Column Top-Left HUD: Live GPU Robot First-Person RGB | Query & 2.5D Plan
      * Stage-by-stage flat floor-projected corridor & trajectory display (auto-clears on Done).
"""
import os
import re
import sys
import json
import time
import atexit
import struct
import tempfile
import threading
import subprocess
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import open3d as o3d
import trimesh
import viser
from PIL import Image as PILImage, ImageDraw as PILDraw, ImageFont as PILFont
from scipy.spatial import HalfspaceIntersection, cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog
from scipy.ndimage import label as cc_label, binary_dilation, binary_erosion, binary_fill_holes

os.environ.setdefault("HF_HUB_OFFLINE", "1")
SPLATNAV_DIR = os.environ.get("SURFINST_SPLATNAV_DIR", "/home/czl/Code/splatnav")
GRASPSPLATS_DIR = os.environ.get("SURFINST_GRASPSPLATS_DIR", "/home/czl/Code/GraspSplats")
if SPLATNAV_DIR and os.path.isdir(SPLATNAV_DIR) and SPLATNAV_DIR not in sys.path:
    sys.path.insert(0, SPLATNAV_DIR)
if GRASPSPLATS_DIR and os.path.isdir(GRASPSPLATS_DIR) and GRASPSPLATS_DIR not in sys.path:
    sys.path.insert(0, GRASPSPLATS_DIR)

VLM_DIR = os.environ.get("SURFINST_VLM_DIR", "/home/czl/Code/data/models/Qwen3-VL-2B-Instruct")
GPD_BIN = os.environ.get("SURFINST_GPD_BIN", os.path.join(GRASPSPLATS_DIR, "gpd/build/detect_grasps"))
GPD_CFG = os.environ.get("SURFINST_GPD_CFG", os.path.join(GRASPSPLATS_DIR, "grasp_cfg/gpd_params_local.cfg"))
FRANKA_MESH_DIR = os.environ.get("SURFINST_FRANKA_MESH_DIR", os.path.join(GRASPSPLATS_DIR, "urdf/franka_description/meshes/visual"))
GSICPSLAM_PY = os.environ.get("GSICP_PY", "/home/czl/miniconda3/envs/gsicpslam/bin/python")
CUDA_FPV_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cuda_fpv_worker.py")


# ---------------------------------------------------------------------------
# Math & Geometry Helpers
# ---------------------------------------------------------------------------
def _o3d_vf(mesh: o3d.geometry.TriangleMesh):
    mesh.compute_vertex_normals()
    return np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.triangles, dtype=np.int32)


def _rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_wxyz_to_R(wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in wxyz]
    n = np.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _R_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q_xyzw = Rotation.from_matrix(R).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)


def _align_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = v_from / (np.linalg.norm(v_from) + 1e-8)
    b = v_to / (np.linalg.norm(v_to) + 1e-8)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.9999:
        return np.eye(3, dtype=np.float64)
    if c < -0.9999:
        perp = np.cross(a, np.array([1.0, 0.0, 0.0])) if abs(a[0]) < 0.8 else np.cross(a, np.array([0.0, 1.0, 0.0]))
        perp /= (np.linalg.norm(perp) + 1e-8)
        K = np.array([[0, -perp[2], perp[1]], [perp[2], 0, -perp[0]], [-perp[1], perp[0], 0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s + 1e-12))


def _obj_world_pts(st) -> np.ndarray:
    R = _quat_wxyz_to_R(st.wxyz)
    return ((st.xyz_local.astype(np.float64) * float(st.scale)) @ R.T + st.position.astype(np.float64)[None, :]).astype(np.float32)


def _obj_world_covs(st) -> np.ndarray:
    R = _quat_wxyz_to_R(st.wxyz)
    s2 = float(st.scale) ** 2
    return (s2 * np.einsum("ij,njk,lk->nil", R, st.covariances.astype(np.float64), R)).astype(np.float32)


def _polytope_floor_decal(A: np.ndarray, b: np.ndarray, z_floor: float, z_slice: float):
    A2, b2 = A[:, :2], b - A[:, 2] * z_slice
    norms = np.linalg.norm(A2, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-6
    A2, b2, norms = A2[valid], b2[valid], norms[valid]
    res = linprog([0.0, 0.0, -1.0], A_ub=np.hstack([A2, norms]), b_ub=b2,
                  bounds=[(-20, 20), (-20, 20), (0, 10)], method="highs")
    if not res.success or res.x[2] < 1e-4:
        return None, None
    try:
        hs = HalfspaceIntersection(np.hstack([A2, -b2[:, None]]), res.x[:2])
        pts2 = hs.intersections
        if len(pts2) < 3:
            return None, None
        c = pts2.mean(axis=0)
        pts2 = pts2[np.argsort(np.arctan2(pts2[:, 1] - c[1], pts2[:, 0] - c[0]))]
        k = len(pts2)
        verts = np.column_stack([pts2, np.full(k, z_floor)]).astype(np.float32)
        faces = np.asarray([[0, i, i + 1] for i in range(1, k - 1)], dtype=np.int32)
        return pts2.astype(np.float32), (verts, faces)
    except Exception:
        return None, None


def _make_tube_mesh(pts: np.ndarray, radius: float = 0.018, sides: int = 8):
    pts = np.asarray(pts, dtype=np.float32)
    if len(pts) < 2:
        return None
    verts, faces = [], []
    angles = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for i in range(len(pts)):
        t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        t /= (np.linalg.norm(t) + 1e-8)
        up = np.array([0, 0, 1], np.float32) if abs(t[2]) < 0.9 else np.array([1, 0, 0], np.float32)
        u = np.cross(t, up); u /= (np.linalg.norm(u) + 1e-8)
        v = np.cross(t, u)
        verts.append(pts[i] + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v))
        if i > 0:
            b0, b1 = (i - 1) * sides, i * sides
            for s in range(sides):
                sn = (s + 1) % sides
                faces.append([b0 + s, b1 + s, b1 + sn]); faces.append([b0 + s, b1 + sn, b0 + sn])
    return np.vstack(verts).astype(np.float32), np.asarray(faces, dtype=np.int32)


def _make_obb_edges(pts: np.ndarray) -> np.ndarray:
    """Tight gravity-aligned 3D Oriented Bounding Box (OBB) via PCA-trimmed 2D cv2.minAreaRect.
    Strictly hugs rotated furniture (tables, sofas, chairs, cushions) at any yaw angle — zero AABB skew!"""
    pts = np.asarray(pts, dtype=np.float32)
    z0, z1 = float(np.percentile(pts[:, 2], 2.0)), float(np.percentile(pts[:, 2], 98.0))
    if z1 - z0 < 0.03:
        z0 -= 0.015; z1 += 0.015
    xy = pts[:, :2].astype(np.float64)
    # Trim 2% outliers along object's OWN 2D principal axes (rotation-invariant!) so stray floaters never inflate OBB
    if len(xy) >= 25:
        c0 = np.median(xy, axis=0)
        _, _, vt = np.linalg.svd(xy - c0[None, :], full_matrices=False)
        proj = (xy - c0[None, :]) @ vt.T
        lo = np.percentile(proj, 2.0, axis=0)
        hi = np.percentile(proj, 98.0, axis=0)
        inb = (proj[:, 0] >= lo[0]) & (proj[:, 0] <= hi[0]) & (proj[:, 1] >= lo[1]) & (proj[:, 1] <= hi[1])
        xy_core = xy[inb] if inb.sum() >= 10 else xy
    else:
        xy_core = xy
    hull = cv2.convexHull(xy_core.astype(np.float32))
    rect = cv2.minAreaRect(hull)
    box2 = cv2.boxPoints(rect).astype(np.float32)  # (4, 2) ordered CCW/CW around rectangle
    bot = np.column_stack([box2, np.full(4, z0, dtype=np.float32)])
    top = np.column_stack([box2, np.full(4, z1, dtype=np.float32)])
    c = np.vstack([bot, top])
    return np.stack([[c[a], c[b]] for a, b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]], axis=0)


_FLAT_LAY_KEYWORDS = (
    "pillow", "cushion", "book", "magazine", "notebook", "laptop", "tablet",
    "tray", "plate", "towel", "cloth", "blanket", "paper", "folder",
    "keyboard", "remote", "phone", "mat", "pad", "抱枕", "靠枕", "书", "本子", "托盘", "毛巾",
)


def _should_lay_flat(obj_label: str = "", target_en: str = "") -> bool:
    """Only soft/flat/leaning items (pillows, books, trays) lay flat onto surfaces;
    upright objects (vases, bottles, mugs, lamps, plants, bowls) MUST stay upright!"""
    txt = f"{obj_label} {target_en}".lower()
    return any(k in txt for k in _FLAT_LAY_KEYWORDS)


def pick_best_standoff(obj_pts: np.ndarray, free_pts: np.ndarray, from_xy: np.ndarray,
                       ideal_dist: float = 0.34, obstacle_pts: np.ndarray = None, zf: float = 0.0) -> np.ndarray:
    """Pick the most natural, unobstructed, open-front walkable standoff pose facing obj_pts.
    Uses 36-sector angularly diverse sampling + 3D swept-arm line-of-sight clearance above support seat
    height so the robot ALWAYS approaches from the open front of armchairs/sofas and NEVER punches
    its right-mounted arm through an armrest or backrest!"""
    c_xyz = np.median(obj_pts, axis=0).astype(np.float32)
    c_xy = c_xyz[:2]
    d_obj, _ = cKDTree(obj_pts[:, :2]).query(free_pts[:, :2])

    # Angularly diverse 36-sector sampling across ALL 360 deg within d_obj <= 1.15m
    # (prevents closer side-armrest cells from crowding out open-front seat cells!)
    in_ring = np.where((d_obj >= 0.16) & (d_obj <= 1.15))[0]
    if len(in_ring) < 20:
        ring_idx = np.argsort(np.abs(d_obj - ideal_dist))[:min(140, len(free_pts))]
    else:
        angs = np.arctan2(free_pts[in_ring, 1] - c_xy[1], free_pts[in_ring, 0] - c_xy[0])
        secs = np.floor((angs + np.pi) / (2.0 * np.pi) * 36.0).astype(int) % 36
        sel = [in_ring[secs == s][np.argsort(d_obj[in_ring[secs == s]])[:4]] for s in range(36) if np.any(secs == s)]
        ring_idx = np.concatenate(sel)
    cand_pts = free_pts[ring_idx]

    # Local openness: count nearby walkable cells within 0.45m (avoids cramped wall/sofa gaps!)
    free_tree = cKDTree(free_pts[:, :2])
    nbr_counts = np.array([len(free_tree.query_ball_point(p[:2], r=0.45)) for p in cand_pts], dtype=np.float32)
    openness = nbr_counts / max(float(nbr_counts.max()), 1.0)

    # 3D Swept-Arm Clearance check strictly ABOVE support seat top (catches armrests & backrests, clears open seat!)
    hits_arr = np.zeros(len(cand_pts), dtype=np.float32)
    if obstacle_pts is not None and len(obstacle_pts) >= 20:
        z_seat_clear = max(float(np.percentile(obj_pts[:, 2], 15)) + 0.10, float(zf) + 0.25)
        near_m = (
            (np.linalg.norm(obstacle_pts[:, :2] - c_xy[None, :], axis=1) < 1.55)
            & (obstacle_pts[:, 2] >= z_seat_clear)
            & (obstacle_pts[:, 2] <= float(zf) + 1.45)
        )
        obs_local = obstacle_pts[near_m]
        if len(obs_local) >= 15:
            if len(obs_local) > 22000:
                obs_local = obs_local[:: max(1, len(obs_local) // 22000)]
            obs_tree = cKDTree(obs_local)
            z_sh = float(zf) + 0.88
            z_mid = max(float(c_xyz[2]) + 0.05, z_seat_clear + 0.04)
            z_tgt_hi = max(float(c_xyz[2]) + 0.04, z_seat_clear + 0.02)
            z_tgt_lo = max(float(c_xyz[2]) + 0.02, z_seat_clear + 0.02)
            ts = np.linspace(0.16, 0.84, 9, dtype=np.float32)
            for ci, cp in enumerate(cand_pts):
                dxy = c_xy - cp[:2]
                fwd = dxy / max(float(np.linalg.norm(dxy)), 1e-4)
                right = np.array([fwd[1], -fwd[0]], dtype=np.float32)
                probes = []
                # Sweep right-mounted arm (+0.12*right), torso center (0.0), and left margin (-0.08*right)
                for lat in (0.12, 0.0, -0.08):
                    p_xy = cp[:2] + lat * right
                    t_xy = c_xy + 0.30 * lat * right
                    for z_s, z_e in ((z_sh, z_tgt_hi), (z_mid, z_tgt_lo)):
                        p0 = np.array([p_xy[0], p_xy[1], z_s], dtype=np.float32)
                        p1 = np.array([t_xy[0], t_xy[1], z_e], dtype=np.float32)
                        probes.append(p0[None, :] * (1.0 - ts[:, None]) + p1[None, :] * ts[:, None])
                probes = np.vstack(probes)
                probes = probes[np.linalg.norm(probes - c_xyz[None, :], axis=1) > 0.16]
                if len(probes) > 0:
                    hits_arr[ci] = float(sum(len(obs_tree.query_ball_point(q, r=0.10)) for q in probes))

    d_from = np.linalg.norm(cand_pts[:, :2] - from_xy[None, :2], axis=1)
    d_o = d_obj[ring_idx]
    # Flat comfort plateau [0.30m, 0.68m] so reachable open-front poses beat closer obstructed armrest corners!
    dist_pen = np.maximum(0.0, d_o - 0.68) * 2.5 + np.maximum(0.0, 0.30 - d_o) * 3.0
    score = dist_pen + 0.25 * d_from - 0.55 * openness + 1.40 * np.log1p(hits_arr)
    return cand_pts[int(np.argmin(score))].copy()


def _query_color_affinity(query_en: str, rgb: np.ndarray, opac: np.ndarray = None) -> tuple[bool, float]:
    """General 3DGS HSV color consistency score in [0, 1] when query_en mentions an explicit color."""
    ql = query_en.lower()
    # Map explicit color keywords to canonical color tag
    color_key = None
    for kw, key in (
        ("yellow", "yellow"), ("gold", "yellow"), ("orange", "orange"), ("red", "red"), ("coral", "red"),
        ("pink", "pink"), ("blue", "blue"), ("navy", "blue"), ("cyan", "blue"), ("purple", "purple"),
        ("violet", "purple"), ("green", "green"), ("white", "white"), ("black", "black"),
        ("gray", "gray"), ("grey", "gray"), ("brown", "brown"), ("beige", "beige"),
    ):
        if re.search(rf"\b{kw}\b", ql):
            color_key = key
            break
    if color_key is None or len(rgb) == 0:
        return False, 0.0
    m = (opac > 0.25) if (opac is not None and np.any(opac > 0.25)) else np.ones(len(rgb), dtype=bool)
    pts_rgb = rgb[m]
    if len(pts_rgb) > 4000:
        pts_rgb = pts_rgb[:: max(1, len(pts_rgb) // 4000)]
    u8 = (np.clip(pts_rgb, 0.0, 1.0) * 255.0).astype(np.uint8).reshape(-1, 1, 3)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    sat = hsv[:, 1].astype(np.float32) / 255.0
    val = hsv[:, 2].astype(np.float32) / 255.0
    hue = hsv[:, 0].astype(np.float32) * 2.0  # 0..360 deg
    hi_s = sat >= float(np.percentile(sat, 60))
    h_med = float(np.median(hue[hi_s])) if np.any(hi_s) else float(np.median(hue))
    s_med = float(np.median(sat[hi_s])) if np.any(hi_s) else float(np.median(sat))
    v_med = float(np.median(val))

    if color_key == "white":
        return True, float(np.clip((0.28 - s_med) / 0.20, 0.0, 1.0) * np.clip((v_med - 0.58) / 0.28, 0.0, 1.0))
    if color_key == "black":
        return True, float(np.clip((0.40 - v_med) / 0.22, 0.0, 1.0))
    if color_key == "gray":
        return True, float(np.clip((0.22 - s_med) / 0.16, 0.0, 1.0) * np.clip(1.0 - abs(v_med - 0.52) / 0.36, 0.0, 1.0))
    if color_key == "brown":
        dh = min(abs(h_med - 24.0), 360.0 - abs(h_med - 24.0))
        return True, float(np.exp(-0.5 * (dh / 18.0) ** 2) * np.clip((s_med - 0.15) / 0.35, 0.0, 1.0) * np.clip((0.68 - v_med) / 0.30, 0.0, 1.0))
    if color_key == "beige":
        dh = min(abs(h_med - 32.0), 360.0 - abs(h_med - 32.0))
        return True, float(np.exp(-0.5 * (dh / 20.0) ** 2) * np.clip((0.42 - s_med) / 0.22, 0.0, 1.0) * np.clip((v_med - 0.55) / 0.25, 0.0, 1.0))

    # Chromatic hues (tuned for real warm indoor 3DGS lighting)
    hue_spec = {
        "yellow": (44.0, 15.0, 0.22, 0.48),
        "orange": (19.0, 10.0, 0.28, 0.38),
        "red":    (2.0,  12.0, 0.28, 0.30),
        "pink":   (335.0, 20.0, 0.18, 0.45),
        "blue":   (218.0, 28.0, 0.16, 0.20),
        "purple": (272.0, 26.0, 0.18, 0.20),
        "green":  (120.0, 34.0, 0.18, 0.20),
    }
    h0, sig, s_min, v_min = hue_spec[color_key]
    dh = min(abs(h_med - h0), 360.0 - abs(h_med - h0))
    h_aff = float(np.exp(-0.5 * (dh / sig) ** 2))
    s_aff = float(np.clip((s_med - s_min * 0.5) / max(s_min, 0.12), 0.0, 1.0))
    v_aff = float(np.clip((v_med - v_min * 0.5) / max(v_min, 0.15), 0.0, 1.0))
    return True, h_aff * s_aff * v_aff


def compute_conformal_placement(dest_pts: np.ndarray, obj_pts: np.ndarray, approach_xy: np.ndarray = None,
                                obj_label: str = "", target_en: str = ""):
    """Physics-aware 6-DoF placement:
      - Flat/soft objects (pillows, books, trays): rotate broad face to lie flush/conformal on seat or tabletop.
      - Upright objects (trash cans, vases, bottles, mugs, lamps, plants, etc.): preserve natural upright +Z
        orientation (max <=5 deg tilt) and preserve TRUE bottom rim (1st percentile) so tall/hollow objects
        NEVER sink into tabletops!
      - Large tables/sofas: choose a reachable near-edge tabletop patch within natural robot arm reach (0.42-0.60m)
        instead of teleporting 1.5m to the far center of a 2.4m conference table!"""
    lay_flat = _should_lay_flat(obj_label, target_en)
    obj_pts64 = obj_pts.astype(np.float64)
    # Box-centered outlier filter (NEVER chop off the bottom of hollow/top-heavy objects like trash cans or vases!)
    p01, p99 = np.percentile(obj_pts64, 1.0, axis=0), np.percentile(obj_pts64, 99.0, axis=0)
    in_box = np.all((obj_pts64 >= p01 - 0.01) & (obj_pts64 <= p99 + 0.01), axis=1)
    obj_core = obj_pts64[in_box] if in_box.sum() >= 15 else obj_pts64
    obj_c = 0.5 * (np.percentile(obj_core, 2.0, axis=0) + np.percentile(obj_core, 98.0, axis=0))

    top_all = dest_pts[dest_pts[:, 2] >= float(np.percentile(dest_pts[:, 2], 70))]
    if len(top_all) < 20:
        top_all = dest_pts
    c_xy_med = np.median(top_all[:, :2], axis=0).astype(np.float64)
    c_xy = c_xy_med.copy()
    # If destination is large (e.g. 2.4m dining/conference table) and median center is beyond arm reach (>0.65m),
    # pick a clean tabletop spot ~24cm inward from the nearest table edge within comfortable arm reach (<=0.60m)!
    if approach_xy is not None:
        app_xy = np.asarray(approach_xy, dtype=np.float64)[:2]
        if float(np.linalg.norm(c_xy_med - app_xy)) > 0.65:
            top_xy = top_all[:, :2].astype(np.float64)
            d_app = np.linalg.norm(top_xy - app_xy[None, :], axis=1)
            k_near = min(20, len(top_xy))
            p_near = np.median(top_xy[np.argpartition(d_app, k_near - 1)[:k_near]], axis=0)
            in_vec = c_xy_med - p_near
            in_len = float(np.linalg.norm(in_vec))
            if in_len > 0.05:
                step_in = min(0.24, 0.55 * in_len)
                cand_xy = p_near + (step_in / in_len) * in_vec
            else:
                cand_xy = p_near.copy()
            # Keep strictly inside natural robot reach (<=0.64m from standoff)
            v_reach = cand_xy - app_xy
            r_dist = float(np.linalg.norm(v_reach))
            if r_dist > 0.64:
                cand_xy = app_xy + (0.64 / r_dist) * v_reach
            # Snap to nearest valid tabletop point
            c_xy = top_xy[int(np.argmin(np.linalg.norm(top_xy - cand_xy[None, :], axis=1)))].copy()

    d_xy = np.linalg.norm(dest_pts[:, :2] - c_xy[None, :], axis=1)
    core = dest_pts[d_xy < 0.24].astype(np.float64)
    if len(core) < 20:
        core = dest_pts[d_xy < max(0.32, float(np.percentile(d_xy, 15)))].astype(np.float64)
    if len(core) < 15:
        core = dest_pts.astype(np.float64)
    top_skin = core[core[:, 2] >= float(np.percentile(core[:, 2], 60))]
    if len(top_skin) < 12:
        top_skin = core

    _, _, Vt_s = np.linalg.svd(top_skin - top_skin.mean(0), full_matrices=False)
    n_surf = Vt_s[2]
    if n_surf[2] < 0:
        n_surf = -n_surf

    if lay_flat:
        _, _, Vt_o = np.linalg.svd(obj_core - obj_core.mean(0), full_matrices=False)
        n_obj = Vt_o[2]
        if n_obj[2] < 0:
            n_obj = -n_obj
        u_obj = Vt_o[0]
        if n_surf[2] < np.cos(np.deg2rad(38.0)):
            horiz = n_surf[:2] / (np.linalg.norm(n_surf[:2]) + 1e-8)
            n_surf = np.array([horiz[0] * np.sin(np.deg2rad(32.0)), horiz[1] * np.sin(np.deg2rad(32.0)), np.cos(np.deg2rad(32.0))], dtype=np.float64)
        n_surf /= (np.linalg.norm(n_surf) + 1e-8)

        R_align = _align_two_vectors(n_obj, n_surf)
        R_place = R_align
        if approach_xy is not None:
            dir_a = np.array([c_xy[0] - approach_xy[0], c_xy[1] - approach_xy[1], 0.0], dtype=np.float64)
            dir_a /= (np.linalg.norm(dir_a) + 1e-8)
            want_u = np.cross(n_surf, dir_a)
            want_u -= np.dot(want_u, n_surf) * n_surf
            cur_u = R_align @ u_obj
            cur_u -= np.dot(cur_u, n_surf) * n_surf
            if np.linalg.norm(want_u) > 1e-4 and np.linalg.norm(cur_u) > 1e-4:
                want_u /= np.linalg.norm(want_u); cur_u /= np.linalg.norm(cur_u)
                if np.dot(cur_u, want_u) < 0:
                    want_u = -want_u
                ang = float(np.arctan2(np.dot(np.cross(cur_u, want_u), n_surf), np.clip(np.dot(cur_u, want_u), -1.0, 1.0)))
                K = np.array([[0, -n_surf[2], n_surf[1]], [n_surf[2], 0, -n_surf[0]], [-n_surf[1], n_surf[0], 0]], dtype=np.float64)
                R_place = (np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)) @ R_align
    else:
        # Upright objects (trash can, vase, bottle, mug, lamp, plant, box): KEEP UPRIGHT (+Z -> near-vertical, max 5 deg!)
        max_tilt = np.deg2rad(5.0)
        if n_surf[2] < np.cos(max_tilt):
            horiz = n_surf[:2] / (np.linalg.norm(n_surf[:2]) + 1e-8)
            n_surf = np.array([horiz[0] * np.sin(max_tilt), horiz[1] * np.sin(max_tilt), np.cos(max_tilt)], dtype=np.float64)
        n_surf /= (np.linalg.norm(n_surf) + 1e-8)
        R_place = _align_two_vectors(np.array([0.0, 0.0, 1.0], dtype=np.float64), n_surf)

    rot_pts = (obj_core - obj_c[None, :]) @ R_place.T
    p_surf = np.median(top_skin, axis=0)
    # Strict non-penetration plane clearance: top 92% of tabletop minus true 1% bottom rim of object!
    surf_top_n = float(np.percentile((top_skin - p_surf[None, :]) @ n_surf, 92 if not lay_flat else 82))
    obj_bot_n = float(np.percentile(rot_pts @ n_surf, 0.8 if not lay_flat else 2.5))
    lift_plane = surf_top_n - obj_bot_n + (0.010 if not lay_flat else 0.006)

    cand_pts = rot_pts + p_surf[None, :]
    dists_xy, nn_i = cKDTree(top_skin[:, :2]).query(cand_pts[:, :2])
    close_m = dists_xy < 0.08
    if close_m.sum() >= 10:
        pen = ((top_skin[nn_i[close_m]] - p_surf[None, :]) @ n_surf) - (rot_pts[close_m] @ n_surf)
        lift_local = float(np.percentile(pen, 99.0 if not lay_flat else 94.0)) + 0.006
        lift_n = max(lift_plane, lift_local)
    else:
        lift_n = lift_plane

    place_center = p_surf + lift_n * n_surf
    tilt_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_place) - 1.0) * 0.5, -1.0, 1.0))))
    return {
        "R_place": R_place, "orig_c": obj_c, "center_w": place_center,
        "z_surf": float(p_surf[2]), "tilt_deg": tilt_deg, "mode": "lay-flat" if lay_flat else "upright",
    }


def resample_drive_keyframes(traj_pts: np.ndarray, zf: float, start_yaw: float, end_yaw: float,
                             arm_q: tuple, grip_open: float, phase: str, stage: str = "s1", pitch: float = 0.25):
    segs = np.linalg.norm(np.diff(traj_pts[:, :2], axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(segs)])
    L = float(arc[-1])
    n = max(36, int(L * 28))
    s = np.linspace(0.0, L, n)
    rx, ry = np.interp(s, arc, traj_pts[:, 0]), np.interp(s, arc, traj_pts[:, 1])
    yaws = np.unwrap(np.arctan2(np.gradient(ry), np.gradient(rx)))
    kfs = []
    if start_yaw is not None:
        d0 = np.arctan2(np.sin(yaws[0] - start_yaw), np.cos(yaws[0] - start_yaw))
        if abs(d0) > 0.15:
            for a in np.linspace(0.0, d0, 10)[:-1]:
                kfs.append({"x": float(rx[0]), "y": float(ry[0]), "z": float(zf), "yaw": float(start_yaw + a),
                            "arm": arm_q, "grip": grip_open, "phase": phase, "stage": stage, "pitch": pitch, "event": None})
    for i in range(n):
        kfs.append({"x": float(rx[i]), "y": float(ry[i]), "z": float(zf), "yaw": float(yaws[i]),
                    "arm": arm_q, "grip": grip_open, "phase": phase, "stage": stage, "pitch": pitch, "event": None})
    if end_yaw is not None:
        dyaw = np.arctan2(np.sin(end_yaw - yaws[-1]), np.cos(end_yaw - yaws[-1]))
        for a in np.linspace(0.0, dyaw, 14)[1:]:
            kfs.append({"x": float(rx[-1]), "y": float(ry[-1]), "z": float(zf), "yaw": float(yaws[-1] + a),
                        "arm": arm_q, "grip": grip_open, "phase": phase, "stage": stage, "pitch": pitch, "event": None})
    tot = max(len(kfs) - 1, 1)
    for ki, kf in enumerate(kfs):
        kf["leg_t"] = float(ki) / float(tot)
    return kfs, L


# ---------------------------------------------------------------------------
# 1. Photorealistic PBR-Textured Industrial Mobile Manipulator + Real Franka Panda CAD Gripper
# ---------------------------------------------------------------------------
def _make_pbr_textures():
    """Generate realistic indoor matte-satin PBR textures (tuned to match indoor 3DGS room lighting, zero plastic glare!)."""
    rng = np.random.default_rng(11)
    # 1) Matte Woven Carbon-Fiber Twill (256x256)
    y, x = np.mgrid[0:256, 0:256]
    twill = (((x // 4 + y // 4) % 4) < 2).astype(np.float32)
    diag = np.sin((x + y) * 0.45) * 0.5 + 0.5
    cf = (36.0 + 16.0 * twill + 6.0 * diag + rng.normal(0, 1.5, (256, 256))).clip(24, 68).astype(np.uint8)
    tex_carbon = PILImage.fromarray(np.stack([cf, cf + 1, cf + 3], axis=-1))

    # 2) Bead-Blasted Satin Anodized Aluminum / Titanium (256x256)
    streaks = rng.normal(0.0, 5.0, size=(256, 1)) + rng.normal(0.0, 2.2, size=(256, 256))
    ti = np.clip(142.0 + streaks, 118, 168).astype(np.uint8)
    tex_ti = PILImage.fromarray(np.stack([ti + 1, ti, ti - 2], axis=-1))

    # 3) Matte Vulcanized Charcoal Rubber Tread (128x128)
    ry, rx = np.mgrid[0:128, 0:128]
    rib = ((rx % 10) < 4).astype(np.float32)
    rb = (32.0 + 12.0 * rib + rng.normal(0, 2.2, (128, 128))).clip(22, 54).astype(np.uint8)
    tex_rubber = PILImage.fromarray(np.stack([rb, rb, rb + 1], axis=-1))

    # 4) Warm Architectural Matte-Satin Off-White Shell with subtle grain & panel seams (matches indoor 3DGS luminance!)
    grain = rng.normal(0.0, 2.4, size=(256, 256, 1))
    base_c = np.array([186.0, 183.0, 176.0], dtype=np.float32)
    pw = np.clip(base_c[None, None, :] + grain, 160, 204).astype(np.uint8)
    pw[:, ::128] = [156, 154, 148]
    pw[::128, :] = [156, 154, 148]
    tex_ceramic = PILImage.fromarray(pw)

    # 5) Subtle Indoor Robotics OLED Telemetry Display (realistic brightness, not glowing neon!)
    oled = PILImage.new("RGB", (256, 256), (14, 18, 24))
    dr = PILDraw.Draw(oled)
    dr.rectangle([8, 8, 248, 248], outline=(48, 130, 155), width=2)
    dr.rectangle([16, 18, 240, 52], fill=(22, 34, 46))
    dr.text((26, 28), "SURFINST // AMR-01", fill=(135, 195, 215))
    dr.text((24, 68), "3DGS-NAV : ACTIVE", fill=(78, 178, 142))
    dr.text((24, 92), "VLM CORE : QWEN3-VL", fill=(175, 188, 200))
    dr.text((24, 116), "GRASP 6D : GPD-CPP", fill=(175, 188, 200))
    dr.ellipse([86, 140, 170, 224], outline=(38, 96, 122), width=2)
    dr.ellipse([106, 160, 150, 204], outline=(38, 96, 122), width=1)
    dr.line([128, 182, 160, 158], fill=(72, 182, 150), width=2)
    dr.rectangle([24, 230, 232, 242], outline=(78, 92, 108), width=1)
    dr.rectangle([26, 232, 220, 240], fill=(64, 168, 128))

    return {
        "carbon": trimesh.visual.material.PBRMaterial(baseColorTexture=tex_carbon, metallicFactor=0.14, roughnessFactor=0.64),
        "titanium": trimesh.visual.material.PBRMaterial(baseColorTexture=tex_ti, metallicFactor=0.46, roughnessFactor=0.48),
        "gunmetal": trimesh.visual.material.PBRMaterial(baseColorFactor=[54, 57, 63, 255], metallicFactor=0.30, roughnessFactor=0.56),
        "ceramic": trimesh.visual.material.PBRMaterial(baseColorTexture=tex_ceramic, metallicFactor=0.04, roughnessFactor=0.68),
        "rubber": trimesh.visual.material.PBRMaterial(baseColorTexture=tex_rubber, metallicFactor=0.0, roughnessFactor=0.92),
        "glass": trimesh.visual.material.PBRMaterial(baseColorFactor=[18, 20, 26, 255], metallicFactor=0.25, roughnessFactor=0.16),
        "lens": trimesh.visual.material.PBRMaterial(baseColorFactor=[22, 34, 48, 255], metallicFactor=0.35, roughnessFactor=0.14),
        "led": trimesh.visual.material.PBRMaterial(baseColorFactor=[110, 170, 188, 255], emissiveFactor=[0.08, 0.22, 0.28], metallicFactor=0.1, roughnessFactor=0.45),
        "oled": trimesh.visual.material.PBRMaterial(baseColorTexture=oled, emissiveTexture=oled, emissiveFactor=[0.30, 0.30, 0.30], metallicFactor=0.08, roughnessFactor=0.28),
    }


def _apply_box_uv(mesh: trimesh.Trimesh, mat, uv_scale: float = 3.0) -> trimesh.Trimesh:
    """Assign clean planar/triplanar UV coordinates and PBRMaterial to any trimesh primitive."""
    v = np.asarray(mesh.vertices, dtype=np.float32)
    n = np.abs(np.asarray(mesh.vertex_normals, dtype=np.float32))
    uv = np.zeros((len(v), 2), dtype=np.float32)
    ax = np.argmax(n, axis=1)
    uv[ax == 0] = v[ax == 0][:, [1, 2]] * uv_scale
    uv[ax == 1] = v[ax == 1][:, [0, 2]] * uv_scale
    uv[ax == 2] = v[ax == 2][:, [0, 1]] * uv_scale
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return mesh


def _load_franka_dae_scene(dae_name: str, transform: np.ndarray = None) -> bytes | None:
    """Pure-Python COLLADA (.dae) parser -> multi-material PBR GLB bytes (authentic Franka Panda CAD!)."""
    path = os.path.join(FRANKA_MESH_DIR, dae_name)
    if not os.path.exists(path):
        return None
    try:
        tree = ET.parse(path)
        root = tree.getroot()
        ns = {"c": root.tag.split("}")[0].strip("{")}

        eff_col = {}
        for eff in root.findall(".//c:effect", ns):
            eid = eff.attrib.get("id", "")
            col_el = eff.find(".//c:diffuse/c:color", ns)
            if col_el is not None and col_el.text:
                eff_col[eid] = [float(x) for x in col_el.text.split()[:4]]
        mat_col = {}
        for mat in root.findall(".//c:material", ns):
            mid = mat.attrib.get("id", "")
            ie = mat.find("c:instance_effect", ns)
            if ie is not None:
                ref = ie.attrib.get("url", "").lstrip("#")
                if ref in eff_col:
                    mat_col[mid] = eff_col[ref]

        # Parse node transforms from <visual_scene>
        geom_xform = {}
        for node in root.findall(".//c:visual_scene//c:node", ns):
            m_el = node.find("c:matrix", ns)
            M = np.fromstring(m_el.text, sep=" ", dtype=np.float64).reshape(4, 4) if (m_el is not None and m_el.text) else np.eye(4)
            for ig in node.findall("c:instance_geometry", ns):
                gid = ig.attrib.get("url", "").lstrip("#")
                geom_xform[gid] = M

        meshes = []
        for geom in root.findall(".//c:geometry", ns):
            gid = geom.attrib.get("id", "")
            M_node = geom_xform.get(gid, np.eye(4))
            M_tot = (transform @ M_node) if transform is not None else M_node
            m_el = geom.find("c:mesh", ns)
            if m_el is None:
                continue
            sources = {}
            for src in m_el.findall("c:source", ns):
                fa = src.find("c:float_array", ns)
                if fa is not None and fa.text:
                    sources[src.attrib["id"]] = np.fromstring(fa.text, sep=" ", dtype=np.float32)
            verts_map = {}
            for v_el in m_el.findall("c:vertices", ns):
                for inp in v_el.findall("c:input", ns):
                    if inp.attrib.get("semantic") == "POSITION":
                        verts_map[v_el.attrib["id"]] = sources[inp.attrib["source"].lstrip("#")].reshape(-1, 3)
            for tris in m_el.findall("c:triangles", ns) + m_el.findall("c:polylist", ns):
                inputs = tris.findall("c:input", ns)
                stride = max(int(i.attrib.get("offset", 0)) for i in inputs) + 1
                v_off, v_arr = 0, None
                for inp in inputs:
                    if inp.attrib.get("semantic") == "VERTEX":
                        v_off = int(inp.attrib.get("offset", 0))
                        v_arr = verts_map[inp.attrib["source"].lstrip("#")]
                p_el = tris.find("c:p", ns)
                if v_arr is None or p_el is None or not p_el.text:
                    continue
                idx = np.fromstring(p_el.text, sep=" ", dtype=np.int32)[v_off::stride].reshape(-1, 3)
                col = mat_col.get(tris.attrib.get("material", ""), [0.88, 0.90, 0.92, 1.0])
                luma = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]
                # Match warm indoor matte-satin finishes so Franka CAD gripper blends naturally with 3DGS lighting
                if luma > 0.65:
                    rgba = [186, 183, 176, 255]
                    metal, rough = 0.04, 0.64
                else:
                    rgba = [int(np.clip(col[0] * 175, 36, 86)), int(np.clip(col[1] * 175, 38, 88)), int(np.clip(col[2] * 175, 40, 94)), 255]
                    metal, rough = 0.35, 0.52
                tm = trimesh.Trimesh(vertices=v_arr, faces=idx, process=False)
                tm.apply_transform(M_tot)
                tm.visual = trimesh.visual.TextureVisuals(
                    material=trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, metallicFactor=metal, roughnessFactor=rough)
                )
                meshes.append(tm)
        if not meshes:
            return None
        return trimesh.Scene(meshes).export(file_type="glb")
    except Exception as e:
        print(f"[Robot] Warn parsing {dae_name}: {e}", flush=True)
        return None


def _beveled_box(extents, chamfer: float = 0.014) -> trimesh.Trimesh:
    """Create a sleek industrial chamfered housing (rounded convex hull of inset corners — zero toy-cube edges!)."""
    ex, ey, ez = [e * 0.5 for e in extents]
    c = min(chamfer, ex * 0.45, ey * 0.45, ez * 0.45)
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append([sx * (ex - c), sy * ey, sz * (ez - c)])
                pts.append([sx * ex, sy * (ey - c), sz * (ez - c)])
                pts.append([sx * (ex - c), sy * (ey - c), sz * ez])
    return trimesh.convex.convex_hull(np.asarray(pts, dtype=np.float64))


class ArticulatedMobileRobot:
    SH_LOCAL = np.array([0.07, -0.095, 0.78], dtype=np.float64)
    L1 = 0.36
    L2 = 0.34
    EE_LEN = 0.095

    def __init__(self, server: viser.ViserServer, prefix: str = "/robot"):
        self.server = server
        self.prefix = prefix
        self.mats = _make_pbr_textures()
        self.root = server.scene.add_frame(prefix, show_axes=False, position=(0.0, 0.0, 0.0), wxyz=(1.0, 0.0, 0.0, 0.0), visible=False)
        self._build_contact_shadow()
        self._build_body_pbr()
        self._build_arm_pbr()
        self.carried_handle = None
        self.carried_oid = None
        self.carried_local_xyz = None
        self.carried_rgb = None
        self.carried_opac = None
        self.carried_sc = None
        self.base_pos = np.zeros(3, dtype=np.float64)
        self.base_yaw = 0.0
        self.q_yaw, self.q_sh, self.q_el, self.q_wr = 0.0, 0.55, 1.55, -2.10
        self.grip_open = 0.042
        self.set_arm_joints(0.0, 0.55, 1.55, -2.10, 0.042)

    def set_visible(self, vis: bool):
        self.root.visible = vis

    def _add_pbr_scene(self, path: str, meshes: list[trimesh.Trimesh]):
        glb = trimesh.Scene(meshes).export(file_type="glb")
        return self.server.scene.add_glb(path, glb_data=glb)

    def _build_contact_shadow(self):
        """Soft radial Gaussian Ambient-Occlusion floor contact shadow — grounds the robot physically onto 3DGS carpet!"""
        yy, xx = np.mgrid[-1.0:1.0:128j, -1.0:1.0:128j]
        r_base = np.hypot(xx, yy)
        # Tight contact umbra directly under chassis/wheels + wide soft penumbra + subtle right-arm overhang shadow
        r_arm = np.hypot(xx - 0.36, yy + 0.16)
        alpha = (
            0.66 * np.exp(-((r_base / 0.34) ** 2))
            + 0.24 * np.exp(-((r_base / 0.66) ** 2))
            + 0.14 * np.exp(-((r_arm / 0.36) ** 2))
        )
        alpha = np.clip(alpha, 0.0, 0.76)
        alpha[r_base > 0.96] = 0.0
        rgba = np.zeros((128, 128, 4), dtype=np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = 16, 15, 16
        rgba[..., 3] = (alpha * 255.0).astype(np.uint8)
        img = PILImage.fromarray(rgba)
        S = 0.56
        v = np.array([[-S, -S, 0.008], [S, -S, 0.008], [S, S, 0.008], [-S, S, 0.008]], dtype=np.float32)
        f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=img, metallicFactor=0.0, roughnessFactor=1.0, alphaMode="BLEND", doubleSided=True
        )
        m = trimesh.Trimesh(vertices=v, faces=f, process=False)
        m.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        self._add_pbr_scene(f"{self.prefix}/contact_shadow", [m])

    def _build_body_pbr(self):
        p = self.prefix
        M = self.mats
        parts = []

        def add_t(mesh: trimesh.Trimesh, mat, xyz=(0, 0, 0), rot_xyz=None, uv_scale=3.0):
            if rot_xyz is not None:
                mesh.apply_transform(trimesh.transformations.euler_matrix(*rot_xyz))
            mesh.apply_translation(xyz)
            _apply_box_uv(mesh, mat, uv_scale=uv_scale)
            parts.append(mesh)

        # 1) Low-profile industrial AMR wheeled base (rubber bumper + woven carbon body + titanium deck)
        add_t(trimesh.creation.cylinder(radius=0.178, height=0.045, sections=40), M["rubber"], (0, 0, 0.048), uv_scale=6.0)
        add_t(trimesh.creation.cylinder(radius=0.170, height=0.145, sections=40), M["carbon"], (0, 0, 0.142), uv_scale=5.0)
        # Sleek thin automotive DRL status ring (not thick neon)
        add_t(trimesh.creation.cylinder(radius=0.173, height=0.010, sections=40), M["led"], (0, 0, 0.190))
        add_t(trimesh.creation.cylinder(radius=0.168, height=0.024, sections=40), M["titanium"], (0, 0, 0.226), uv_scale=4.0)
        add_t(trimesh.creation.cylinder(radius=0.156, height=0.016, sections=40), M["gunmetal"], (0, 0, 0.246))

        # 2) Ouster-style metallic 3D LiDAR cylinder (brushed titanium cooling cap + smoked optical glass!)
        add_t(trimesh.creation.cylinder(radius=0.040, height=0.016, sections=32), M["titanium"], (0.105, 0, 0.262))
        add_t(trimesh.creation.cylinder(radius=0.038, height=0.034, sections=32), M["glass"], (0.105, 0, 0.287))
        add_t(trimesh.creation.cylinder(radius=0.041, height=0.014, sections=32), M["titanium"], (0.105, 0, 0.311))

        # 3) Dual treaded rubber wheels + recessed machined titanium hub rims
        for sy in (0.170, -0.170):
            add_t(trimesh.creation.cylinder(radius=0.070, height=0.038, sections=32), M["rubber"], (0, sy, 0.070), (np.pi / 2, 0, 0), uv_scale=8.0)
            add_t(trimesh.creation.cylinder(radius=0.042, height=0.042, sections=24), M["titanium"], (0, sy, 0.070), (np.pi / 2, 0, 0), uv_scale=6.0)
            add_t(trimesh.creation.cylinder(radius=0.018, height=0.046, sections=16), M["gunmetal"], (0, sy, 0.070), (np.pi / 2, 0, 0))

        # 4) Sculpted chamfered industrial torso (carbon spine + brushed titanium rails + satin ceramic shell)
        add_t(_beveled_box([0.11, 0.12, 0.72], 0.018), M["carbon"], (-0.065, 0, 0.61), uv_scale=4.5)
        add_t(_beveled_box([0.175, 0.235, 0.56], 0.032), M["ceramic"], (-0.015, 0, 0.66), uv_scale=2.5)
        # Brushed titanium shoulder yoke collar
        add_t(_beveled_box([0.188, 0.252, 0.068], 0.020), M["titanium"], (-0.015, 0, 0.945), uv_scale=4.0)
        # Dark anodized chest bezel + UV-mapped live OLED telemetry screen!
        add_t(_beveled_box([0.024, 0.155, 0.175], 0.008), M["gunmetal"], (0.068, 0, 0.75))
        scr = trimesh.creation.box(extents=[0.004, 0.136, 0.154])
        scr.apply_translation([0.081, 0.0, 0.75])
        v_s = np.asarray(scr.vertices, dtype=np.float32)
        # Clean planar UV on front +X face so text reads upright & crisp!
        u_s = (v_s[:, 1] - (-0.068)) / 0.136
        v_uv = (v_s[:, 2] - (0.75 - 0.077)) / 0.154
        scr.visual = trimesh.visual.TextureVisuals(uv=np.column_stack([1.0 - u_s, v_uv]), material=M["oled"])
        parts.append(scr)

        # 5) Realistic Research Mobile-Manipulator Sensor Head (anodized pan-tilt bracket + RealSense D455 / ZED-2i bar, NO cartoon eyes!)
        add_t(trimesh.creation.cylinder(radius=0.030, height=0.095, sections=28), M["gunmetal"], (-0.005, 0, 1.02))
        add_t(trimesh.creation.cylinder(radius=0.042, height=0.022, sections=28), M["titanium"], (-0.005, 0, 1.068))
        # Machined U-yoke pan-tilt gimbal bracket
        add_t(_beveled_box([0.055, 0.145, 0.026], 0.006), M["gunmetal"], (0.002, 0, 1.090))
        for sy in (0.068, -0.068):
            add_t(_beveled_box([0.045, 0.018, 0.064], 0.005), M["gunmetal"], (0.008, sy, 1.128))
        # Sleek brushed-aluminum RealSense/ZED stereo camera bar + flush dark smoked optical visor
        add_t(_beveled_box([0.064, 0.168, 0.048], 0.010), M["titanium"], (0.026, 0, 1.142), uv_scale=4.5)
        add_t(_beveled_box([0.014, 0.146, 0.032], 0.004), M["glass"], (0.056, 0, 1.142))
        # Recessed tiny dark stereo IR/RGB apertures (subtle & realistic, NOT cartoon eyes)
        for ey in (0.046, -0.046, 0.0):
            add_t(trimesh.creation.cylinder(radius=0.007, height=0.006, sections=16), M["lens"], (0.063, ey, 1.142), (0, np.pi / 2, 0))
        # Compact matte-graphite top compute/GNSS module cap
        add_t(_beveled_box([0.088, 0.105, 0.028], 0.008), M["carbon"], (-0.010, 0, 1.178), uv_scale=5.0)

        self._add_pbr_scene(f"{p}/body_pbr", parts)

    def _build_arm_pbr(self):
        p = self.prefix
        M = self.mats
        self.f_sh_yaw = self.server.scene.add_frame(f"{p}/sh_yaw", show_axes=False, position=tuple(self.SH_LOCAL))
        self.f_upper = self.server.scene.add_frame(f"{p}/sh_yaw/upper", show_axes=False, position=(0.0, 0.0, 0.0))
        self.f_fore = self.server.scene.add_frame(f"{p}/sh_yaw/upper/fore", show_axes=False, position=(self.L1, 0.0, 0.0))
        self.f_wrist = self.server.scene.add_frame(f"{p}/sh_yaw/upper/fore/wrist", show_axes=False, position=(self.L2, 0.0, 0.0))
        self.f_fin_l = self.server.scene.add_frame(f"{p}/sh_yaw/upper/fore/wrist/fin_L", show_axes=False, position=(0.058, 0.042, 0.0))
        self.f_fin_r = self.server.scene.add_frame(f"{p}/sh_yaw/upper/fore/wrist/fin_R", show_axes=False, position=(0.058, -0.042, 0.0))

        def mk_cyl(r, h, mat, xyz=(0, 0, 0), rot=None):
            m = trimesh.creation.cylinder(radius=r, height=h, sections=28)
            if rot is not None:
                m.apply_transform(trimesh.transformations.euler_matrix(*rot))
            m.apply_translation(xyz)
            return _apply_box_uv(m, mat, uv_scale=5.0)

        # Shoulder harmonic-drive housing (brushed titanium + gunmetal ring)
        self._add_pbr_scene(f"{p}/sh_yaw/housing", [
            mk_cyl(0.046, 0.082, M["gunmetal"], (0, 0, 0), (np.pi / 2, 0, 0)),
            mk_cyl(0.050, 0.016, M["titanium"], (0, 0.036, 0), (np.pi / 2, 0, 0)),
            mk_cyl(0.050, 0.016, M["titanium"], (0, -0.036, 0), (np.pi / 2, 0, 0)),
        ])

        # Upper arm (contoured satin-white Panda fairing + carbon core + titanium end collars)
        u_fair = _beveled_box([self.L1 - 0.04, 0.068, 0.072], 0.022)
        u_fair.apply_translation([0.5 * self.L1, 0, 0])
        _apply_box_uv(u_fair, M["ceramic"], uv_scale=3.5)
        self._add_pbr_scene(f"{p}/sh_yaw/upper/link_pbr", [
            u_fair,
            mk_cyl(0.030, self.L1, M["carbon"], (0.5 * self.L1, 0, 0), (0, np.pi / 2, 0)),
            mk_cyl(0.038, 0.022, M["titanium"], (0.045, 0, 0), (0, np.pi / 2, 0)),
            mk_cyl(0.036, 0.022, M["titanium"], (self.L1 - 0.045, 0, 0), (0, np.pi / 2, 0)),
        ])

        # Elbow harmonic-drive + forearm (sculpted satin ceramic + brushed titanium wrist flange)
        f_fair = _beveled_box([self.L2 - 0.05, 0.056, 0.058], 0.018)
        f_fair.apply_translation([0.5 * self.L2, 0, 0])
        _apply_box_uv(f_fair, M["ceramic"], uv_scale=3.5)
        self._add_pbr_scene(f"{p}/sh_yaw/upper/fore/link_pbr", [
            mk_cyl(0.040, 0.074, M["gunmetal"], (0, 0, 0), (np.pi / 2, 0, 0)),
            mk_cyl(0.043, 0.014, M["titanium"], (0, 0.032, 0), (np.pi / 2, 0, 0)),
            mk_cyl(0.043, 0.014, M["titanium"], (0, -0.032, 0), (np.pi / 2, 0, 0)),
            f_fair,
            mk_cyl(0.025, self.L2, M["carbon"], (0.5 * self.L2, 0, 0), (0, np.pi / 2, 0)),
        ])

        # Wrist flange + REAL Franka Emika Panda CAD Parallel-Jaw Hand (`hand.dae` + `finger.dae`!)
        self._add_pbr_scene(f"{p}/sh_yaw/upper/fore/wrist/flange", [
            mk_cyl(0.032, 0.052, M["gunmetal"], (0, 0, 0), (np.pi / 2, 0, 0)),
            mk_cyl(0.034, 0.016, M["titanium"], (0.016, 0, 0), (0, np.pi / 2, 0)),
        ])
        T_hand = trimesh.transformations.euler_matrix(0.0, np.pi / 2, 0.0)
        T_hand[:3, 3] = [0.025, 0.0, 0.0]
        hand_glb = _load_franka_dae_scene("hand.dae", transform=T_hand)
        if hand_glb is not None:
            self.server.scene.add_glb(f"{p}/sh_yaw/upper/fore/wrist/franka_hand", glb_data=hand_glb)
        else:
            palm = _beveled_box([0.042, 0.125, 0.040], 0.008); palm.apply_translation([0.04, 0, 0])
            self._add_pbr_scene(f"{p}/sh_yaw/upper/fore/wrist/franka_hand", [_apply_box_uv(palm, M["ceramic"])])

        # Twin authentic Franka Panda CAD fingers (L & R mirrored cleanly around Z!)
        T_fin_l = trimesh.transformations.euler_matrix(0.0, np.pi / 2, 0.0)
        T_fin_r = trimesh.transformations.euler_matrix(np.pi, np.pi / 2, 0.0)
        fin_l_glb = _load_franka_dae_scene("finger.dae", transform=T_fin_l)
        fin_r_glb = _load_franka_dae_scene("finger.dae", transform=T_fin_r)
        if fin_l_glb is not None and fin_r_glb is not None:
            self.server.scene.add_glb(f"{p}/sh_yaw/upper/fore/wrist/fin_L/mesh", glb_data=fin_l_glb)
            self.server.scene.add_glb(f"{p}/sh_yaw/upper/fore/wrist/fin_R/mesh", glb_data=fin_r_glb)
        else:
            for fh_path in (f"{p}/sh_yaw/upper/fore/wrist/fin_L", f"{p}/sh_yaw/upper/fore/wrist/fin_R"):
                fm = _beveled_box([0.065, 0.014, 0.022], 0.004); fm.apply_translation([0.032, 0, 0])
                self._add_pbr_scene(f"{fh_path}/mesh", [_apply_box_uv(fm, M["titanium"])])

    def set_base(self, x: float, y: float, z: float, yaw: float):
        self.base_pos = np.array([x, y, z], dtype=np.float64)
        self.base_yaw = float(yaw)
        self.root.position = (float(x), float(y), float(z))
        self.root.wxyz = (float(np.cos(0.5 * yaw)), 0.0, 0.0, float(np.sin(0.5 * yaw)))

    def set_arm_joints(self, q_yaw: float, q_sh: float, q_el: float, q_wr: float, grip_open: float):
        self.q_yaw, self.q_sh, self.q_el, self.q_wr, self.grip_open = float(q_yaw), float(q_sh), float(q_el), float(q_wr), float(grip_open)
        self.f_sh_yaw.wxyz = (float(np.cos(0.5 * q_yaw)), 0.0, 0.0, float(np.sin(0.5 * q_yaw)))
        self.f_upper.wxyz = (float(np.cos(0.5 * q_sh)), 0.0, float(np.sin(0.5 * q_sh)), 0.0)
        self.f_fore.wxyz = (float(np.cos(0.5 * q_el)), 0.0, float(np.sin(0.5 * q_el)), 0.0)
        self.f_wrist.wxyz = (float(np.cos(0.5 * q_wr)), 0.0, float(np.sin(0.5 * q_wr)), 0.0)
        self.f_fin_l.position = (0.072, float(grip_open), 0.0)
        self.f_fin_r.position = (0.072, -float(grip_open), 0.0)

    def solve_ik_world(self, target_world: np.ndarray, pitch_bias: float = 0.22):
        R_b = _rot_z(self.base_yaw)
        p_loc = R_b.T @ (np.asarray(target_world, dtype=np.float64) - self.base_pos)
        rel = p_loc - self.SH_LOCAL
        q_yaw = float(np.clip(np.arctan2(rel[1], max(rel[0], 0.08)), -1.15, 1.15))
        r_raw = float(np.hypot(rel[0], rel[1])) - self.EE_LEN * float(np.cos(pitch_bias))
        d_raw = -float(rel[2]) - self.EE_LEN * float(np.sin(pitch_bias))
        max_reach = self.L1 + self.L2 - 0.025
        dist = float(np.hypot(r_raw, d_raw))
        if dist > max_reach:
            scale = max_reach / dist
            r_raw *= scale; d_raw *= scale
        r_raw = max(r_raw, 0.08)
        D = float(np.clip((r_raw * r_raw + d_raw * d_raw - self.L1**2 - self.L2**2) / (2.0 * self.L1 * self.L2), -0.97, 0.97))
        q_el = float(np.arccos(D))
        q_sh = float(np.arctan2(d_raw, r_raw) - np.arctan2(self.L2 * np.sin(q_el), self.L1 + self.L2 * np.cos(q_el)))
        q_wr = float(pitch_bias - (q_sh + q_el))
        return (q_yaw, q_sh, q_el, q_wr)

    def get_wrist_world_pose(self):
        R_b = _rot_z(self.base_yaw)
        t_sh = self.base_pos + R_b @ self.SH_LOCAL
        R_sy = R_b @ _rot_z(self.q_yaw)
        R_u = R_sy @ _rot_y(self.q_sh)
        t_el = t_sh + R_u @ np.array([self.L1, 0.0, 0.0])
        R_f = R_u @ _rot_y(self.q_el)
        t_wr = t_el + R_f @ np.array([self.L2, 0.0, 0.0])
        R_wr = R_f @ _rot_y(self.q_wr)
        return R_wr, t_wr

    def get_head_camera_w2c(self, pitch_rad: float = 0.28) -> np.ndarray:
        cy, sy = np.cos(self.base_yaw), np.sin(self.base_yaw)
        f_h = np.array([cy, sy, 0.0], dtype=np.float64)
        r_v = np.array([sy, -cy, 0.0], dtype=np.float64)
        u_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_cam = np.cos(pitch_rad) * f_h - np.sin(pitch_rad) * u_w
        x_cam = r_v
        y_cam = np.cross(z_cam, x_cam)
        cam_pos = self.base_pos + 0.125 * f_h + 1.135 * u_w
        R_w2c = np.stack([x_cam, y_cam, z_cam], axis=0)
        t_w2c = -R_w2c @ cam_pos
        return np.hstack([R_w2c, t_w2c[:, None]]).astype(np.float32)

    def attach_studio_object(self, st):
        """Attach a live SurfInst-GS ObjectSplatState rigidly onto wrist frame for 60 FPS carry!"""
        self.clear_carried()
        xyz_w = _obj_world_pts(st)
        covs_w = _obj_world_covs(st)
        R_wr, t_wr = self.get_wrist_world_pose()
        xyz_loc = ((xyz_w.astype(np.float64) - t_wr[None, :]) @ R_wr).astype(np.float32)
        covs_loc = np.einsum("ji,njk,kl->nil", R_wr, covs_w.astype(np.float64), R_wr).astype(np.float32)
        self.carried_handle = self.server.scene.add_gaussian_splats(
            f"{self.prefix}/sh_yaw/upper/fore/wrist/carried_object",
            centers=xyz_loc, covariances=covs_loc, rgbs=st.rgb_curr.astype(np.float32), opacities=st.opacities.astype(np.float32),
        )
        self.carried_oid = int(st.obj_id)
        self.carried_local_xyz = xyz_loc
        self.carried_cov3 = covs_loc.astype(np.float32)
        self.carried_rgb = st.rgb_curr.astype(np.float32)
        self.carried_opac = st.opacities[:, 0].astype(np.float32)
        self.carried_sc = np.clip(np.exp(st.raw_scale).max(axis=1) * float(st.scale), 0.005, 0.09).astype(np.float32)

    def get_carried_wrist_T(self):
        if self.carried_local_xyz is None:
            return None
        R_wr, t_wr = self.get_wrist_world_pose()
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_wr.astype(np.float32)
        T[:3, 3] = t_wr.astype(np.float32)
        return T

    def get_carried_world_for_fpv(self, device: torch.device):
        if self.carried_local_xyz is None:
            return None
        R_wr, t_wr = self.get_wrist_world_pose()
        xyz_w = (self.carried_local_xyz.astype(np.float64) @ R_wr.T + t_wr[None, :]).astype(np.float32)
        return (
            torch.tensor(xyz_w, dtype=torch.float32, device=device),
            torch.tensor(self.carried_rgb, dtype=torch.float32, device=device),
            torch.tensor(self.carried_opac, dtype=torch.float32, device=device),
            torch.tensor(self.carried_sc, dtype=torch.float32, device=device),
        )

    def clear_carried(self):
        if self.carried_handle is not None:
            self.carried_handle.remove()
            self.carried_handle = None
        self.carried_oid = None
        self.carried_local_xyz = None
        self.carried_cov3 = None
        self.carried_rgb = None
        self.carried_opac = None
        self.carried_sc = None


# ---------------------------------------------------------------------------
# 2. Local Qwen3-VL-2B Planner + C++ GPD Top-K Grasp Synthesizer
# ---------------------------------------------------------------------------
class LocalVLMPlanner:
    def __init__(self, model_dir: str, device: torch.device):
        self.device = device
        self.proc = None
        self.model = None
        if os.path.exists(os.path.join(model_dir, "model.safetensors")):
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            t0 = time.time()
            print(f"[Embodied] Loading VLM {os.path.basename(model_dir)}...", flush=True)
            self.proc = AutoProcessor.from_pretrained(model_dir)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=torch.bfloat16).to(device).eval()
            print(f"[Embodied] VLM ready in {time.time() - t0:.2f}s", flush=True)

    def parse_instruction(self, cmd: str, topdown_rgb: np.ndarray) -> dict:
        t0 = time.time()
        if self.model is None:
            is_fetch = any(w in cmd.lower() for w in ["拿", "取", "搬", "抓", "bring", "fetch", "pick"])
            return {"task_type": "fetch" if is_fetch else "navigate", "target_en": cmd, "context_en": "", "dest_en": "", "vlm_ms": 1.0}
        img = PILImage.fromarray(topdown_rgb)
        prompt = (
            "You are an indoor mobile manipulation robot planner.\n"
            "Parse the user instruction into STRICT JSON ONLY (no markdown) with keys:\n"
            '  "task_type": "pick_place" if moving an object onto/to another destination furniture/place, '
            '"fetch" if bringing an object to the user/here, else "navigate",\n'
            '  "target_en": concise English noun phrase with color/attribute of target object,\n'
            '  "context_en": ONLY fill if the user instruction EXPLICITLY names where the target currently sits (e.g. "on the sofa" / "沙发上的"); if NOT explicitly mentioned in the text, MUST be "",\n'
            '  "dest_en": destination furniture/place to put the object on (for pick_place), else "".\n'
            'Ex1: 帮我把沙发上的黄色抱枕拿过来 -> {"task_type":"fetch","target_en":"yellow pillow","context_en":"sofa","dest_en":""}\n'
            'Ex2: 去把黄色抱枕拿到蓝色椅子上 -> {"task_type":"pick_place","target_en":"yellow pillow","context_en":"","dest_en":"blue chair"}\n'
            'Ex3: Pick up the blue cushion and place it on the small stool. -> {"task_type":"pick_place","target_en":"blue cushion","context_en":"","dest_en":"small stool"}\n'
            'Ex4: 带我去餐桌旁边 -> {"task_type":"navigate","target_en":"dining table","context_en":"","dest_en":""}\n'
            f"User instruction: {cmd}"
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        txt = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[txt], images=[img], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=110, do_sample=False)
        raw = self.proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        dt_ms = (time.time() - t0) * 1000.0
        try:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            parsed = json.loads(m.group(0) if m else raw)
        except Exception:
            parsed = {"task_type": "navigate", "target_en": cmd, "context_en": "", "dest_en": ""}
        tt = str(parsed.get("task_type", "navigate")).lower()
        if tt not in ("pick_place", "fetch", "navigate"):
            tt = "navigate"
        dest_en = str(parsed.get("dest_en") or "").strip()
        context_en = str(parsed.get("context_en") or "").strip()
        # Guard against VLM hallucinating an unmentioned source furniture from the map image
        if context_en:
            cmd_l = cmd.lower()
            ctx_words = [w for w in re.findall(r"[a-z]+", context_en.lower()) if len(w) >= 3]
            zh_map = {
                "sofa": ("沙发",), "couch": ("沙发",), "chair": ("椅",), "armchair": ("沙发", "椅"),
                "table": ("桌",), "desk": ("桌",), "stool": ("凳",), "bed": ("床",),
                "cabinet": ("柜",), "shelf": ("架",), "floor": ("地",), "rug": ("毯",),
            }
            mentioned = any(w in cmd_l for w in ctx_words) or any(
                zh in cmd for w in ctx_words for zh in zh_map.get(w, ())
            )
            if not mentioned:
                context_en = ""
        if tt == "pick_place" and not dest_en:
            tt = "fetch"
        return {
            "task_type": tt,
            "target_en": str(parsed.get("target_en") or cmd).strip(),
            "context_en": context_en,
            "dest_en": dest_en,
            "vlm_ms": dt_ms,
        }


def synthesize_6dof_grasps_topk(obj_pts: np.ndarray, robot_xy: np.ndarray, max_k: int = 8):
    from grasping import grasping_utils
    t0 = time.time()
    c_w = np.median(obj_pts, axis=0)
    dists = np.linalg.norm(obj_pts - c_w[None, :], axis=1)
    pts_clean = obj_pts[dists < max(np.percentile(dists, 94), 0.12)]
    if len(pts_clean) > 4000:
        pts_clean = pts_clean[np.linspace(0, len(pts_clean) - 1, 4000, dtype=int)]
    center = pts_clean.mean(axis=0)

    raw_cands = []
    if os.path.exists(GPD_BIN):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_clean - center[None, :])
        with tempfile.NamedTemporaryFile(suffix=".pcd", delete=False) as tf:
            pcd_path = tf.name
        o3d.io.write_point_cloud(pcd_path, pcd)
        try:
            res = subprocess.run([GPD_BIN, GPD_CFG, pcd_path], cwd="/home/czl/Code/GraspSplats", capture_output=True, text=True, timeout=6.0)
            out = res.stdout
            marker = "FINAL RESULTS FOR PYTHON:\n"
            idx = out.find(marker)
            if idx != -1:
                for block in out[idx + len(marker):].strip().split("position:")[1:]:
                    lines = block.strip().split("\n")
                    pos = np.array(list(map(float, lines[0].strip().split())), dtype=np.float64) + center
                    app = np.array(list(map(float, lines[1].split(":")[1].strip().split())), dtype=np.float64)
                    binorm = np.array(list(map(float, lines[2].split(":")[1].strip().split())), dtype=np.float64)
                    axis = np.array(list(map(float, lines[3].split(":")[1].strip().split())), dtype=np.float64)
                    sc = float(lines[4].split(":")[1].strip())
                    raw_cands.append((pos, np.column_stack([app, binorm, axis]), sc))
        except Exception as e:
            print(f"[GPD] Warn: {e}", flush=True)
        finally:
            if os.path.exists(pcd_path):
                os.remove(pcd_path)

    rob_dir = np.array([center[0] - robot_xy[0], center[1] - robot_xy[1], -0.45], dtype=np.float64)
    rob_dir /= (np.linalg.norm(rob_dir) + 1e-8)

    ranked = sorted(
        [(sc * 0.15 + 1.45 * float(np.dot(R[:, 0], rob_dir)) + 0.40 * float(-R[2, 0]), pos, R, sc) for pos, R, sc in raw_cands],
        key=lambda x: -x[0],
    )
    diverse = []
    for rv, pos, R, sc in ranked:
        if all(np.linalg.norm(pos - d["pos"]) > 0.035 or np.dot(R[:, 0], d["R"][:, 0]) < 0.88 for d in diverse):
            mesh = grasping_utils.plot_gripper_pro_max(pos, R, width=0.085, depth=0.055, color=(0.06, 0.85, 0.48))
            diverse.append({"pos": pos, "R": R, "gpd_score": sc, "vf": _o3d_vf(mesh)})
            if len(diverse) >= max_k:
                break
    if not diverse:
        pos = center.copy(); pos[2] = float(np.percentile(pts_clean[:, 2], 70))
        app = rob_dir.copy()
        binorm = np.cross(np.array([0.0, 0.0, 1.0]), app); binorm /= (np.linalg.norm(binorm) + 1e-8)
        R = np.column_stack([app, binorm, np.cross(app, binorm)])
        mesh = grasping_utils.plot_gripper_pro_max(pos, R, width=0.085, depth=0.055, color=(0.06, 0.85, 0.48))
        diverse.append({"pos": pos, "R": R, "gpd_score": 0.0, "vf": _o3d_vf(mesh)})
    return diverse, len(raw_cands), (time.time() - t0) * 1000.0


# ---------------------------------------------------------------------------
# 3. Live Studio-Synced 2.5D Splat-Nav & GPU First-Person RGB + Two-Col HUD
# ---------------------------------------------------------------------------
class _StudioProjectedGS:
    """Exact 2.5D analytical XY ellipsoid projection built directly from live GSInstanceStudio states!"""
    def __init__(self, xyz_np: np.ndarray, covs_np: np.ndarray, z_lo: float, z_hi: float, z_plane: float,
                 device: torch.device, min_voxel_nbrs: int = 16, voxel_size: float = 0.06):
        from ellipsoids.covariance_utils import compute_cov
        means_all = torch.tensor(xyz_np, dtype=torch.float32, device=device)
        covs_all = torch.tensor(covs_np, dtype=torch.float32, device=device)
        z_rad = torch.sqrt(torch.clamp(covs_all[:, 2, 2], min=1e-8))
        z_c = means_all[:, 2]
        mask = ((z_c + z_rad) >= z_lo) & ((z_c - z_rad) <= z_hi)
        means_3d, covs_3d = means_all[mask], covs_all[mask]

        # Layer-1 3DGS Floater Denoising: drop isolated stray/ghost splats using fast 6 cm 3x3x3 voxel support
        # (real furniture/chair legs/walls have dozens-to-hundreds of surface splats per 18 cm cube; stray floaters < 16).
        if min_voxel_nbrs > 1 and len(means_3d) > 64:
            pts_np = means_3d.detach().cpu().numpy()
            pmin = pts_np.min(axis=0)
            ijk = np.floor((pts_np - pmin) / float(voxel_size)).astype(np.int32)
            dims = ijk.max(axis=0) + 3  # +1 padding on each side for 3x3x3 convolution
            if int(dims[0]) * int(dims[1]) * int(dims[2]) <= 4_000_000:
                grid = np.zeros(tuple(dims.tolist()), dtype=np.int32)
                np.add.at(grid, (ijk[:, 0] + 1, ijk[:, 1] + 1, ijk[:, 2] + 1), 1)
                # Separable 3-tap box sum along X, Y, Z -> exact 3x3x3 neighborhood count in ~2 ms!
                nbr = grid[:-2, :, :] + grid[1:-1, :, :] + grid[2:, :, :]
                nbr = nbr[:, :-2, :] + nbr[:, 1:-1, :] + nbr[:, 2:, :]
                nbr = nbr[:, :, :-2] + nbr[:, :, 1:-1] + nbr[:, :, 2:]
                support = nbr[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
                keep_np = support >= int(min_voxel_nbrs)
                if int(keep_np.sum()) >= 32:
                    keep_t = torch.from_numpy(keep_np).to(device=device)
                    means_3d = means_3d[keep_t]
                    covs_3d = covs_3d[keep_t]

        a, b, c = covs_3d[:, 0, 0], covs_3d[:, 0, 1], covs_3d[:, 1, 1]
        tr, diff = 0.5 * (a + c), 0.5 * (a - c)
        rad = torch.sqrt(torch.clamp(diff * diff + b * b, min=1e-12))
        lam1, lam2 = torch.clamp(tr + rad, min=1e-6), torch.clamp(tr - rad, min=1e-6)
        half_th = 0.25 * torch.atan2(2.0 * b, a - c)

        rots_2d = torch.zeros((len(means_3d), 4), dtype=torch.float32, device=device)
        rots_2d[:, 0], rots_2d[:, 3] = torch.cos(half_th), torch.sin(half_th)
        scales_2d = torch.stack([torch.sqrt(lam1), torch.sqrt(lam2), torch.full_like(lam1, 0.04)], dim=-1)
        means_2d = means_3d.clone(); means_2d[:, 2] = float(z_plane)

        self.device, self.means, self.rots, self.scales = device, means_2d, rots_2d, scales_2d
        self.covs = compute_cov(self.rots, self.scales)
        self.covs_inv = compute_cov(self.rots, 1.0 / torch.clamp(self.scales, min=1e-4))


class _CudaFpvClient:
    """Thread-safe resident client for true CUDA anisotropic diff_gaussian_rasterization (~2.5 ms/frame, 35 dB PSNR!)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._proc = None
        self._failed = False
        self._shm_scene = f"/dev/shm/surfinst_fpv_scene_{os.getpid()}.npz"
        self._shm_car = f"/dev/shm/surfinst_fpv_car_{os.getpid()}.npz"
        atexit.register(self.close)

    @staticmethod
    def _read_exact(stream, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                raise EOFError("CUDA FPV worker closed")
            buf.extend(chunk)
        return bytes(buf)

    def _ensure_started(self) -> bool:
        if self._failed:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        if not (os.path.exists(GSICPSLAM_PY) and os.path.exists(CUDA_FPV_WORKER)):
            self._failed = True
            return False
        try:
            self._proc = subprocess.Popen(
                [GSICPSLAM_PY, CUDA_FPV_WORKER],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            rdy = self._read_exact(self._proc.stdout, 4)
            if rdy != b"RDY!":
                raise RuntimeError(f"unexpected handshake {rdy!r}")
            print("[Embodied] CUDA 3DGS FPV rasterizer ready (diff_gaussian_rasterization, ~2.5 ms/frame).", flush=True)
            return True
        except Exception as e:
            print(f"[Embodied] CUDA FPV worker unavailable ({e}); falling back to Soft-EWA.", flush=True)
            self.close()
            self._failed = True
            return False

    def sync_scene(self, xyz: np.ndarray, rgb: np.ndarray, op: np.ndarray, cov3: np.ndarray) -> bool:
        with self._lock:
            if not self._ensure_started():
                return False
            try:
                cov6 = np.stack([
                    cov3[:, 0, 0], cov3[:, 0, 1], cov3[:, 0, 2],
                    cov3[:, 1, 1], cov3[:, 1, 2], cov3[:, 2, 2],
                ], axis=-1).astype(np.float32)
                np.savez(self._shm_scene, xyz=xyz.astype(np.float32), rgb=rgb.astype(np.float32),
                         op=op.reshape(-1, 1).astype(np.float32), cov6=cov6)
                pb = self._shm_scene.encode("utf-8")
                self._proc.stdin.write(b"SYNC" + struct.pack("<I", len(pb)) + pb)
                self._proc.stdin.flush()
                ok = self._read_exact(self._proc.stdout, 4)
                return ok == b"OKOK"
            except Exception as e:
                print(f"[Embodied] CUDA FPV sync failed ({e})", flush=True)
                self.close()
                return False
            finally:
                if os.path.exists(self._shm_scene):
                    try:
                        os.remove(self._shm_scene)
                    except OSError:
                        pass

    def set_carried(self, xyz_local: np.ndarray, rgb: np.ndarray, op: np.ndarray, cov3: np.ndarray) -> bool:
        with self._lock:
            if not self._ensure_started():
                return False
            try:
                np.savez(self._shm_car, xyz=xyz_local.astype(np.float32), rgb=rgb.astype(np.float32),
                         op=op.reshape(-1, 1).astype(np.float32), cov3=cov3.astype(np.float32))
                pb = self._shm_car.encode("utf-8")
                self._proc.stdin.write(b"CSET" + struct.pack("<I", len(pb)) + pb)
                self._proc.stdin.flush()
                return self._read_exact(self._proc.stdout, 4) == b"OKOK"
            except Exception:
                self.close()
                return False
            finally:
                if os.path.exists(self._shm_car):
                    try:
                        os.remove(self._shm_car)
                    except OSError:
                        pass

    def clear_carried(self):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            try:
                self._proc.stdin.write(b"CCLR")
                self._proc.stdin.flush()
                self._read_exact(self._proc.stdout, 4)
            except Exception:
                self.close()

    def render(self, W: int, H: int, fx: float, fy: float, w2c_np: np.ndarray, T_carried_np=None):
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return None
            try:
                has_car = 1 if T_carried_np is not None else 0
                w2c4 = np.eye(4, dtype=np.float32)
                w2c_arr = np.asarray(w2c_np, dtype=np.float32)
                w2c4[:w2c_arr.shape[0], :w2c_arr.shape[1]] = w2c_arr
                payload = b"REND" + struct.pack("<iiffi", int(W), int(H), float(fx), float(fy), has_car)
                payload += np.ascontiguousarray(w2c4, dtype=np.float32).tobytes()
                if has_car:
                    T4 = np.eye(4, dtype=np.float32)
                    T_arr = np.asarray(T_carried_np, dtype=np.float32)
                    T4[:T_arr.shape[0], :T_arr.shape[1]] = T_arr
                    payload += np.ascontiguousarray(T4, dtype=np.float32).tobytes()
                self._proc.stdin.write(payload)
                self._proc.stdin.flush()
                hdr = self._read_exact(self._proc.stdout, 4)
                if hdr != b"IMGR":
                    return None
                raw = self._read_exact(self._proc.stdout, int(H) * int(W) * 3)
                return np.ascontiguousarray(np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).copy())
            except Exception:
                self.close()
                return None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.stdin.write(b"QUIT")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None


def _compute_room_alignment_2d(xy_pts: np.ndarray):
    """Fit exact straight-wall room orientation via cv2.minAreaRect on convex hull.
    Returns (center_xy, R_2d, maj_span, min_span) where R_2d rows are [u_major (right), v_minor (up)], det=+1."""
    xy = np.asarray(xy_pts, dtype=np.float32)
    lo, hi = np.percentile(xy, 1.0, axis=0), np.percentile(xy, 99.0, axis=0)
    m = np.all((xy >= lo) & (xy <= hi), axis=1)
    pts = xy[m] if m.sum() >= 10 else xy
    hull = cv2.convexHull(pts.astype(np.float32))
    (cx, cy), (w, h), ang_deg = cv2.minAreaRect(hull)
    rad = np.deg2rad(ang_deg)
    u = np.array([np.cos(rad), np.sin(rad)], dtype=np.float64)
    v = np.array([-np.sin(rad), np.cos(rad)], dtype=np.float64)
    if h > w:
        u, v = v, -u
        w, h = h, w
    if u[0] < 0.0:
        u, v = -u, -v
    R_2d = np.stack([u, v], axis=0)  # det = +1
    center_xy = np.array([cx, cy], dtype=np.float64)
    rot_xy = (pts.astype(np.float64) - center_xy[None, :]) @ R_2d.T
    maj_span = float(max(np.percentile(rot_xy[:, 0], 99) - np.percentile(rot_xy[:, 0], 1), 1.0))
    min_span = float(max(np.percentile(rot_xy[:, 1], 99) - np.percentile(rot_xy[:, 1], 1), 1.0))
    return center_xy, R_2d, maj_span, min_span


class _StudioTwoColHUD:
    # Compact vertical 2-panel HUD: exact 0.4x Replica training FPV (480x272) stacked above aligned 480x272 top-down map!
    FPV_W, FPV_H = 480, 272
    FPV_FX, FPV_FY = 240.0, 240.0
    MAP_W, MAP_H = 480, 272
    HDR_H = 22
    BANNER_W, BANNER_H = 920, 94
    SEP = 4

    def __init__(self, device: torch.device):
        self.device = device
        self.center_xy = np.zeros(2, dtype=np.float64)
        self.R_align = np.eye(2, dtype=np.float64)
        self.scale = 1.0
        self.img_rgb = np.full((self.MAP_H, self.MAP_W, 3), 248, dtype=np.uint8)
        self.oid_map = np.full((self.MAP_H, self.MAP_W), -1, dtype=np.int32)
        self.vlm_rgb = np.full((320, 320, 3), 248, dtype=np.uint8)
        self._col2_nav_base = None
        self.fpv_xyz = None
        self.fpv_rgb = None
        self.fpv_op = None
        self.fpv_sc = None
        self.cuda_fpv = _CudaFpvClient()
        self.cuda_ready = False
        self._font_prompt = self._load_font(15)
        self._font_step = self._load_font(12)
        self._font_badge = self._load_font(11)
        self._font_small = self._load_font(11)

    @staticmethod
    def _load_font(size: int):
        for p in (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if os.path.exists(p):
                try:
                    return PILFont.truetype(p, size)
                except Exception:
                    pass
        return PILFont.load_default()

    def render_banner(self, prompt_text: str, step_labels: list, active_stage: str,
                      total_progress: float = 0.0, stage_progress: float = 0.0,
                      phase_tag: str = "") -> np.ndarray:
        """Render standalone horizontal top VLM Task Bar (920x94) with CJK/EN prompt, step pills, and dual progress bars (Current Stage + Total)."""
        W, H = self.BANNER_W, self.BANNER_H
        img = PILImage.new("RGB", (W, H), (15, 23, 42))
        draw = PILDraw.Draw(img)
        draw.line([(0, 0), (W, 0)], fill=(51, 65, 85), width=1)

        tot_p = 1.0 if active_stage == "done" else float(np.clip(total_progress, 0.0, 1.0))
        stg_p = 1.0 if active_stage == "done" else float(np.clip(stage_progress, 0.0, 1.0))

        # Row 1: Mode badge + Full CJK/EN Prompt + Live Stage/Total percentage summary
        if active_stage == "parsing":
            badge_txt, badge_bg, badge_fg = "VLM PARSING", (180, 83, 9), (254, 243, 199)
            right_txt, right_fg = "Qwen3-VL...", (251, 191, 36)
        elif active_stage == "done":
            badge_txt, badge_bg, badge_fg = "TASK DONE", (5, 150, 105), (236, 253, 245)
            right_txt, right_fg = "Stage 100%  |  Total 100% ✓", (52, 211, 153)
        elif active_stage in ("s0", "s1", "s2", "s3", "s4"):
            badge_txt, badge_bg, badge_fg = "VLM TASK", (2, 132, 199), (224, 242, 254)
            right_txt, right_fg = f"Stage {int(round(stg_p*100)):d}%  |  Total {int(round(tot_p*100)):d}%", (56, 189, 248)
        else:
            badge_txt, badge_bg, badge_fg = "STANDBY", (51, 65, 85), (203, 213, 225)
            right_txt, right_fg = "READY", (148, 163, 184)

        draw.rounded_rectangle([10, 7, 104, 29], radius=5, fill=badge_bg)
        bb = draw.textbbox((0, 0), badge_txt, font=self._font_badge)
        draw.text((10 + (94 - (bb[2] - bb[0])) // 2, 11), badge_txt, font=self._font_badge, fill=badge_fg)

        rb = draw.textbbox((0, 0), right_txt, font=self._font_step)
        right_x = W - (rb[2] - rb[0]) - 12
        draw.text((right_x, 10), right_txt, font=self._font_step, fill=right_fg)

        p_disp = (prompt_text or "").strip()
        p_disp = f"“{p_disp}”" if p_disp else "Ready — Enter a 中/EN VLM prompt in Section 5 or click floor to navigate"
        max_px = max(180, right_x - 124)
        while len(p_disp) > 8:
            tb = draw.textbbox((0, 0), p_disp, font=self._font_prompt)
            if (tb[2] - tb[0]) <= max_px:
                break
            p_disp = p_disp[:-3] + "…”"
        draw.text((112, 8), p_disp, font=self._font_prompt, fill=(248, 250, 252))

        # Row 2: Wide Horizontal Stage Pipeline Pills
        y0, y1 = 34, 58
        active_step_name = phase_tag or "Idle"
        if not step_labels:
            draw.text((12, 39), "Waiting for VLM Task (0. Query Map → 1. Navigate → 2. Grasp → 3. Carry → 4. Place)",
                      font=self._font_step, fill=(148, 163, 184))
        else:
            keys = [k for k, _ in step_labels]
            if active_stage == "done":
                active_idx = len(step_labels)
                active_step_name = "Completed"
            elif active_stage in keys:
                active_idx = keys.index(active_stage)
                active_step_name = phase_tag or step_labels[active_idx][1]
            else:
                active_idx = 0

            n_steps = len(step_labels)
            arrow_w = 20
            pad_x = 10
            pill_w = min(210, max(110, (W - 2 * pad_x - arrow_w * (n_steps - 1)) // n_steps))
            x = pad_x
            for i, (sk, slabel) in enumerate(step_labels):
                if i < active_idx:
                    fill_c, out_c, txt_c, prefix = (6, 95, 70), (52, 211, 153), (209, 250, 229), "✓ "
                elif i == active_idx:
                    if active_stage == "parsing":
                        fill_c, out_c, txt_c, prefix = (146, 64, 14), (251, 191, 36), (254, 243, 199), "▶ "
                    else:
                        fill_c, out_c, txt_c, prefix = (3, 105, 161), (56, 224, 255), (255, 255, 255), "▶ "
                else:
                    fill_c, out_c, txt_c, prefix = (30, 41, 59), (71, 85, 105), (148, 163, 184), "○ "

                draw.rounded_rectangle([x, y0, x + pill_w, y1], radius=6, fill=fill_c, outline=out_c, width=2 if i == active_idx else 1)
                lbl = prefix + slabel
                tb = draw.textbbox((0, 0), lbl, font=self._font_step)
                tx = x + max(6, (pill_w - (tb[2] - tb[0])) // 2)
                draw.text((tx, y0 + 5), lbl, font=self._font_step, fill=txt_c)
                x += pill_w
                if i < n_steps - 1:
                    arr_col = (52, 211, 153) if i < active_idx else (100, 116, 139)
                    draw.text((x + 4, y0 + 4), "→", font=self._font_step, fill=arr_col)
                    x += arrow_w

        # Row 3: Dual Progress Bars (Left = Current Stage Progress, Right = Total Task Progress)
        gap = 20
        half_w = (W - 20 - gap) // 2
        lx0, lx1 = 10, 10 + half_w
        rx0, rx1 = lx1 + gap, W - 10
        bar_y0, bar_y1 = 79, 87

        # Left: Current Stage Progress
        stg_title = f"Current: {active_step_name[:28]}"
        stg_pct = f"{int(round(stg_p * 100)):d}%"
        draw.text((lx0, 64), stg_title, font=self._font_small, fill=(186, 230, 253))
        sb = draw.textbbox((0, 0), stg_pct, font=self._font_small)
        draw.text((lx1 - (sb[2] - sb[0]), 64), stg_pct, font=self._font_small, fill=(56, 189, 248))
        draw.rounded_rectangle([lx0, bar_y0, lx1, bar_y1], radius=4, fill=(30, 41, 59))
        if stg_p > 0.0:
            s_col = (16, 185, 129) if active_stage == "done" else ((245, 158, 11) if active_stage == "parsing" else (56, 189, 248))
            draw.rounded_rectangle([lx0, bar_y0, max(lx0 + 8, int(round(lx0 + (lx1 - lx0) * stg_p))), bar_y1], radius=4, fill=s_col)

        # Right: Total Progress
        tot_pct = f"{int(round(tot_p * 100)):d}%"
        draw.text((rx0, 64), "Total Progress", font=self._font_small, fill=(167, 243, 208))
        tb2 = draw.textbbox((0, 0), tot_pct, font=self._font_small)
        draw.text((rx1 - (tb2[2] - tb2[0]), 64), tot_pct, font=self._font_small, fill=(52, 211, 153))
        draw.rounded_rectangle([rx0, bar_y0, rx1, bar_y1], radius=4, fill=(30, 41, 59))
        if tot_p > 0.0:
            t_col = (16, 185, 129) if active_stage == "done" else (34, 197, 94)
            draw.rounded_rectangle([rx0, bar_y0, max(rx0 + 8, int(round(rx0 + (rx1 - rx0) * tot_p))), bar_y1], radius=4, fill=t_col)

        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    def sync_from_studio(self, studio, zf: float):
        """Snapshot live studio background + non-deleted visible objects + LaMa/Geo-IDW patches for CUDA 3DGS FPV & 2D maps!"""
        xyz_l, rgb_l, op_l, sc_l, cov_l, oid_l = [], [], [], [], [], []
        states = []
        if studio.bg_state is not None and studio.bg_state.visible:
            states.append((studio.bg_state, 0))
        for pst in studio.patches.values():
            if pst.visible and not pst.deleted:
                states.append((pst, 0))
        for oid, st in studio.objects.items():
            if st.visible and not st.deleted:
                states.append((st, int(oid)))

        for st, oid in states:
            op_vals = st.opacities[:, 0]
            keep = op_vals > 0.05  # keep full valid 3DGS density for exact CUDA rasterization!
            if not np.any(keep):
                continue
            pts = _obj_world_pts(st)[keep]
            rgb = st.rgb_curr[keep]
            sc = np.clip(np.exp(st.raw_scale[keep]).max(axis=1) * float(st.scale), 0.004, 0.085)
            cov = _obj_world_covs(st)[keep]
            xyz_l.append(pts); rgb_l.append(rgb); op_l.append(op_vals[keep]); sc_l.append(sc); cov_l.append(cov)
            oid_l.append(np.full(len(pts), oid, dtype=np.int32))

        xyz = np.vstack(xyz_l).astype(np.float32)
        rgb = np.vstack(rgb_l).astype(np.float32)
        op_all = np.concatenate(op_l).astype(np.float32)
        sc = np.concatenate(sc_l).astype(np.float32)
        cov3 = np.vstack(cov_l).astype(np.float32)
        oids = np.concatenate(oid_l).astype(np.int32)

        # Primary: true CUDA anisotropic 3DGS rasterizer (~2.5 ms/frame, 35 dB PSNR sharpness!)
        self.cuda_ready = self.cuda_fpv.sync_scene(xyz, rgb, op_all, cov3)

        # Fallback GPU buffers for PyTorch Soft-EWA if CUDA worker unavailable
        if not self.cuda_ready:
            hi = op_all > 0.28
            self.fpv_xyz = torch.tensor(xyz[hi], dtype=torch.float32, device=self.device)
            self.fpv_rgb = torch.tensor(rgb[hi], dtype=torch.float32, device=self.device)
            self.fpv_op = torch.tensor(op_all[hi], dtype=torch.float32, device=self.device)
            self.fpv_sc = torch.tensor(sc[hi], dtype=torch.float32, device=self.device)

        # Rebuild Axis-Aligned Top-Down 2D RGB map (walls strictly horizontal & vertical, zero tilt!)
        MW, MH = self.MAP_W, self.MAP_H
        vis = xyz[:, 2] < (zf + 2.02)
        xv, rv, ov = xyz[vis], (np.clip(rgb[vis], 0, 1) * 255).astype(np.uint8), oids[vis]
        self.center_xy, self.R_align, maj_span, min_span = _compute_room_alignment_2d(xv[:, :2])
        self.scale = min((MW - 16) / (1.06 * maj_span), (MH - 16) / (1.06 * min_span))

        order = np.argsort(xv[:, 2])
        pxy = self.world_to_px(xv[order, :2])
        px, py = pxy[:, 0], pxy[:, 1]
        img_rgb = np.full((MH, MW, 3), 246, dtype=np.uint8)
        oid_map = np.full((MH, MW), -1, dtype=np.int32)
        ro, oo = rv[order], ov[order]
        for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            pxs, pys = np.clip(px + dx, 0, MW - 1), np.clip(py + dy, 0, MH - 1)
            img_rgb[pys, pxs], oid_map[pys, pxs] = ro, oo
        self.img_rgb, self.oid_map = img_rgb, oid_map
        self.vlm_rgb = cv2.resize(img_rgb, (384, 224), interpolation=cv2.INTER_LINEAR)

    def world_to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.atleast_2d(xy).astype(np.float64)
        rot = (xy - self.center_xy[None, :]) @ self.R_align.T
        u = np.round(rot[:, 0] * self.scale + 0.5 * self.MAP_W).astype(np.int32)
        v = np.round(0.5 * self.MAP_H - rot[:, 1] * self.scale).astype(np.int32)
        return np.column_stack([np.clip(u, 0, self.MAP_W - 1), np.clip(v, 0, self.MAP_H - 1)])

    def _hdr(self, w: int, title: str) -> np.ndarray:
        h = np.full((self.HDR_H, w, 3), 26, dtype=np.uint8)
        cv2.putText(h, title, (7, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 247, 250), 1, cv2.LINE_AA)
        return h

    def build_col2_maps(self, heat_title: str, oid_scores: dict, best_oid: int, dest_oid: int,
                        walkable_pts: np.ndarray, poly_2d_list: list, traj_xy: np.ndarray,
                        start_xy: np.ndarray, goal_xy: np.ndarray,
                        traj_color: tuple = (230, 45, 58), poly_color: tuple = (255, 175, 45)):
        p_nav = (self.img_rgb.astype(np.float32) * 0.72 + 68.0).clip(0, 255).astype(np.uint8)
        if walkable_pts is not None and len(walkable_pts) > 0:
            ov = p_nav.copy()
            for u, v in self.world_to_px(walkable_pts[:, :2]):
                cv2.circle(ov, (int(u), int(v)), 2, (16, 185, 129), -1)
            p_nav = cv2.addWeighted(ov, 0.24, p_nav, 0.76, 0)
        if poly_2d_list:
            ov = p_nav.copy()
            for pts2 in poly_2d_list:
                ppx = self.world_to_px(pts2)
                cv2.fillPoly(ov, [ppx], poly_color)
                cv2.polylines(p_nav, [ppx], True, tuple(max(0, c - 35) for c in poly_color), 1, cv2.LINE_AA)
            p_nav = cv2.addWeighted(ov, 0.30, p_nav, 0.70, 0)
        # Highlight target & destination footprints crisply on the aligned top-down map
        for oid_box, bcol in [(best_oid, (250, 204, 21)), (dest_oid, (168, 85, 247))]:
            if oid_box > 0:
                bm = (self.oid_map == oid_box)
                if np.any(bm):
                    ys, xs = np.where(bm)
                    cv2.rectangle(p_nav, (max(0, int(xs.min()) - 3), max(0, int(ys.min()) - 3)),
                                  (min(self.MAP_W - 1, int(xs.max()) + 3), min(self.MAP_H - 1, int(ys.max()) + 3)), bcol, 2)
        if traj_xy is not None and len(traj_xy) >= 2:
            cv2.polylines(p_nav, [self.world_to_px(traj_xy)], False, traj_color, 2, cv2.LINE_AA)
        if start_xy is not None:
            cv2.circle(p_nav, tuple(self.world_to_px(start_xy)[0]), 6, (16, 185, 129), -1, cv2.LINE_AA)
        if goal_xy is not None:
            cv2.circle(p_nav, tuple(self.world_to_px(goal_xy)[0]), 6, (245, 158, 11), -1, cv2.LINE_AA)
        self._col2_nav_base = p_nav

    @torch.no_grad()
    def render_fpv(self, w2c_np: np.ndarray, carried_extra=None, carried_T=None, traj_3d=None, target_3d=None) -> np.ndarray:
        """Photorealistic CUDA Anisotropic 3DGS First-Person Renderer (~2.5 ms, exact paper PSNR!), with Soft-EWA fallback."""
        W, H = self.FPV_W, self.FPV_H
        fx, fy = self.FPV_FX, self.FPV_FY
        cx, cy = W * 0.5, H * 0.5
        out = None
        if self.cuda_ready:
            out = self.cuda_fpv.render(W, H, fx, fy, w2c_np, T_carried_np=carried_T)
        if out is None:
            if self.fpv_xyz is None:
                return np.full((H, W, 3), 235, dtype=np.uint8)
            dev = self.device
            w2c = torch.tensor(w2c_np, dtype=torch.float32, device=dev)
            xyz_all, rgb_all, op_all, sc_all = self.fpv_xyz, self.fpv_rgb, self.fpv_op, self.fpv_sc
            if carried_extra is not None:
                xyz_all = torch.cat([xyz_all, carried_extra[0]], dim=0)
                rgb_all = torch.cat([rgb_all, carried_extra[1]], dim=0)
                op_all = torch.cat([op_all, carried_extra[2]], dim=0)
                sc_all = torch.cat([sc_all, carried_extra[3]], dim=0)

            pc = xyz_all @ w2c[:3, :3].T + w2c[:3, 3]
            z = pc[:, 2]
            inv_z = 1.0 / z.clamp(min=0.06)
            u = fx * pc[:, 0] * inv_z + cx
            v = fy * pc[:, 1] * inv_z + cy
            m = (z > 0.14) & (u >= -3) & (u < W + 3) & (v >= -3) & (v < H + 3)
            z, u, v, c, a, r = z[m], u[m], v[m], rgb_all[m], op_all[m], (fx * sc_all[m] * inv_z[m]).clamp(0.80, 3.6)

            if len(z) == 0:
                out = np.full((H, W, 3), 235, dtype=np.uint8)
            else:
                ui, vi = u.round().long(), v.round().long()
                z_buf = torch.full((H * W,), 1e6, dtype=torch.float32, device=dev)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        d2 = dx * dx + dy * dy
                        if d2 == 0:
                            idx = vi.clamp(0, H - 1) * W + ui.clamp(0, W - 1)
                            z_buf.scatter_reduce_(0, idx, z, reduce="amin", include_self=True)
                        else:
                            sel = r >= (1.55 if d2 == 2 else 1.05)
                            idx = (vi[sel] + dy).clamp(0, H - 1) * W + (ui[sel] + dx).clamp(0, W - 1)
                            z_buf.scatter_reduce_(0, idx, z[sel], reduce="amin", include_self=True)

                num = torch.zeros((H * W, 3), dtype=torch.float32, device=dev)
                den = torch.zeros((H * W,), dtype=torch.float32, device=dev)
                inv_2s2 = 0.5 / (r * r).clamp(min=0.55)
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        d2 = dx * dx + dy * dy
                        if d2 > 5:
                            continue
                        sel = torch.ones_like(r, dtype=torch.bool) if d2 == 0 else (r >= (1.85 if d2 >= 2 else 1.02))
                        uu = (ui[sel] + dx).clamp(0, W - 1)
                        vv = (vi[sel] + dy).clamp(0, H - 1)
                        idx = vv * W + uu
                        dz = z[sel] - z_buf[idx]
                        vis = dz < 0.065
                        if not vis.any():
                            continue
                        idx_v = idx[vis]
                        du = uu[vis].float() - u[sel][vis]
                        dv = vv[vis].float() - v[sel][vis]
                        w = a[sel][vis] * torch.exp(-(du * du + dv * dv) * inv_2s2[sel][vis] - dz[vis].clamp(min=0.0) * 35.0)
                        num.index_add_(0, idx_v, c[sel][vis] * w[:, None])
                        den.index_add_(0, idx_v, w)

                num_2d = num.view(H, W, 3).permute(2, 0, 1).unsqueeze(0)
                den_2d = den.view(1, 1, H, W)
                empty = den_2d < 1e-4
                if empty.any():
                    num_pad = F.avg_pool2d(num_2d, kernel_size=3, stride=1, padding=1)
                    den_pad = F.avg_pool2d(den_2d, kernel_size=3, stride=1, padding=1)
                    num_2d = torch.where(empty.expand_as(num_2d), num_pad, num_2d)
                    den_2d = torch.where(empty, den_pad, den_2d)
                img = (num_2d / den_2d.clamp(min=1e-5)).squeeze(0).permute(1, 2, 0)
                img[den_2d.squeeze(0).squeeze(0) < 1e-5] = 0.92
                out = np.ascontiguousarray((img.clamp(0.0, 1.0).contiguous().cpu().numpy() * 255.0).astype(np.uint8))

        if traj_3d is not None and len(traj_3d) >= 2:
            pts_c = (traj_3d @ w2c_np[:3, :3].T) + w2c_np[:3, 3]
            inf = pts_c[:, 2] > 0.25
            if inf.sum() >= 2:
                pf = pts_c[inf]
                pu = (fx * pf[:, 0] / pf[:, 2] + cx).astype(np.int32)
                pv = (fy * pf[:, 1] / pf[:, 2] + cy).astype(np.int32)
                vp = (pu >= -80) & (pu < W + 80) & (pv >= -80) & (pv < H + 80)
                if vp.sum() >= 2:
                    cv2.polylines(out, [np.column_stack([pu[vp], pv[vp]])], False, (240, 65, 75), 2, cv2.LINE_AA)
        if target_3d is not None:
            tc = w2c_np[:3, :3] @ target_3d + w2c_np[:3, 3]
            if tc[2] > 0.20:
                tu, tv = int(round(fx * tc[0] / tc[2] + cx)), int(round(fy * tc[1] / tc[2] + cy))
                if 16 <= tu < W - 16 and 16 <= tv < H - 16:
                    cv2.circle(out, (tu, tv), 12, (250, 204, 21), 2, cv2.LINE_AA)
                    cv2.drawMarker(out, (tu, tv), (250, 204, 21), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
        return out

    def compose(self, robot: ArticulatedMobileRobot, pitch_rad: float = 0.25, phase_tag: str = "Ready",
                traj_3d=None, target_3d=None, prompt_text: str = "", step_labels: list = None,
                active_stage: str = "idle", progress: float = 0.0) -> np.ndarray:
        if self._col2_nav_base is None:
            return None
        fpv = self.render_fpv(robot.get_head_camera_w2c(pitch_rad=pitch_rad),
                              carried_extra=(None if self.cuda_ready else robot.get_carried_world_for_fpv(self.device)),
                              carried_T=robot.get_carried_wrist_T(),
                              traj_3d=traj_3d, target_3d=target_3d)
        tag = f"CUDA 3DGS FPV | {phase_tag}" if self.cuda_ready else f"FPV | {phase_tag}"
        cv2.rectangle(fpv, (8, self.FPV_H - 28), (min(self.FPV_W - 8, 16 + 7 * len(tag)), self.FPV_H - 6), (18, 22, 30), -1)
        cv2.putText(fpv, tag, (13, self.FPV_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (56, 232, 180), 1, cv2.LINE_AA)
        hdr_fpv = "Robot First-Person RGB (CUDA 3DGS)" if self.cuda_ready else "Robot First-Person RGB (Head Cam)"
        panel1 = np.vstack([self._hdr(self.FPV_W, hdr_fpv), fpv])

        p_nav = self._col2_nav_base.copy()
        rxy = robot.base_pos[:2]
        rp = self.world_to_px(rxy)[0]
        tip = self.world_to_px(rxy + 0.48 * np.array([np.cos(robot.base_yaw), np.sin(robot.base_yaw)]))[0]
        cv2.circle(p_nav, tuple(rp), 7, (37, 99, 235), -1, cv2.LINE_AA)
        cv2.circle(p_nav, tuple(rp), 7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.arrowedLine(p_nav, tuple(rp), tuple(tip), (14, 210, 247), 2, cv2.LINE_AA, tipLength=0.42)
        panel2 = np.vstack([self._hdr(self.MAP_W, "Top-Down Map & Robot (Aligned)"), p_nav])

        sep = np.full((self.SEP, self.FPV_W, 3), 220, np.uint8)
        return np.vstack([panel1, sep, panel2])


# ---------------------------------------------------------------------------
# 4. Main Plugin Class Mounted Inside GSInstanceStudio
# ---------------------------------------------------------------------------
class EmbodiedRobotPlugin:
    # Elbow-up compact stow (wr z=0.79m) and high proud carry (wr z=0.96m, clears every stool/table/sofa!)
    ARM_TUCK = (0.0, -0.78, 2.20, -1.42)
    ARM_CARRY = (0.0, -1.10, 1.88, -0.78)

    def __init__(self, studio, server: viser.ViserServer, click_select_cb, select_object_fn, studio_status_md, view_dropdown=None):
        self.studio = studio
        self.server = server
        self.click_select_cb = click_select_cb
        self.select_object_fn = select_object_fn
        self.studio_status_md = studio_status_md
        self.view_dropdown = view_dropdown
        self.device = torch.device(studio.device)

        self.enabled = False
        self.initialized = False
        self.vlm = None
        self.robot = None
        self.planner = None
        self.free_pts = None
        self.zf = 0.0
        self.z_plane = 0.35
        self.hud = None
        self.hud_panel = None
        self.hud_img = None
        self.banner_panel = None
        self.banner_img = None

        self.handles = {
            "s0_nav": [], "s1_polys": [], "s1_nav": [], "s2_nav": [], "grasp": [],
            "s3_polys": [], "s3_nav": [], "s4_nav": [],
        }
        self.state = {
            "lock": threading.Lock(),
            "keyframes": [], "k_idx": 0, "playing": False,
            "attached_this_run": False, "placed_this_run": False,
            "pickup_oid": None, "pickup_init_pose": None, "place_payload": None,
            "gpd_cands": [], "gpd_sel": 0, "gpd_goal_pose": None,
            "vis_stage": None, "stage_hud": {},
            "last_oid_scores": {},
            "active_traj_3d": None, "active_target_3d": None,
            "active_prompt": "", "step_labels": [],
            "is_vlm_task": False,
        }
        self._tick_count = 0
        self._prev_click_select = None
        self.scene_dirty = False
        self.nav_map_dirty = False
        self.room_bounds = None
        self._cam_obs_tree = None
        self._cam_safe_grid = None
        self._cam_safe_xy = None
        self._cam_safe_tree = None
        self._room_overview = None
        self._cam_curr_pos = None
        self._cam_curr_look = None
        self._cam_sent_pos = None
        self._cam_sent_look = None
        self._cam_up_clients = set()
        self._cam_glide_from_pos = None
        self._cam_glide_from_look = None
        self._cam_glide_to_pos = None
        self._cam_glide_to_look = None
        self._cam_glide_step = 0
        self._cam_glide_total = 14
        self._cam_locked_stage = None
        self._cam_user_override_shot = None
        self._cam_tripod_pos = None
        self._hud_lock = threading.Lock()
        self._hud_pending = None
        self._hud_event = threading.Event()
        self._hud_thread = threading.Thread(target=self._hud_worker_loop, daemon=True)
        self._hud_thread.start()
        self._light_handles = []
        self._build_gui()

    def _sync_scene_lighting(self, xyz_all: np.ndarray, rgb_all: np.ndarray, zf: float):
        """Relight robot PBR meshes to match the ACTUAL 3DGS room's warm ambient & floor bounce color!"""
        self._restore_default_lighting()
        try:
            hi_m = xyz_all[:, 2] > (zf + 1.35)
            lo_m = xyz_all[:, 2] < (zf + 0.30)
            up_rgb = np.median(rgb_all[hi_m], axis=0) if np.any(hi_m) else np.array([0.82, 0.78, 0.74])
            fl_rgb = np.median(rgb_all[lo_m], axis=0) if np.any(lo_m) else np.array([0.45, 0.43, 0.42])
            # Blend gently with warm indoor white so lighting stays natural and balanced
            sky_col = tuple(int(np.clip((0.55 * up_rgb[c] + 0.45 * 0.92) * 255, 110, 245)) for c in range(3))
            gnd_col = tuple(int(np.clip((0.65 * fl_rgb[c] + 0.35 * 0.45) * 255, 55, 185)) for c in range(3))
            key_col = tuple(int(np.clip((0.35 * up_rgb[c] + 0.65 * [0.98, 0.94, 0.88][c]) * 255, 180, 255)) for c in range(3))
            rc = np.median(xyz_all[:, :2], axis=0)
            self.server.scene.configure_environment_map(hdri="apartment", background=False, environment_intensity=0.40)
            self.server.scene.configure_default_lights(enabled=False)
            self._light_handles.append(self.server.scene.add_light_hemisphere(
                "/robot_lights/hemi", sky_color=sky_col, ground_color=gnd_col, intensity=1.05,
            ))
            self._light_handles.append(self.server.scene.add_light_directional(
                "/robot_lights/key", color=key_col, intensity=0.72, cast_shadow=True,
                position=(float(rc[0] + 1.8), float(rc[1] + 1.4), float(zf + 3.4)),
            ))
        except Exception as e:
            print(f"[Embodied] Scene lighting setup skipped ({e})", flush=True)

    def _restore_default_lighting(self):
        for h in self._light_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._light_handles.clear()
        try:
            self.server.scene.configure_default_lights(enabled=True)
        except Exception:
            pass

    def _hud_worker_loop(self):
        """Asynchronous HUD composer so CUDA FPV + PIL + JPEG push never causes animation frame-pacing stutter."""
        while True:
            self._hud_event.wait(timeout=0.5)
            self._hud_event.clear()
            with self._hud_lock:
                req = self._hud_pending
                self._hud_pending = None
            if req is None or self.hud is None or self.hud_img is None or self.robot is None:
                continue
            try:
                pitch_rad, phase_tag, active_stage, progress, stage_progress, traj_3d, target_3d = req
                im = self.hud.compose(
                    self.robot, pitch_rad=pitch_rad, phase_tag=phase_tag,
                    traj_3d=traj_3d, target_3d=target_3d,
                )
                if im is not None:
                    self.hud_img.image = im
                if self.banner_img is not None:
                    self.banner_img.image = self.hud.render_banner(
                        self.state.get("active_prompt", ""),
                        self.state.get("step_labels", []),
                        active_stage, total_progress=progress, stage_progress=stage_progress,
                        phase_tag=phase_tag,
                    )
            except Exception:
                pass

    def _set_studio_view_mode(self, mode: str, hide_ceiling: bool = False):
        """Cleanly switch main 3DGS Studio view ('RGB' / 'Instance Segmentation' / 'Similarity Heatmap') & optional ceiling hide."""
        want_z = float(self.zf + 1.82) if hide_ceiling else None
        if self.studio.view_mode == mode and getattr(self.studio, "hide_ceiling_z", None) == want_z:
            return
        self.studio.view_mode = mode
        self.studio.hide_ceiling_z = want_z
        if self.view_dropdown is not None:
            try:
                self.studio.syncing_ui = True
                self.view_dropdown.value = mode
            except Exception:
                pass
            finally:
                self.studio.syncing_ui = False
        self.studio._refresh_all(self.server)

    def _send_camera(self, pos: np.ndarray, look: np.ndarray, force: bool = False):
        """Send Viser camera update cleanly: skip when steady, only send position when moved (avoids look_at jitter!)."""
        pos_moved = force or (self._cam_sent_pos is None) or (float(np.linalg.norm(pos - self._cam_sent_pos)) > 0.004)
        look_moved = force or (self._cam_sent_look is None) or (float(np.linalg.norm(look - self._cam_sent_look)) > 0.008)
        if not (pos_moved or look_moved):
            return
        pos_t = (float(pos[0]), float(pos[1]), float(pos[2]))
        look_t = (float(look[0]), float(look[1]), float(look[2]))
        for cid, client in self.server.get_clients().items():
            try:
                with client.atomic():
                    if cid not in self._cam_up_clients:
                        client.camera.up_direction = (0.0, 0.0, 1.0)
                        self._cam_up_clients.add(cid)
                    if pos_moved:
                        client.camera.position = pos_t
                        client.camera.look_at = look_t
                    elif look_moved:
                        client.camera.look_at = look_t
            except Exception:
                pass
        if pos_moved:
            self._cam_sent_pos = pos.copy()
        if pos_moved or look_moved:
            self._cam_sent_look = look.copy()

    def _user_grabbed_camera(self) -> bool:
        """Detect if the user manually orbited/zoomed with the mouse so we immediately yield and never fight their hand."""
        if self._cam_sent_pos is None:
            return False
        for client in self.server.get_clients().values():
            try:
                cp = np.asarray(client.camera.position, dtype=np.float64)
                if float(np.linalg.norm(cp - self._cam_sent_pos)) > 0.28:
                    return True
            except Exception:
                pass
        return False

    def _update_follow_camera(self, stage: str = "s1", snap: bool = False, leg_t: float = 0.0):
        """Multi-Shot Staged Cinema Camera (分阶段机位切换 + 随时可自由拖拽):
          - Stage 0 (Query): 100% STILL medium-high dollhouse global overview (ceiling hidden).
          - Stage 1/3 (Nav/Carry): Automatically splits longer paths into 2-3 clean staged shots
            (Departure -> [Mid-Corridor] -> Arrival); each shot glides smoothly once (~0.55s) to a wall-safe
            vantage and holds 100% STILL (zero jitter!), yielding immediately if user orbits with mouse!
          - Stage 2/4/Done (Grasp/Place): Smooth 0.5s glide to unobstructed 3/4 arm-side close-up, then 100% STILL!"""
        if (not self.enabled) or (not self.initialized) or (self.robot is None) or (not self.cb_follow_cam.value):
            return
        base = self.robot.base_pos.astype(np.float64)
        yaw = float(self.robot.base_yaw)
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float64)
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.0], dtype=np.float64)
        tgt = self.state.get("active_target_3d")
        sh = self.state.get("stage_hud", {}).get(stage, {})

        # Pseudo-Follow Multi-Shot Camera: divide driving legs every ~1.35m (1..4 crisp close shots per leg!)
        if stage in ("s1", "s3"):
            leg_len = float(sh.get("leg_len", 0.0))
            n_shots = max(1, min(4, int(np.ceil(leg_len / 1.35)))) if leg_len >= 1.35 else 1
            shot_idx = min(n_shots - 1, int(np.floor(float(np.clip(leg_t, 0.0, 0.9999)) * n_shots)))
            shot_id = f"{stage}_{shot_idx}_{n_shots}"
        else:
            n_shots, shot_idx = 1, 0
            shot_id = stage

        def _project_inside_room(p: np.ndarray):
            """Clamp camera strictly inside the EXACT rotated 2D room polygon & below ceiling."""
            q = p.copy()
            clamp_d = 0.0
            if self._cam_safe_grid is not None and self._cam_safe_tree is not None:
                mask, g0, cell = self._cam_safe_grid
                nx, ny = mask.shape
                ix = int(round((q[0] - g0[0]) / cell[0]))
                iy = int(round((q[1] - g0[1]) / cell[1]))
                if not (0 <= ix < nx and 0 <= iy < ny and mask[ix, iy]):
                    d_nn, idx_nn = self._cam_safe_tree.query(q[:2])
                    q[:2] = self._cam_safe_xy[int(idx_nn)]
                    clamp_d = float(d_nn)
            elif self.room_bounds is not None:
                xy_lo, xy_hi, _, _ = self.room_bounds
                q[0] = float(np.clip(q[0], xy_lo[0], xy_hi[0]))
                q[1] = float(np.clip(q[1], xy_lo[1], xy_hi[1]))
                clamp_d = float(np.linalg.norm(q[:2] - p[:2]))
            if self.room_bounds is not None:
                _, _, z_lo, z_hi = self.room_bounds
                q[2] = float(np.clip(q[2], z_lo, z_hi))
            return q, clamp_d

        def _score_cam_cand(raw_p: np.ndarray, look_pts: list, pref_pen: float = 0.0):
            q, clamp_d = _project_inside_room(raw_p)
            cost = pref_pen + 4.5 * clamp_d
            if self._cam_obs_tree is not None:
                # Strict wide clearance around camera lens (r=0.38m) -> NEVER clips walls, curtains, lamps, or ceiling!
                body_hits = len(self._cam_obs_tree.query_ball_point(q, r=0.38))
                cost += 3.2 * float(np.log1p(body_hits))
                # Dense sightline check INCLUDING near-lens zone (t=0.08, 0.16) so no wall/beam sits right in front of lens!
                ray_hits = 0.0
                for lp in look_pts:
                    for t, rad in ((0.08, 0.24), (0.16, 0.20), (0.28, 0.16), (0.44, 0.14), (0.62, 0.14), (0.80, 0.12)):
                        probe = q * (1.0 - t) + lp * t
                        ray_hits += len(self._cam_obs_tree.query_ball_point(probe, r=rad))
                cost += 2.0 * float(np.log1p(ray_hits / max(len(look_pts), 1)))
            return cost, q

        prev_shot = self._cam_locked_stage
        shot_entered = snap or (shot_id != prev_shot) or (self._cam_curr_pos is None)

        if shot_entered:
            self._cam_locked_stage = shot_id
            self._cam_user_override_shot = None
            coming_from_above_ceiling = (prev_shot == "s0")
            if stage == "s0":
                # Axis-aligned Global Bird's-Eye Overview: look STRICTLY at exact room center so walls stay 0.0 deg straight!
                if self._room_overview is not None:
                    rc_look, ov_pos = self._room_overview
                    target_look = rc_look.copy()
                    target_pos = ov_pos.copy()
                else:
                    target_look = base + np.array([0.0, 0.0, 0.4])
                    target_pos = base + np.array([0.0, -2.2, 4.0])
                glide_n = 1
            elif stage in ("s2", "s4", "done"):
                _, t_wr = self.robot.get_wrist_world_pose()
                if tgt is not None:
                    target_look = 0.45 * t_wr.astype(np.float64) + 0.55 * np.asarray(tgt, dtype=np.float64)
                else:
                    target_look = 0.65 * t_wr.astype(np.float64) + 0.35 * (base + 0.60 * fwd + np.array([0.0, 0.0, 0.80]))
                cands = [
                    (base - 0.55 * fwd + 1.28 * right + np.array([0.0, 0.0, 1.32]), 0.00),
                    (base - 0.55 * fwd - 1.28 * right + np.array([0.0, 0.0, 1.32]), 0.35),
                    (base - 1.15 * fwd + 0.95 * right + np.array([0.0, 0.0, 1.52]), 0.40),
                    (base - 1.15 * fwd - 0.95 * right + np.array([0.0, 0.0, 1.52]), 0.55),
                    (base + 0.42 * fwd + 1.22 * right + np.array([0.0, 0.0, 1.34]), 0.65),
                    (base - 0.95 * fwd + 0.40 * right + np.array([0.0, 0.0, 1.65]), 0.85),
                ]
                target_pos = min((_score_cam_cand(cp, [target_look], pen) for cp, pen in cands), key=lambda x: x[0])[1]
                glide_n = 1 if coming_from_above_ceiling else 9
            else:
                # Tight Pseudo-Follow Staged Shots (~every 1.35m along actual trajectory!) — stays close & 100% below ceiling!
                traj_3d = sh.get("fpv_traj_3d")
                g_xy = sh.get("goal_xy")
                goal_3d = (
                    np.array([float(g_xy[0]), float(g_xy[1]), float(self.zf + 0.65)], dtype=np.float64)
                    if g_xy is not None
                    else (np.asarray(tgt, dtype=np.float64) if tgt is not None else base + 1.5 * fwd + np.array([0.0, 0.0, 0.65]))
                )
                cur_3d = base + np.array([0.0, 0.0, 0.65])
                if traj_3d is not None and len(traj_3d) >= 4:
                    nt = len(traj_3d)
                    i_end = min(nt - 1, int(round(float(shot_idx + 1) / float(n_shots) * (nt - 1))))
                    seg_end = np.array([float(traj_3d[i_end, 0]), float(traj_3d[i_end, 1]), float(self.zf + 0.65)], dtype=np.float64)
                else:
                    seg_end = goal_3d
                seg_mid = 0.45 * cur_3d + 0.55 * seg_end
                seg_v = seg_end[:2] - cur_3d[:2]
                seg_len = float(np.linalg.norm(seg_v))
                u_dir = np.array([seg_v[0] / seg_len, seg_v[1] / seg_len, 0.0], dtype=np.float64) if seg_len > 0.20 else fwd
                v_perp = np.array([u_dir[1], -u_dir[0], 0.0], dtype=np.float64)
                h_cam = float(self.room_bounds[3] - 0.14) if self.room_bounds is not None else float(self.zf + 1.54)
                rc_fallback = (
                    np.array([self._room_overview[0][0], self._room_overview[0][1], h_cam], dtype=np.float64)
                    if self._room_overview is not None
                    else np.array([seg_mid[0], seg_mid[1], h_cam], dtype=np.float64)
                )

                is_arrival = (n_shots >= 2 and shot_idx == n_shots - 1)
                if is_arrival:
                    # Arrival pseudo-follow shot: close side-3/4 reception angle watching robot pull right up to target!
                    target_look = 0.40 * cur_3d + 0.60 * seg_end
                    cands = [
                        (seg_end + 0.45 * u_dir + 1.35 * v_perp + np.array([0.0, 0.0, h_cam - seg_end[2]]), 0.00),
                        (seg_end + 0.45 * u_dir - 1.35 * v_perp + np.array([0.0, 0.0, h_cam - seg_end[2]]), 0.08),
                        (seg_mid - 0.65 * u_dir + 1.45 * v_perp + np.array([0.0, 0.0, h_cam - seg_mid[2]]), 0.18),
                        (seg_mid - 0.65 * u_dir - 1.45 * v_perp + np.array([0.0, 0.0, h_cam - seg_mid[2]]), 0.22),
                        (rc_fallback, 0.45),
                    ]
                else:
                    # Departure / Mid pseudo-follow shot: close rear-3/4 over-the-shoulder angle following this ~1.35m segment!
                    target_look = seg_mid.copy()
                    cands = [
                        (cur_3d - 1.25 * u_dir + 0.92 * v_perp + np.array([0.0, 0.0, h_cam - cur_3d[2]]), 0.00),
                        (cur_3d - 1.25 * u_dir - 0.92 * v_perp + np.array([0.0, 0.0, h_cam - cur_3d[2]]), 0.08),
                        (seg_mid - 1.15 * u_dir + 1.15 * v_perp + np.array([0.0, 0.0, h_cam - seg_mid[2]]), 0.18),
                        (seg_mid - 1.15 * u_dir - 1.15 * v_perp + np.array([0.0, 0.0, h_cam - seg_mid[2]]), 0.22),
                        (rc_fallback, 0.45),
                    ]
                target_pos = min((_score_cam_cand(cp, [cur_3d, seg_mid, seg_end], pen) for cp, pen in cands), key=lambda x: x[0])[1]
                # CRITICAL: when cutting from Stage 0 (above ceiling!) into the room, snap cleanly so camera NEVER flies through the ceiling!
                glide_n = 1 if coming_from_above_ceiling else 9

            self._cam_tripod_pos = target_pos.copy()
            # Start glide from the user's ACTUAL current camera if available so cuts never snap harshly!
            start_pos = self._cam_curr_pos
            start_look = self._cam_curr_look
            for client in self.server.get_clients().values():
                try:
                    start_pos = np.asarray(client.camera.position, dtype=np.float64)
                    start_look = np.asarray(client.camera.look_at, dtype=np.float64)
                    break
                except Exception:
                    pass
            if snap or start_pos is None or start_look is None or glide_n <= 1:
                self._cam_curr_pos = target_pos.copy()
                self._cam_curr_look = target_look.copy()
                self._cam_glide_step = glide_n
                self._cam_glide_total = glide_n
                self._send_camera(self._cam_curr_pos, self._cam_curr_look, force=True)
                return
            self._cam_glide_from_pos = start_pos.copy()
            self._cam_glide_from_look = start_look.copy()
            self._cam_glide_to_pos = target_pos.copy()
            self._cam_glide_to_look = target_look.copy()
            self._cam_glide_step = 0
            self._cam_glide_total = glide_n

        # Yield immediately if user grabbed the viewport with their mouse during a glide!
        if self._cam_user_override_shot == shot_id:
            return
        if self._cam_glide_step < self._cam_glide_total:
            if self._cam_glide_step >= 2 and self._user_grabbed_camera():
                self._cam_user_override_shot = shot_id
                self._cam_glide_step = self._cam_glide_total
                return
            self._cam_glide_step += 1
            t = float(self._cam_glide_step) / float(self._cam_glide_total)
            s = t * t * (3.0 - 2.0 * t)
            self._cam_curr_pos = (1.0 - s) * self._cam_glide_from_pos + s * self._cam_glide_to_pos
            self._cam_curr_look = (1.0 - s) * self._cam_glide_from_look + s * self._cam_glide_to_look
            self._send_camera(self._cam_curr_pos, self._cam_curr_look, force=False)

    def _push_hud(self, pitch_rad: float = 0.25, phase_tag: str = "Ready",
                  active_stage: str = "idle", progress: float = 0.0,
                  stage_progress: float = 0.0,
                  traj_3d=None, target_3d=None, async_ok: bool = False):
        if self.hud is None or self.hud_img is None or self.robot is None:
            return
        if async_ok:
            with self._hud_lock:
                self._hud_pending = (pitch_rad, phase_tag, active_stage, progress, stage_progress, traj_3d, target_3d)
            self._hud_event.set()
            return
        im = self.hud.compose(
            self.robot, pitch_rad=pitch_rad, phase_tag=phase_tag,
            traj_3d=traj_3d, target_3d=target_3d,
        )
        if im is not None:
            self.hud_img.image = im
        if self.banner_img is not None:
            self.banner_img.image = self.hud.render_banner(
                self.state.get("active_prompt", ""),
                self.state.get("step_labels", []),
                active_stage, total_progress=progress, stage_progress=stage_progress,
                phase_tag=phase_tag,
            )

    def on_scene_switched(self, default_cmd: str = ""):
        """Cleanly reset overlays/carried state when GSInstanceStudio switches to a new scene."""
        with self.state["lock"]:
            self.state["playing"] = False
            self.state["keyframes"] = []
            self.state["k_idx"] = 0
            self.state["pickup_oid"] = None
            self.state["place_payload"] = None
            self.state["gpd_cands"] = []
            self.state["last_oid_scores"] = {}
            self.state["stage_hud"] = {}
            self.state["active_traj_3d"] = None
            self.state["active_target_3d"] = None
            self.state["active_prompt"] = ""
            self.state["step_labels"] = []
        self._clear_overlays()
        self._set_studio_view_mode("RGB")
        if self.robot is not None:
            self.robot.clear_carried()
        if self.hud is not None:
            self.hud.cuda_fpv.clear_carried()
        if default_cmd:
            self.cmd_in.value = default_cmd
        self.sl_prog.value = 0.0
        if self.enabled and self.initialized:
            self.rebuild_nav_map(spawn_robot=True)
            self.scene_dirty = False
            self.nav_map_dirty = False
            self.md_status.content = f"**Switched scene** — robot spawned cleanly & ready!"
        else:
            self.scene_dirty = True
            self.nav_map_dirty = True

    def is_click_nav_active(self) -> bool:
        return self.enabled and self.initialized and self.cb_click_nav.value

    def _build_gui(self):
        d_low = str(getattr(self.studio, "data_dir", "")).lower()
        if "room0" in d_low:
            init_cmd = "Pick up the blue cushion and place it on the small stool."
        elif "office3" in d_low:
            init_cmd = "Place the blue trash can on the white table."
        else:
            init_cmd = "Walk to the monitor"
        with self.server.gui.add_folder("5. Embodied Robot Mode"):
            self.cb_enable = self.server.gui.add_checkbox("Enable Embodied Robot", initial_value=False)
            self.cmd_in = self.server.gui.add_text("VLM Command (中/EN)", initial_value=init_cmd, visible=False)
            self.btn_run = self.server.gui.add_button("Run VLM Task (From Current Pose)", visible=False)
            self.btn_replay = self.server.gui.add_button("Replay Last Task", visible=False)
            self.btn_place_here = self.server.gui.add_button("Place Held Object Here", visible=False)
            self.btn_sync = self.server.gui.add_button("Sync 2.5D Map (After Edits)", visible=False)
            self.sl_gpd = self.server.gui.add_slider("GPD Grasp Candidate #", min=1, max=8, step=1, initial_value=1, visible=False)
            self.cb_gpd_all = self.server.gui.add_checkbox("Show All GPD Grasps", initial_value=True, visible=False)
            self.cb_click_nav = self.server.gui.add_checkbox("Click Floor to Navigate", initial_value=True, visible=False)
            self.cb_follow_cam = self.server.gui.add_checkbox("Follow Robot Cam (3rd-Person)", initial_value=True, visible=False)
            self.cb_poly = self.server.gui.add_checkbox("Show Floor Corridor", initial_value=True, visible=False)
            self.sl_prog = self.server.gui.add_slider("Task Progress", min=0.0, max=1.0, step=0.01, initial_value=0.0, visible=False)
            self.md_status = self.server.gui.add_markdown("_Disabled. Check **Enable Embodied Robot** to activate VLM + Splat-Nav + GPD._")

        self._sub_controls = [
            self.cmd_in, self.btn_run, self.btn_replay, self.btn_place_here, self.btn_sync,
            self.sl_gpd, self.cb_gpd_all, self.cb_click_nav, self.cb_follow_cam, self.cb_poly, self.sl_prog,
        ]
        self._wire_callbacks()

    def _lazy_init(self):
        self.md_status.content = "**Initializing Embodied Mode** (`Qwen3-VL-2B` + 2.5D `Splat-Nav` + Robot)..."
        self.vlm = LocalVLMPlanner(VLM_DIR, self.device)
        self.robot = ArticulatedMobileRobot(self.server, "/robot")
        self.hud = _StudioTwoColHUD(self.device)
        self.hud_panel = self.server.gui.add_panel(visible=True)
        with self.hud_panel.add_tab("Robot FPV & Top-Down Map"):
            self.hud_img = self.server.gui.add_image(np.full((592, 480, 3), 240, dtype=np.uint8), format="jpeg", jpeg_quality=92)
        self.hud_panel.float(x=14, y=14, width=370)

        self.banner_panel = self.server.gui.add_panel(visible=True)
        with self.banner_panel.add_tab("VLM Task Progress"):
            self.banner_img = self.server.gui.add_image(np.full((94, 920, 3), 15, dtype=np.uint8), format="png")
        self.banner_panel.float(x=400, y=10, width=740)

        self.rebuild_nav_map(spawn_robot=True)
        self.initialized = True

    def rebuild_nav_map(self, spawn_robot: bool = False):
        """Build/refresh 2.5D Splat-Nav grid & FPV buffers directly from LIVE SurfInst-GS scene states (~60 ms)!"""
        from splatplan.splatplan import SplatPlan
        from splatplan.spline_utils import SplinePlanner

        xyz_l, cov_l, rgb_l = [], [], []
        bg_pts_w = None
        bg_covs_w = None
        bg_rgb_w = None
        if self.studio.bg_state is not None and self.studio.bg_state.visible:
            op = self.studio.bg_state.opacities[:, 0] > 0.20
            if np.any(op):
                bg_pts_w = _obj_world_pts(self.studio.bg_state)[op]
                bg_covs_w = _obj_world_covs(self.studio.bg_state)[op]
                bg_rgb_w = self.studio.bg_state.rgb_curr[op]
                xyz_l.append(bg_pts_w)
                cov_l.append(bg_covs_w)
                rgb_l.append(bg_rgb_w)
        obj_xyz_l, obj_cov_l = [], []
        for st in self.studio.objects.values():
            if st.visible and not st.deleted:
                op = st.opacities[:, 0] > 0.20
                if np.any(op):
                    p_o = _obj_world_pts(st)[op]
                    c_o = _obj_world_covs(st)[op]
                    xyz_l.append(p_o)
                    cov_l.append(c_o)
                    rgb_l.append(st.rgb_curr[op])
                    obj_xyz_l.append(p_o)
                    obj_cov_l.append(c_o)

        xyz_all = np.vstack(xyz_l).astype(np.float32)
        cov_all = np.vstack(cov_l).astype(np.float32)
        rgb_all = np.vstack(rgb_l).astype(np.float32)
        zf = float(np.percentile(xyz_all[:, 2], 3.0))
        self._sync_scene_lighting(xyz_all, rgb_all, zf)
        z_ceil = float(np.percentile(xyz_all[:, 2], 98.5))
        z_plane = zf + 0.35
        xy_min = np.percentile(xyz_all[:, :2], 0.5, axis=0) - 0.1
        xy_max = np.percentile(xyz_all[:, :2], 99.5, axis=0) + 0.1
        self.room_bounds = (
            (xy_min + 0.42).astype(np.float64),
            (xy_max - 0.42).astype(np.float64),
            float(zf + 0.85),
            # Stay ~0.8-1.0m safely BELOW ceiling panels & hanging lamps so NO ceiling ever clips the camera!
            float(max(zf + 1.25, min(zf + 1.72, z_ceil - 0.65))),
        )

        # Layer-2 Residual Background Bleed Cleaning for Deleted / Moved Objects:
        # When an object is deleted or moved away, a handful of leaked obj_id=0 rim/ghost splats can remain
        # hovering inside its former 3D footprint. Strip those leaked bg splats from obstacle planning while
        # preserving real structural walls (columns that have dense bg splats above the object's original top).
        nav_xyz_l = list(obj_xyz_l)
        nav_cov_l = list(obj_cov_l)
        if bg_pts_w is not None:
            bg_keep = np.ones(len(bg_pts_w), dtype=bool)
            edited_objs = [
                st for st in self.studio.objects.values()
                if st.deleted or (not st.visible) or float(np.linalg.norm(st.position - st.centroid0)) > 0.15
            ]
            if edited_objs:
                bg_obs_idx = np.where((bg_pts_w[:, 2] >= zf + 0.10) & (bg_pts_w[:, 2] <= zf + 1.28))[0]
                if len(bg_obs_idx) > 0:
                    bg_obs_pts = bg_pts_w[bg_obs_idx]
                    # Build fast 2D spatial index of upper-wall bg splats (above typical furniture height, below ceiling)
                    wall_m = (bg_pts_w[:, 2] >= zf + 1.35) & (bg_pts_w[:, 2] <= z_ceil - 0.25)
                    wall_tree = cKDTree(bg_pts_w[wall_m, :2]) if int(wall_m.sum()) >= 50 else None
                    for st in edited_objs:
                        orig_pts = st.xyz_local.astype(np.float32) + st.centroid0.astype(np.float32)[None, :]
                        if len(orig_pts) < 10:
                            continue
                        oz_max = float(np.percentile(orig_pts[:, 2], 98.0))
                        # Coarse AABB pre-filter in XY
                        ox_lo, oy_lo = orig_pts[:, 0].min() - 0.10, orig_pts[:, 1].min() - 0.10
                        ox_hi, oy_hi = orig_pts[:, 0].max() + 0.10, orig_pts[:, 1].max() + 0.10
                        cand_m = (
                            (bg_obs_pts[:, 0] >= ox_lo) & (bg_obs_pts[:, 0] <= ox_hi)
                            & (bg_obs_pts[:, 1] >= oy_lo) & (bg_obs_pts[:, 1] <= oy_hi)
                            & (bg_obs_pts[:, 2] <= oz_max + 0.12)
                        )
                        cand_sub = np.where(cand_m)[0]
                        if len(cand_sub) == 0:
                            continue
                        stride = max(1, len(orig_pts) // 2500)
                        otree = cKDTree(orig_pts[::stride])
                        d3, _ = otree.query(bg_obs_pts[cand_sub], k=1)
                        near_obj = d3 < 0.09
                        if not np.any(near_obj):
                            continue
                        drop_sub = cand_sub[near_obj]
                        # Protect real vertical walls directly behind wall-adjacent furniture
                        if wall_tree is not None:
                            wall_cnt = np.array([
                                len(wall_tree.query_ball_point(xy, r=0.08))
                                for xy in bg_obs_pts[drop_sub, :2]
                            ], dtype=np.int32)
                            drop_sub = drop_sub[wall_cnt < 12]
                        if len(drop_sub) > 0:
                            bg_keep[bg_obs_idx[drop_sub]] = False
            if np.any(bg_keep):
                nav_xyz_l.insert(0, bg_pts_w[bg_keep])
                nav_cov_l.insert(0, bg_covs_w[bg_keep])
        xyz_nav = np.vstack(nav_xyz_l).astype(np.float32) if nav_xyz_l else xyz_all
        cov_nav = np.vstack(nav_cov_l).astype(np.float32) if nav_cov_l else cov_all

        gs_proj = _StudioProjectedGS(xyz_nav, cov_nav, z_lo=zf + 0.14, z_hi=zf + 1.22, z_plane=z_plane, device=self.device)
        lb = torch.tensor([xy_min[0], xy_min[1], z_plane - 0.08], dtype=torch.float32, device=self.device)
        ub = torch.tensor([xy_max[0], xy_max[1], z_plane + 0.08], dtype=torch.float32, device=self.device)
        planner = SplatPlan(
            gs_proj,
            {"radius": 0.14, "vmax": 0.8, "amax": 1.0},
            {"lower_bound": lb, "upper_bound": ub, "resolution": torch.tensor([112, 112, 3], dtype=torch.int64, device=self.device)},
            SplinePlanner(spline_deg=6, device=self.device),
            self.device,
        )

        nx, ny = planner.gsplat_voxel.non_navigable_grid.shape[:2]
        cell = planner.gsplat_voxel.cell_sizes.cpu().numpy()
        g0 = planner.gsplat_voxel.grid_centers[0, 0, 0, :2].cpu().numpy()
        ix = np.round((xyz_all[:, 0] - g0[0]) / cell[0]).astype(int)
        iy = np.round((xyz_all[:, 1] - g0[1]) / cell[1]).astype(int)
        inb = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        has_gs = np.zeros((nx, ny), dtype=bool)
        has_gs[ix[inb], iy[inb]] = True
        room_mask = binary_fill_holes(binary_dilation(has_gs, iterations=2))
        room_t = torch.tensor(room_mask, dtype=torch.bool, device=self.device)
        occ = planner.gsplat_voxel.non_navigable_grid
        occ_2d_np = (torch.any(occ, dim=2) | (~room_t)).cpu().numpy()
        # Prune isolated 1-2 cell interior noise specks (< ~0.008 m^2, never real furniture or walls)
        interior_occ = occ_2d_np & room_mask
        obs_lbl, n_obs_cc = cc_label(interior_occ)
        wall_adj = binary_dilation(~room_mask, iterations=1)
        for cid in range(1, n_obs_cc + 1):
            cm = (obs_lbl == cid)
            if int(cm.sum()) <= 2 and not np.any(cm & wall_adj):
                occ_2d_np[cm] = False
        occ_2d = torch.tensor(occ_2d_np, dtype=torch.bool, device=self.device)
        occ[:, :, 0] = True; occ[:, :, 1] = occ_2d; occ[:, :, 2] = True

        free_2d = (~occ_2d.cpu().numpy()) & room_mask
        labeled, ncc = cc_label(free_2d)
        traj_path = os.path.join(self.studio.data_dir, "traj_est.npy")
        if os.path.exists(traj_path):
            traj = np.load(traj_path)[:, :3, 3]
            tx = np.clip(np.round((traj[:, 0] - g0[0]) / cell[0]).astype(int), 0, nx - 1)
            ty = np.clip(np.round((traj[:, 1] - g0[1]) / cell[1]).astype(int), 0, ny - 1)
            hits = labeled[tx, ty]; hits = hits[hits > 0]
            if len(hits) > 0:
                vals, cnts = np.unique(hits, return_counts=True)
                best_cid = int(vals[np.argmax(cnts)])
            else:
                best_cid = int(np.argmax([(labeled == c).sum() for c in range(1, ncc + 1)])) + 1
        else:
            best_cid = int(np.argmax([(labeled == c).sum() for c in range(1, ncc + 1)])) + 1
        comp_mask = (labeled == best_cid)
        free_pts = planner.gsplat_voxel.grid_centers.cpu().numpy()[:, :, 1, :][comp_mask].astype(np.float32)

        self.zf, self.z_plane, self.planner, self.free_pts = zf, z_plane, planner, free_pts
        self.nav_map_dirty = False
        # Exact rotated-room interior safe zone for camera (eroded ~0.50m from ALL walls/curtains/blinds!)
        cam_safe_mask = binary_erosion(room_mask, iterations=7)
        if cam_safe_mask.sum() < 40:
            cam_safe_mask = binary_erosion(room_mask, iterations=4)
        if cam_safe_mask.sum() < 15:
            cam_safe_mask = room_mask
        grid_xy = planner.gsplat_voxel.grid_centers.cpu().numpy()[:, :, 1, :2].astype(np.float64)
        self._cam_safe_grid = (cam_safe_mask, g0.astype(np.float64), cell.astype(np.float64))
        self._cam_safe_xy = grid_xy[cam_safe_mask]
        self._cam_safe_tree = cKDTree(self._cam_safe_xy)
        self._cam_locked_stage = None
        self._cam_curr_pos = None
        self._cam_curr_look = None
        self._cam_sent_pos = None
        self._cam_sent_look = None

        # Precompute EXACT wall-aligned Global Bird's-Eye camera (Stage 0 Query View) matching the 2D HUD orientation 1:1!
        rc_xy, R_room, maj_span, min_span = _compute_room_alignment_2d(xyz_all[:, :2])
        v_minor = R_room[1]  # strictly perpendicular to long wall u_major -> screen right == +u_major (0.0 deg tilt!)
        ov_look = np.array([rc_xy[0], rc_xy[1], float(zf + 0.35)], dtype=np.float64)
        ov_h = max(4.2, 0.68 * max(maj_span, min_span))
        ov_side = max(0.85, 0.24 * min_span)
        ov_pos = np.array([rc_xy[0] - ov_side * v_minor[0], rc_xy[1] - ov_side * v_minor[1], float(zf + ov_h)], dtype=np.float64)
        self._room_overview = (ov_look, ov_pos)

        # Obstacle KDTree INCLUDING upper walls & ceiling panels (z > zf+0.35, NO upper cutoff!) so ceiling/wall edges never occlude!
        cam_m = xyz_all[:, 2] > (zf + 0.35)
        cam_pts = xyz_all[cam_m]
        if len(cam_pts) > 25000:
            cam_pts = cam_pts[:: max(1, len(cam_pts) // 25000)]
        self._cam_obs_tree = cKDTree(cam_pts) if len(cam_pts) >= 20 else None
        self.hud.sync_from_studio(self.studio, zf)

        if spawn_robot:
            room_c = np.median(xyz_all[:, :2], axis=0)
            d_c = np.linalg.norm(free_pts[:, :2] - room_c[None, :], axis=1)
            sp = free_pts[int(np.argmin(np.abs(d_c - np.percentile(d_c, 55))))]
            yaw0 = float(np.arctan2(room_c[1] - sp[1], room_c[0] - sp[0]))
            self.robot.set_base(float(sp[0]), float(sp[1]), float(zf), yaw0)
            self.robot.set_arm_joints(*self.ARM_TUCK, 0.048)

        self.hud.build_col2_maps("Ready (Synced Map)", self.state["last_oid_scores"], -1, -1, free_pts, [], None, None, None)
        self._push_hud(pitch_rad=0.22, phase_tag="Standby (Ready)", active_stage="idle", progress=0.0)

    def _clear_overlays(self):
        for k in self.handles:
            for h in self.handles[k]:
                h.remove()
            self.handles[k].clear()
        self.state["vis_stage"] = None

    def _render_gpd_candidates(self, visible_now: bool = False):
        for h in self.handles["grasp"]:
            h.remove()
        self.handles["grasp"].clear()
        cands = self.state["gpd_cands"]
        if not cands:
            return
        sel = min(max(int(self.state["gpd_sel"]), 0), len(cands) - 1)
        show_all = self.cb_gpd_all.value
        for i, c in enumerate(cands):
            if (not show_all) and (i != sel):
                continue
            v, f = c["vf"]
            is_sel = (i == sel)
            self.handles["grasp"].append(self.server.scene.add_mesh_simple(
                f"/nav/gpd_{i}", vertices=v, faces=f,
                color=(16, 230, 128) if is_sel else (56, 189, 248),
                opacity=1.0 if is_sel else 0.42, visible=visible_now,
            ))

    def _set_visual_stage(self, stage: str, force: bool = False):
        if (not force) and self.state["vis_stage"] == stage:
            return
        self.state["vis_stage"] = stage
        show_p = self.cb_poly.value
        for h in self.handles["s0_nav"]:
            h.visible = (stage == "s0")
        for h in self.handles["s1_polys"]:
            h.visible = (stage == "s1") and show_p
        for h in self.handles["s1_nav"]:
            h.visible = (stage == "s1")
        for h in self.handles["s2_nav"]:
            h.visible = (stage == "s2")
        for h in self.handles["grasp"]:
            h.visible = (stage == "s2")
        for h in self.handles["s3_polys"]:
            h.visible = (stage == "s3") and show_p
        for h in self.handles["s3_nav"]:
            h.visible = (stage == "s3")
        for h in self.handles["s4_nav"]:
            h.visible = (stage == "s4")

        sh = self.state["stage_hud"].get(stage)
        if sh is not None:
            self.hud.build_col2_maps(
                sh["heat_title"], sh["oid_scores"], sh["best_oid"], sh["dest_oid"],
                self.free_pts, sh["polys_2d"], sh["traj_2d"], sh["start_xy"], sh["goal_xy"],
                traj_color=sh.get("traj_color", (230, 45, 58)),
                poly_color=sh.get("poly_color", (255, 175, 45)),
            )
            self.state["active_traj_3d"] = sh.get("fpv_traj_3d")
            self.state["active_target_3d"] = sh.get("fpv_target_3d")

    def _siglip_score_objects(self, text: str):
        """Reuse studio.clip_model directly (zero extra VRAM!)."""
        ql = text.strip().lower()
        prompts = [f"a photo of a {ql}.", f"there is the {ql} in the scene."] if getattr(self.studio, "is_siglip", False) else [ql]
        with torch.no_grad():
            txt = F.normalize(self.studio.clip_model.encode_text(self.studio.clip_tokenizer(prompts).to(self.device)).float(), dim=-1).mean(0, keepdim=True)
            txt = F.normalize(txt, dim=-1)
            tdim = int(txt.shape[-1])
            active = [st for st in self.studio.objects.values() if not st.deleted and st.clip_ft is not None
                      and np.asarray(st.clip_ft).reshape(-1).shape[0] == tdim]
            fts = F.normalize(torch.from_numpy(np.stack([np.asarray(st.clip_ft, np.float32).reshape(-1) for st in active])).to(self.device), dim=-1)
            sims = F.cosine_similarity(txt, fts, dim=-1).cpu().numpy()
        return active, sims

    def _ground_object(self, query_en: str, context_en: str = "", exclude_oid: int = -1, avoid_floor: bool = False):
        active, sims_t = self._siglip_score_objects(query_en)
        z_t = (sims_t - float(sims_t.mean())) / (float(sims_t.std()) + 1e-6)
        combined = z_t.copy()
        if exclude_oid > 0:
            for i, st in enumerate(active):
                if st.obj_id == exclude_oid:
                    combined[i] -= 10.0
        if avoid_floor and not any(w in query_en.lower() for w in ["floor", "carpet", "rug"]):
            for i, st in enumerate(active):
                pts = _obj_world_pts(st)
                if st.class_name.lower() in ("carpet", "rug", "floor") or (float(np.percentile(pts[:, 2], 95)) - self.zf) < 0.14:
                    combined[i] -= 2.5
        if context_en:
            _, sims_c = self._siglip_score_objects(context_en)
            anc_st = active[int(np.argmax(sims_c))]
            anc_pts = _obj_world_pts(anc_st)
            if len(anc_pts) >= 10:
                tree_anc = cKDTree(anc_pts)
                for i, st in enumerate(active):
                    if st.obj_id == anc_st.obj_id:
                        combined[i] -= 1.2
                        continue
                    d_anc = float(tree_anc.query(st.position)[0])
                    combined[i] += 1.15 * float(np.exp(-0.5 * (d_anc / 0.65) ** 2))
        # General 3DGS HSV color-attribute consistency for explicit color words (yellow/red/blue/white/black/etc.)
        for i, st in enumerate(active):
            if z_t[i] > 0.35:
                has_col, c_score = _query_color_affinity(query_en, st.rgb_curr, st.opacities[:, 0])
                if has_col:
                    combined[i] += 1.75 * c_score - 0.35 * (1.0 - c_score)
        best_i = int(np.argmax(combined))
        oid_scores = {int(st.obj_id): float(s) for st, s in zip(active, combined)}
        return active[best_i], float(z_t[best_i]), oid_scores

    def _place_held_into_studio(self, place_info: dict = None):
        """Commit carried object's new 6-DoF conformal pose directly back into SurfInst-GS ObjectSplatState!"""
        oid = self.robot.carried_oid
        if oid is None or oid not in self.studio.objects:
            return None
        st = self.studio.objects[oid]
        R_curr = _quat_wxyz_to_R(st.wxyz)
        if place_info is not None:
            R_p = place_info["R_place"]
            obj_c = place_info["orig_c"]
            center_w = place_info["center_w"]
            R_new = R_p @ R_curr
            new_pos = center_w - R_p @ (obj_c - st.position.astype(np.float64))
        else:
            pts_w = _obj_world_pts(st)
            obj_c = np.median(pts_w, axis=0).astype(np.float64)
            if _should_lay_flat(st.class_name, ""):
                _, _, Vt_o = np.linalg.svd(pts_w.astype(np.float64) - obj_c[None, :], full_matrices=False)
                n_obj = Vt_o[2]
                if n_obj[2] < 0:
                    n_obj = -n_obj
                R_p = _align_two_vectors(n_obj, np.array([0.0, 0.0, 1.0]))
            else:
                R_p = np.eye(3, dtype=np.float64)
            _, t_wr = self.robot.get_wrist_world_pose()
            rot_pts = (pts_w.astype(np.float64) - obj_c[None, :]) @ R_p.T
            z_bot = float(np.percentile(rot_pts[:, 2], 4))
            center_w = np.array([t_wr[0], t_wr[1], self.zf - z_bot + 0.008], dtype=np.float64)
            R_new = R_p @ R_curr
            new_pos = center_w - R_p @ (obj_c - st.position.astype(np.float64))

        st.position = new_pos.astype(np.float32)
        st.wxyz = _R_to_quat_wxyz(R_new)
        st.visible = True
        self.robot.clear_carried()
        if self.hud is not None:
            self.hud.cuda_fpv.clear_carried()
        self.studio._refresh_handle(self.server, st)
        self.hud.sync_from_studio(self.studio, self.zf)
        self.nav_map_dirty = True
        return oid

    def _collect_non_target_obstacles(self, exclude_oid: int) -> np.ndarray:
        """Collect visible scene points excluding exclude_oid for 3D arm-reach line-of-sight clearance."""
        pts_l = []
        if self.studio.bg_state is not None and self.studio.bg_state.visible:
            op = self.studio.bg_state.opacities[:, 0] > 0.20
            if np.any(op):
                pts_l.append(_obj_world_pts(self.studio.bg_state)[op])
        for oid, st in self.studio.objects.items():
            if oid == exclude_oid or st.deleted or (not st.visible):
                continue
            op = st.opacities[:, 0] > 0.20
            if np.any(op):
                pts_l.append(_obj_world_pts(st)[op])
        return np.vstack(pts_l).astype(np.float32) if pts_l else None

    def execute_vlm_command(self):
        cmd = self.cmd_in.value.strip()
        if not cmd or not self.enabled or not self.initialized:
            return
        # Only rebuild 2.5D Splat-Nav & FPV buffers if Studio scene was edited/placed since last sync (saves ~150 ms!)
        if self.nav_map_dirty or self.planner is None:
            self.rebuild_nav_map(spawn_robot=False)
        cur_xy = self.robot.base_pos[:2].astype(np.float32).copy()
        cur_yaw = float(self.robot.base_yaw)
        start_pt = self.free_pts[int(np.argmin(np.linalg.norm(self.free_pts[:, :2] - cur_xy[None, :], axis=1)))].copy()

        # Immediately display the user's prompt & "VLM Parsing..." banner on screen!
        self.state["is_vlm_task"] = True
        self.state["active_prompt"] = cmd
        self.state["step_labels"] = [("parsing", "1. VLM Parsing"), ("s0", "2. Semantic Query"), ("s1", "3. Plan & Run")]
        self._push_hud(pitch_rad=0.24, phase_tag="VLM Parsing...", active_stage="parsing", progress=0.06)

        self.md_status.content = f"**Qwen3-VL-2B** parsing `{cmd}`..."
        plan = self.vlm.parse_instruction(cmd, self.hud.vlm_rgb)
        task_type, target_en, context_en, dest_en = plan["task_type"], plan["target_en"], plan["context_en"], plan["dest_en"]
        print(f"[Embodied-VLM] ({plan['vlm_ms']:.0f} ms) '{cmd}' -> {plan}", flush=True)

        if task_type == "pick_place":
            step_labels = [("s0", "0. Query Map"), ("s1", "1. Navigate"), ("s2", "2. Grasp (GPD)"), ("s3", "3. Carry"), ("s4", "4. Place")]
        elif task_type == "fetch":
            step_labels = [("s0", "0. Query Map"), ("s1", "1. Navigate"), ("s2", "2. Grasp (GPD)"), ("s3", "3. Carry Back")]
        else:
            step_labels = [("s0", "0. Query Map"), ("s1", "1. 2.5D Safe Nav")]
        self.state["step_labels"] = step_labels

        best_st, best_z, oid_scores = self._ground_object(target_en, context_en)
        best_oid = int(best_st.obj_id)

        # Populate Studio's native Similarity Heatmap & Top-Match buffers for Stage 0 visualization!
        vals = np.array(list(oid_scores.values()), dtype=np.float32)
        v_lo, v_hi = float(np.percentile(vals, 15)), float(vals.max()) + 1e-5
        self.studio.last_similarities = {
            int(oid): float(np.clip((sc_v - v_lo) / max(v_hi - v_lo, 1e-4), 0.0, 1.0))
            for oid, sc_v in oid_scores.items()
        }
        self.studio.last_top_ids = [best_oid]

        # If holding an earlier object and starting a new pick, place the earlier object into studio first
        if task_type in ("fetch", "pick_place") and self.robot.carried_oid is not None:
            self._place_held_into_studio(place_info=None)

        obj_pts = _obj_world_pts(best_st)
        c_xyz = np.median(obj_pts, axis=0).astype(np.float32)

        obs_for_pick = self._collect_non_target_obstacles(best_oid)
        goal_pt = pick_best_standoff(obj_pts, self.free_pts, start_pt[:2], ideal_dist=0.38,
                                     obstacle_pts=obs_for_pick, zf=self.zf)
        yaw_face = float(np.arctan2(c_xyz[1] - goal_pt[1], c_xyz[0] - goal_pt[0]))

        self._clear_overlays()
        s1_polys_2d, s3_polys_2d = [], []
        dist_sg = float(np.linalg.norm(start_pt[:2] - goal_pt[:2]))
        start_arm = self.ARM_CARRY if self.robot.carried_handle is not None else self.ARM_TUCK
        start_grip = 0.016 if self.robot.carried_handle is not None else 0.048
        tot_stages = 4 if task_type == "pick_place" else (3 if task_type == "fetch" else 1)

        # Stage 0: Crisp Full-Room Dollhouse Semantic Map (~1.8s) -> Open-Vocab Query Heatmap (~2.0s) with 3D labels!
        tgt_lo, tgt_hi = np.percentile(obj_pts, 2, axis=0), np.percentile(obj_pts, 98, axis=0)
        bbox_tgt = _make_obb_edges(obj_pts)
        self.handles["s0_nav"].append(self.server.scene.add_line_segments("/nav/s0_tbox", points=bbox_tgt, colors=(250, 204, 21), line_width=4.5, visible=False))
        self.handles["s0_nav"].append(self.server.scene.add_label(
            "/nav/s0_tlbl", text=f"TARGET: {target_en} (#{best_oid})",
            position=(float(c_xyz[0]), float(c_xyz[1]), float(tgt_hi[2] + 0.22)),
            font_screen_scale=1.1, depth_test=False, anchor="bottom-center", visible=False,
        ))
        self.handles["s0_nav"].append(self.server.scene.add_label(
            "/nav/s0_rlbl", text="Robot",
            position=(float(cur_xy[0]), float(cur_xy[1]), float(self.zf + 1.42)),
            font_screen_scale=0.95, depth_test=False, anchor="bottom-center", visible=False,
        ))
        kfs = []
        for i in range(36):
            kfs.append({"x": float(cur_xy[0]), "y": float(cur_xy[1]), "z": float(self.zf), "yaw": cur_yaw,
                        "arm": start_arm, "grip": start_grip, "phase": "0. Global Semantic Map", "stage": "s0",
                        "pitch": 0.22, "event": "view_semantic" if i == 0 else None, "view_mode": "Instance Segmentation"})
        for i in range(40):
            kfs.append({"x": float(cur_xy[0]), "y": float(cur_xy[1]), "z": float(self.zf), "yaw": cur_yaw,
                        "arm": start_arm, "grip": start_grip, "phase": f"0. Global Heatmap ('{target_en}')", "stage": "s0",
                        "pitch": 0.22, "event": "view_heatmap" if i == 0 else None, "view_mode": "Similarity Heatmap"})

        # Stage 1: Switch back to RGB & Outbound 2.5D Splat-Nav (flat floor corridor!)
        if dist_sg > 0.25:
            t_p0 = time.time()
            td_out = self.planner.generate_path(
                torch.tensor(start_pt, dtype=torch.float32, device=self.device),
                torch.tensor(goal_pt, dtype=torch.float32, device=self.device),
            )
            t_nav_ms = (time.time() - t_p0) * 1000.0
            traj_out = np.asarray(td_out["traj"], dtype=np.float32)[:, :3]
            traj_out[:, 2] = self.zf + 0.055
            for pi, pm in enumerate(td_out["polytopes"]):
                P = np.asarray(pm, dtype=np.float64)
                pts2, decal = _polytope_floor_decal(P[:, :3], P[:, 3], self.zf + 0.022, self.z_plane)
                if pts2 is not None:
                    s1_polys_2d.append(pts2)
                    self.handles["s1_polys"].append(self.server.scene.add_mesh_simple(
                        f"/nav/s1_poly_{pi}", vertices=decal[0], faces=decal[1],
                        color=(255, 175, 45), opacity=0.26, flat_shading=True, side="double", visible=False,
                    ))
            tm_out = _make_tube_mesh(traj_out, radius=0.018)
            if tm_out is not None:
                self.handles["s1_nav"].append(self.server.scene.add_mesh_simple("/nav/s1_traj", vertices=tm_out[0], faces=tm_out[1], color=(230, 50, 62), visible=False))
            kfs_s1, len_out = resample_drive_keyframes(traj_out, self.zf, cur_yaw, yaw_face, start_arm, start_grip, f"1/{tot_stages} Navigate", stage="s1", pitch=0.24)
        else:
            t_nav_ms, len_out = 0.0, 0.0
            traj_out = np.vstack([start_pt, goal_pt]).astype(np.float32); traj_out[:, 2] = self.zf + 0.055
            dyaw = np.arctan2(np.sin(yaw_face - cur_yaw), np.cos(yaw_face - cur_yaw))
            kfs_s1 = [{"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": float(cur_yaw + a),
                       "arm": start_arm, "grip": start_grip, "phase": f"1/{tot_stages} Face Target", "stage": "s1", "pitch": 0.28, "event": None}
                      for a in np.linspace(0.0, dyaw, 14)]
        if kfs_s1:
            kfs_s1[0]["event"] = "view_rgb"
        kfs.extend(kfs_s1)

        self.handles["s1_nav"].append(self.server.scene.add_icosphere("/nav/s1_start", radius=0.06, color=(16, 185, 129), position=(float(start_pt[0]), float(start_pt[1]), self.zf + 0.06), visible=False))
        self.handles["s1_nav"].append(self.server.scene.add_icosphere("/nav/s1_goal", radius=0.065, color=(245, 158, 11), position=(float(goal_pt[0]), float(goal_pt[1]), self.zf + 0.06), visible=False))
        self.handles["s1_nav"].append(self.server.scene.add_line_segments("/nav/s1_tbox", points=bbox_tgt, colors=(250, 204, 21), line_width=3.5, visible=False))

        traj_leg2, pickup_oid, pickup_init_pose, place_payload = None, None, None, None
        len_leg2 = 0.0
        dest_oid, dest_standoff, place_center = -1, None, None
        extra_md, gpd_cands = "", []

        if task_type in ("fetch", "pick_place"):
            self.handles["s2_nav"].append(self.server.scene.add_line_segments("/nav/s2_tbox", points=bbox_tgt, colors=(250, 204, 21), line_width=3.5, visible=False))
            gpd_cands, n_raw_gpd, g_ms = synthesize_6dof_grasps_topk(obj_pts, goal_pt[:2], max_k=8)
            sel_g = gpd_cands[0]
            extra_md += f"\n- **2. GPD 6-DoF**: Top-`{len(gpd_cands)}`/{n_raw_gpd} (`{g_ms:.0f} ms`)"

            saved_pos, saved_yaw = self.robot.base_pos.copy(), self.robot.base_yaw
            self.robot.set_base(float(goal_pt[0]), float(goal_pt[1]), float(self.zf), yaw_face)
            g_pos = np.asarray(sel_g["pos"], dtype=np.float64)
            q_pre_grasp = self.robot.solve_ik_world(g_pos + np.array([0.0, 0.0, 0.20]), pitch_bias=0.18)
            q_grasp = self.robot.solve_ik_world(g_pos, pitch_bias=0.22)
            q_lift = self.robot.solve_ik_world(g_pos + np.array([0.0, 0.0, 0.28]), pitch_bias=0.12)
            self.robot.set_base(saved_pos[0], saved_pos[1], saved_pos[2], saved_yaw)

            # 5-substep collision-free pick: Pre-Grasp (above) -> Descend -> Close -> Vertical Lift Up -> Hold High (Carry)
            for t in np.linspace(0.0, 1.0, 10):
                qa = tuple((1 - t) * a + t * b for a, b in zip(self.ARM_TUCK, q_pre_grasp))
                kfs.append({"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": yaw_face,
                            "arm": qa, "grip": 0.048, "phase": f"2/{tot_stages} Pre-Grasp (GPD #1)", "stage": "s2",
                            "pitch": 0.24 + 0.14 * t, "event": None, "tag": "grasp_pre", "t": float(t)})
            for t in np.linspace(0.0, 1.0, 10):
                qa = tuple((1 - t) * a + t * b for a, b in zip(q_pre_grasp, q_grasp))
                kfs.append({"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": yaw_face,
                            "arm": qa, "grip": 0.048, "phase": f"2/{tot_stages} Grasp (GPD #1)", "stage": "s2",
                            "pitch": 0.38 + 0.10 * t, "event": None, "tag": "grasp_reach", "t": float(t)})
            for i, g_val in enumerate(np.linspace(0.048, 0.016, 7)):
                kfs.append({"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": yaw_face,
                            "arm": q_grasp, "grip": float(g_val), "phase": f"2/{tot_stages} Pick 3DGS", "stage": "s2", "pitch": 0.48,
                            "event": "attach" if i == 6 else None, "tag": "grasp_close"})
            for t in np.linspace(0.0, 1.0, 10):
                qa = tuple((1 - t) * a + t * b for a, b in zip(q_grasp, q_lift))
                kfs.append({"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": yaw_face,
                            "arm": qa, "grip": 0.016, "phase": f"2/{tot_stages} Lift Up", "stage": "s2",
                            "pitch": 0.48 - 0.14 * t, "event": None, "tag": "grasp_lift_up", "t": float(t)})
            for t in np.linspace(0.0, 1.0, 10):
                qa = tuple((1 - t) * a + t * b for a, b in zip(q_lift, self.ARM_CARRY))
                kfs.append({"x": float(goal_pt[0]), "y": float(goal_pt[1]), "z": float(self.zf), "yaw": yaw_face,
                            "arm": qa, "grip": 0.016, "phase": f"2/{tot_stages} Hold High", "stage": "s2",
                            "pitch": 0.34 - 0.04 * t, "event": None, "tag": "grasp_lift_carry", "t": float(t)})
            pickup_oid = best_oid
            pickup_init_pose = (best_st.position.copy(), best_st.wxyz.copy())

            if task_type == "fetch":
                if dist_sg > 0.25:
                    t_r0 = time.time()
                    td_ret = self.planner.generate_path(
                        torch.tensor(goal_pt, dtype=torch.float32, device=self.device),
                        torch.tensor(start_pt, dtype=torch.float32, device=self.device),
                    )
                    t_ret_ms = (time.time() - t_r0) * 1000.0
                    traj_leg2 = np.asarray(td_ret["traj"], dtype=np.float32)[:, :3]
                    traj_leg2[:, 2] = self.zf + 0.055
                    for pi, pm in enumerate(td_ret["polytopes"]):
                        P = np.asarray(pm, dtype=np.float64)
                        pts2, decal = _polytope_floor_decal(P[:, :3], P[:, 3], self.zf + 0.022, self.z_plane)
                        if pts2 is not None:
                            s3_polys_2d.append(pts2)
                            self.handles["s3_polys"].append(self.server.scene.add_mesh_simple(
                                f"/nav/s3_poly_{pi}", vertices=decal[0], faces=decal[1],
                                color=(16, 185, 129), opacity=0.26, flat_shading=True, side="double", visible=False,
                            ))
                    tm_r = _make_tube_mesh(traj_leg2, radius=0.018)
                    if tm_r is not None:
                        self.handles["s3_nav"].append(self.server.scene.add_mesh_simple("/nav/s3_traj", vertices=tm_r[0], faces=tm_r[1], color=(16, 185, 129), visible=False))
                    self.handles["s3_nav"].append(self.server.scene.add_icosphere("/nav/s3_end", radius=0.065, color=(16, 185, 129), position=(float(start_pt[0]), float(start_pt[1]), self.zf + 0.06), visible=False))
                    kfs_ret, len_ret = resample_drive_keyframes(traj_leg2, self.zf, yaw_face, None, self.ARM_CARRY, 0.016, "3/3 Carry Back", stage="s3", pitch=0.32)
                    len_leg2 = len_ret
                    kfs.extend(kfs_ret)
                    extra_md += f"\n- **3. Carry Back**: `{t_ret_ms:.0f} ms` | `{len_ret:.2f} m`"
            else:
                dest_st, dest_z, _ = self._ground_object(dest_en, exclude_oid=best_oid, avoid_floor=True)
                dest_oid = int(dest_st.obj_id)
                dest_pts = _obj_world_pts(dest_st)
                obs_for_dest = self._collect_non_target_obstacles(dest_oid)
                dest_standoff = pick_best_standoff(dest_pts, self.free_pts, goal_pt[:2], ideal_dist=0.36,
                                                   obstacle_pts=obs_for_dest, zf=self.zf)
                place_payload = compute_conformal_placement(
                    dest_pts, obj_pts, approach_xy=dest_standoff[:2],
                    obj_label=best_st.class_name, target_en=target_en,
                )
                place_center = place_payload["center_w"]
                yaw_dest = float(np.arctan2(place_center[1] - dest_standoff[1], place_center[0] - dest_standoff[0]))

                dest_lo, dest_hi = np.percentile(dest_pts, 2, axis=0), np.percentile(dest_pts, 98, axis=0)
                bbox_dest = _make_obb_edges(dest_pts)
                self.handles["s0_nav"].append(self.server.scene.add_line_segments("/nav/s0_dbox", points=bbox_dest, colors=(168, 85, 247), line_width=4.0, visible=False))
                self.handles["s0_nav"].append(self.server.scene.add_label(
                    "/nav/s0_dlbl", text=f"DEST: {dest_en} (#{dest_oid})",
                    position=(float(place_center[0]), float(place_center[1]), float(dest_hi[2] + 0.22)),
                    font_screen_scale=1.05, depth_test=False, anchor="bottom-center", visible=False,
                ))
                self.handles["s3_nav"].append(self.server.scene.add_line_segments("/nav/s3_dbox", points=bbox_dest, colors=(168, 85, 247), line_width=3.5, visible=False))
                self.handles["s3_nav"].append(self.server.scene.add_icosphere("/nav/s3_dest", radius=0.065, color=(168, 85, 247), position=(float(dest_standoff[0]), float(dest_standoff[1]), self.zf + 0.06), visible=False))
                self.handles["s4_nav"].append(self.server.scene.add_line_segments("/nav/s4_dbox", points=bbox_dest, colors=(168, 85, 247), line_width=3.5, visible=False))

                dist_gd = float(np.linalg.norm(goal_pt[:2] - dest_standoff[:2]))
                if dist_gd > 0.25:
                    t_d0 = time.time()
                    td_dest = self.planner.generate_path(
                        torch.tensor(goal_pt, dtype=torch.float32, device=self.device),
                        torch.tensor(dest_standoff, dtype=torch.float32, device=self.device),
                    )
                    t_dest_ms = (time.time() - t_d0) * 1000.0
                    traj_leg2 = np.asarray(td_dest["traj"], dtype=np.float32)[:, :3]
                    traj_leg2[:, 2] = self.zf + 0.055
                    for pi, pm in enumerate(td_dest["polytopes"]):
                        P = np.asarray(pm, dtype=np.float64)
                        pts2, decal = _polytope_floor_decal(P[:, :3], P[:, 3], self.zf + 0.022, self.z_plane)
                        if pts2 is not None:
                            s3_polys_2d.append(pts2)
                            self.handles["s3_polys"].append(self.server.scene.add_mesh_simple(
                                f"/nav/s3_poly_{pi}", vertices=decal[0], faces=decal[1],
                                color=(16, 185, 129), opacity=0.26, flat_shading=True, side="double", visible=False,
                            ))
                    tm_d = _make_tube_mesh(traj_leg2, radius=0.018)
                    if tm_d is not None:
                        self.handles["s3_nav"].append(self.server.scene.add_mesh_simple("/nav/s3_traj", vertices=tm_d[0], faces=tm_d[1], color=(16, 185, 129), visible=False))
                    kfs_d, len_d = resample_drive_keyframes(traj_leg2, self.zf, yaw_face, yaw_dest, self.ARM_CARRY, 0.016, "3/4 Carry to Dest", stage="s3", pitch=0.30)
                    len_leg2 = len_d
                    kfs.extend(kfs_d)
                else:
                    t_dest_ms, len_d = 0.0, 0.0
                    dyaw = np.arctan2(np.sin(yaw_dest - yaw_face), np.cos(yaw_dest - yaw_face))
                    for a in np.linspace(0.0, dyaw, 12)[1:]:
                        kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": float(yaw_face + a),
                                    "arm": self.ARM_CARRY, "grip": 0.016, "phase": "3/4 Face Dest", "stage": "s3", "pitch": 0.30, "event": None})

                saved_pos, saved_yaw = self.robot.base_pos.copy(), self.robot.base_yaw
                self.robot.set_base(float(dest_standoff[0]), float(dest_standoff[1]), float(self.zf), yaw_dest)
                # Collision-free top-down placement: Hover Above (+0.26m) -> Gentle Lower (+0.05m) -> Release -> Retract Up (+0.24m) -> Stow!
                q_pre_place = self.robot.solve_ik_world(place_center + np.array([0.0, 0.0, 0.26]), pitch_bias=0.14)
                q_place = self.robot.solve_ik_world(place_center + np.array([0.0, 0.0, 0.05]), pitch_bias=0.22)
                q_retreat = self.robot.solve_ik_world(place_center + np.array([0.0, 0.0, 0.24]), pitch_bias=0.14)
                self.robot.set_base(saved_pos[0], saved_pos[1], saved_pos[2], saved_yaw)

                for t in np.linspace(0.0, 1.0, 12):
                    qa = tuple((1 - t) * a + t * b for a, b in zip(self.ARM_CARRY, q_pre_place))
                    kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": yaw_dest,
                                "arm": qa, "grip": 0.016, "phase": "4/4 Hover Above Dest", "stage": "s4", "pitch": 0.28 + 0.08 * t, "event": None})
                for t in np.linspace(0.0, 1.0, 12):
                    qa = tuple((1 - t) * a + t * b for a, b in zip(q_pre_place, q_place))
                    kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": yaw_dest,
                                "arm": qa, "grip": 0.016, "phase": "4/4 Lower Gently", "stage": "s4", "pitch": 0.36 + 0.12 * t, "event": None})
                for i, g_val in enumerate(np.linspace(0.016, 0.048, 7)):
                    kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": yaw_dest,
                                "arm": q_place, "grip": float(g_val), "phase": "4/4 Release 3DGS", "stage": "s4", "pitch": 0.48,
                                "event": "place" if i == 2 else None})
                for t in np.linspace(0.0, 1.0, 9):
                    qa = tuple((1 - t) * a + t * b for a, b in zip(q_place, q_retreat))
                    kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": yaw_dest,
                                "arm": qa, "grip": 0.048, "phase": "4/4 Retract Up", "stage": "s4", "pitch": 0.48 - 0.14 * t, "event": None})
                for t in np.linspace(0.0, 1.0, 10):
                    qa = tuple((1 - t) * a + t * b for a, b in zip(q_retreat, self.ARM_TUCK))
                    kfs.append({"x": float(dest_standoff[0]), "y": float(dest_standoff[1]), "z": float(self.zf), "yaw": yaw_dest,
                                "arm": qa, "grip": 0.048, "phase": "4/4 Done", "stage": "s4", "pitch": 0.34 - 0.10 * t, "event": None})

                extra_md += (
                    f"\n- **3. Carry -> `{dest_en}`**: `#{dest_oid}` (`{dest_st.class_name}`) | `{t_dest_ms:.0f} ms`, `{len_d:.2f} m`\n"
                    f"- **4. Place (`{place_payload['mode']}`)**: rot `{place_payload['tilt_deg']:.0f}°` (use **Sec 3 LaMa/Geo-IDW** to patch hole!)"
                )

        ctx_str = f"->{dest_en}" if dest_en else (f"@{context_en}" if context_en else "")
        htitle = f"'{target_en}{ctx_str}'"
        leg2_end = dest_standoff[:2] if dest_standoff is not None else start_pt[:2]
        stage_hud = {
            "s0": {
                "heat_title": f"Query: {htitle}", "oid_scores": oid_scores, "best_oid": best_oid, "dest_oid": dest_oid,
                "polys_2d": [], "traj_2d": None, "start_xy": start_pt[:2], "goal_xy": goal_pt[:2],
                "fpv_traj_3d": None, "fpv_target_3d": c_xyz,
            },
            "s1": {
                "heat_title": htitle, "oid_scores": oid_scores, "best_oid": best_oid, "dest_oid": -1,
                "polys_2d": s1_polys_2d, "traj_2d": traj_out[:, :2] if dist_sg > 0.25 else None,
                "start_xy": start_pt[:2], "goal_xy": goal_pt[:2], "leg_len": float(len_out),
                "traj_color": (230, 45, 58), "poly_color": (255, 175, 45),
                "fpv_traj_3d": traj_out if dist_sg > 0.25 else None, "fpv_target_3d": c_xyz,
            },
            "s2": {
                "heat_title": f"Grasp: '{target_en}'", "oid_scores": oid_scores, "best_oid": best_oid, "dest_oid": -1,
                "polys_2d": [], "traj_2d": None, "start_xy": None, "goal_xy": goal_pt[:2],
                "fpv_traj_3d": None, "fpv_target_3d": c_xyz,
            },
            "s3": {
                "heat_title": f"Dest: '{dest_en}'" if dest_en else "Return Home",
                "oid_scores": oid_scores, "best_oid": best_oid, "dest_oid": dest_oid,
                "polys_2d": s3_polys_2d, "traj_2d": traj_leg2[:, :2] if traj_leg2 is not None else None,
                "start_xy": goal_pt[:2], "goal_xy": leg2_end, "leg_len": float(len_leg2),
                "traj_color": (16, 185, 129), "poly_color": (52, 211, 153),
                "fpv_traj_3d": traj_leg2, "fpv_target_3d": place_center.astype(np.float32) if place_center is not None else None,
            },
            "s4": {
                "heat_title": f"Place on '{dest_en}'", "oid_scores": oid_scores, "best_oid": -1, "dest_oid": dest_oid,
                "polys_2d": [], "traj_2d": None, "start_xy": None, "goal_xy": leg2_end,
                "fpv_traj_3d": None, "fpv_target_3d": place_center.astype(np.float32) if place_center is not None else None,
            },
            "done": {
                "heat_title": htitle, "oid_scores": oid_scores, "best_oid": best_oid, "dest_oid": dest_oid,
                "polys_2d": [], "traj_2d": None, "start_xy": None, "goal_xy": None,
                "fpv_traj_3d": None, "fpv_target_3d": None,
            },
        }

        # Stamp per-stage local progress (0.0 -> 1.0) onto every keyframe for dual Current/Total progress bars!
        stage_counts = {}
        for kf in kfs:
            st_k = kf["stage"]
            stage_counts[st_k] = stage_counts.get(st_k, 0) + 1
        stage_seen = {}
        for kf in kfs:
            st_k = kf["stage"]
            c_i = stage_seen.get(st_k, 0)
            kf["stage_prog"] = float(c_i) / float(max(stage_counts[st_k] - 1, 1))
            stage_seen[st_k] = c_i + 1

        with self.state["lock"]:
            self.state["keyframes"] = kfs
            self.state["k_idx"] = 0
            self.state["playing"] = True
            self.state["last_oid_scores"] = oid_scores
            self.state["attached_this_run"] = False
            self.state["placed_this_run"] = False
            self.state["pickup_oid"] = pickup_oid
            self.state["pickup_init_pose"] = pickup_init_pose
            self.state["place_payload"] = place_payload
            self.state["gpd_cands"] = gpd_cands
            self.state["gpd_sel"] = 0
            self.state["gpd_goal_pose"] = (float(goal_pt[0]), float(goal_pt[1]), float(self.zf), yaw_face)
            self.state["stage_hud"] = stage_hud

        self.sl_gpd.value = 1
        self._render_gpd_candidates(visible_now=False)
        self.sl_prog.value = 0.0

        k0 = kfs[0]
        self._set_visual_stage(k0["stage"], force=True)
        self._apply_keyframe(k0, trigger_events=True)
        self._update_follow_camera(stage=k0["stage"], snap=True)
        self._push_hud(pitch_rad=k0["pitch"], phase_tag=k0["phase"],
                       active_stage=k0["stage"], progress=0.0,
                       traj_3d=self.state["active_traj_3d"], target_3d=self.state["active_target_3d"])

        self.md_status.content = (
            f"**VLM (`{plan['vlm_ms']:.0f} ms`)**: `{task_type.upper()}` | `{target_en}`" + (f" -> `{dest_en}`" if dest_en else "") + "\n"
            f"- **Target**: `#{best_oid}` `{best_st.class_name}` (`z={best_z:+.2f}`)\n"
            f"- **1. Navigate**: `{t_nav_ms:.0f} ms` | `{len(s1_polys_2d)}` polys | `{len_out:.2f} m`"
            + extra_md
        )

    def handle_floor_click(self, ray_origin: np.ndarray, ray_direction: np.ndarray):
        if not self.is_click_nav_active():
            return False
        # Auto-sync 2.5D Splat-Nav & aligned top-down HUD whenever the Studio scene was edited!
        if self.nav_map_dirty or self.planner is None:
            self.rebuild_nav_map(spawn_robot=False)
        if abs(ray_direction[2]) < 1e-4:
            return False
        t = (self.zf - ray_origin[2]) / ray_direction[2]
        if t <= 0.05 or t > 40.0:
            return False
        hit_xy = (ray_origin + t * ray_direction)[:2].astype(np.float32)

        cur_xy = self.robot.base_pos[:2].astype(np.float32)
        cur_yaw = float(self.robot.base_yaw)
        start_pt = self.free_pts[int(np.argmin(np.linalg.norm(self.free_pts[:, :2] - cur_xy[None, :], axis=1)))].copy()
        goal_pt = self.free_pts[int(np.argmin(np.linalg.norm(self.free_pts[:, :2] - hit_xy[None, :], axis=1)))].copy()
        if np.linalg.norm(start_pt[:2] - goal_pt[:2]) < 0.18:
            return True

        t0 = time.time()
        try:
            td = self.planner.generate_path(
                torch.tensor(start_pt, dtype=torch.float32, device=self.device),
                torch.tensor(goal_pt, dtype=torch.float32, device=self.device),
            )
        except Exception as e:
            self.md_status.content = f"**Click-Nav**: unreachable (`{e}`)"
            return True
        t_ms = (time.time() - t0) * 1000.0
        traj = np.asarray(td["traj"], dtype=np.float32)[:, :3]
        traj[:, 2] = self.zf + 0.055

        self._clear_overlays()
        poly_2d_list = []
        for pi, pm in enumerate(td["polytopes"]):
            P = np.asarray(pm, dtype=np.float64)
            pts2, decal = _polytope_floor_decal(P[:, :3], P[:, 3], self.zf + 0.022, self.z_plane)
            if pts2 is not None:
                poly_2d_list.append(pts2)
                self.handles["s1_polys"].append(self.server.scene.add_mesh_simple(
                    f"/nav/s1_poly_{pi}", vertices=decal[0], faces=decal[1],
                    color=(56, 189, 248), opacity=0.26, flat_shading=True, side="double", visible=False,
                ))
        tm = _make_tube_mesh(traj, radius=0.018)
        if tm is not None:
            self.handles["s1_nav"].append(self.server.scene.add_mesh_simple("/nav/s1_traj", vertices=tm[0], faces=tm[1], color=(14, 165, 233), visible=False))
        self.handles["s1_nav"].append(self.server.scene.add_icosphere("/nav/s1_click", radius=0.07, color=(14, 210, 247), position=(float(goal_pt[0]), float(goal_pt[1]), self.zf + 0.06), visible=False))

        arm_pose = self.ARM_CARRY if self.robot.carried_handle is not None else self.ARM_TUCK
        grip_w = 0.016 if self.robot.carried_handle is not None else 0.048
        kfs, L = resample_drive_keyframes(traj, self.zf, cur_yaw, None, arm_pose, grip_w, "Click-Nav", stage="s1", pitch=0.25)
        for ki, kf in enumerate(kfs):
            kf["stage_prog"] = float(ki) / float(max(len(kfs) - 1, 1))

        stage_hud = {
            "s1": {
                "heat_title": "Click-to-Navigate", "oid_scores": self.state["last_oid_scores"], "best_oid": -1, "dest_oid": -1,
                "polys_2d": poly_2d_list, "traj_2d": traj[:, :2], "start_xy": start_pt[:2], "goal_xy": goal_pt[:2],
                "traj_color": (14, 165, 233), "poly_color": (56, 189, 248),
                "fpv_traj_3d": traj, "fpv_target_3d": None,
            },
            "done": {
                "heat_title": "Click-to-Navigate", "oid_scores": self.state["last_oid_scores"], "best_oid": -1, "dest_oid": -1,
                "polys_2d": [], "traj_2d": None, "start_xy": None, "goal_xy": None,
                "fpv_traj_3d": None, "fpv_target_3d": None,
            },
        }
        with self.state["lock"]:
            self.state["keyframes"] = kfs
            self.state["k_idx"] = 0
            self.state["playing"] = True
            self.state["pickup_oid"] = None
            self.state["place_payload"] = None
            self.state["attached_this_run"] = False
            self.state["placed_this_run"] = False
            self.state["stage_hud"] = stage_hud
            self.state["active_prompt"] = f"Click-to-Navigate -> ({goal_pt[0]:.2f}, {goal_pt[1]:.2f})"
            self.state["step_labels"] = [("s1", "1. 2.5D Safe Nav")]
            self.state["is_vlm_task"] = False

        self._set_studio_view_mode("RGB")
        self._set_visual_stage("s1", force=True)
        self._push_hud(pitch_rad=0.25, phase_tag="Click-Nav", active_stage="s1", progress=0.0, traj_3d=traj)
        self.sl_prog.value = 0.0
        self.md_status.content = f"**Click-to-Navigate**: `{t_ms:.0f} ms` | `{len(poly_2d_list)}` polys | `{L:.2f} m`"
        return True

    def _apply_keyframe(self, kf: dict, trigger_events: bool = True):
        self.robot.set_base(kf["x"], kf["y"], kf["z"], kf["yaw"])
        self.robot.set_arm_joints(*kf["arm"], kf["grip"])
        if not trigger_events:
            return
        ev = kf.get("event")
        if ev == "view_semantic":
            self._set_studio_view_mode("Instance Segmentation", hide_ceiling=True)
        elif ev == "view_heatmap":
            self._set_studio_view_mode("Similarity Heatmap", hide_ceiling=True)
        elif ev == "view_rgb":
            self._set_studio_view_mode("RGB", hide_ceiling=False)
        elif ev == "attach" and (not self.state["attached_this_run"]) and self.state["pickup_oid"] is not None:
            oid = self.state["pickup_oid"]
            if oid in self.studio.objects:
                self.studio._push_undo()
                st = self.studio.objects[oid]
                self.robot.attach_studio_object(st)
                if self.hud is not None and self.robot.carried_local_xyz is not None:
                    self.hud.cuda_fpv.set_carried(
                        self.robot.carried_local_xyz, self.robot.carried_rgb,
                        self.robot.carried_opac, self.robot.carried_cov3,
                    )
                st.visible = False
                self.studio._refresh_handle(self.server, st)
                self.hud.sync_from_studio(self.studio, self.zf)
            for h in self.handles["grasp"] + self.handles["s2_nav"]:
                h.visible = False
            self.state["attached_this_run"] = True

        elif ev == "place" and (not self.state["placed_this_run"]) and self.state["place_payload"] is not None:
            self._place_held_into_studio(place_info=self.state["place_payload"])
            for h in self.handles["s4_nav"]:
                h.visible = False
            self.state["placed_this_run"] = True

    def _wire_callbacks(self):
        @self.cb_enable.on_update
        def _(_):
            self.enabled = self.cb_enable.value
            for ctrl in self._sub_controls:
                ctrl.visible = self.enabled
            if self.enabled:
                if not self.initialized:
                    self._lazy_init()
                    self.scene_dirty = False
                else:
                    self.rebuild_nav_map(spawn_robot=self.scene_dirty)
                    self.scene_dirty = False
                self.robot.set_visible(True)
                self.hud_panel.visible = True
                if self.banner_panel is not None:
                    self.banner_panel.visible = True
                if self.cb_click_nav.value:
                    self._prev_click_select = self.click_select_cb.value
                    self.click_select_cb.value = False
                self.md_status.content = (
                    "**Embodied Robot Active!**\n"
                    "- Run a VLM command (e.g. `去把黄色抱枕拿到蓝色椅子上`) or click floor to drive.\n"
                    "- After picking up an object, use **Section 3 `Geo-IDW` / `LaMa`** to patch holes!"
                )
            else:
                with self.state["lock"]:
                    self.state["playing"] = False
                self._clear_overlays()
                self._set_studio_view_mode("RGB")
                self._restore_default_lighting()
                if self.robot is not None:
                    if self.robot.carried_oid is not None:
                        self._place_held_into_studio(place_info=None)
                    self.robot.set_visible(False)
                if self.hud_panel is not None:
                    self.hud_panel.visible = False
                if self.banner_panel is not None:
                    self.banner_panel.visible = False
                if self._prev_click_select is not None:
                    self.click_select_cb.value = self._prev_click_select
                    self._prev_click_select = None
                self.md_status.content = "_Disabled. Check **Enable Embodied Robot** to activate._"

        @self.cb_click_nav.on_update
        def _(_):
            if self.enabled and self.cb_click_nav.value:
                self.click_select_cb.value = False

        @self.cb_follow_cam.on_update
        def _(_):
            if self.enabled and self.initialized and self.cb_follow_cam.value:
                self._update_follow_camera(stage=self.state.get("vis_stage") or "s1", snap=True)

        @self.btn_run.on_click
        def _(_):
            self.execute_vlm_command()

        @self.btn_sync.on_click
        def _(_):
            if self.enabled and self.initialized:
                t0 = time.time()
                self.rebuild_nav_map(spawn_robot=False)
                self.md_status.content = f"**Synced 2.5D Nav Map & FPV** with latest Studio edits (`{(time.time()-t0)*1000:.0f} ms`)."

        @self.btn_place_here.on_click
        def _(_):
            if not self.enabled or not self.initialized or self.robot.carried_oid is None:
                self.md_status.content = "**No object held** — run a `fetch` command first!"
                return
            oid = self._place_held_into_studio(place_info=None)
            self.robot.set_arm_joints(*self.ARM_TUCK, 0.048)
            self._push_hud(pitch_rad=0.25, phase_tag="Placed Here", active_stage="done", progress=1.0)
            self.md_status.content = f"**Placed `#{oid}`** into SurfInst-GS scene (Undo / LaMa ready)!"

        @self.btn_replay.on_click
        def _(_):
            with self.state["lock"]:
                if not self.state["keyframes"]:
                    return
                p_oid = self.state["pickup_oid"]
                p_init = self.state.get("pickup_init_pose")
                first_stage = self.state["keyframes"][0]["stage"]
                self.state["k_idx"] = 0
                self.state["playing"] = True
                self.state["attached_this_run"] = False
                self.state["placed_this_run"] = False
            if p_oid is not None and p_oid in self.studio.objects:
                self.robot.clear_carried()
                if self.hud is not None:
                    self.hud.cuda_fpv.clear_carried()
                st = self.studio.objects[p_oid]
                if p_init is not None:
                    st.position = p_init[0].copy()
                    st.wxyz = p_init[1].copy()
                else:
                    st.position = st.centroid0.copy()
                    st.wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                st.visible = True
                self.studio._refresh_handle(self.server, st)
                self.hud.sync_from_studio(self.studio, self.zf)
                self._render_gpd_candidates(visible_now=False)
            self._set_visual_stage(first_stage, force=True)
            k0 = self.state["keyframes"][0]
            self._apply_keyframe(k0, trigger_events=True)
            if self.state.get("is_vlm_task"):
                self._update_follow_camera(stage=first_stage, snap=True)
            self.sl_prog.value = 0.0

        @self.sl_gpd.on_update
        def _(_):
            cands = self.state["gpd_cands"]
            if not cands:
                return
            idx = min(max(int(self.sl_gpd.value) - 1, 0), len(cands) - 1)
            self.state["gpd_sel"] = idx
            self._render_gpd_candidates(visible_now=True)
            if self.state["gpd_goal_pose"] is not None and self.state["keyframes"]:
                gx, gy, gzf, gyaw = self.state["gpd_goal_pose"]
                saved_pos, saved_yaw = self.robot.base_pos.copy(), self.robot.base_yaw
                self.robot.set_base(gx, gy, gzf, gyaw)
                gp = np.asarray(cands[idx]["pos"], dtype=np.float64)
                q_pre = self.robot.solve_ik_world(gp + np.array([0.0, 0.0, 0.20]), pitch_bias=0.18)
                q_new = self.robot.solve_ik_world(gp, pitch_bias=0.22)
                q_lft = self.robot.solve_ik_world(gp + np.array([0.0, 0.0, 0.28]), pitch_bias=0.12)
                self.robot.set_base(saved_pos[0], saved_pos[1], saved_pos[2], saved_yaw)
                with self.state["lock"]:
                    for kf in self.state["keyframes"]:
                        tg = kf.get("tag")
                        if tg == "grasp_pre":
                            t = kf["t"]
                            kf["arm"] = tuple((1 - t) * a + t * b for a, b in zip(self.ARM_TUCK, q_pre))
                            kf["phase"] = kf["phase"].split("(")[0] + f"(GPD #{idx+1})"
                        elif tg == "grasp_reach":
                            t = kf["t"]
                            kf["arm"] = tuple((1 - t) * a + t * b for a, b in zip(q_pre, q_new))
                            kf["phase"] = kf["phase"].split("(")[0] + f"(GPD #{idx+1})"
                        elif tg == "grasp_close":
                            kf["arm"] = q_new
                        elif tg == "grasp_lift_up":
                            t = kf["t"]
                            kf["arm"] = tuple((1 - t) * a + t * b for a, b in zip(q_new, q_lft))
                        elif tg == "grasp_lift_carry":
                            t = kf["t"]
                            kf["arm"] = tuple((1 - t) * a + t * b for a, b in zip(q_lft, self.ARM_CARRY))
            c = cands[idx]
            self.md_status.content = f"**GPD Candidate `#{idx+1}/{len(cands)}`** (`score={c['gpd_score']:.2f}`) — click **Replay Last Task** to use."

        @self.cb_gpd_all.on_update
        def _(_):
            self._render_gpd_candidates(visible_now=(self.state["vis_stage"] == "s2" or any(h.visible for h in self.handles["grasp"])))

        @self.cb_poly.on_update
        def _(_):
            st = self.state["vis_stage"]
            for h in self.handles["s1_polys"]:
                h.visible = (st == "s1") and self.cb_poly.value
            for h in self.handles["s3_polys"]:
                h.visible = (st == "s3") and self.cb_poly.value

        @self.sl_prog.on_update
        def _(_):
            if not self.enabled or not self.initialized or self.state["playing"]:
                return
            with self.state["lock"]:
                kfs = self.state["keyframes"]
                if not kfs:
                    return
                idx = int(np.clip(self.sl_prog.value * (len(kfs) - 1), 0, len(kfs) - 1))
                self.state["k_idx"] = idx
                kf = kfs[idx]
                is_end = (idx >= len(kfs) - 1)
            vm = kf.get("view_mode", "RGB")
            self._set_visual_stage("done" if is_end else kf["stage"])
            self._set_studio_view_mode(vm, hide_ceiling=(kf["stage"] == "s0"))
            self._apply_keyframe(kf, trigger_events=False)
            if self.state.get("is_vlm_task"):
                self._update_follow_camera(stage=("done" if is_end else kf["stage"]), snap=True, leg_t=kf.get("leg_t", 0.0))
            prog = float(idx) / max(len(kfs) - 1, 1)
            stg_p = 1.0 if is_end else float(kf.get("stage_prog", prog))
            self._push_hud(pitch_rad=kf["pitch"], phase_tag=("Done" if is_end else kf["phase"]),
                           active_stage=("done" if is_end else kf["stage"]), progress=prog, stage_progress=stg_p,
                           traj_3d=self.state["active_traj_3d"], target_3d=self.state["active_target_3d"])

    def tick(self) -> float:
        """Called inside GSInstanceStudio main loop; returns sleep duration (0.04s playing, 0.12s idle)."""
        if (not self.enabled) or (not self.initialized) or (not self.state["playing"]):
            return 0.12
        self._tick_count += 1
        with self.state["lock"]:
            kfs = self.state["keyframes"]
            if not kfs:
                self.state["playing"] = False
                return 0.12
            idx = min(self.state["k_idx"], len(kfs) - 1)
            kf = kfs[idx]
            finished = idx >= (len(kfs) - 1)
            self.state["k_idx"] = idx + 1
            if finished:
                self.state["playing"] = False
        target_stage = "done" if finished else kf["stage"]
        stage_changed = (target_stage != self.state["vis_stage"])
        self._set_visual_stage(target_stage)
        self._apply_keyframe(kf, trigger_events=True)
        if self.state.get("is_vlm_task"):
            self._update_follow_camera(stage=target_stage, snap=False, leg_t=kf.get("leg_t", 0.0))
        if finished or stage_changed or self._tick_count % 3 == 0:
            prog = float(idx) / max(len(kfs) - 1, 1)
            stg_p = 1.0 if finished else float(kf.get("stage_prog", prog))
            self.sl_prog.value = round(prog, 2)
            self._push_hud(pitch_rad=kf["pitch"], phase_tag=("Done" if finished else kf["phase"]),
                           active_stage=target_stage, progress=(1.0 if finished else prog), stage_progress=stg_p,
                           traj_3d=self.state["active_traj_3d"], target_3d=self.state["active_target_3d"],
                           async_ok=True)
        return 0.05
