"""Stage-III: Multi-Plane Support-Graph 3DGS Local Editing & Verification.

Supports:
  1. Support-Graph dependent object detection (e.g., pillows on sofa, bowl/vase on table)
     with `co_remove` or `gravity_drop` physical consistency modes.
  2. Multi-Plane Support Decomposition (1..3 intersecting planes: floor + wall + side-wall)
     with half-space plane clipping at intersections.
  3. Side-by-side Before / Single-Plane / Multi-Plane (+ Support-Graph) visual & metric comparison.

Run in `gsicpslam` conda env:
  python scripts/run_multiplane_edit.py \
    --data_dir /home/czl/Code/DualMap/output/gs_contrastive_room0 \
    --target_oid 3 \
    --support_mode gravity_drop \
    --out_dir /home/czl/Code/DualMap/output/gs_contrastive_room0/multiplane_edit_demo
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "slam"))
from gaussian_renderer import render
from refine_edited_holes import (
    SimplePipe,
    load_ply_with_obj_id,
    make_lookat_cam,
    refine_multi_plane_hole,
    refine_single_hole,
    resolve_interior_point,
)


def detect_supported_objects(gm, target_oid: int, z_tol_lo: float = -0.05, z_tol_hi: float = 0.10, xy_overlap_th: float = 0.35):
    """Detect foreground 3DGS instances physically resting on top of `target_oid`."""
    xyz = gm._xyz.detach().cpu().numpy()
    oid = gm._obj_id.detach().cpu().numpy().astype(np.int32)
    t_pts = xyz[oid == target_oid]
    if len(t_pts) < 30:
        return []
    t_xy_min = np.percentile(t_pts[:, :2], 2, axis=0)
    t_xy_max = np.percentile(t_pts[:, :2], 98, axis=0)
    t_z_min = float(np.percentile(t_pts[:, 2], 2))
    t_z_max = float(np.percentile(t_pts[:, 2], 98))

    supported = []
    for o in np.unique(oid):
        oi = int(o)
        if oi <= 0 or oi == target_oid:
            continue
        pts = xyz[oid == oi]
        if len(pts) < 40:
            continue
        z_lo = float(np.percentile(pts[:, 2], 5))
        z_hi = float(np.percentile(pts[:, 2], 95))
        # Must sit on/within the top surface of target_oid (e.g. pillow on sofa seat, vase on table)
        if z_lo < t_z_min + 0.10 or z_lo > t_z_max + z_tol_hi or z_hi <= t_z_min + 0.15:
            continue
        # XY footprint containment ratio inside target_oid
        in_xy = (
            (pts[:, 0] >= t_xy_min[0] - 0.04) & (pts[:, 0] <= t_xy_max[0] + 0.04)
            & (pts[:, 1] >= t_xy_min[1] - 0.04) & (pts[:, 1] <= t_xy_max[1] + 0.04)
        )
        if float(in_xy.mean()) >= xy_overlap_th:
            supported.append((oi, int(len(pts)), round(z_lo, 3)))
    return supported


@torch.no_grad()
def remove_oids_from_gm(gm, oids_to_remove):
    oid_np = gm._obj_id.detach().cpu().numpy()
    rem_mask = np.isin(oid_np, list(oids_to_remove))
    footprint_xyz = gm._xyz.detach().cpu().numpy()[rem_mask].copy()
    keep = torch.from_numpy(~rem_mask).cuda()
    gm._xyz = torch.nn.Parameter(gm._xyz.detach()[keep], requires_grad=True)
    gm._features_dc = torch.nn.Parameter(gm._features_dc.detach()[keep], requires_grad=True)
    gm._features_rest = torch.nn.Parameter(gm._features_rest.detach()[keep], requires_grad=True)
    gm._opacity = torch.nn.Parameter(gm._opacity.detach()[keep], requires_grad=True)
    gm._scaling = torch.nn.Parameter(gm._scaling.detach()[keep], requires_grad=True)
    gm._rotation = torch.nn.Parameter(gm._rotation.detach()[keep], requires_grad=True)
    gm._obj_id = gm._obj_id[keep]
    return footprint_xyz


@torch.no_grad()
def apply_gravity_drop(gm, dep_oids, planes):
    """Drop dependent objects vertically onto the highest horizontal floor support plane."""
    floor_planes = [p for p in planes if p[0][2] > 0.85]
    if not floor_planes or not dep_oids:
        return 0
    _, p0_floor, _ = floor_planes[0]
    floor_z = float(p0_floor[2])
    oid = gm._obj_id
    dropped = 0
    for oi in dep_oids:
        m = oid == oi
        if not torch.any(m):
            continue
        z_cur = float(torch.quantile(gm._xyz.data[m, 2], 0.03).item())
        dz = floor_z - z_cur + 0.005
        if dz < -0.02:
            gm._xyz.data[m, 2] += dz
            dropped += 1
    return dropped


@torch.no_grad()
def render_comparison_panel(gm, cam, pipe, label: str, hcol=(30, 40, 56)):
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")
    rgb = (torch.clamp(render(cam, gm, pipe, bg)["render"], 0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    bar = np.full((30, rgb.shape[1], 3), hcol, dtype=np.uint8)
    cv2.putText(bar, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, rgb])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--target_oid", type=int, required=True)
    ap.add_argument("--support_mode", choices=["co_remove", "gravity_drop", "none"], default="co_remove")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    in_ply = os.path.join(args.data_dir, "scene_instances.ply")
    traj_p = os.path.join(args.data_dir, "traj_est.npy")
    lama = torch.jit.load(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "big-lama.pt"), map_location="cuda").eval()
    pipe = SimplePipe()

    gm_orig = load_ply_with_obj_id(in_ply)
    interior_pt = resolve_interior_point(gm_orig, traj_p, in_ply)
    deps = detect_supported_objects(gm_orig, args.target_oid)
    dep_oids = [d[0] for d in deps]
    print(f"[Stage3] Target oid={args.target_oid} | Detected {len(deps)} supported object(s): {deps}", flush=True)

    # Choose 2 clean viewing cameras looking at the target from room interior
    xyz_all = gm_orig._xyz.detach().cpu().numpy()
    oid_all = gm_orig._obj_id.detach().cpu().numpy()
    t_pts = xyz_all[oid_all == args.target_oid]
    center = t_pts.mean(axis=0).astype(np.float32)
    vec_in = interior_pt - center
    vec_in[2] = 0.0
    vec_in = vec_in / max(float(np.linalg.norm(vec_in)), 1e-4)
    side = np.array([-vec_in[1], vec_in[0], 0.0], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    cams = [
        make_lookat_cam(center + vec_in * 1.85 + side * 0.45 + np.array([0, 0, 0.65], np.float32), center, up, W=480, H=340, f=390.0)[0],
        make_lookat_cam(center + vec_in * 1.85 - side * 0.55 + np.array([0, 0, 0.55], np.float32), center, up, W=480, H=340, f=390.0)[0],
    ]
    p_orig = [render_comparison_panel(gm_orig, c, pipe, "Original 3DGS", (45, 55, 72)) for c in cams]
    del gm_orig
    torch.cuda.empty_cache()

    # 1) Single-Plane Baseline (old Slab-3DGS)
    t0 = time.time()
    gm_sp = load_ply_with_obj_id(in_ply)
    rem_ids_sp = [args.target_oid] + (dep_oids if args.support_mode == "co_remove" else [])
    fp_sp = remove_oids_from_gm(gm_sp, rem_ids_sp)
    n_sp = refine_single_hole(gm_sp, {"obj_id": args.target_oid, "footprint_xyz": fp_sp}, lama, pipe, interior_pt, iters=args.iters)
    t_sp = time.time() - t0
    p_sp = [render_comparison_panel(gm_sp, c, pipe, f"Single-Plane ({t_sp:.1f}s)", (110, 62, 34)) for c in cams]
    del gm_sp
    torch.cuda.empty_cache()

    # 2) Multi-Plane + Half-Space Clipping + Support-Graph
    t0 = time.time()
    gm_mp = load_ply_with_obj_id(in_ply)
    rem_ids_mp = [args.target_oid] + (dep_oids if args.support_mode == "co_remove" else [])
    fp_mp = remove_oids_from_gm(gm_mp, rem_ids_mp)
    n_mp, planes = refine_multi_plane_hole(gm_mp, {"obj_id": args.target_oid, "footprint_xyz": fp_mp}, lama, pipe, interior_pt, iters=args.iters, max_planes=3)
    n_dropped = 0
    if args.support_mode == "gravity_drop":
        n_dropped = apply_gravity_drop(gm_mp, dep_oids, planes)
    t_mp = time.time() - t0
    p_mp = [render_comparison_panel(gm_mp, c, pipe, f"Multi-Plane [{len(planes)}p, {args.support_mode}] ({t_mp:.1f}s)", (20, 92, 58)) for c in cams]
    out_ply = os.path.join(args.out_dir, f"edited_oid{args.target_oid}_multiplane.ply")
    gm_mp.save_ply_with_obj_id(out_ply)
    del gm_mp
    torch.cuda.empty_cache()

    grid = np.vstack([np.hstack([p_orig[i], p_sp[i], p_mp[i]]) for i in range(len(cams))])
    out_img = os.path.join(args.out_dir, f"compare_multiplane_oid{args.target_oid}.png")
    cv2.imwrite(out_img, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

    meta = {
        "target_oid": args.target_oid,
        "support_mode": args.support_mode,
        "supported_objects": deps,
        "gravity_dropped": n_dropped,
        "detected_planes": [p[2] for p in planes],
        "single_plane_sec": round(t_sp, 2),
        "multi_plane_sec": round(t_mp, 2),
        "single_plane_splats": int(n_sp),
        "multi_plane_splats": int(n_mp),
    }
    with open(os.path.join(args.out_dir, f"meta_oid{args.target_oid}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Stage3] Saved comparison -> {out_img} | PLY -> {out_ply} | meta={meta}", flush=True)


if __name__ == "__main__":
    main()
