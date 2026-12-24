"""Quantitative Evaluation of Arbitrary-Plane 3DGS Object Removal & Hole Inpainting.

Automatically selects representative editable instances per scene across both horizontal
(floor/tabletop furniture) and non-horizontal (vertical wall/ceiling mounted) planes, deletes
each instance, runs `refine_edited_holes.py`, and evaluates objective 3DGS editing metrics
across 5 camera viewpoints (1 frontal + 4 oblique):
  - Alpha Hole-Fill Coverage (%): mean rendered opacity inside the deleted footprint (Raw Hole vs Refined)
  - Boundary Seam Continuity (Seam L1): RGB jump across the hole border ring (Raw Hole vs Refined)
  - Non-Hole Scene Preservation (PSNR dB): fidelity of untouched scene regions before vs after refinement
  - Plane Detection Type & Normal
  - Per-Object GPU Refinement Runtime (s)

Usage (in `gsicpslam` conda env):
  python eval_gs_editing.py \
    --data_dir /home/czl/Code/DualMap/output/gs_opt1_room0 \
    --lama_path /home/czl/Code/DualMap/model/big-lama.pt
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_fill_holes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaussian_renderer import render
from refine_edited_holes import (
    SimplePipe,
    build_plane_frame,
    detect_support_plane,
    load_ply_with_obj_id,
    make_lookat_cam,
    refine_single_hole,
    resolve_interior_point,
)


@torch.no_grad()
def render_rgb_alpha(gm, cam, pipe):
    bg0 = torch.zeros(3, dtype=torch.float32, device="cuda")
    bg1 = torch.ones(3, dtype=torch.float32, device="cuda")
    p0 = render(cam, gm, pipe, bg0)
    p1 = render(cam, gm, pipe, bg1)
    rgb0 = torch.clamp(p0["render"], 0.0, 1.0)
    rgb1 = torch.clamp(p1["render"], 0.0, 1.0)
    trans = torch.clamp((rgb1 - rgb0).mean(dim=0), 0.0, 1.0)
    alpha = 1.0 - trans
    return rgb0.permute(1, 2, 0).cpu().numpy(), alpha.cpu().numpy()


def compute_seam_l1(rgb_np: np.ndarray, mask: np.ndarray) -> float:
    """Mean RGB difference between inner 4px border of hole and outer 4px surrounding ring."""
    if int(mask.sum()) < 20:
        return 0.0
    outer_ring = binary_dilation(mask, iterations=5) & (~binary_dilation(mask, iterations=1))
    inner_ring = mask & (~binary_dilation(~mask, iterations=4))
    inner_band = mask & (~inner_ring)
    if int(outer_ring.sum()) < 10 or int(inner_band.sum()) < 10:
        return 0.0
    c_out = rgb_np[outer_ring].mean(axis=0)
    c_in = rgb_np[inner_band].mean(axis=0)
    return float(np.mean(np.abs(c_in - c_out)))


def auto_select_test_objects(gm, summary_list, interior_pt, max_floor: int = 2, max_non_floor: int = 2):
    """Deterministically pick representative floor + wall/ceiling objects with clean supporting planes."""
    xyz = gm._xyz.detach().cpu().numpy()
    op = gm.get_opacity.detach().squeeze(-1).cpu().numpy()
    oid_arr = gm._obj_id.detach().cpu().numpy()
    by_id = {int(x["obj_id"]): x for x in summary_list}

    # Skip giant room-spanning floor rugs/carpets as removal targets
    skip_kw = ("rug", "carpet", "floor", "wall", "ceiling")
    cands = []
    for oid_val in np.unique(oid_arr):
        oid_i = int(oid_val)
        if oid_i <= 0:
            continue
        m = oid_arr == oid_i
        n_pts = int(m.sum())
        if n_pts < 1200 or n_pts > 150000:
            continue
        cname = str(by_id.get(oid_i, {}).get("class_name", "object"))
        if any(kw in cname.lower() for kw in skip_kw):
            continue
        pts_obj = xyz[m]
        ext = np.percentile(pts_obj, 98, axis=0) - np.percentile(pts_obj, 2, axis=0)
        if float(ext.max()) < 0.25 or float(ext.max()) > 3.2:
            continue
        det = detect_support_plane(xyz[~m], op[~m], pts_obj, interior_pt)
        if det is None:
            continue
        n_vec, p0, ptype = det
        cands.append((oid_i, cname, n_pts, ptype, n_vec, p0))

    # Prefer medium-large prominent instances
    floor_cands = [c for c in cands if c[3] == "floor/horizontal"]
    non_floor_cands = [c for c in cands if c[3] != "floor/horizontal"]
    floor_cands.sort(key=lambda c: -c[2])
    non_floor_cands.sort(key=lambda c: -c[2])

    # Diversify non-floor: pick 1 wall + 1 ceiling if available
    picked_nf = []
    walls = [c for c in non_floor_cands if c[3] == "wall/vertical"]
    ceils = [c for c in non_floor_cands if c[3] == "ceiling"]
    if walls:
        picked_nf.append(walls[0])
    if ceils and len(picked_nf) < max_non_floor:
        picked_nf.append(ceils[0])
    for c in non_floor_cands:
        if len(picked_nf) >= max_non_floor:
            break
        if c[0] not in {x[0] for x in picked_nf}:
            picked_nf.append(c)

    picked = floor_cands[:max_floor] + picked_nf[:max_non_floor]
    return picked


def eval_single_object_edit(ply_path: str, traj_path: str, oid: int, cname: str, lama, pipe, iters: int = 240):
    gm = load_ply_with_obj_id(ply_path)
    interior_pt = resolve_interior_point(gm, traj_path or None, ply_path)

    with torch.no_grad():
        oid_np = gm._obj_id.detach().cpu().numpy()
        xyz_np = gm._xyz.detach().cpu().numpy()
        op_np = gm.get_opacity.detach().squeeze(-1).cpu().numpy()
        del_m = oid_np == oid
        pts_obj = xyz_np[del_m]

    det = detect_support_plane(xyz_np[~del_m], op_np[~del_m], pts_obj, interior_pt)
    if det is None:
        return None
    n_vec, p0, ptype = det
    u_vec, v_vec, n_vec = build_plane_frame(n_vec)

    # Build 5 evaluation cameras (1 frontal + 4 oblique) on the support plane
    rel_o = pts_obj - p0[None, :]
    u_o, v_o = rel_o @ u_vec, rel_o @ v_vec
    cu = 0.5 * (float(np.percentile(u_o, 2)) + float(np.percentile(u_o, 98)))
    cv_c = 0.5 * (float(np.percentile(v_o, 2)) + float(np.percentile(v_o, 98)))
    span = max(
        float(np.percentile(u_o, 98) - np.percentile(u_o, 2)),
        float(np.percentile(v_o, 98) - np.percentile(v_o, 2)),
        0.35,
    )
    target_pt = (p0 + cu * u_vec + cv_c * v_vec).astype(np.float32)
    W, H, f_cam = 512, 512, 460.0
    cam_h = float(np.clip(span * 2.1, 1.30, 3.80))
    dist_obl = float(np.clip(span * 2.0, 1.30, 3.60))

    eval_cams = [make_lookat_cam(target_pt + cam_h * n_vec, target_pt, v_vec, W, H, f_cam)]
    elev = np.deg2rad(52.0)
    for az_deg in (35.0, 125.0, 215.0, 305.0):
        az = np.deg2rad(az_deg)
        eye_o = (
            target_pt
            + dist_obl * np.cos(elev) * (np.cos(az) * u_vec + np.sin(az) * v_vec)
            + dist_obl * np.sin(elev) * n_vec
        ).astype(np.float32)
        eval_cams.append(make_lookat_cam(eye_o, target_pt, n_vec, W, H, f_cam))

    # Delete target object
    with torch.no_grad():
        keep = torch.from_numpy(~del_m).cuda()
        gm._xyz = torch.nn.Parameter(gm._xyz.detach()[keep], requires_grad=True)
        gm._features_dc = torch.nn.Parameter(gm._features_dc.detach()[keep], requires_grad=True)
        gm._features_rest = torch.nn.Parameter(gm._features_rest.detach()[keep], requires_grad=True)
        gm._opacity = torch.nn.Parameter(gm._opacity.detach()[keep], requires_grad=True)
        gm._scaling = torch.nn.Parameter(gm._scaling.detach()[keep], requires_grad=True)
        gm._rotation = torch.nn.Parameter(gm._rotation.detach()[keep], requires_grad=True)
        gm._obj_id = gm._obj_id[keep]

    # Temporarily isolate support slab for clean hole alpha/seam measurements (consistent across views)
    with torch.no_grad():
        xyz_cur = gm._xyz.detach().cpu().numpy()
        w_cur = (xyz_cur - p0[None, :]) @ n_vec
        off_slab = torch.from_numpy((w_cur > 0.14) | (w_cur < -0.25)).cuda()
        saved_op = gm._opacity.detach()[off_slab].clone() if torch.any(off_slab) else None
        if saved_op is not None:
            gm._opacity.data[off_slab] = -20.0

    # Render RAW HOLE before refinement across all 5 views
    raw_renders = []
    hole_masks = []
    for cam, _, w2c in eval_cams:
        rgb_raw, alpha_raw = render_rgb_alpha(gm, cam, pipe)
        pts_c = (pts_obj @ w2c[:3, :3].T) + w2c[:3, 3]
        in_f = pts_c[:, 2] > 0.1
        foot = np.zeros((H, W), dtype=bool)
        if np.any(in_f):
            uu = np.clip(np.round(f_cam * pts_c[in_f, 0] / pts_c[in_f, 2] + W * 0.5).astype(np.int32), 0, W - 1)
            vv = np.clip(np.round(f_cam * pts_c[in_f, 1] / pts_c[in_f, 2] + H * 0.5).astype(np.int32), 0, H - 1)
            foot[vv, uu] = True
            foot = binary_fill_holes(binary_dilation(foot, iterations=2))
        raw_renders.append((rgb_raw, alpha_raw))
        hole_masks.append(foot)

    # Restore off-slab before running full refine_single_hole
    if saved_op is not None:
        with torch.no_grad():
            gm._opacity.data[off_slab] = saved_op

    # Run 3DGS Native Arbitrary-Plane Refinement
    stride = max(1, len(pts_obj) // 4000)
    hole_dict = {"obj_id": oid, "class_name": cname, "footprint_xyz": pts_obj[::stride].tolist()}
    t0 = time.time()
    n_added = refine_single_hole(gm, hole_dict, lama, pipe, interior_pt=interior_pt, iters=iters)
    dt_sec = time.time() - t0

    # Measure AFTER refinement on the exact same isolated slab & 5 views
    with torch.no_grad():
        xyz_post = gm._xyz.detach().cpu().numpy()
        w_post = (xyz_post - p0[None, :]) @ n_vec
        off_post = torch.from_numpy((w_post > 0.14) | (w_post < -0.25)).cuda()
        if torch.any(off_post):
            gm._opacity.data[off_post] = -20.0

    raw_alphas, ref_alphas = [], []
    raw_seams, ref_seams = [], []
    bg_pres_psnrs = []

    for (cam, _, _), (rgb_raw, alpha_raw), foot in zip(eval_cams, raw_renders, hole_masks):
        if int(foot.sum()) < 30:
            continue
        rgb_ref, alpha_ref = render_rgb_alpha(gm, cam, pipe)
        raw_alphas.append(float(alpha_raw[foot].mean()) * 100.0)
        ref_alphas.append(float(alpha_ref[foot].mean()) * 100.0)
        raw_seams.append(compute_seam_l1(rgb_raw, foot))
        ref_seams.append(compute_seam_l1(rgb_ref, foot))

        # Non-hole preservation PSNR strictly outside dilated hole zone
        non_hole = (~binary_dilation(foot, iterations=12)) & (alpha_raw > 0.85)
        if int(non_hole.sum()) > 100:
            mse = float(np.mean((rgb_ref[non_hole] - rgb_raw[non_hole]) ** 2))
            bg_pres_psnrs.append(float(10.0 * np.log10(1.0 / max(mse, 1e-10))))

    return {
        "obj_id": int(oid),
        "class_name": cname,
        "plane_type": ptype,
        "plane_normal": [round(float(x), 3) for x in n_vec],
        "n_added_splats": int(n_added),
        "runtime_s": round(dt_sec, 2),
        "raw_alpha_cov_pct": round(float(np.mean(raw_alphas)), 2) if raw_alphas else 0.0,
        "refined_alpha_cov_pct": round(float(np.mean(ref_alphas)), 2) if ref_alphas else 0.0,
        "raw_seam_l1": round(float(np.mean(raw_seams)), 4) if raw_seams else 0.0,
        "refined_seam_l1": round(float(np.mean(ref_seams)), 4) if ref_seams else 0.0,
        "bg_preserve_psnr_dB": round(float(np.mean(bg_pres_psnrs)), 2) if bg_pres_psnrs else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Quantitative benchmark of arbitrary-plane 3DGS hole inpainting")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--lama_path", default="/home/czl/Code/DualMap/model/big-lama.pt")
    parser.add_argument("--iters", type=int, default=240)
    parser.add_argument("--max_floor", type=int, default=2)
    parser.add_argument("--max_non_floor", type=int, default=2)
    parser.add_argument("--oids", default="", help="Optional comma-separated fixed object IDs to evaluate")
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()

    ply_path = os.path.join(args.data_dir, "scene_instances.ply")
    traj_path = os.path.join(args.data_dir, "traj_est.npy")
    summ_path = os.path.join(args.data_dir, "instances_summary.json")
    summary_list = json.load(open(summ_path, "r", encoding="utf-8")) if os.path.isfile(summ_path) else []

    gm0 = load_ply_with_obj_id(ply_path)
    interior0 = resolve_interior_point(gm0, traj_path if os.path.isfile(traj_path) else None, ply_path)
    if args.oids.strip():
        by_id = {int(x["obj_id"]): x for x in summary_list}
        with torch.no_grad():
            obj_ids_np = gm0._obj_id.detach().cpu().numpy()
        picked = []
        for tok in args.oids.split(","):
            oid = int(tok.strip())
            npts = int((obj_ids_np == oid).sum())
            if npts <= 0:
                print(f"[EditEval] Requested oid #{oid} not found in PLY; skipping")
                continue
            cname = str(by_id.get(oid, {}).get("class_name", "object"))
            picked.append((oid, cname, npts, "fixed", None, None))
    else:
        picked = auto_select_test_objects(gm0, summary_list, interior0, args.max_floor, args.max_non_floor)
    del gm0
    torch.cuda.empty_cache()

    print(f"[EditEval] Auto-selected {len(picked)} objects in {args.data_dir}:")
    for oid, cname, npts, ptype, _, _ in picked:
        print(f"  #{oid:3d} ({cname:16s}) [{ptype}] ({npts:,} splats)")

    lama = torch.jit.load(args.lama_path, map_location="cuda").eval()
    pipe = SimplePipe()

    per_obj = []
    for oid, cname, _, _, _, _ in picked:
        res = eval_single_object_edit(
            ply_path,
            traj_path if os.path.isfile(traj_path) else "",
            oid,
            cname,
            lama,
            pipe,
            iters=args.iters,
        )
        if res is not None:
            per_obj.append(res)

    def agg(items, key):
        vals = [x[key] for x in items]
        return round(float(np.mean(vals)), 4) if vals else None

    floor_items = [x for x in per_obj if x["plane_type"] == "floor/horizontal"]
    non_floor_items = [x for x in per_obj if x["plane_type"] != "floor/horizontal"]

    summary = {
        "data_dir": args.data_dir,
        "num_tested": len(per_obj),
        "num_floor": len(floor_items),
        "num_non_floor": len(non_floor_items),
        "raw_alpha_cov_pct": agg(per_obj, "raw_alpha_cov_pct"),
        "refined_alpha_cov_pct": agg(per_obj, "refined_alpha_cov_pct"),
        "raw_seam_l1": agg(per_obj, "raw_seam_l1"),
        "refined_seam_l1": agg(per_obj, "refined_seam_l1"),
        "bg_preserve_psnr_dB": agg(per_obj, "bg_preserve_psnr_dB"),
        "mean_runtime_s": agg(per_obj, "runtime_s"),
        "floor_refined_alpha_pct": agg(floor_items, "refined_alpha_cov_pct"),
        "non_floor_refined_alpha_pct": agg(non_floor_items, "refined_alpha_cov_pct"),
        "per_object": per_obj,
    }

    print("\n=== Arbitrary-Plane 3DGS Editing Benchmark ===")
    for k in [
        "num_tested", "num_floor", "num_non_floor",
        "raw_alpha_cov_pct", "refined_alpha_cov_pct",
        "raw_seam_l1", "refined_seam_l1",
        "bg_preserve_psnr_dB", "mean_runtime_s",
    ]:
        print(f"  {k:24s}: {summary[k]}")

    out_json = args.out_json or os.path.join(args.data_dir, "eval_editing.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
