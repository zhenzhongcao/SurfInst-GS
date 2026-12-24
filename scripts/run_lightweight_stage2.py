"""Lightweight Stage-II Offline Purification & Open-Vocabulary Feature Lifting (~5-8s/scene).

Replaces heavy 7B VLM + offscreen 3DGS dual-view rendering + 8-rule CL-STP + separate
boundary cleanup scripts with THREE unified, principled steps:
  1. Top-K Visibility Original-Image Open-Vocab Lifting (SigLIP2-SO400M, zero VLM)
  2. Structural Background Soft Demotion + Single-Formula Semantic-Geometric Affinity Graph Merge
  3. 3D Connected-Component Ghost Removal + Color-Normal-Aware Gaussian CRF Refinement

Run in `dualmap` conda env:
  python scripts/run_lightweight_stage2.py \
    --data_dir /home/czl/Code/DualMap/output/gs_contrastive_room0 \
    --dataset_dir /home/czl/Code/data/Replica/room0 \
    --cam_cfg /home/czl/Code/GS_ICP_SLAM/configs/Replica/caminfo.txt
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import time
from collections import defaultdict

import cv2
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.ndimage import label as cc_label
from scipy.spatial import cKDTree

_LOCAL_SIGLIP = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "ViT-SO400M-14-SigLIP2-378"
)
SIGLIP_SPEC = os.environ.get(
    "SIGLIP_SPEC",
    f"local-dir:{_LOCAL_SIGLIP}" if os.path.isdir(_LOCAL_SIGLIP) else "hf-hub:timm/ViT-SO400M-14-SigLIP2-378",
)
SH_C0 = 0.28209479177387814

STRUCT_PROMPTS = [
    "a photo of a plain empty wall",
    "a photo of a bare room floor",
    "a photo of a white ceiling",
    "a photo of a wall surface",
    "a photo of a room floor",
    "a photo of a ceiling surface",
]
FG_PROMPTS = [
    "a photo of a sofa or couch",
    "a photo of a chair or armchair",
    "a photo of a coffee table or desk",
    "a photo of a pillow or cushion",
    "a photo of a lamp or light",
    "a photo of a recessed ceiling light or downlight",
    "a photo of a cabinet or shelf",
    "a photo of window blinds or curtains",
    "a photo of a rug or carpet",
    "a photo of a stool or ottoman",
    "a photo of a vase or potted plant",
    "a photo of a framed painting or picture",
    "a photo of a door",
    "a photo of a tv or monitor screen",
    "a photo of a bed",
    "a photo of a blanket or throw",
]


def load_cam_intrinsics(cam_cfg: str):
    lines = [l.strip() for l in open(cam_cfg) if l.strip()]
    toks = lines[2].split()
    W, H = int(toks[0]), int(toks[1])
    fx, fy, cx, cy = float(toks[2]), float(toks[3]), float(toks[4]), float(toks[5])
    depth_scale = float(toks[6]) if len(toks) > 6 else 6553.5
    return W, H, fx, fy, cx, cy, depth_scale


def read_ply_full(path: str):
    ply = PlyData.read(path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    oid = np.asarray(v["obj_id"], dtype=np.int32).copy()
    rgb = np.clip(np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1) * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
    # Compute shortest-axis world normals from quaternion + log-scale
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
    q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    s = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    min_ax = np.argmin(s, axis=1)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    c0 = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + r * z), 2 * (x * z - r * y)], axis=1)
    c1 = np.stack([2 * (x * y - r * z), 1 - 2 * (x * x + z * z), 2 * (y * z + r * x)], axis=1)
    c2 = np.stack([2 * (x * z + r * y), 2 * (y * z - r * x), 1 - 2 * (x * x + y * y)], axis=1)
    cols = np.stack([c0, c1, c2], axis=1)  # (N, 3, 3)
    normals = cols[np.arange(len(xyz)), min_ax]
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)
    return ply, xyz, rgb, normals, oid


def write_ply_with_new_oid(ply: PlyData, new_oid: np.ndarray, out_path: str):
    v = ply["vertex"].data.copy()
    v["obj_id"] = new_oid.astype(np.int32)
    el = PlyElement.describe(v, "vertex")
    PlyData([el], text=False).write(out_path)


def step1_topk_siglip_lifting(
    xyz: np.ndarray,
    oid: np.ndarray,
    traj: np.ndarray,
    dataset_dir: str,
    cam_params,
    sig_model,
    sig_preproc,
    device: str,
    frame_stride: int = 20,
    top_k: int = 3,
):
    """Select Top-K clearest, least-occluded original HD RGB views per 3D instance and batch-encode with SigLIP2."""
    t0 = time.time()
    W, H, fx, fy, cx, cy, depth_scale = cam_params
    rgb_files = sorted(glob.glob(os.path.join(dataset_dir, "results", "frame*.jpg")))
    dep_files = sorted(glob.glob(os.path.join(dataset_dir, "results", "depth*.png")))
    n_frames = min(len(rgb_files), len(dep_files), len(traj))
    kf_indices = list(range(0, n_frames, frame_stride))

    uniq_oids = [int(o) for o in np.unique(oid) if o > 0]
    # Subsample up to 1500 points per object for fast vectorized projection
    obj_pts = {}
    for o in uniq_oids:
        idx = np.flatnonzero(oid == o)
        if len(idx) < 30:
            continue
        step = max(1, len(idx) // 1500)
        obj_pts[o] = xyz[idx[::step]]

    live_oids = sorted(obj_pts.keys())
    if not live_oids:
        return {}

    # Pack all subsampled object points into one array for single vectorized matmul per frame
    all_pts = np.concatenate([obj_pts[o] for o in live_oids], axis=0)
    all_lbl = np.concatenate([np.full(len(obj_pts[o]), o, dtype=np.int32) for o in live_oids], axis=0)
    oid_to_cnt = {o: len(obj_pts[o]) for o in live_oids}

    # Track best (score, kf_idx, bbox_xyxy) per object
    views_per_obj = defaultdict(list)

    for fi in kf_indices:
        c2w = traj[fi]
        if c2w.shape != (4, 4):
            continue
        w2c = np.linalg.inv(c2w)
        R = w2c[:3, :3].astype(np.float32)
        t = w2c[:3, 3].astype(np.float32)

        pts_c = all_pts @ R.T + t
        z = pts_c[:, 2]
        in_front = z > 0.2
        if not np.any(in_front):
            continue
        idx_f = np.flatnonzero(in_front)
        zc = z[idx_f]
        u = np.round(fx * (pts_c[idx_f, 0] / zc) + cx).astype(np.int32)
        v = np.round(fy * (pts_c[idx_f, 1] / zc) + cy).astype(np.int32)
        in_img = (u >= 4) & (u < W - 4) & (v >= 4) & (v < H - 4)
        if not np.any(in_img):
            continue
        idx_f = idx_f[in_img]
        u, v, zc = u[in_img], v[in_img], zc[in_img]

        dep_raw = cv2.imread(dep_files[fi], cv2.IMREAD_UNCHANGED)
        if dep_raw is None:
            continue
        d_gt = dep_raw.astype(np.float32) / depth_scale
        d_at = d_gt[v, u]
        vis = (d_at > 0.15) & (np.abs(zc - d_at) <= 0.10)
        if not np.any(vis):
            continue

        vis_lbl = all_lbl[idx_f[vis]]
        vis_u = u[vis]
        vis_v = v[vis]

        for o in np.unique(vis_lbl):
            oi = int(o)
            m = vis_lbl == oi
            n_vis = int(m.sum())
            if n_vis < 15:
                continue
            us, vs = vis_u[m], vis_v[m]
            x0, x1 = int(np.percentile(us, 3)), int(np.percentile(us, 97))
            y0, y1 = int(np.percentile(vs, 3)), int(np.percentile(vs, 97))
            bw, bh = x1 - x0, y1 - y0
            if bw < 16 or bh < 16:
                continue
            vis_ratio = n_vis / float(oid_to_cnt[oi])
            # Penalize crops clipped at image border
            border_pen = 0.65 if (x0 <= 8 or y0 <= 8 or x1 >= W - 8 or y1 >= H - 8) else 1.0
            area_score = np.sqrt(min(bw * bh, W * H * 0.35))
            score = float(vis_ratio * area_score * border_pen)
            views_per_obj[oi].append((score, fi, (x0, y0, x1, y1)))

    # Select Top-K views per object and group by frame index so each JPG is loaded at most once
    crops_to_encode = []  # (oid, score, PIL.Image)
    frame_requests = defaultdict(list)
    for o in live_oids:
        cands = sorted(views_per_obj.get(o, []), key=lambda x: x[0], reverse=True)
        # Encourage view diversity (at least 1 frame apart in kf_indices)
        chosen = []
        for cand in cands:
            if all(abs(cand[1] - c[1]) >= frame_stride * 2 for c in chosen) or len(cands) <= top_k:
                chosen.append(cand)
            if len(chosen) >= top_k:
                break
        for score, fi, bbox in chosen:
            frame_requests[fi].append((o, score, bbox))

    for fi, reqs in frame_requests.items():
        bgr = cv2.imread(rgb_files[fi])
        if bgr is None:
            continue
        rgb_img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for o, score, (x0, y0, x1, y1) in reqs:
            bw, bh = x1 - x0, y1 - y0
            pad_x = int(max(10, bw * 0.14))
            pad_y = int(max(10, bh * 0.14))
            cx0, cy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
            cx1, cy1 = min(W, x1 + pad_x), min(H, y1 + pad_y)
            crop = rgb_img[cy0:cy1, cx0:cx1]
            crops_to_encode.append((o, score, Image.fromarray(crop)))

    # Batch-encode all crops through SigLIP2 in one GPU pass
    feat_accum = defaultdict(lambda: np.zeros(1152, dtype=np.float32))
    w_accum = defaultdict(float)
    bs = 64
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(crops_to_encode), bs):
            batch = crops_to_encode[s:s + bs]
            imgs = torch.stack([sig_preproc(x[2]) for x in batch], dim=0).to(device)
            embs = F.normalize(sig_model.encode_image(imgs).float(), dim=-1).cpu().numpy()
            for (o, sc, _), emb in zip(batch, embs):
                feat_accum[o] += emb * sc
                w_accum[o] += sc

    sig_feats = {}
    for o, vec in feat_accum.items():
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            sig_feats[o] = (vec / norm).astype(np.float32)

    print(
        f"[Stage2][Step1] Top-{top_k} SigLIP2 lifting: {len(sig_feats)}/{len(live_oids)} objs "
        f"({len(crops_to_encode)} crops) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return sig_feats


def step2_demote_and_affinity_merge(
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray,
    oid: np.ndarray,
    sig_feats: dict,
    sig_model,
    sig_tok,
    device: str,
    merge_thresh: float = 0.72,
):
    """Demote large planar structural backgrounds and merge over-segmented fragments via single affinity formula."""
    t0 = time.time()
    # Encode structural vs foreground template banks
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        t_st = F.normalize(sig_model.encode_text(sig_tok(STRUCT_PROMPTS).to(device)).float(), dim=-1).cpu().numpy()
        t_fg = F.normalize(sig_model.encode_text(sig_tok(FG_PROMPTS).to(device)).float(), dim=-1).cpu().numpy()

    z_min, z_max = float(np.percentile(xyz[:, 2], 1)), float(np.percentile(xyz[:, 2], 99))
    uniq_oids = [int(o) for o in np.unique(oid) if o > 0]
    demoted = set()
    obj_stats = {}

    for o in uniq_oids:
        m = oid == o
        pts = xyz[m]
        if len(pts) < 40:
            demoted.add(o)
            continue
        # PCA planarity & spatial span
        sub = pts[::max(1, len(pts) // 2000)]
        centered = sub - sub.mean(axis=0, keepdims=True)
        evals, evecs = np.linalg.eigh((centered.T @ centered) / max(1, len(sub)))
        l0, l1, l2 = np.maximum(evals, 1e-8)
        planarity = float((l1 - l0) / l2)
        dom_n = evecs[:, 0]  # smallest variance axis = plane normal
        span = float(np.linalg.norm(np.percentile(sub, 98, axis=0) - np.percentile(sub, 2, axis=0)))
        mean_rgb = rgb[m].mean(axis=0)
        mean_z = float(sub[:, 2].mean())

        ft = sig_feats.get(o)
        if ft is not None:
            s_st = float((ft @ t_st.T).max())
            s_fg = float((ft @ t_fg.T).max())
            is_floor_or_ceil = (abs(dom_n[2]) > 0.88) and (span > 1.35) and (len(pts) > 12000) and ((mean_z < z_min + 0.16) or (mean_z > z_max - 0.16))
            is_large_plane = (planarity > 0.78) and (span > 1.60) and (len(pts) > 15000)
            # Only demote clearly structural large planes (never demote ceiling lights, vents, rugs, blinds)
            if (is_floor_or_ceil or is_large_plane) and (s_st > s_fg + 0.03):
                demoted.add(o)
                continue

        obj_stats[o] = {
            "sub": sub,
            "mean_rgb": mean_rgb,
            "dom_n": dom_n,
            "count": len(pts),
            "bbox_min": sub.min(axis=0),
            "bbox_max": sub.max(axis=0),
        }

    new_oid = oid.copy()
    for o in demoted:
        new_oid[new_oid == o] = 0

    # Single-formula Semantic-Geometric Affinity Graph Merge on adjacent foreground instances
    fg_oids = sorted(obj_stats.keys())
    parent = {o: o for o in fg_oids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    # Build per-object KDTree only for pairs with overlapping expanded bboxes
    trees = {}
    merges = []
    for i in range(len(fg_oids)):
        o1 = fg_oids[i]
        ft1 = sig_feats.get(o1)
        if ft1 is None:
            continue
        st1 = obj_stats[o1]
        for j in range(i + 1, len(fg_oids)):
            o2 = fg_oids[j]
            ft2 = sig_feats.get(o2)
            if ft2 is None:
                continue
            st2 = obj_stats[o2]
            # Fragment-to-parent guard: never merge two massive independent objects (e.g. adjacent window blinds)
            c_min, c_max = min(st1["count"], st2["count"]), max(st1["count"], st2["count"])
            if c_min > 12000 and c_min > 0.35 * c_max:
                continue
            # Fast AABB rejection (10cm margin)
            if np.any(st1["bbox_min"] > st2["bbox_max"] + 0.10) or np.any(st2["bbox_min"] > st1["bbox_max"] + 0.10):
                continue
            sem_cos = float(np.dot(ft1, ft2))
            if sem_cos < 0.70:
                continue
            # Surface-to-surface 3D distance (5th percentile nearest distance)
            if o1 not in trees:
                trees[o1] = cKDTree(st1["sub"])
            d21, _ = trees[o1].query(st2["sub"], k=1)
            d_surf = float(np.percentile(d21, 5))
            if d_surf > 0.08:
                continue
            d_rgb = float(np.linalg.norm(st1["mean_rgb"] - st2["mean_rgb"]))
            n_align = 0.5 + 0.5 * abs(float(np.dot(st1["dom_n"], st2["dom_n"])))
            W_kl = sem_cos * np.exp(-(d_surf ** 2) / (2 * 0.05 ** 2)) * np.exp(-(d_rgb ** 2) / (2 * 0.18 ** 2)) * n_align
            if W_kl >= merge_thresh:
                r1, r2 = find(o1), find(o2)
                if r1 != r2:
                    # Merge smaller into larger
                    if obj_stats[r1]["count"] >= obj_stats[r2]["count"]:
                        parent[r2] = r1
                    else:
                        parent[r1] = r2
                    merges.append((o1, o2, round(W_kl, 3), round(sem_cos, 3), round(d_surf, 3)))

    remap = {}
    for o in fg_oids:
        r = find(o)
        if r != o:
            remap[o] = r
            new_oid[new_oid == o] = r

    print(
        f"[Stage2][Step2] Demoted {len(demoted)} structural BG objs, merged {len(remap)} fragments "
        f"(pairs={len(merges)}) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return new_oid, demoted, remap, merges


def step3_cc_and_bilateral_crf(
    xyz: np.ndarray,
    rgb: np.ndarray,
    normals: np.ndarray,
    oid: np.ndarray,
    voxel_size: float = 0.04,
    k_crf: int = 12,
):
    """3D Connected-Component Ghost Removal + 1-pass Color-Normal-Aware Gaussian CRF."""
    t0 = time.time()
    out_oid = oid.copy()
    n_cc_removed = 0

    # 1) 3D Connected-Component Pruning per foreground instance (removes wall-bleed ghosts & floating specks)
    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    for o in np.unique(out_oid):
        oi = int(o)
        if oi <= 0:
            continue
        idx = np.flatnonzero(out_oid == oi)
        if len(idx) < 40:
            out_oid[idx] = 0
            n_cc_removed += len(idx)
            continue
        pts = xyz[idx]
        vq = np.floor((pts - pts.min(axis=0, keepdims=True)) / voxel_size).astype(np.int32)
        # Compact unique occupied voxels
        grid_shape = vq.max(axis=0) + 1
        if int(np.prod(grid_shape)) > 4_000_000:
            # Fallback to coarser voxel for giant objects
            vq = np.floor((pts - pts.min(axis=0, keepdims=True)) / 0.08).astype(np.int32)
            grid_shape = vq.max(axis=0) + 1
        occ = np.zeros(grid_shape, dtype=np.uint8)
        occ[vq[:, 0], vq[:, 1], vq[:, 2]] = 1
        lbl_grid, n_cc = cc_label(occ, structure=struct26)
        if n_cc <= 1:
            continue
        pt_cc = lbl_grid[vq[:, 0], vq[:, 1], vq[:, 2]]
        cc_ids, cc_cnts = np.unique(pt_cc, return_counts=True)
        main_cc = int(cc_ids[np.argmax(cc_cnts)])
        main_cnt = int(cc_cnts.max())
        main_pts = pts[pt_cc == main_cc]
        main_tree = cKDTree(main_pts[::max(1, len(main_pts) // 2000)])

        keep_ccs = {main_cc}
        for cid, cnt in zip(cc_ids, cc_cnts):
            ci = int(cid)
            if ci == main_cc:
                continue
            # Keep secondary component ONLY if substantial (>=20% of main) AND close (<12cm)
            if cnt >= max(150, int(0.20 * main_cnt)):
                c_pts = pts[pt_cc == ci]
                d_min = float(main_tree.query(c_pts[::max(1, len(c_pts) // 500)], k=1)[0].min())
                if d_min <= 0.12:
                    keep_ccs.add(ci)

        drop_mask = ~np.isin(pt_cc, list(keep_ccs))
        if np.any(drop_mask):
            out_oid[idx[drop_mask]] = 0
            n_cc_removed += int(drop_mask.sum())

    # 2) 1-Pass Color-Normal-Aware Gaussian CRF (cleans fuzzy rims without eroding distinct small objects)
    n = len(xyz)
    tree = cKDTree(xyz)
    crf_oid = out_oid.copy()
    n_flipped = 0
    inv_2sp2 = 1.0 / (2.0 * 0.03 ** 2)
    inv_2sc2 = 1.0 / (2.0 * 0.10 ** 2)
    chunk = 200000

    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dists, nn = tree.query(xyz[s:e], k=k_crf, workers=-1)
        nbr_ids = out_oid[nn]
        w_p = np.exp(-(dists * dists) * inv_2sp2)
        dc = rgb[nn] - rgb[s:e, None, :]
        w_c = np.exp(-np.sum(dc * dc, axis=-1) * inv_2sc2)
        ndot = np.abs(np.sum(normals[nn] * normals[s:e, None, :], axis=-1))
        w = (w_p * w_c * (ndot * ndot)).astype(np.float32)
        w[:, 0] = 0.0  # exclude self

        w_sum = np.sum(w, axis=1) + 1e-8
        eq = nbr_ids[:, :, None] == nbr_ids[:, None, :]
        slot_w = np.sum(eq * w[:, None, :], axis=2)
        best_slot = np.argmax(slot_w, axis=1)
        row_idx = np.arange(e - s)
        cand_id = nbr_ids[row_idx, best_slot]
        cand_ratio = slot_w[row_idx, best_slot] / w_sum

        cur_id = out_oid[s:e]
        flip = (cand_id != cur_id) & (cand_ratio >= 0.72) & (w_sum > 0.25)
        if np.any(flip):
            out_c = cur_id.copy()
            out_c[flip] = cand_id[flip]
            crf_oid[s:e] = out_c
            n_flipped += int(flip.sum())

    print(
        f"[Stage2][Step3] 3D CC removed {n_cc_removed:,} ghost/floater splats; "
        f"Bilateral CRF refined {n_flipped:,} boundary splats in {time.time() - t0:.2f}s",
        flush=True,
    )
    return crf_oid, n_cc_removed, n_flipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--cam_cfg", default="/home/czl/Code/GS_ICP_SLAM/configs/Replica/caminfo.txt")
    ap.add_argument("--merge_thresh", type=float, default=0.58)
    args = ap.parse_args()

    t_total = time.time()
    ply_path = os.path.join(args.data_dir, "scene_instances.ply")
    bak_ply = os.path.join(args.data_dir, "scene_instances_pre_stage2.ply")
    if not os.path.exists(bak_ply):
        shutil.copy2(ply_path, bak_ply)
    src_ply = bak_ply

    pkl_path = os.path.join(args.data_dir, "instances.pkl")
    bak_pkl = os.path.join(args.data_dir, "instances_pre_stage2.pkl")
    if os.path.exists(pkl_path) and not os.path.exists(bak_pkl):
        shutil.copy2(pkl_path, bak_pkl)

    ply, xyz, rgb, normals, oid = read_ply_full(src_ply)
    traj = np.load(os.path.join(args.data_dir, "traj_est.npy"))
    cam_params = load_cam_intrinsics(args.cam_cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_load = time.time()
    sig_model, _, sig_preproc = open_clip.create_model_and_transforms(SIGLIP_SPEC)
    sig_model = sig_model.to(device).eval()
    sig_tok = open_clip.get_tokenizer(SIGLIP_SPEC)
    print(f"[Stage2] Loaded SigLIP2-SO400M in {time.time() - t_load:.2f}s", flush=True)

    t_alg = time.time()
    sig_feats = step1_topk_siglip_lifting(xyz, oid, traj, args.dataset_dir, cam_params, sig_model, sig_preproc, device)
    oid_s2, demoted, remap, merges = step2_demote_and_affinity_merge(
        xyz, rgb, normals, oid, sig_feats, sig_model, sig_tok, device, merge_thresh=args.merge_thresh
    )
    oid_final, n_cc_rm, n_crf_flip = step3_cc_and_bilateral_crf(xyz, rgb, normals, oid_s2)
    alg_sec = time.time() - t_alg

    write_ply_with_new_oid(ply, oid_final, ply_path)

    # Update instances.pkl with merged/surviving IDs and 1152-d SigLIP2 features
    surviving = set(int(o) for o in np.unique(oid_final) if o > 0)
    if os.path.exists(bak_pkl):
        raw_insts = pickle.load(open(bak_pkl, "rb"))
        if isinstance(raw_insts, dict):
            new_insts = {}
            for k, v in raw_insts.items():
                ki = int(k) if str(k).isdigit() else -1
                if ki in surviving and isinstance(v, dict):
                    nv = dict(v)
                    if ki in sig_feats:
                        nv["online_clip_ft"] = nv.get("clip_ft")
                        nv["clip_ft"] = sig_feats[ki]
                    new_insts[k] = nv
            pickle.dump(new_insts, open(pkl_path, "wb"))
        elif isinstance(raw_insts, list):
            new_insts = []
            for x in raw_insts:
                if not isinstance(x, dict):
                    continue
                ki = int(x.get("obj_id", x.get("id", 0)))
                if ki in surviving:
                    nx = dict(x)
                    if ki in sig_feats:
                        nx["online_clip_ft"] = nx.get("clip_ft")
                        nx["clip_ft"] = sig_feats[ki]
                    new_insts.append(nx)
            pickle.dump(new_insts, open(pkl_path, "wb"))

    # Save clip_meta.json in exact Dual-Space Z-Score schema
    with open(os.path.join(args.data_dir, "clip_meta.json"), "w") as f:
        json.dump(
            {
                "model_name": "ViT-SO400M-14-SigLIP2-378",
                "pretrained": "local",
                "local_dir": "/home/czl/Code/data/models/ViT-SO400M-14-SigLIP2-378",
                "feature_dim": 1152,
                "online_model_name": "MobileCLIP-S2",
                "online_pretrained": "datacompdr",
            },
            f,
            indent=2,
        )

    summary = {
        "alg_time_sec": round(alg_sec, 2),
        "total_time_sec": round(time.time() - t_total, 2),
        "orig_instances": int(len(np.unique(oid[oid > 0]))),
        "final_instances": int(len(surviving)),
        "demoted_bg_count": int(len(demoted)),
        "merged_count": int(len(remap)),
        "merges": merges,
        "cc_removed_splats": int(n_cc_rm),
        "crf_flipped_splats": int(n_crf_flip),
    }
    with open(os.path.join(args.data_dir, "stage2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Stage2] DONE in {alg_sec:.2f}s alg ({time.time()-t_total:.2f}s incl. model load) | "
        f"Instances: {summary['orig_instances']} -> {summary['final_instances']} | "
        f"Saved -> {ply_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
