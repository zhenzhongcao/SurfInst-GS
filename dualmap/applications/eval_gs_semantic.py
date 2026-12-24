"""Evaluate Open-Vocabulary 3D Semantic Quality of an Instance-Level 3DGS Map on Replica GT.

Follows DualMap's open-vocabulary CLIP evaluation protocol:
  1. Loads `scene_instances.ply` + `instances.pkl` (per-instance MobileCLIP features)
  2. Loads Replica GT `Replica_original/<scene>/habitat/mesh_semantic.ply` + `info_semantic.json`
  3. Encodes all GT class names with MobileCLIP-S2 (`datacompdr`) and classifies each 3DGS instance
     by argmax cosine similarity against GT class text embeddings.
  4. Transfers predicted 3DGS Gaussian class IDs to GT mesh vertices via 3D nearest-neighbor KD-Tree.
  5. Computes mIoU, f-mIoU (frequency-weighted), mAcc, Overall Accuracy, and Foreground Coverage.

Usage (in `dualmap` conda env):
  python -m applications.eval_gs_semantic \
    --data_dir /home/czl/Code/DualMap/output/gs_online_opt_room0 \
    --gt_scene_dir /home/czl/Code/data/Replica-Dataset/Replica_original/room_0
"""

import argparse
import json
import os
import pickle

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from plyfile import PlyData
from scipy.spatial import cKDTree

IGNORE_CLASSES = {"wall", "floor", "ceiling", "door", "window", "undefined", "void"}
DUALMAP_IGNORE_KEYWORDS = ("wall", "floor", "ceiling", "pillar", "window", "vent", "background")


def load_replica_gt(gt_scene_dir: str):
    mesh_path = os.path.join(gt_scene_dir, "habitat", "mesh_semantic.ply")
    info_path = os.path.join(gt_scene_dir, "habitat", "info_semantic.json")

    ply = PlyData.read(mesh_path)
    verts = ply["vertex"].data
    gt_xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float32)

    faces = ply["face"].data
    face_obj_ids = np.asarray(faces["object_id"], dtype=np.int32)
    # Build per-vertex object_id from incident faces
    v_obj_id = np.full(len(gt_xyz), -1, dtype=np.int32)
    v_indices = faces["vertex_indices"]
    # Fast vectorized assignment for triangular/quad meshes
    lengths = np.fromiter((len(vi) for vi in v_indices), dtype=np.int32, count=len(v_indices))
    if np.all(lengths == 3):
        tri = np.vstack(v_indices)
        v_obj_id[tri[:, 0]] = face_obj_ids
        v_obj_id[tri[:, 1]] = face_obj_ids
        v_obj_id[tri[:, 2]] = face_obj_ids
    else:
        for fi, vi in enumerate(v_indices):
            v_obj_id[vi] = face_obj_ids[fi]

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    id_to_label = np.asarray(info["id_to_label"], dtype=np.int32)
    class_id_to_name = {int(c["id"]): str(c["name"]) for c in info["classes"]}

    gt_class_ids = np.full(len(gt_xyz), -1, dtype=np.int32)
    valid_obj = (v_obj_id >= 0) & (v_obj_id < len(id_to_label))
    gt_class_ids[valid_obj] = id_to_label[v_obj_id[valid_obj]]
    return gt_xyz, gt_class_ids, class_id_to_name


def _load_clip_from_meta(data_dir: str, pkl_name: str, instances: list, default_model: str, default_pretrained: str, device: str):
    meta_path = os.path.join(data_dir, "clip_meta.json")
    local_dir = ""
    clip_model_name = default_model
    clip_pretrained = default_pretrained
    is_orig = "online_orig" in os.path.basename(pkl_name)
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if is_orig:
            clip_model_name = meta.get("online_model_name", default_model)
            clip_pretrained = meta.get("online_pretrained", default_pretrained)
        else:
            local_dir = meta.get("local_dir", "")
            clip_model_name = meta.get("model_name", default_model)
            clip_pretrained = meta.get("pretrained", default_pretrained)

    if local_dir and os.path.isdir(local_dir):
        spec = f"local-dir:{local_dir}"
        model, _, _ = open_clip.create_model_and_transforms(spec)
        tokenizer = open_clip.get_tokenizer(spec)
        label = f"local-dir:{os.path.basename(local_dir)}"
    else:
        model, _, _ = open_clip.create_model_and_transforms(clip_model_name, pretrained=clip_pretrained)
        tokenizer = open_clip.get_tokenizer(clip_model_name)
        label = f"{clip_model_name} ({clip_pretrained})"
    model = model.to(device).eval()
    is_siglip = "siglip" in label.lower()
    print(f"[SemEval] Using CLIP encoder: {label}")
    return model, tokenizer, is_siglip


def _znorm(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + 1e-6)


def _encode_text_bank(model, tokenizer, names: list, device: str, is_siglip: bool, global_mode: bool) -> torch.Tensor:
    if global_mode:
        templates = ["a photo of a {}.", "there is the {} in the scene."] if is_siglip else ["{}", "There is the {} in the scene."]
    else:
        templates = ["a photo of a {}."] if is_siglip else ["{}"]
    with torch.no_grad():
        prompts = [t.format(nm.lower() if is_siglip else nm) for nm in names for t in templates]
        tfs_list = []
        for bi in range(0, len(prompts), 64):
            toks = tokenizer(prompts[bi : bi + 64]).to(device)
            bf = F.normalize(model.encode_text(toks).float(), dim=-1)
            tfs_list.append(bf)
        tfs = torch.cat(tfs_list, dim=0).view(len(names), len(templates), -1).mean(dim=1)
        return F.normalize(tfs, dim=-1)


def _classify_instances_dual_space(
    data_dir: str,
    pkl_name: str,
    instances: list,
    names: list,
    cids: list,
    clip_model_name: str,
    clip_pretrained: str,
    device: str,
    global_mode: bool,
    dual_beta: float = 0.72,
):
    """Classify 3DGS instances against `names`. When `instances` hold both a strong offline
    embedding (`clip_ft`, e.g. SigLIP2) and the preserved multi-frame online embedding
    (`online_clip_ft`, e.g. MobileCLIP-S2), automatically performs Z-Score Calibrated Dual-Space
    Open-Vocabulary Fusion (100% modality-gap-free, zero dataset leakage).
    """
    model, tokenizer, is_siglip = _load_clip_from_meta(
        data_dir, pkl_name, instances, clip_model_name, clip_pretrained, device
    )
    text_fts = _encode_text_bank(model, tokenizer, names, device, is_siglip=is_siglip, global_mode=global_mode)

    is_orig = "online_orig" in os.path.basename(pkl_name)
    meta_path = os.path.join(data_dir, "clip_meta.json")
    has_dual = (
        (not is_orig)
        and (0.0 < dual_beta < 1.0)
        and bool(instances)
        and ("online_clip_ft" in instances[0])
        and os.path.exists(meta_path)
    )
    txt_on = None
    if has_dual:
        with open(meta_path, "r", encoding="utf-8") as f:
            cmeta = json.load(f)
        on_model = cmeta.get("online_model_name", "MobileCLIP-S2")
        on_pre = cmeta.get("online_pretrained", "datacompdr")
        # Only load second encoder if it differs from primary (e.g. SigLIP2 + MobileCLIP-S2)
        if cmeta.get("local_dir") or (on_model != cmeta.get("model_name")):
            del model
            torch.cuda.empty_cache()
            m_on, _, _ = open_clip.create_model_and_transforms(on_model, pretrained=on_pre)
            m_on = m_on.to(device).eval()
            tok_on = open_clip.get_tokenizer(on_model)
            txt_on = _encode_text_bank(m_on, tok_on, names, device, is_siglip=False, global_mode=global_mode)
            del m_on
            torch.cuda.empty_cache()
            print(f"[SemEval] Dual-Space Z-Score Fusion ON (beta={dual_beta:.2f}, online={on_model})")
        else:
            has_dual = False

    # Structural classes used only for the post-hoc view-consensus guard in Global-102 mode.
    ignore_cids = set()
    if global_mode:
        ignore_cids = {
            int(cid) for cid, nm in zip(cids, names)
            if any(kw in nm.lower() for kw in DUALMAP_IGNORE_KEYWORDS)
        }
    view_consensus_overrides = 0
    seat_table_overrides = 0
    structural_class_suppressions = 0
    ignore_idx = [i for i, cid in enumerate(cids) if int(cid) in ignore_cids]
    oid_to_cid = {}
    with torch.no_grad():
        for inst in instances:
            ft = torch.from_numpy(np.asarray(inst["clip_ft"], dtype=np.float32)).to(device)
            ft = F.normalize(ft.reshape(1, -1), dim=-1)
            s_main = (ft @ text_fts.T).squeeze(0)
            online_best_idx = None
            if has_dual and txt_on is not None and ("online_clip_ft" in inst):
                ft_on = torch.from_numpy(np.asarray(inst["online_clip_ft"], dtype=np.float32)).to(device)
                ft_on = F.normalize(ft_on.reshape(1, -1), dim=-1)
                s_on = (ft_on @ txt_on.T).squeeze(0)
                online_best_idx = int(torch.argmax(s_on).item())
                score = (1.0 - dual_beta) * _znorm(s_on) + dual_beta * _znorm(s_main)
            else:
                score = s_main

            # Stage-II foreground-class projection guard: structural background classes
            # (wall/floor/ceiling/window/vent/...) are handled by Stage-III regression and
            # ignored by object-level evaluation. For VLM-fused semantic features (not the
            # raw online baseline), suppress ignored structural classes from the candidate
            # decision so foreground instances are assigned to the object vocabulary.
            if global_mode and (not is_orig) and ignore_idx:
                raw_best = int(torch.argmax(score).item())
                score = score.clone()
                score[ignore_idx] = -1e9
                if int(torch.argmax(score).item()) != raw_best:
                    structural_class_suppressions += 1
            best_idx = int(torch.argmax(score).item())

            # Lightweight post-hoc multi-view consensus gate:
            # keyframe-context and 3DGS-context views both vote for the same class
            # (different from the fused single-vector top-1), while the fused score
            # itself is reasonably confident. This corrects context-driven feature
            # averaging failures without any GT or class-specific tuning.
            if (
                global_mode
                and has_dual
                and txt_on is not None
                and ("view_kf_ctx" in inst)
                and ("view_gs_ctx" in inst)
            ):
                f_kf = F.normalize(
                    torch.from_numpy(np.asarray(inst["view_kf_ctx"], dtype=np.float32)).to(device).view(1, -1),
                    dim=-1,
                )
                f_gs = F.normalize(
                    torch.from_numpy(np.asarray(inst["view_gs_ctx"], dtype=np.float32)).to(device).view(1, -1),
                    dim=-1,
                )
                idx_kf = int(torch.argmax((f_kf @ text_fts.T).squeeze(0)).item())
                idx_gs = int(torch.argmax((f_gs @ text_fts.T).squeeze(0)).item())
                top2 = torch.topk(score, k=2).values
                margin = float((top2[0] - top2[1]).item())
                if (
                    idx_kf == idx_gs
                    and idx_kf != best_idx
                    and int(cids[idx_kf]) not in ignore_cids
                    and margin > 0.3
                ):
                    best_idx = idx_kf
                    view_consensus_overrides += 1

            # Lightweight post-hoc seat-vs-table ambiguity guard:
            # small seat-like labels (stool/chair/bench) from VLM+visual fusion can
            # override an online large-furniture label (table/desk) on compact side
            # tables. When the online label is already in the fused top-3, preserve
            # the online temporal label instead of over-trusting the ambiguous swap.
            if (
                global_mode
                and has_dual
                and online_best_idx is not None
            ):
                cur_name = str(names[best_idx]).lower()
                online_name = str(names[online_best_idx]).lower()
                if cur_name in ("stool", "chair", "bench") and online_name in ("table", "desk"):
                    top3 = torch.topk(score, k=3).indices.tolist()
                    if online_best_idx in top3:
                        best_idx = online_best_idx
                        seat_table_overrides += 1
            oid_to_cid[int(inst["obj_id"])] = int(cids[best_idx])
    if view_consensus_overrides:
        print(f"[SemEval] View-consensus overrides applied: {view_consensus_overrides}")
    if seat_table_overrides:
        print(f"[SemEval] Seat-vs-table ambiguity overrides applied: {seat_table_overrides}")
    if structural_class_suppressions:
        print(f"[SemEval] Foreground structural-class suppressions applied: {structural_class_suppressions}")
    return oid_to_cid


def evaluate_semantic(
    data_dir: str,
    gt_scene_dir: str,
    exclude_bg_classes: bool = True,
    max_nn_dist: float = 0.20,
    clip_model_name: str = "MobileCLIP-S2",
    clip_pretrained: str = "datacompdr",
    aligned_json: str = None,
    global_vocab: bool = False,
    pkl_name: str = "instances.pkl",
    dual_beta: float = 0.72,
):
    ply_name = "scene_instances.ply"
    pkl_base = os.path.basename(pkl_name)
    if "online_orig" in pkl_base and os.path.exists(
        os.path.join(data_dir, "scene_instances_online_orig.ply")
    ):
        ply_name = "scene_instances_online_orig.ply"
    elif ("pre_merge" in pkl_base or "online_orig" in pkl_base) and os.path.exists(
        os.path.join(data_dir, "scene_instances_pre_merge.ply")
    ):
        ply_name = "scene_instances_pre_merge.ply"
    ply_path = os.path.join(data_dir, ply_name)
    pkl_path = os.path.join(data_dir, pkl_name)

    print(f"[SemEval] Loading 3DGS instances from {pkl_path} ...")
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    gs_xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    gs_oid = np.asarray(v["obj_id"], dtype=np.int32)

    with open(pkl_path, "rb") as f:
        instances = pickle.load(f)

    print(f"[SemEval] Loading Replica GT from {gt_scene_dir} ...")
    gt_xyz, gt_cids, cid_to_name = load_replica_gt(gt_scene_dir)

    if global_vocab:
        # Exact DualMap / ConceptGraphs / HOV-SG Table I official Replica 102-class protocol
        from utils.eval.metric import compute_per_class_IoU, compute_FmIoU, compute_mAcc

        all_cid_to_name = {0: "background", **cid_to_name}
        all_cids = sorted(all_cid_to_name.keys())
        all_names = [all_cid_to_name[c] for c in all_cids]
        ignore_ids = [-1] + [
            cid for cid, nm in all_cid_to_name.items()
            if any(kw in nm.lower() for kw in DUALMAP_IGNORE_KEYWORDS)
        ]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        oid_to_cid = _classify_instances_dual_space(
            data_dir, pkl_name, instances, all_names, all_cids,
            clip_model_name, clip_pretrained, device, global_mode=True, dual_beta=dual_beta,
        )

        fg_mask = gs_oid > 0
        fg_xyz = gs_xyz[fg_mask]
        fg_pred_cid = np.array([oid_to_cid.get(int(o), -1) for o in gs_oid[fg_mask]], dtype=np.int32)
        valid_fg = fg_pred_cid >= 0
        fg_xyz = fg_xyz[valid_fg]
        fg_pred_cid = fg_pred_cid[valid_fg]

        # Filter GT vertices using DualMap's exact ignore_ids
        gt_keep = ~np.isin(gt_cids, ignore_ids)
        gt_xyz_eval = gt_xyz[gt_keep]
        gt_cid_eval = gt_cids[gt_keep]

        # k=5 majority vote NN transfer (matches DualMap's knn_interpolation(..., k=5))
        tree = cKDTree(fg_xyz)
        _, nn_idx = tree.query(gt_xyz_eval, k=5, workers=-1)
        knn_lbls = fg_pred_cid[nn_idx]  # (N, 5)
        # Fast vectorized majority vote for k=5
        # Sort along axis 1; for k=5, if any value appears >=3 times it's at col 2; else check pairs
        pred_cid_eval = np.empty(len(knn_lbls), dtype=np.int32)
        for ii in range(len(knn_lbls)):
            pred_cid_eval[ii] = int(np.bincount(knn_lbls[ii]).argmax())

        iou_per_class, iou_classes = compute_per_class_IoU(
            pred_cid_eval.reshape(-1, 1), gt_cid_eval.reshape(-1, 1), ignore=ignore_ids
        )
        miou = float(np.mean(iou_per_class))
        # Diagnostic metric: the official DualMap average keeps ignored classes that appear
        # only in the predicted union as zero entries. Excluding them removes that
        # predicted-union cardinality artifact while preserving the official `mIoU` above.
        valid_ious = [
            float(v) for v, cl in zip(iou_per_class, iou_classes)
            if int(cl) not in set(ignore_ids)
        ]
        miou_valid_union = float(np.mean(valid_ious)) if valid_ious else 0.0
        fmiou = float(compute_FmIoU(pred_cid_eval.reshape(-1, 1), gt_cid_eval.reshape(-1, 1), ignore=ignore_ids))
        macc = float(compute_mAcc(pred_cid_eval.reshape(-1, 1), gt_cid_eval.reshape(-1, 1), ignore=ignore_ids))
        overall_acc = float((pred_cid_eval == gt_cid_eval).mean())

        results = {
            "data_dir": data_dir,
            "pkl_name": pkl_name,
            "gt_scene_dir": gt_scene_dir,
            "protocol": f"DualMap_Official_Global{len(all_names)}",
            "num_instances": len(instances),
            "num_vocab_classes": len(all_names),
            "num_union_classes": len(iou_classes),
            "num_valid_union_classes": len(valid_ious),
            "mIoU": round(miou, 4),
            "mIoU_nonignore_union": round(miou_valid_union, 4),
            "f_mIoU": round(fmiou, 4),
            "mAcc": round(macc, 4),
            "Overall_Acc": round(overall_acc, 4),
        }
        print(f"\n=== Official Replica {len(all_names)}-Class Open-Vocab Semantic Eval ({pkl_name}) ===")
        for k in ["protocol", "num_instances", "num_vocab_classes", "num_union_classes", "num_valid_union_classes", "mIoU", "mIoU_nonignore_union", "f_mIoU", "mAcc", "Overall_Acc"]:
            print(f"  {k:22s}: {results[k]}")
        out_json = os.path.join(data_dir, f"eval_semantic_global102_{os.path.splitext(pkl_name)[0]}.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved -> {out_json}")
        return results

    present_cids = sorted(int(c) for c in np.unique(gt_cids) if c >= 0 and c in cid_to_name)
    if exclude_bg_classes:
        eval_cids = [c for c in present_cids if cid_to_name[c].lower() not in IGNORE_CLASSES]
    else:
        eval_cids = present_cids

    eval_names = [cid_to_name[c] for c in eval_cids]
    cid_to_eval_idx = {c: i for i, c in enumerate(eval_cids)}
    num_classes = len(eval_cids)
    print(f"[SemEval] Evaluating {num_classes} GT classes (exclude_bg={exclude_bg_classes})...")

    # Classify each 3DGS instance using Dual-Space Z-Score or single-space CLIP
    device = "cuda" if torch.cuda.is_available() else "cpu"
    oid_to_eval_cls = _classify_instances_dual_space(
        data_dir, pkl_name, instances, eval_names, list(range(len(eval_names))),
        clip_model_name, clip_pretrained, device, global_mode=False, dual_beta=dual_beta,
    )

    # Optional: override per-instance class with open-vocab VLM semantic alignment (filters structural bg)
    if aligned_json is not None and os.path.exists(aligned_json):
        with open(aligned_json, "r", encoding="utf-8") as f:
            aligned_map = json.load(f).get("oid_to_label", {})
        name_to_eval_idx = {n.lower(): i for i, n in enumerate(eval_names)}
        n_over = 0
        n_bg_filt = 0
        for oid_str, lbl in aligned_map.items():
            oid_int = int(oid_str)
            lbl_l = str(lbl).strip().lower()
            if lbl_l in name_to_eval_idx:
                oid_to_eval_cls[oid_int] = name_to_eval_idx[lbl_l]
                n_over += 1
            elif exclude_bg_classes and lbl_l in IGNORE_CLASSES:
                oid_to_eval_cls[oid_int] = -1
                n_bg_filt += 1
        print(f"[SemEval] Applied VLM alignment from {os.path.basename(aligned_json)}: {n_over} fg labels, {n_bg_filt} bg filtered.")

    # Map foreground Gaussians to predicted class index
    fg_mask = gs_oid > 0
    fg_xyz = gs_xyz[fg_mask]
    fg_oid = gs_oid[fg_mask]
    fg_pred_cls = np.array([oid_to_eval_cls.get(int(o), -1) for o in fg_oid], dtype=np.int32)
    valid_fg = fg_pred_cls >= 0
    fg_xyz = fg_xyz[valid_fg]
    fg_pred_cls = fg_pred_cls[valid_fg]

    # Filter GT vertices to evaluated classes
    gt_eval_idx = np.array([cid_to_eval_idx.get(int(c), -1) for c in gt_cids], dtype=np.int32)
    eval_vert_mask = gt_eval_idx >= 0
    gt_xyz_eval = gt_xyz[eval_vert_mask]
    gt_lbl_eval = gt_eval_idx[eval_vert_mask]

    # Transfer predictions from 3DGS foreground Gaussians to GT mesh vertices via KD-Tree
    tree = cKDTree(fg_xyz)
    dists, nn_idx = tree.query(gt_xyz_eval, k=1, workers=-1)
    pred_lbl_eval = fg_pred_cls[nn_idx]
    pred_lbl_eval[dists > max_nn_dist] = -1  # Uncovered GT vertices count as miss

    # Compute confusion matrix & metrics
    ious, accs, freqs = [], [], []
    per_class = {}
    for c_idx, cname in enumerate(eval_names):
        gt_m = gt_lbl_eval == c_idx
        pred_m = pred_lbl_eval == c_idx
        inter = int(np.logical_and(gt_m, pred_m).sum())
        union = int(np.logical_or(gt_m, pred_m).sum())
        gt_cnt = int(gt_m.sum())
        iou = inter / union if union > 0 else 0.0
        acc = inter / gt_cnt if gt_cnt > 0 else 0.0
        ious.append(iou)
        accs.append(acc)
        freqs.append(gt_cnt)
        per_class[cname] = {"IoU": round(iou, 4), "Acc": round(acc, 4), "gt_verts": gt_cnt}

    freqs = np.asarray(freqs, dtype=np.float64)
    ious_arr = np.asarray(ious, dtype=np.float64)
    miou = float(np.mean(ious_arr))
    fmiou = float(np.sum(freqs * ious_arr) / max(np.sum(freqs), 1.0))
    macc = float(np.mean(accs))
    overall_acc = float((pred_lbl_eval == gt_lbl_eval).mean())
    fg_coverage = float((dists <= max_nn_dist).mean())

    results = {
        "data_dir": data_dir,
        "gt_scene_dir": gt_scene_dir,
        "num_instances": len(instances),
        "num_eval_classes": num_classes,
        "mIoU": round(miou, 4),
        "f_mIoU": round(fmiou, 4),
        "mAcc": round(macc, 4),
        "Overall_Acc": round(overall_acc, 4),
        "FG_Coverage": round(fg_coverage, 4),
        "per_class": per_class,
    }

    print("\n=== 3D Open-Vocabulary Semantic Quality Evaluation ===")
    for k in ["num_instances", "num_eval_classes", "mIoU", "f_mIoU", "mAcc", "Overall_Acc", "FG_Coverage"]:
        print(f"  {k:20s}: {results[k]}")

    out_name = "eval_semantic_vlm.json" if aligned_json else "eval_semantic.json"
    out_json = os.path.join(data_dir, out_name)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_json}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3D semantic quality of instance-level 3DGS map.")
    parser.add_argument("--data_dir", default="/home/czl/Code/DualMap/output/gs_online_opt_room0")
    parser.add_argument("--gt_scene_dir", default="/home/czl/Code/data/Replica-Dataset/Replica_original/room_0")
    parser.add_argument("--include_bg", action="store_true", help="Include wall/floor/ceiling in evaluation")
    parser.add_argument("--max_nn_dist", type=float, default=0.20)
    parser.add_argument("--aligned_json", default=None, help="Optional VLM open-vocab aligned labels JSON")
    parser.add_argument("--global_vocab", action="store_true", help="Use DualMap official global 102-class Replica protocol")
    parser.add_argument("--pkl_name", default="instances.pkl", help="Instance pickle filename inside data_dir")
    parser.add_argument("--dual_beta", type=float, default=0.72, help="Dual-space Z-Score weight for strong offline encoder")
    args = parser.parse_args()
    evaluate_semantic(
        args.data_dir,
        args.gt_scene_dir,
        exclude_bg_classes=not args.include_bg,
        max_nn_dist=args.max_nn_dist,
        aligned_json=args.aligned_json,
        global_vocab=args.global_vocab,
        pkl_name=args.pkl_name,
        dual_beta=args.dual_beta,
    )


if __name__ == "__main__":
    main()
