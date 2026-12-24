"""Evaluate 3D Geometric Reconstruction Quality (Acc, Comp, Comp<5cm, F1) on Replica GT Meshes.

Follows standard NICE-SLAM / Point-SLAM / SplaTAM / GS-ICP-SLAM / SGS-SLAM geometry protocol:
  1. Loads reconstructed 3DGS surface centers (filtered by opacity >= min_opacity).
  2. Optionally aligns to GT coordinate frame via Umeyama SE(3) from `traj_est.npy` vs Replica `traj.txt`.
  3. Uniformly samples 200,000 points on the Replica GT mesh (`mesh.ply` or `habitat/mesh_semantic.ply`).
  4. Computes bidirectional nearest-neighbor surface distances via cKDTree:
       - Accuracy (cm): mean distance from reconstructed points -> GT surface
       - Completion (cm): mean distance from GT surface -> reconstructed points
       - Completion Ratio < 5cm (%): fraction of GT points within 5cm of reconstruction
       - Precision / Recall / F1 @ 5cm (%) and @ 2cm (%)

Usage (in `dualmap` conda env):
  python -m applications.eval_gs_geometry \
    --data_dir /home/czl/Code/DualMap/output/gs_opt1_room0 \
    --gt_scene_dir /home/czl/Code/data/Replica-Dataset/Replica_original/room_0 \
    --dataset_dir /home/czl/Code/data/Replica/room0
"""

import argparse
import json
import os

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def umeyama_se3(src: np.ndarray, dst: np.ndarray):
    """Rigid SE(3) alignment mapping src -> dst: dst_hat = src @ R.T + t."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R.astype(np.float32), t.astype(np.float32)


def load_replica_gt_poses(dataset_dir: str) -> np.ndarray | None:
    traj_txt = os.path.join(dataset_dir, "traj.txt")
    if not os.path.isfile(traj_txt):
        return None
    poses = []
    with open(traj_txt, "r", encoding="utf-8") as f:
        for line in f:
            vals = [float(x) for x in line.strip().split()]
            if len(vals) == 16:
                poses.append(np.asarray(vals, dtype=np.float32).reshape(4, 4))
    return np.stack(poses, axis=0) if poses else None


def find_gt_mesh(gt_scene_dir: str) -> str:
    for rel in (os.path.join("habitat", "mesh_semantic.ply"), "mesh.ply"):
        p = os.path.join(gt_scene_dir, rel)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find GT mesh under {gt_scene_dir}")


def load_gt_surface_points(mesh_path: str, num_samples: int = 200000) -> np.ndarray:
    """Load Replica GT mesh via plyfile (handles quads/polygons cleanly) and sample area-weighted surface points."""
    ply = PlyData.read(mesh_path)
    verts = ply["vertex"].data
    v_xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=1).astype(np.float32)

    if "face" not in ply or len(ply["face"].data) == 0:
        if len(v_xyz) <= num_samples:
            return v_xyz
        rng = np.random.default_rng(42)
        return v_xyz[rng.choice(len(v_xyz), size=num_samples, replace=False)]

    v_indices = ply["face"].data["vertex_indices"]
    # Fan-triangulate triangles, quads, and arbitrary polygons cleanly
    tri_list = []
    lengths = np.fromiter((len(vi) for vi in v_indices), dtype=np.int32, count=len(v_indices))
    if np.all(lengths == 3):
        tris = np.vstack(v_indices).astype(np.int32)
    else:
        t3 = [vi for vi in v_indices if len(vi) == 3]
        t4 = [vi for vi in v_indices if len(vi) == 4]
        if t3:
            tri_list.append(np.asarray(t3, dtype=np.int32))
        if t4:
            q = np.asarray(t4, dtype=np.int32)
            tri_list.append(q[:, [0, 1, 2]])
            tri_list.append(q[:, [0, 2, 3]])
        for vi in v_indices:
            if len(vi) > 4:
                for k in range(1, len(vi) - 1):
                    tri_list.append(np.array([[vi[0], vi[k], vi[k + 1]]], dtype=np.int32))
        tris = np.concatenate(tri_list, axis=0)

    # Exact uniform area-weighted barycentric sampling over all triangles
    v0 = v_xyz[tris[:, 0]]
    v1 = v_xyz[tris[:, 1]]
    v2 = v_xyz[tris[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).astype(np.float64)
    total_area = float(areas.sum())
    if total_area <= 1e-8:
        rng = np.random.default_rng(42)
        return v_xyz[rng.choice(len(v_xyz), size=min(num_samples, len(v_xyz)), replace=False)]

    probs = areas / total_area
    rng = np.random.default_rng(42)
    tri_idx = rng.choice(len(tris), size=num_samples, replace=True, p=probs)
    r1 = np.sqrt(rng.random(num_samples, dtype=np.float32))
    r2 = rng.random(num_samples, dtype=np.float32)
    a = (1.0 - r1)[:, None]
    b = (r1 * (1.0 - r2))[:, None]
    c = (r1 * r2)[:, None]
    pts = a * v0[tri_idx] + b * v1[tri_idx] + c * v2[tri_idx]
    return pts.astype(np.float32)


def evaluate_geometry(
    data_dir: str,
    gt_scene_dir: str,
    dataset_dir: str = "",
    ply_name: str = "scene_instances.ply",
    min_opacity: float = 0.10,
    num_gt_samples: int = 200000,
    out_json: str = "",
) -> dict:
    ply_path = os.path.join(data_dir, ply_name)
    if not os.path.isfile(ply_path):
        ply_path = os.path.join(data_dir, "scene.ply")

    print(f"[GeoEval] Loading 3DGS PLY: {ply_path} ...")
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    op = sigmoid(np.asarray(v["opacity"], dtype=np.float32))
    keep = op >= min_opacity
    rec_pts = xyz[keep]
    if len(rec_pts) < 100:
        raise RuntimeError(f"Too few opaque Gaussians ({len(rec_pts)}) in {ply_path}")

    # Optional SE(3) alignment using estimated vs GT camera trajectory
    aligned = False
    traj_est_path = os.path.join(data_dir, "traj_est.npy")
    if dataset_dir and os.path.isfile(traj_est_path):
        gt_poses = load_replica_gt_poses(dataset_dir)
        if gt_poses is not None:
            est_poses = np.load(traj_est_path)
            n_cmp = min(len(est_poses), len(gt_poses))
            if n_cmp >= 10:
                R_al, t_al = umeyama_se3(est_poses[:n_cmp, :3, 3], gt_poses[:n_cmp, :3, 3])
                rec_pts = (rec_pts @ R_al.T) + t_al[None, :]
                aligned = True

    mesh_path = find_gt_mesh(gt_scene_dir)
    print(f"[GeoEval] Sampling {num_gt_samples:,} area-weighted surface pts from GT mesh: {mesh_path} ...")
    gt_pts = load_gt_surface_points(mesh_path, num_samples=num_gt_samples)

    # Crop reconstructed points to slightly padded GT room AABB (standard NICE-SLAM culling of stray out-of-room floaters)
    gt_min = gt_pts.min(axis=0) - 0.15
    gt_max = gt_pts.max(axis=0) + 0.15
    in_bounds = np.all((rec_pts >= gt_min[None, :]) & (rec_pts <= gt_max[None, :]), axis=1)
    rec_eval = rec_pts[in_bounds]
    # Subsample rec_eval if huge for consistent density & speed
    if len(rec_eval) > 300000:
        rng = np.random.default_rng(42)
        rec_eval = rec_eval[rng.choice(len(rec_eval), size=300000, replace=False)]

    # Bidirectional nearest-neighbor distances
    gt_tree = cKDTree(gt_pts)
    rec_tree = cKDTree(rec_eval)
    dist_rec_to_gt, _ = gt_tree.query(rec_eval, k=1, workers=-1)
    dist_gt_to_rec, _ = rec_tree.query(gt_pts, k=1, workers=-1)

    acc_cm = float(np.mean(dist_rec_to_gt) * 100.0)
    comp_cm = float(np.mean(dist_gt_to_rec) * 100.0)
    prec_5 = float(np.mean(dist_rec_to_gt < 0.05) * 100.0)
    comp_5 = float(np.mean(dist_gt_to_rec < 0.05) * 100.0)
    f1_5 = (2.0 * prec_5 * comp_5 / (prec_5 + comp_5)) if (prec_5 + comp_5) > 0 else 0.0

    prec_2 = float(np.mean(dist_rec_to_gt < 0.02) * 100.0)
    comp_2 = float(np.mean(dist_gt_to_rec < 0.02) * 100.0)
    f1_2 = (2.0 * prec_2 * comp_2 / (prec_2 + comp_2)) if (prec_2 + comp_2) > 0 else 0.0

    results = {
        "ply": ply_path,
        "gt_mesh": mesh_path,
        "traj_aligned": aligned,
        "num_rec_pts": int(len(rec_eval)),
        "num_gt_pts": int(len(gt_pts)),
        "Acc_cm": round(acc_cm, 3),
        "Comp_cm": round(comp_cm, 3),
        "Comp_Ratio_5cm_pct": round(comp_5, 2),
        "Prec_5cm_pct": round(prec_5, 2),
        "F1_5cm_pct": round(f1_5, 2),
        "Comp_Ratio_2cm_pct": round(comp_2, 2),
        "F1_2cm_pct": round(f1_2, 2),
    }

    print("\n=== 3D Geometric Reconstruction Evaluation ===")
    for k, val in results.items():
        print(f"  {k:22s}: {val}")

    if not out_json:
        out_json = os.path.join(data_dir, "eval_geometry.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_json}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3D geometric reconstruction accuracy/completion on Replica GT.")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--gt_scene_dir", required=True)
    parser.add_argument("--dataset_dir", default="")
    parser.add_argument("--ply_name", default="scene_instances.ply")
    parser.add_argument("--min_opacity", type=float, default=0.10)
    parser.add_argument("--num_gt_samples", type=int, default=200000)
    parser.add_argument("--out_json", default="")
    args = parser.parse_args()
    evaluate_geometry(
        data_dir=args.data_dir,
        gt_scene_dir=args.gt_scene_dir,
        dataset_dir=args.dataset_dir,
        ply_name=args.ply_name,
        min_opacity=args.min_opacity,
        num_gt_samples=args.num_gt_samples,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
