"""Evaluate 3DGS Rendering Quality (PSNR, SSIM, LPIPS, Depth L1) and Geometry Hygiene.

Usage (in `gsicpslam` conda env):
  python eval_gs_render.py \
    --ply /home/czl/Code/DualMap/output/gs_online_opt_room0/scene_instances.ply \
    --dataset_path /home/czl/Code/data/Replica/room0 \
    --config configs/Replica/caminfo.txt \
    --eval_stride 20
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d
import torch
from plyfile import PlyData
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm

sys.path.append(os.path.dirname(__file__))
from gaussian_renderer import render
from scene.gaussian_model import GaussianModel
from scene.shared_objs import SharedCam
from utils.graphics_utils import focal2fov
from utils.loss_utils import ssim
from utils.traj_utils import TrajManager


class SimplePipe:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False


def load_ply_into_gaussian_model(ply_path: str) -> tuple:
    ply = PlyData.read(ply_path)
    v = ply["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)[:, :, None]
    op = np.asarray(v["opacity"], dtype=np.float32)[:, None]
    sc = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)

    gm = GaussianModel(sh_degree=0)
    gm.active_sh_degree = 0
    gm._xyz = torch.nn.Parameter(torch.from_numpy(xyz).cuda(), requires_grad=False)
    gm._features_dc = torch.nn.Parameter(torch.from_numpy(f_dc).transpose(1, 2).contiguous().cuda(), requires_grad=False)
    gm._features_rest = torch.nn.Parameter(torch.zeros((len(xyz), 0, 3), dtype=torch.float32, device="cuda"), requires_grad=False)
    gm._opacity = torch.nn.Parameter(torch.from_numpy(op).cuda(), requires_grad=False)
    gm._scaling = torch.nn.Parameter(torch.from_numpy(sc).cuda(), requires_grad=False)
    gm._rotation = torch.nn.Parameter(torch.from_numpy(rot).cuda(), requires_grad=False)

    # Geometry hygiene stats
    sc_lin = np.exp(sc)
    s_sorted = np.sort(sc_lin, axis=1)
    needle_ratio = s_sorted[:, 2] / np.maximum(s_sorted[:, 1], 1e-6)
    geom_stats = {
        "num_gaussians": int(len(xyz)),
        "max_scale_p99_m": float(np.percentile(s_sorted[:, 2], 99)),
        "needle_ratio_p99": float(np.percentile(needle_ratio, 99)),
        "num_needles_gt8x": int(((s_sorted[:, 2] > 0.015) & (needle_ratio > 8.0)).sum()),
        "num_oversized_gt10cm": int((s_sorted[:, 2] > 0.10).sum()),
    }
    return gm, geom_stats


@torch.no_grad()
def evaluate_rendering(
    ply_path: str,
    dataset_path: str,
    config_path: str,
    eval_stride: int = 20,
    out_json: str = None,
    poses_path: str = None,
    use_gt_poses: bool = False,
    eval_static_mask: bool = False,
):
    cam_line = open(config_path, "r").readlines()[2].split()
    W, H = int(cam_line[0]), int(cam_line[1])
    fx, fy, cx, cy = float(cam_line[2]), float(cam_line[3]), float(cam_line[4]), float(cam_line[5])
    depth_scale = float(cam_line[6])
    dataset_type = cam_line[8]

    traj = TrajManager(dataset_type, dataset_path)
    gm, geom_stats = load_ply_into_gaussian_model(ply_path)
    pipe = SimplePipe()
    bg = torch.zeros(3, dtype=torch.float32, device="cuda")

    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()

    # Standard 3DGS-SLAM evaluation protocol uses estimated poses (traj_est.npy) when available
    auto_poses = os.path.join(os.path.dirname(ply_path), "traj_est.npy")
    if not use_gt_poses and poses_path is None and os.path.exists(auto_poses):
        poses_path = auto_poses

    ate_rmse_cm = None
    if poses_path is not None and os.path.exists(poses_path) and not use_gt_poses:
        eval_poses = np.load(poses_path)
        pose_source = f"estimated ({os.path.basename(poses_path)})"
        n_cmp = min(len(eval_poses), len(traj.gt_poses))
        est_t = eval_poses[:n_cmp, :3, 3]
        gt_t = np.asarray(traj.gt_poses[:n_cmp])[:, :3, 3]
        est_c = est_t - est_t.mean(axis=0, keepdims=True)
        gt_c = gt_t - gt_t.mean(axis=0, keepdims=True)
        H_mat = est_c.T @ gt_c
        U, _, Vt = np.linalg.svd(H_mat)
        R_align = Vt.T @ U.T
        if np.linalg.det(R_align) < 0:
            Vt[-1, :] *= -1
            R_align = Vt.T @ U.T
        est_aligned = (R_align @ est_c.T).T
        ate_rmse_cm = float(np.sqrt(np.mean(np.sum((est_aligned - gt_c) ** 2, axis=1))) * 100.0)
    else:
        eval_poses = traj.gt_poses
        pose_source = "gt"

    if dataset_type == "tum":
        color_paths = traj.color_paths
        depth_paths = traj.depth_paths
    else:
        img_dir = os.path.join(dataset_path, "images")
        depth_dir = os.path.join(dataset_path, "depth_images")
        image_files = sorted(os.listdir(img_dir))
        color_paths = [os.path.join(img_dir, f) for f in image_files]
        depth_paths = [
            os.path.join(depth_dir, f"depth{f.split('.')[0][5:]}.png") for f in image_files
        ]
    eval_indices = list(range(0, min(len(color_paths), len(eval_poses)), eval_stride))

    dummy_rgb = np.zeros((H, W, 3), dtype=np.uint8)
    dummy_depth = np.zeros((H, W), dtype=np.float32)
    cam = SharedCam(
        FoVx=focal2fov(fx, W), FoVy=focal2fov(fy, H),
        image=dummy_rgb, depth_image=dummy_depth,
        cx=cx, cy=cy, fx=fx, fy=fy,
    )
    cam.on_cuda()

    dyn_masker = None
    if eval_static_mask:
        from utils.dynamic_mask import DynamicMasker
        dyn_masker = DynamicMasker(H, W, fx, fy, cx, cy)

    psnrs, ssims, lpipss, depth_l1s = [], [], [], []
    static_psnrs, static_depth_l1s = [], []
    for idx in tqdm(eval_indices, desc=f"Eval 3DGS Render ({pose_source})"):
        rgb_bgr = cv2.imread(color_paths[idx])
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
        depth_raw = np.array(o3d.io.read_image(depth_paths[idx])).astype(np.float32)
        depth_m = depth_raw / depth_scale

        c2w = eval_poses[idx]
        w2c = np.linalg.inv(c2w)
        T = w2c[:3, 3]
        R = w2c[:3, :3].transpose()
        cam.R[:, :] = torch.from_numpy(R)
        cam.t[:] = torch.from_numpy(T)
        cam.update_matrix()
        cam.world_view_transform = cam.world_view_transform.cuda()
        cam.full_proj_transform = cam.full_proj_transform.cuda()
        cam.camera_center = cam.camera_center.cuda()

        pkg = render(cam, gm, pipe, bg)
        pred_rgb = torch.clamp(pkg["render"], 0.0, 1.0)
        pred_depth = pkg["render_depth"].squeeze(0)

        gt_rgb = torch.from_numpy(rgb).float().permute(2, 0, 1).cuda() / 255.0
        gt_depth = torch.from_numpy(depth_m).float().cuda()
        valid = gt_depth > 0.05

        mse = torch.mean((pred_rgb - gt_rgb) ** 2).item()
        psnr = 10.0 * np.log10(1.0 / max(mse, 1e-10))
        _, ssim_val = ssim(pred_rgb, gt_rgb)
        lpips_val = lpips_fn(pred_rgb.unsqueeze(0), gt_rgb.unsqueeze(0)).item()
        d_l1_cm = torch.abs(pred_depth[valid] - gt_depth[valid]).mean().item() * 100.0 if torch.any(valid) else 0.0

        psnrs.append(float(psnr))
        ssims.append(float(ssim_val.item()))
        lpipss.append(float(lpips_val))
        depth_l1s.append(float(d_l1_cm))

        if dyn_masker is not None:
            sm_np = dyn_masker.compute_semantic_static_mask(rgb)
            sm_t = torch.from_numpy(sm_np > 0.5).cuda()
            if torch.any(sm_t):
                diff2 = (pred_rgb - gt_rgb) ** 2
                s_mse = diff2[:, sm_t].mean().item()
                static_psnrs.append(float(10.0 * np.log10(1.0 / max(s_mse, 1e-10))))
            sv = valid & sm_t
            if torch.any(sv):
                static_depth_l1s.append(float(torch.abs(pred_depth[sv] - gt_depth[sv]).mean().item() * 100.0))

    results = {
        "ply": ply_path,
        "pose_source": pose_source,
        "ATE_RMSE_cm": round(ate_rmse_cm, 3) if ate_rmse_cm is not None else None,
        "num_eval_views": len(eval_indices),
        "PSNR_dB": round(float(np.mean(psnrs)), 3),
        "SSIM": round(float(np.mean(ssims)), 4),
        "LPIPS": round(float(np.mean(lpipss)), 4),
        "Depth_L1_cm": round(float(np.mean(depth_l1s)), 3),
        **(
            {
                "Static_PSNR_dB": round(float(np.mean(static_psnrs)), 3) if static_psnrs else None,
                "Static_Depth_L1_cm": round(float(np.mean(static_depth_l1s)), 3) if static_depth_l1s else None,
            }
            if eval_static_mask
            else {}
        ),
        **geom_stats,
    }
    print("\n=== 3DGS Rendering Quality Evaluation ===")
    for k, v in results.items():
        print(f"  {k:24s}: {v}")

    if out_json is None:
        out_json = os.path.join(os.path.dirname(ply_path), "eval_render.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {out_json}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate 3DGS rendering quality on Replica/TUM.")
    parser.add_argument("--ply", required=True, help="Path to scene_instances.ply or scene.ply")
    parser.add_argument("--dataset_path", default="/home/czl/Code/data/Replica/room0")
    parser.add_argument("--config", default="/home/czl/Code/GS_ICP_SLAM/configs/Replica/caminfo.txt")
    parser.add_argument("--eval_stride", type=int, default=20, help="Evaluate every N frames")
    parser.add_argument("--out_json", default=None)
    parser.add_argument("--poses", default=None, help="Optional path to traj_est.npy (auto-detected next to --ply)")
    parser.add_argument("--use_gt_poses", action="store_true", help="Force evaluation using GT poses instead of traj_est.npy")
    parser.add_argument("--eval_static_mask", action="store_true", help="Also report static-pixel PSNR/Depth_L1 excluding dynamic people")
    args = parser.parse_args()
    evaluate_rendering(
        args.ply, args.dataset_path, args.config, args.eval_stride, args.out_json,
        poses_path=args.poses, use_gt_poses=args.use_gt_poses,
        eval_static_mask=args.eval_static_mask,
    )


if __name__ == "__main__":
    main()
