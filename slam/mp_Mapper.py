import os
import torch
import torch.multiprocessing as mp
import torch.multiprocessing
import copy
import random
import sys
import cv2
import numpy as np
import time
import rerun as rr
sys.path.append(os.path.dirname(__file__))
from arguments import SLAMParameters
from utils.traj_utils import TrajManager
from utils.loss_utils import l1_loss, ssim
from utils.semantic_ipc import SemanticIPCClient
from utils.contrastive_inst import InstancePrototypeBank
from scene import GaussianModel
from gaussian_renderer import render, render_3, render_inst_features, network_gui
from tqdm import tqdm
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import open3d as o3d
import matplotlib.pyplot as plt
import colorsys

def _build_obj_palette(max_ids=4096, device="cuda"):
    pal = np.zeros((max_ids, 3), dtype=np.float32)
    pal[0] = [0.45, 0.45, 0.48]
    for i in range(1, max_ids):
        hue = (i * 0.618033988749895) % 1.0
        sat = 0.75 if (i % 2 == 0) else 0.90
        val = 0.92 if (i % 3 != 0) else 0.78
        pal[i] = colorsys.hsv_to_rgb(hue, sat, val)
    return torch.from_numpy(pal).to(device=device, dtype=torch.float32)

class Pipe():
    def __init__(self, convert_SHs_python, compute_cov3D_python, debug):
        self.convert_SHs_python = convert_SHs_python
        self.compute_cov3D_python = compute_cov3D_python
        self.debug = debug
        
class Mapper(SLAMParameters):
    def __init__(self, slam):   
        super().__init__()
        self.dataset_path = slam.dataset_path
        self.output_path = slam.output_path
        os.makedirs(self.output_path, exist_ok=True)
        self.verbose = slam.verbose
        self.keyframe_th = float(slam.keyframe_th)
        self.trackable_opacity_th = slam.trackable_opacity_th
        self.save_results = slam.save_results
        self.rerun_viewer = slam.rerun_viewer
        self.semantic_port = getattr(slam, "semantic_port", 0)
        self.semantic_host = getattr(slam, "semantic_host", "127.0.0.1")
        self.semantic_stride = getattr(slam, "semantic_stride", 10)
        self.no_semantic_boundary_opt = getattr(slam, "no_semantic_boundary_opt", False)
        self.contrastive_inst_gs = getattr(slam, "contrastive_inst_gs", False)
        self.enable_flatness_reg = getattr(slam, "enable_flatness_reg", False)
        self.no_inst_split = getattr(slam, "no_inst_split", False)
        self.polish_iters = getattr(slam, "polish_iters", 1500)
        self.enable_dynamic_carving = getattr(slam, "enable_dynamic_carving", False)
        self._carve_kf_count = 0
        self._total_carved = 0
        self.skip_eval = getattr(slam, "skip_eval", False)
        self.iter_shared = slam.iter_shared

        self.camera_parameters = slam.camera_parameters
        self.W = slam.W
        self.H = slam.H
        self.fx = slam.fx
        self.fy = slam.fy
        self.cx = slam.cx
        self.cy = slam.cy
        self.depth_scale = slam.depth_scale
        self.depth_trunc = slam.depth_trunc
        self.cam_intrinsic = np.array([[self.fx, 0., self.cx],
                                       [0., self.fy, self.cy],
                                       [0.,0.,1]])
        
        self.downsample_rate = slam.downsample_rate
        self.viewer_fps = slam.viewer_fps
        self.keyframe_freq = slam.keyframe_freq
        
        # Camera poses
        self.trajmanager = TrajManager(self.camera_parameters[8], self.dataset_path)
        self.poses = [self.trajmanager.gt_poses[0]]
        # Keyframes(added to map gaussians)
        self.keyframe_idxs = []
        self.last_t = time.time()
        self.iteration_images = 0
        self.end_trigger = False
        self.covisible_keyframes = []
        self.new_target_trigger = False
        self.start_trigger = False
        self.if_mapping_keyframe = False
        self.cam_t = []
        self.cam_R = []
        self.points_cat = []
        self.colors_cat = []
        self.rots_cat = []
        self.scales_cat = []
        self.trackable_mask = []
        self.from_last_tracking_keyframe = 0
        self.from_last_mapping_keyframe = 0
        self.scene_extent = 2.5
        if self.trajmanager.which_dataset == "replica":
            self.prune_th = 2.5
        else:
            self.prune_th = 10.0
        
        self.downsample_idxs, self.x_pre, self.y_pre = self.set_downsample_filter(self.downsample_rate)

        self.gaussians = GaussianModel(self.sh_degree)
        self.pipe = Pipe(self.convert_SHs_python, self.compute_cov3D_python, self.debug)
        self.bg_color = [1, 1, 1] if self.white_background else [0, 0, 0]
        self.background = torch.tensor(self.bg_color, dtype=torch.float32, device="cuda")
        self.train_iter = 0
        self.mapping_cams = []
        self.mapping_losses = []
        self.new_keyframes = []
        self.gaussian_keyframe_idxs = []
        
        self.shared_cam = slam.shared_cam
        self.shared_new_points = slam.shared_new_points
        self.shared_new_gaussians = slam.shared_new_gaussians
        self.shared_target_gaussians = slam.shared_target_gaussians
        self.end_of_dataset = slam.end_of_dataset
        self.is_tracking_keyframe_shared = slam.is_tracking_keyframe_shared
        self.is_mapping_keyframe_shared = slam.is_mapping_keyframe_shared
        self.target_gaussians_ready = slam.target_gaussians_ready
        self.final_pose = slam.final_pose
        self.demo = slam.demo
        self.is_mapping_process_started = slam.is_mapping_process_started
    
    def run(self):
        self.mapping()
    
    def mapping(self):
        t = torch.zeros((1,1)).float().cuda()
        if self.verbose:
            network_gui.init("127.0.0.1", 6009)
        
        if self.rerun_viewer:
            rr.init("3dgsviewer")
            rr.connect()
            self._obj_palette = _build_obj_palette(4096, device="cuda")
            self._last_vis_3d_t = 0.0
        
        # Mapping Process is ready to receive first frame
        self.semantic_client = None
        self.cam_by_kf = {}
        self.mask_by_kf = {}
        self.remap_history_all = {}
        self.last_semantic_kf = -999999
        if self.semantic_port > 0:
            self.semantic_client = SemanticIPCClient(host=self.semantic_host, port=self.semantic_port)
        self.inst_proto_bank = InstancePrototypeBank(dim=12, device="cuda") if self.contrastive_inst_gs else None
        self.is_mapping_process_started[0] = 1
        
        # Wait for initial gaussians
        while not self.is_tracking_keyframe_shared[0]:
            time.sleep(1e-15)
            
        self.total_start_time_viewer = time.time()
        
        points, colors, rots, scales, z_values, trackable_filter = self.shared_new_gaussians.get_values()
        self.gaussians.create_from_pcd2_tensor(points, colors, rots, scales, z_values, trackable_filter)
        self.gaussians.spatial_lr_scale = self.scene_extent
        self.gaussians.training_setup(self)
        self.gaussians.update_learning_rate(1)
        self.gaussians.active_sh_degree = self.gaussians.max_sh_degree
        self.is_tracking_keyframe_shared[0] = 0
        
        if self.demo[0]:
            a = time.time()
            while (time.time()-a)<30.:
                print(30.-(time.time()-a))
                self.run_viewer()
        self.demo[0] = 0
        
        newcam = copy.deepcopy(self.shared_cam)
        newcam.on_cuda()

        self.mapping_cams.append(newcam)
        self.keyframe_idxs.append(newcam.cam_idx[0])
        self.new_keyframes.append(len(self.mapping_cams)-1)
        if self.semantic_client is not None:
            kf0 = int(newcam.cam_idx[0].item())
            self.cam_by_kf[kf0] = newcam
            self.last_semantic_kf = kf0
            self.semantic_client.enqueue_keyframe(kf0, newcam, self.cam_intrinsic)

        new_keyframe = False
        while True:
            if self.end_of_dataset[0]:
                break
 
            if self.verbose:
                self.run_viewer()       
            
            if self.is_tracking_keyframe_shared[0]:
                # get shared gaussians
                points, colors, rots, scales, z_values, trackable_filter = self.shared_new_gaussians.get_values()
                
                # Add new gaussians to map gaussians
                self.gaussians.add_from_pcd2_tensor(points, colors, rots, scales, z_values, trackable_filter)

                # Allocate new target points to shared memory
                target_points, target_rots, target_scales  = self.gaussians.get_trackable_gaussians_tensor(self.trackable_opacity_th)
                self.shared_target_gaussians.input_values(target_points, target_rots, target_scales)
                self.target_gaussians_ready[0] = 1

                # Add new keyframe
                newcam = copy.deepcopy(self.shared_cam)
                newcam.on_cuda()
            
                self.mapping_cams.append(newcam)
                self.keyframe_idxs.append(newcam.cam_idx[0])
                self.new_keyframes.append(len(self.mapping_cams)-1)
                if self.semantic_client is not None:
                    kfi = int(newcam.cam_idx[0].item())
                    if kfi - self.last_semantic_kf >= self.semantic_stride:
                        self.cam_by_kf[kfi] = newcam
                        self.last_semantic_kf = kfi
                        self.semantic_client.enqueue_keyframe(kfi, newcam, self.cam_intrinsic)
                self.is_tracking_keyframe_shared[0] = 0

            elif self.is_mapping_keyframe_shared[0]:
                # get shared gaussians
                points, colors, rots, scales, z_values, _ = self.shared_new_gaussians.get_values()
                
                # Add new gaussians to map gaussians
                self.gaussians.add_from_pcd2_tensor(points, colors, rots, scales, z_values, [])
                
                # Add new keyframe
                newcam = copy.deepcopy(self.shared_cam)
                newcam.on_cuda()
                self.mapping_cams.append(newcam)
                self.keyframe_idxs.append(newcam.cam_idx[0])
                self.new_keyframes.append(len(self.mapping_cams)-1)
                if self.semantic_client is not None:
                    kfi = int(newcam.cam_idx[0].item())
                    if kfi - self.last_semantic_kf >= self.semantic_stride:
                        self.cam_by_kf[kfi] = newcam
                        self.last_semantic_kf = kfi
                        self.semantic_client.enqueue_keyframe(kfi, newcam, self.cam_intrinsic)
                self.is_mapping_keyframe_shared[0] = 0
        
            if len(self.mapping_cams)>0:
                
                # train once on new keyframe, and random
                if len(self.new_keyframes) > 0:
                    train_idx = self.new_keyframes.pop(0)
                    viewpoint_cam = self.mapping_cams[train_idx]
                    new_keyframe = True
                    if self.enable_dynamic_carving:
                        self._carve_kf_count += 1
                        if self._carve_kf_count % 5 == 0:
                            c_n = self.gaussians.carve_dynamic_ghosts(
                                viewpoint_cam, min_hits=2, opacity_decay=0.25
                            )
                            if c_n > 0:
                                self._total_carved += c_n
                                print(
                                    f"[Mapper][DynamicCarve] Pruned {c_n:,} free-space ghosts (cum={self._total_carved:,})",
                                    flush=True,
                                )
                else:
                    train_idx = random.choice(range(len(self.mapping_cams)))
                    viewpoint_cam = self.mapping_cams[train_idx]
                
                if self.training_stage==0:
                    gt_image = viewpoint_cam.original_image.cuda()
                    gt_depth_image = viewpoint_cam.original_depth_image.cuda()
                elif self.training_stage==1:
                    gt_image = viewpoint_cam.rgb_level_1.cuda()
                    gt_depth_image = viewpoint_cam.depth_level_1.cuda()
                elif self.training_stage==2:
                    gt_image = viewpoint_cam.rgb_level_2.cuda()
                    gt_depth_image = viewpoint_cam.depth_level_2.cuda()
                
                self.training=True
                render_pkg = render_3(viewpoint_cam, self.gaussians, self.pipe, self.background, training_stage=self.training_stage)
                
                depth_image = render_pkg["render_depth"]
                image = render_pkg["render"]
                viewspace_point_tensor, visibility_filter, radii = render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
                
                static_m = viewpoint_cam.static_mask.cuda() if hasattr(viewpoint_cam, "static_mask") else 1.0
                mask = ((gt_depth_image > 0.) & (static_m > 0.5)).detach()
                # color_mask = torch.tile(mask, (3,1,1))
                gt_image = gt_image * mask
                gt_depth_image = gt_depth_image * mask
                
                # Loss
                Ll1_map, Ll1 = l1_loss(image, gt_image)
                L_ssim_map, L_ssim = ssim(image, gt_image)

                d_max = 10.
                Ll1_d_map, Ll1_d = l1_loss(depth_image/d_max, gt_depth_image/d_max)

                loss_rgb = (1.0 - self.lambda_dssim) * Ll1 + self.lambda_dssim * (1.0 - L_ssim)
                loss_d = Ll1_d
                
                loss = loss_rgb + 0.1*loss_d + self.gaussians.scale_anisotropy_loss()
                if self.contrastive_inst_gs or self.enable_flatness_reg:
                    loss = loss + self.gaussians.scale_flatness_loss(weight=0.4)
                if self.contrastive_inst_gs:
                    if self.train_iter % 4 == 0 and len(self.mask_by_kf) > 0:
                        skf = random.choice(list(self.mask_by_kf.keys()))
                        scam = self.cam_by_kf.get(skf)
                        if scam is not None:
                            feat_map = render_inst_features(scam, self.gaussians, self.pipe, training_stage=2)
                            d_val = scam.original_depth_image.cuda() > 0.0
                            loss_inst = self.inst_proto_bank.compute_loss(feat_map, self.mask_by_kf[skf], depth_valid_mask=d_val)
                            loss = loss + 0.15 * loss_inst
                
                loss.backward()
                with torch.no_grad():
                    if self.contrastive_inst_gs:
                        self.gaussians.accumulate_inst_grad()
                        if (not self.no_inst_split) and self.train_iter > 0 and self.train_iter % 600 == 0 and len(self.mask_by_kf) > 0:
                            self.gaussians.split_by_inst_grad(grad_quantile=0.93, min_hits=3, min_scale=0.012, max_split=20000)
                    if self.train_iter % 200 == 0:  # 200
                        self.gaussians.prune_floaters(min_opacity=0.015, max_scale=0.14, max_needle_ratio=12.0)
                    
                    self.gaussians.optimizer.step()
                    self.gaussians.optimizer.zero_grad(set_to_none = True)
                    
                    if new_keyframe and self.rerun_viewer:
                        current_i = copy.deepcopy(self.iter_shared[0])
                        rgb_np = image.cpu().numpy().transpose(1,2,0)
                        rgb_np = (np.clip(rgb_np, 0., 1.0) * 255).astype(np.uint8)
                        rr.set_time_seconds("log_time", time.time() - self.total_start_time_viewer)
                        rr.log("rendered_rgb", rr.Image(rgb_np))
                        if self.gaussians._obj_id.numel() == self.gaussians._xyz.shape[0]:
                            oid_clamped = torch.clamp(self.gaussians._obj_id.long(), 0, self._obj_palette.shape[0] - 1)
                            inst_colors = self._obj_palette[oid_clamped]
                            seg_img = render(viewpoint_cam, self.gaussians, self.pipe, self.background, override_color=inst_colors)["render"]
                            seg_np = (np.clip(seg_img.cpu().numpy().transpose(1, 2, 0), 0.0, 1.0) * 255).astype(np.uint8)
                            rr.log("rendered_instance_seg", rr.Image(seg_np))
                            now_t = time.time()
                            if now_t - self._last_vis_3d_t >= 1.0:
                                self._last_vis_3d_t = now_t
                                n_gs = self.gaussians._xyz.shape[0]
                                step = max(1, n_gs // 25000)
                                pts_np = self.gaussians._xyz.detach()[::step].cpu().numpy()
                                cols_np = (inst_colors[::step].cpu().numpy() * 255).astype(np.uint8)
                                rr.log("world/gaussians_inst", rr.Points3D(pts_np, colors=cols_np, radii=0.018))
                        new_keyframe = False
                        
                self.training = False
                self.train_iter += 1
                if self.semantic_client is not None:
                    for res_kf, inst_mask, remap in self.semantic_client.poll_results():
                        self.remap_history_all.update(remap)
                        cam_kf = self.cam_by_kf.get(res_kf)
                        if cam_kf is not None and self.enable_dynamic_carving and hasattr(cam_kf, "static_mask"):
                            sm_np = cam_kf.static_mask.detach().cpu().squeeze(0).numpy()
                            if sm_np.shape == inst_mask.shape:
                                inst_mask = inst_mask.copy()
                                inst_mask[sm_np < 0.5] = 0
                        self.mask_by_kf[res_kf] = inst_mask
                        if self.contrastive_inst_gs:
                            self.inst_proto_bank.apply_remap(remap)
                        else:
                            self.gaussians.remap_obj_ids(remap)
                            if cam_kf is not None:
                                self.gaussians.assign_obj_ids_from_keyframe(
                                    cam_kf, inst_mask, simple_projection=self.no_semantic_boundary_opt
                                )
                # torch.cuda.empty_cache()
        if self.verbose:
            while True:
                self.run_viewer(False)
        
        # Semantic -> Geometry coupling: split high-entropy / high-semantic-grad boundary Gaussians before global polish
        if self.contrastive_inst_gs and self.semantic_client is not None and len(self.mask_by_kf) > 0:
            for res_kf, inst_mask, remap in self.semantic_client.poll_results():
                self.remap_history_all.update(remap)
                self.mask_by_kf[res_kf] = inst_mask
                self.inst_proto_bank.apply_remap(remap)
            if not self.no_inst_split:
                self.gaussians.split_by_inst_grad(grad_quantile=0.90, min_hits=2, min_scale=0.010, max_split=30000)
        elif (not self.no_semantic_boundary_opt) and self.semantic_client is not None and len(self.mask_by_kf) > 0:
            # Drain any ready semantic results before computing boundary entropy
            for res_kf, inst_mask, remap in self.semantic_client.poll_results():
                self.remap_history_all.update(remap)
                self.mask_by_kf[res_kf] = inst_mask
                self.gaussians.remap_obj_ids(remap)
                cam_kf = self.cam_by_kf.get(res_kf)
                if cam_kf is not None:
                    self.gaussians.assign_obj_ids_from_keyframe(cam_kf, inst_mask)
            n_split, child_mask = self.gaussians.split_semantic_boundary_gaussians(
                entropy_th=0.45, min_votes=2.5, min_scale=0.012, max_split=40000
            )
            if n_split > 0 and child_mask is not None:
                for kf_id, inst_mask in self.mask_by_kf.items():
                    cam_kf = self.cam_by_kf.get(kf_id)
                    if cam_kf is not None:
                        self.gaussians.assign_obj_ids_from_keyframe(
                            cam_kf, inst_mask, subset_mask=child_mask
                        )
                self.gaussians.remap_obj_ids(self.remap_history_all)

        # Post-SLAM global polish pass to remove floaters/spikes and sharpen surfaces
        if self.polish_iters > 0 and len(self.mapping_cams) > 0:
            t_pol = time.time()
            print(f"[Mapper] Running {self.polish_iters} global polish iterations on {len(self.mapping_cams)} keyframes...", flush=True)
            base_lrs = [pg["lr"] for pg in self.gaussians.optimizer.param_groups]
            prune_every = max(500, self.polish_iters // 10)
            for p_it in range(self.polish_iters):
                # Smooth cosine LR decay (1.0 -> 0.2) for clean fine-detail convergence
                progress = p_it / max(self.polish_iters - 1, 1)
                lr_factor = 0.2 + 0.8 * 0.5 * (1.0 + np.cos(np.pi * progress))
                for pg, blr in zip(self.gaussians.optimizer.param_groups, base_lrs):
                    pg["lr"] = blr * lr_factor

                viewpoint_cam = random.choice(self.mapping_cams)
                gt_image = viewpoint_cam.original_image.cuda()
                gt_depth_image = viewpoint_cam.original_depth_image.cuda()
                render_pkg = render_3(viewpoint_cam, self.gaussians, self.pipe, self.background, training_stage=0)
                depth_image = render_pkg["render_depth"]
                image = render_pkg["render"]
                static_m = viewpoint_cam.static_mask.cuda() if hasattr(viewpoint_cam, "static_mask") else 1.0
                mask = ((gt_depth_image > 0.) & (static_m > 0.5)).detach()
                gt_image = gt_image * mask
                gt_depth_image = gt_depth_image * mask
                _, Ll1 = l1_loss(image, gt_image)
                _, L_ssim = ssim(image, gt_image)
                _, Ll1_d = l1_loss(depth_image / 10., gt_depth_image / 10.)
                loss_rgb = (1.0 - self.lambda_dssim) * Ll1 + self.lambda_dssim * (1.0 - L_ssim)
                loss = loss_rgb + 0.1 * Ll1_d + self.gaussians.scale_anisotropy_loss(max_needle_ratio=4.5, max_scale_th=0.05)
                if self.contrastive_inst_gs or self.enable_flatness_reg:
                    loss = loss + self.gaussians.scale_flatness_loss(weight=0.4)
                if self.contrastive_inst_gs:
                    if p_it % 2 == 0 and len(self.mask_by_kf) > 0:
                        skf = random.choice(list(self.mask_by_kf.keys()))
                        scam = self.cam_by_kf.get(skf)
                        if scam is not None:
                            feat_map = render_inst_features(scam, self.gaussians, self.pipe, training_stage=2)
                            d_val = scam.original_depth_image.cuda() > 0.0
                            loss_inst = self.inst_proto_bank.compute_loss(feat_map, self.mask_by_kf[skf], depth_valid_mask=d_val)
                            loss = loss + 0.15 * loss_inst
                loss.backward()
                with torch.no_grad():
                    self.gaussians.optimizer.step()
                    self.gaussians.optimizer.zero_grad(set_to_none=True)
                    if (p_it + 1) % prune_every == 0:
                        pruned = self.gaussians.prune_floaters(min_opacity=0.025, max_scale=0.10, max_needle_ratio=8.5)
                        print(f"[Mapper][Polish {p_it+1}/{self.polish_iters}] Pruned {pruned:,} floaters (remain: {self.gaussians._xyz.shape[0]:,})", flush=True)
            pruned_final = self.gaussians.prune_floaters(min_opacity=0.03, max_scale=0.09, max_needle_ratio=8.0)
            print(f"[Mapper] Polish done in {time.time()-t_pol:.1f}s (final pruned {pruned_final:,}, total={self.gaussians._xyz.shape[0]:,}).", flush=True)

        # End of data
        if self.semantic_client is not None:
            remaining, final_remap = self.semantic_client.finish(self.output_path)
            if self.contrastive_inst_gs:
                for res_kf, inst_mask, remap in remaining:
                    self.mask_by_kf[res_kf] = inst_mask
                    self.inst_proto_bank.apply_remap(remap)
                self.inst_proto_bank.apply_remap(final_remap)
                # Filter readout strictly to finalized live instance IDs from DualMap
                live_ids = None
                pkl_p = os.path.join(self.output_path, "instances.pkl")
                if os.path.exists(pkl_p):
                    import pickle
                    inst_data = pickle.load(open(pkl_p, "rb"))
                    if isinstance(inst_data, dict):
                        live_ids = [int(k) for k in inst_data.keys() if str(k).isdigit()]
                    elif isinstance(inst_data, list):
                        live_ids = [int(x.get("obj_id", x.get("id", 0))) for x in inst_data if isinstance(x, dict)]
                # Exact closed-form visibility-weighted posterior lifting fused with online differentiable field (<1.2s)
                if len(self.mask_by_kf) > 0:
                    t_ft = time.time()
                    self.gaussians._obj_id = self.inst_proto_bank.lift_closed_form_from_keyframes(
                        self.gaussians, self.cam_by_kf, self.mask_by_kf, self.pipe, render_3,
                        valid_ids=live_ids, depth_tol=0.04, bg_weight=0.0, diff_blend=0.05,
                    )
                    print(f"[Mapper][ContrastiveInst] Exact closed-form posterior lifting done in {time.time()-t_ft:.2f}s ({len(self.mask_by_kf)} kfs).", flush=True)
                else:
                    self.gaussians._obj_id = self.inst_proto_bank.assign_gaussians(
                        self.gaussians._inst_feat, min_cos=0.45, valid_ids=live_ids
                    )
                np.save(os.path.join(self.output_path, "inst_feat.npy"), self.gaussians._inst_feat.detach().cpu().numpy().astype(np.float16))
                self.inst_proto_bank.save(os.path.join(self.output_path, "inst_protos.pt"))
            else:
                for res_kf, inst_mask, remap in remaining:
                    self.gaussians.remap_obj_ids(remap)
                    cam_kf = self.cam_by_kf.get(res_kf)
                    if cam_kf is not None:
                        self.gaussians.assign_obj_ids_from_keyframe(
                            cam_kf, inst_mask, simple_projection=self.no_semantic_boundary_opt
                        )
                self.gaussians.remap_obj_ids(final_remap)
                # Geometry -> Semantics coupling: edge-preserving bilateral k-NN (protects confident small objects)
                if not self.no_semantic_boundary_opt:
                    self.gaussians.refine_obj_ids_bilateral_knn(k=7, sigma_p=0.025, sigma_c=0.12, agree_th=0.78, hole_th=0.65)
                else:
                    self.gaussians.smooth_obj_ids_knn(k=7, min_agree=5)
            n_assigned = int((self.gaussians._obj_id > 0).sum().item())
            n_total = int(self.gaussians._obj_id.numel())
            print(f"[Mapper] Online semantic binding done: {n_assigned:,}/{n_total:,} Gaussians assigned.", flush=True)
            self.gaussians.save_ply_with_obj_id(os.path.join(self.output_path, "scene_instances.ply"))
            print(f"[Mapper] Saved {os.path.join(self.output_path, 'scene_instances.ply')}", flush=True)
            if getattr(self, "final_pose", None) is not None:
                traj_path = os.path.join(self.output_path, "traj_est.npy")
                np.save(traj_path, self.final_pose.detach().cpu().numpy())
                print(f"[Mapper] Saved estimated trajectory -> {traj_path}", flush=True)

        if self.save_results and not self.rerun_viewer:
            self.gaussians.save_ply(os.path.join(self.output_path, "scene.ply"))
        
        if not self.skip_eval:
            self.calc_2d_metric()
    
    def run_viewer(self, lower_speed=True):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            if time.time()-self.last_t < 1/self.viewer_fps and lower_speed:
                break
            try:
                net_image_bytes = None
                custom_cam, do_training, self.pipe.convert_SHs_python, self.pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, self.gaussians, self.pipe, self.background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    
                    # net_image = render(custom_cam, self.gaussians, self.pipe, self.background, scaling_modifer)["render_depth"]
                    # net_image = torch.concat([net_image,net_image,net_image], dim=0)
                    # net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=7.0) * 50).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    
                self.last_t = time.time()
                network_gui.send(net_image_bytes, self.dataset_path) 
                if do_training and (not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

    def set_downsample_filter( self, downsample_scale):
        # Get sampling idxs
        sample_interval = downsample_scale
        h_val = sample_interval * torch.arange(0,int(self.H/sample_interval)+1)
        h_val = h_val-1
        h_val[0] = 0
        h_val = h_val*self.W
        a, b = torch.meshgrid(h_val, torch.arange(0,self.W,sample_interval))
        # For tensor indexing, we need tuple
        pick_idxs = ((a+b).flatten(),)
        # Get u, v values
        v, u = torch.meshgrid(torch.arange(0,self.H), torch.arange(0,self.W))
        u = u.flatten()[pick_idxs]
        v = v.flatten()[pick_idxs]
        
        # Calculate xy values, not multiplied with z_values
        x_pre = (u-self.cx)/self.fx # * z_values
        y_pre = (v-self.cy)/self.fy # * z_values
        
        return pick_idxs, x_pre, y_pre
    
    def get_image_dirs(self, images_folder):
        color_paths = []
        depth_paths = []
        if self.trajmanager.which_dataset == "replica":
            images_folder = os.path.join(images_folder, "images")
            image_files = os.listdir(images_folder)
            image_files = sorted(image_files.copy())
            for key in tqdm(image_files):
                image_name = key.split(".")[0]
                depth_image_name = f"depth{image_name[5:]}"    
                color_paths.append(f"{self.dataset_path}/images/{image_name}.jpg")            
                depth_paths.append(f"{self.dataset_path}/depth_images/{depth_image_name}.png")
                
            return color_paths, depth_paths
        elif self.trajmanager.which_dataset == "tum":
            return self.trajmanager.color_paths, self.trajmanager.depth_paths

    
    def calc_2d_metric(self):
        psnrs = []
        ssims = []
        lpips = []
        
        cal_lpips = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).to("cuda")
        original_resolution = True
        image_names, depth_image_names = self.get_image_dirs(self.dataset_path)
        final_poses = self.final_pose
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        
        with torch.no_grad():
            for i in tqdm(range(len(image_names))):
                gt_depth_ = []
                cam = self.mapping_cams[0]
                c2w = final_poses[i]
                
                if original_resolution:
                    gt_rgb = cv2.imread(image_names[i])
                    gt_depth = cv2.imread(depth_image_names[i] ,cv2.IMREAD_UNCHANGED).astype(np.float32)
                    
                    gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2BGR)
                    gt_rgb = gt_rgb/255
                    gt_rgb_ = torch.from_numpy(gt_rgb).float().cuda().permute(2,0,1)
                    
                    gt_depth_ = torch.from_numpy(gt_depth).float().cuda().unsqueeze(0)
                else:
                    gt_rgb_ = cam.original_image.cuda()
                    gt_rgb = np.asarray(gt_rgb_.detach().cpu()).squeeze().transpose((1,2,0))
                    gt_depth_ = cam.original_depth_image.cuda()
                    gt_depth = np.asarray(cam.original_depth_image.detach().cpu()).squeeze()
                
                w2c = np.linalg.inv(c2w)
                # rendered
                R = w2c[:3,:3].transpose()
                T = w2c[:3,3]
                
                cam.R = torch.tensor(R)
                cam.t = torch.tensor(T)
                if original_resolution:
                    cam.image_width = gt_rgb_.shape[2]
                    cam.image_height = gt_rgb_.shape[1]
                else:
                    pass
                
                cam.update_matrix()
                # rendered rgb
                ours_rgb_ = render(cam, self.gaussians, self.pipe, self.background)["render"]
                ours_rgb_ = torch.clamp(ours_rgb_, 0., 1.).cuda()
                
                valid_depth_mask_ = (gt_depth_>0)
                
                gt_rgb_ = gt_rgb_ * valid_depth_mask_
                ours_rgb_ = ours_rgb_ * valid_depth_mask_
                
                square_error = (gt_rgb_-ours_rgb_)**2
                mse_error = torch.mean(torch.mean(square_error, axis=2))
                psnr = mse2psnr(mse_error)
                
                psnrs += [psnr.detach().cpu()]
                _, ssim_error = ssim(ours_rgb_, gt_rgb_)
                ssims += [ssim_error.detach().cpu()]
                lpips_value = cal_lpips(gt_rgb_.unsqueeze(0), ours_rgb_.unsqueeze(0))
                lpips += [lpips_value.detach().cpu()]
                
                if self.save_results and ((i+1)%100==0 or i==len(image_names)-1):
                    ours_rgb = np.asarray(ours_rgb_.detach().cpu()).squeeze().transpose((1,2,0))
                    
                    axs[0].set_title("gt rgb")
                    axs[0].imshow(gt_rgb)
                    axs[0].axis("off")
                    axs[1].set_title("rendered rgb")
                    axs[1].imshow(ours_rgb)
                    axs[1].axis("off")
                    plt.suptitle(f'{i+1} frame')
                    plt.pause(1e-15)
                    plt.savefig(f"{self.output_path}/result_{i}.png")
                    plt.cla()
                
                torch.cuda.empty_cache()
            
            psnrs = np.array(psnrs)
            ssims = np.array(ssims)
            lpips = np.array(lpips)
            
            print(f"PSNR: {psnrs.mean():.2f}\nSSIM: {ssims.mean():.3f}\nLPIPS: {lpips.mean():.3f}")

def mse2psnr(x):
    return -10.*torch.log(x)/torch.log(torch.tensor(10.))