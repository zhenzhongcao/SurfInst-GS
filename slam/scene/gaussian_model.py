#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
import matplotlib.pyplot as plt


class GaussianModel(nn.Module):

    def build_covariance_from_scaling_rotation(self, scaling, scaling_modifier, rotation):
        L = build_scaling_rotation(scaling_modifier * scaling, rotation)
        actual_covariance = L @ L.transpose(1, 2)
        symm = strip_symmetric(actual_covariance)
        return symm

    def setup_functions(self):
        
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = self.build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, sh_degree : int):
        super().__init__()
        
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree  
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        
        self.keyframe_idx = torch.empty(0)
        self.trackable_mask = torch.empty(0)
        self._obj_id = torch.empty(0, dtype=torch.int32)
        self._obj_votes = torch.empty(0, dtype=torch.float32)
        self._sec_id = torch.empty(0, dtype=torch.int32)
        self._sec_votes = torch.empty(0, dtype=torch.float32)
        self._free_space_hits = torch.empty(0, dtype=torch.int16)
        self.inst_dim = 12
        self._inst_feat = torch.empty(0)
        self.inst_grad_accum = torch.empty(0)
        self.inst_grad_denom = torch.empty(0)
        
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum,
            self.denom,
            self.optimizer.state_dict(),
            self.spatial_lr_scale,
        )
    
    def restore(self, model_args, training_args):
        (self.active_sh_degree, 
        self._xyz, 
        self._features_dc, 
        self._features_rest,
        self._scaling, 
        self._rotation, 
        self._opacity,
        self.max_radii2D, 
        xyz_gradient_accum, 
        denom,
        opt_dict, 
        self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1
    
    def create_from_pcd2_tensor(self, points, colors, rots_, scales_, z_vals_, trackable_idxs):
        # Create initial gaussian map
        # Initialize with rotations/scales from gicp
        fused_point_cloud = points
        fused_color = RGB2SH(colors)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0
        
        z_vals = torch.clamp_min((z_vals_**1.5)*2., 1.).unsqueeze(-1).repeat(1,3)
        scales_withz = scales_ / z_vals
        scales = torch.log(scales_withz)
        rots = rots_
        
        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
    
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        
        self.trackable_mask = torch.zeros((self.get_xyz.shape[0]), dtype=torch.bool, device="cuda")
        self.trackable_mask[(trackable_idxs)] = 1
        
        self.keyframe_idx = torch.ones((self.get_xyz.shape[0],1), dtype=torch.bool, device="cuda")
        self._obj_id = torch.zeros((self.get_xyz.shape[0],), dtype=torch.int32, device="cuda")
        self._obj_votes = torch.zeros((self.get_xyz.shape[0],), dtype=torch.float32, device="cuda")
        self._sec_id = torch.zeros((self.get_xyz.shape[0],), dtype=torch.int32, device="cuda")
        self._sec_votes = torch.zeros((self.get_xyz.shape[0],), dtype=torch.float32, device="cuda")
        self._free_space_hits = torch.zeros((self.get_xyz.shape[0],), dtype=torch.int16, device="cuda")
        self._inst_feat = nn.Parameter(
            (torch.randn((self.get_xyz.shape[0], self.inst_dim), dtype=torch.float32, device="cuda") * 0.05).requires_grad_(True)
        )
        self.inst_grad_accum = torch.zeros((self.get_xyz.shape[0], 1), dtype=torch.float32, device="cuda")
        self.inst_grad_denom = torch.zeros((self.get_xyz.shape[0], 1), dtype=torch.float32, device="cuda")
        
        torch.cuda.empty_cache()
    
    def add_from_pcd2_tensor(self, points, colors, rots_, scales_, z_vals_, trackable_idxs):
        # Add new gaussians to the whole gaussian map
        # Initialize with rotations/scales from gicp
        fused_point_cloud = points
        fused_color = RGB2SH(colors)
        features = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        features[:, :3, 0 ] = fused_color
        features[:, 3:, 1:] = 0.0
        
        # Ours(z_value**1.5*2)
        z_vals = torch.clamp_min((z_vals_**1.5)*2., 1.).unsqueeze(-1).repeat(1,3)
        scales_withz = scales_ / z_vals
        scales = torch.log(scales_withz)
        rots = rots_

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))
        self.new_xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self.new_features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self.new_features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self.new_scaling = nn.Parameter(scales.requires_grad_(True))
        self.new_rotation = nn.Parameter(rots.requires_grad_(True))
        self.new_opacities = nn.Parameter(opacities.requires_grad_(True))
        
        
        # Update trackable table #
        self.new_trackable_mask = torch.zeros((self.new_xyz.shape[0]), dtype=torch.bool, device="cuda")
        if len(trackable_idxs) != 0:
            self.new_trackable_mask[(trackable_idxs)] = 1
            
        # self.trackable_mask = torch.concat([self.trackable_mask, self.new_trackable_mask], dim=0)
        self.densification_postfix(self.new_xyz, self.new_features_dc, 
                                   self.new_features_rest, self.new_opacities,
                                   self.new_scaling, self.new_rotation, self.new_trackable_mask)
        new_keyframe_idx = torch.zeros((self.new_xyz.shape[0], self.keyframe_idx.shape[1]), device="cuda", dtype=torch.bool)
        # Expanding keyframe_idx table
        # Add new gaussians
        self.keyframe_idx = torch.concat([  self.keyframe_idx,
                                            new_keyframe_idx], dim=0)
        
        torch.cuda.empty_cache()


    def get_trackable_gaussians_tensor(self, opacity_th):
        with torch.no_grad():
            opacity_filter = self.get_opacity > opacity_th
            target_idxs = torch.logical_and(opacity_filter.squeeze(-1), self.trackable_mask)
            target_points = self.get_xyz[target_idxs]
            target_rots = self.get_rotation[target_idxs]
            target_scales = self.get_scaling[target_idxs]
            
            return target_points.cpu(), target_rots.cpu(), target_scales.cpu()

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._inst_feat], 'lr': 0.03, "name": "inst_feat"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)
    

    def training_update(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"}
        ]

        # self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init*self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final*self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)


    def update_learning_rate(self, iteration):
        ''' Learning rate scheduling per step '''
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        # All channels except the 3 DC
        for i in range(self._features_dc.shape[1]*self._features_dc.shape[2]):
            l.append('f_dc_{}'.format(i))
        for i in range(self._features_rest.shape[1]*self._features_rest.shape[2]):
            l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity)*0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def reset_unreliable_opacity(self, filter):
        opacities_new = self._opacity.clone()
        opacities_new[filter] = inverse_sigmoid(torch.min(self.get_opacity[filter], torch.ones_like(self.get_opacity[filter])*0.01))

        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def reset_visible_opacity(self, visibility_filter):
        def func(x):
            mean = 0.5
            result = 2*mean * 1/(1 + torch.exp(-10*(x-(mean))))
            return torch.min(x, result)
            # return torch.clip(result, min=None, max=0.99)
        
        def func2(x, mean):
            mean = 0.7
            return 1.2 * 1/(1 + torch.exp(-5*(x-(mean))))
        
        def func3(x, mean):
            return 2. * 1/(1 + torch.exp(-2.*(x))) - 1
        
        def func4(x):
            # return 0.9 * x
            # return torch.relu(1.1*x - 0.1) + 0.01
            return torch.log(x+1.)
        
        opacities_new = self._opacity
        # visible_opacity = self.get_opacity[visibility_filter].detach().cpu().numpy()
        large_gaussians = self.get_scaling.max(dim=1).values > 0.03
        very_large_gaussians = self.get_scaling.max(dim=1).values > 0.07
        mask = torch.logical_and(visibility_filter, large_gaussians)
        # mask = visibility_filter
        # plt.hist(visible_opacity, bins=np.arange(0.,1.0,0.005))
        # plt.show()
        
        # opacities_new[visibility_filter] = inverse_sigmoid(torch.min(self.get_opacity[visibility_filter], torch.ones_like(self.get_opacity[visibility_filter])*0.01))
        # opacities_new[visibility_filter] = inverse_sigmoid(torch.min(self.get_opacity[visibility_filter], func(self.get_opacity[visibility_filter])))
        opacities_new[mask] = inverse_sigmoid(torch.min(self.get_opacity[mask], func4(self.get_opacity[mask])))
        # opacities_new[mask] = inverse_sigmoid(torch.min(self.get_opacity[mask], torch.ones_like(self.get_opacity[mask])*0.01))
        # opacities_new[large_gaussians] = inverse_sigmoid(torch.min(self.get_opacity[large_gaussians], func4(self.get_opacity[large_gaussians])))
        # opacities_new[very_large_gaussians] = inverse_sigmoid(torch.min(self.get_opacity[very_large_gaussians], func4(self.get_opacity[very_large_gaussians])))


        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
    
    def reset_visible_opacity2(self, visibility_filter):
        # like dropout? 
        # or decay opacities of large gaussians
        
        opacities_new = self._opacity
        visible_opacity = self.get_opacity[visibility_filter].detach().cpu().numpy()
        # plt.hist(visible_opacity, bins=np.arange(0.,1.0,0.005))
        # plt.show()
        # print(f"Opacity mean : {np.mean(visible_opacity)}")
        
        # opacities_new[visibility_filter] = inverse_sigmoid(torch.min(self.get_opacity[visibility_filter], torch.ones_like(self.get_opacity[visibility_filter])*0.01))
        # opacities_new[visibility_filter] = inverse_sigmoid(torch.min(self.get_opacity[visibility_filter], func4(self.get_opacity[visibility_filter], np.mean(visible_opacity))))
        
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]
    

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._features_dc = nn.Parameter(torch.tensor(features_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest = nn.Parameter(torch.tensor(features_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

        self.active_sh_degree = self.max_sh_degree

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if "inst_feat" in optimizable_tensors:
            self._inst_feat = optimizable_tensors["inst_feat"]
        if self.inst_grad_accum.numel() == valid_points_mask.shape[0]:
            self.inst_grad_accum = self.inst_grad_accum[valid_points_mask]
            self.inst_grad_denom = self.inst_grad_denom[valid_points_mask]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]

        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.trackable_mask = self.trackable_mask[valid_points_mask]
        if self._obj_id.numel() == valid_points_mask.shape[0]:
            self._obj_id = self._obj_id[valid_points_mask]
            self._obj_votes = self._obj_votes[valid_points_mask]
            if self._sec_id.numel() == valid_points_mask.shape[0]:
                self._sec_id = self._sec_id[valid_points_mask]
                self._sec_votes = self._sec_votes[valid_points_mask]
            if self._free_space_hits.numel() == valid_points_mask.shape[0]:
                self._free_space_hits = self._free_space_hits[valid_points_mask]
        
        try:
            self.keyframe_idx = self.keyframe_idx[valid_points_mask]
        except:
            pass


    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_trackable_mask, new_obj_id=None, new_obj_votes=None, new_sec_id=None, new_sec_votes=None, new_inst_feat=None):
        n_new = new_xyz.shape[0]
        if new_inst_feat is None:
            new_inst_feat = torch.randn((n_new, self.inst_dim), dtype=torch.float32, device="cuda") * 0.05
        d = {"xyz": new_xyz,
        "f_dc": new_features_dc,
        "f_rest": new_features_rest,
        "opacity": new_opacities,
        "scaling" : new_scaling,
        "rotation" : new_rotation,
        "inst_feat": new_inst_feat}

        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz = optimizable_tensors["xyz"]
        self._features_dc = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        if "inst_feat" in optimizable_tensors:
            self._inst_feat = optimizable_tensors["inst_feat"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        if self.inst_grad_accum.numel() == 0:
            self.inst_grad_accum = torch.zeros((self.get_xyz.shape[0], 1), dtype=torch.float32, device="cuda")
            self.inst_grad_denom = torch.zeros((self.get_xyz.shape[0], 1), dtype=torch.float32, device="cuda")
        else:
            self.inst_grad_accum = torch.concat([self.inst_grad_accum, torch.zeros((n_new, 1), dtype=torch.float32, device="cuda")], dim=0)
            self.inst_grad_denom = torch.concat([self.inst_grad_denom, torch.zeros((n_new, 1), dtype=torch.float32, device="cuda")], dim=0)
        
        self.trackable_mask = torch.concat([self.trackable_mask, new_trackable_mask], dim=0)
        if new_obj_id is None:
            new_obj_id = torch.zeros((n_new,), dtype=torch.int32, device="cuda")
        if new_obj_votes is None:
            new_obj_votes = torch.zeros((n_new,), dtype=torch.float32, device="cuda")
        if new_sec_id is None:
            new_sec_id = torch.zeros((n_new,), dtype=torch.int32, device="cuda")
        if new_sec_votes is None:
            new_sec_votes = torch.zeros((n_new,), dtype=torch.float32, device="cuda")
        if self._obj_id.numel() == 0:
            self._obj_id = new_obj_id
            self._obj_votes = new_obj_votes.float()
            self._sec_id = new_sec_id
            self._sec_votes = new_sec_votes.float()
            self._free_space_hits = torch.zeros((n_new,), dtype=torch.int16, device="cuda")
        else:
            self._obj_id = torch.concat([self._obj_id, new_obj_id], dim=0)
            self._obj_votes = torch.concat([self._obj_votes, new_obj_votes.float()], dim=0)
            self._sec_id = torch.concat([self._sec_id, new_sec_id], dim=0)
            self._sec_votes = torch.concat([self._sec_votes, new_sec_votes.float()], dim=0)
            self._free_space_hits = torch.concat(
                [self._free_space_hits, torch.zeros((n_new,), dtype=torch.int16, device="cuda")], dim=0
            )

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        #torch.cuda.empty_cache()
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        if scene_extent != None:
            selected_pts_mask = torch.logical_and(selected_pts_mask,
                                            torch.max(self.get_scaling, dim=1).values > self.percent_dense*scene_extent)

        #torch.cuda.empty_cache()
        stds = self.get_scaling[selected_pts_mask].repeat(N,1)
        means =torch.zeros((stds.size(0), 3),device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N,1,1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N,1) / (0.8*N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N,1)
        new_features_dc = self._features_dc[selected_pts_mask].repeat(N,1,1)
        new_features_rest = self._features_rest[selected_pts_mask].repeat(N,1,1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N,1)
        new_trackable_mask = self.trackable_mask[selected_pts_mask].repeat(N)
        new_obj_id = self._obj_id[selected_pts_mask].repeat(N) if self._obj_id.numel() > 0 else None
        new_obj_votes = self._obj_votes[selected_pts_mask].repeat(N) if self._obj_votes.numel() > 0 else None
        new_sec_id = self._sec_id[selected_pts_mask].repeat(N) if self._sec_id.numel() > 0 else None
        new_sec_votes = self._sec_votes[selected_pts_mask].repeat(N) if self._sec_votes.numel() > 0 else None

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacity, new_scaling, new_rotation, new_trackable_mask, new_obj_id, new_obj_votes, new_sec_id, new_sec_votes)

        prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        #torch.cuda.empty_cache()
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        #torch.cuda.empty_cache()
        if scene_extent != None:
            selected_pts_mask = torch.logical_and(selected_pts_mask,
                                    torch.max(self.get_scaling, dim=1).values <= self.percent_dense*scene_extent)
                                              
        #torch.cuda.empty_cache()
        new_xyz = self._xyz[selected_pts_mask]
        new_features_dc = self._features_dc[selected_pts_mask]
        new_features_rest = self._features_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_trackable_mask = self.trackable_mask[selected_pts_mask]
        new_obj_id = self._obj_id[selected_pts_mask] if self._obj_id.numel() > 0 else None
        new_obj_votes = self._obj_votes[selected_pts_mask] if self._obj_votes.numel() > 0 else None
        new_sec_id = self._sec_id[selected_pts_mask] if self._sec_id.numel() > 0 else None
        new_sec_votes = self._sec_votes[selected_pts_mask] if self._sec_votes.numel() > 0 else None

        self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_opacities, new_scaling, new_rotation, new_trackable_mask, new_obj_id, new_obj_votes, new_sec_id, new_sec_votes)
        #torch.cuda.empty_cache()

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        #torch.cuda.empty_cache()
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        #torch.cuda.empty_cache()
        self.densify_and_clone(grads, max_grad, extent)
        #torch.cuda.empty_cache()
        self.densify_and_split(grads, max_grad, extent)
        #torch.cuda.empty_cache()

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            if extent != None:
                big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
                prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)
            else:
                prune_mask = torch.logical_or(prune_mask, big_points_vs)
        self.prune_points(prune_mask)

    def densify_only(self, max_grad, extent):
        #torch.cuda.empty_cache()
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        # if SLAM mode, extent = None

        #torch.cuda.empty_cache()
        self.densify_and_clone(grads, max_grad, extent)
        #torch.cuda.empty_cache()
        self.densify_and_split(grads, max_grad, extent)
        #torch.cuda.empty_cache()

        torch.cuda.empty_cache()

    def prune_large_and_transparent(self, min_opacity, extent):
        
        #torch.cuda.empty_cache()
        # grads = self.xyz_gradient_accum / self.denom
        # grads[grads.isnan()] = 0.0
        # plt.hist(self.get_scaling.max(dim=1).values.detach().cpu().numpy()) # , bins=np.arange(0.,1.0,0.005)
        # plt.show()
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        
        if extent != None:
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(prune_mask, big_points_ws)
        self.prune_points(prune_mask)
        
    def prune_large_and_transparent2(self, min_opacity, scaling_threshold, visibility_filter):
        # reduce size of large gaussians
        scales_new = self._scaling
        scales = self.get_scaling
        large_gaussians = (scales.max(dim=1).values > scaling_threshold).reshape(-1,1)
        large_gaussians = torch.concat([large_gaussians,large_gaussians,large_gaussians], dim=-1)
        scales_new[large_gaussians] = self.scaling_inverse_activation(scales[large_gaussians] * 0.1)
        optimizable_tensors = self.replace_tensor_to_optimizer(scales_new, "scaling")
        self._scaling = optimizable_tensors["scaling"]
        
        # erase transparent gaussians
        transparent_gaussians = (self.get_opacity[visibility_filter] < min_opacity).squeeze()
        self.prune_points(transparent_gaussians)
        
    # def get_target_gaussians(self, current_iter, N):
    #     target_indices = torch.where(self.keyframe_idx >= current_iter - N)
    #     print(current_iter - N, "\n\n\n")
    #     return  self.get_xyz[target_indices].detach().cpu().numpy(),\
    #             self.get_scaling[target_indices].detach().cpu().numpy(), \
    #             self.get_rotation[target_indices].detach().cpu().numpy()
        
    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1
        
    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    @torch.no_grad()
    def remap_obj_ids(self, remap_dict):
        if not remap_dict or self._obj_id.numel() == 0:
            return
        has_sec = self._sec_id.numel() == self._obj_id.numel()
        for old_id, new_id in remap_dict.items():
            old_i, new_i = int(old_id), int(new_id)
            if old_i == new_i:
                continue
            m = self._obj_id == old_i
            if torch.any(m):
                self._obj_id[m] = new_i
                if new_i == 0:
                    self._obj_votes[m] = 0.0
            if has_sec:
                m2 = self._sec_id == old_i
                if torch.any(m2):
                    self._sec_id[m2] = new_i
                    if new_i == 0:
                        self._sec_votes[m2] = 0.0
        # Merge top-2 slots if remapping collapsed them to the same ID
        if has_sec:
            same_slot = (self._sec_votes > 0.0) & (self._sec_id == self._obj_id)
            if torch.any(same_slot):
                self._obj_votes[same_slot] = torch.clamp(
                    self._obj_votes[same_slot] + self._sec_votes[same_slot], max=30.0
                )
                self._sec_id[same_slot] = 0
                self._sec_votes[same_slot] = 0.0
            # Swap if secondary slot now exceeds primary (e.g. primary was eliminated to 0)
            swap = (self._sec_votes > self._obj_votes) & (self._sec_id > 0)
            if torch.any(swap):
                tmp_id = self._obj_id[swap].clone()
                tmp_v = self._obj_votes[swap].clone()
                self._obj_id[swap] = self._sec_id[swap]
                self._obj_votes[swap] = self._sec_votes[swap]
                self._sec_id[swap] = tmp_id
                self._sec_votes[swap] = tmp_v

    @torch.no_grad()
    def assign_obj_ids_from_keyframe(
        self, viewpoint_cam, inst_mask_np, depth_tol=0.035, max_obj_scale=0.15, subset_mask=None, simple_projection=False
    ):
        """Project 3D Gaussians into a keyframe and fuse 2D instance labels via confidence-weighted Top-2 voting."""
        if self._xyz.shape[0] == 0:
            return 0
        device = self._xyz.device
        H, W = inst_mask_np.shape[:2]
        inst_mask = torch.from_numpy(inst_mask_np).to(device=device, dtype=torch.int32)
        gt_depth = viewpoint_cam.original_depth_image.squeeze(0).to(device=device, dtype=torch.float32)

        if simple_projection:
            depth_tol = 0.08
            max_obj_scale = 0.0
            pix_conf = torch.ones_like(gt_depth)
        else:
            # Multi-ring 2D mask rim attenuation on GPU:
            # deep interior (>=3px from edge): 1.0, mid rim (2-3px): 0.35, outer 1px edge: 0.10.
            m_f = inst_mask.float().unsqueeze(0).unsqueeze(0)
            m_sq = m_f.squeeze(0).squeeze(0)
            max_nb3 = torch.nn.functional.max_pool2d(m_f, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
            min_nb3 = -torch.nn.functional.max_pool2d(-m_f, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
            is_int1 = (max_nb3 == m_sq) & (min_nb3 == m_sq)
            max_nb7 = torch.nn.functional.max_pool2d(m_f, kernel_size=7, stride=1, padding=3).squeeze(0).squeeze(0)
            min_nb7 = -torch.nn.functional.max_pool2d(-m_f, kernel_size=7, stride=1, padding=3).squeeze(0).squeeze(0)
            is_int3 = (max_nb7 == m_sq) & (min_nb7 == m_sq)
            pix_conf = torch.where(
                is_int3,
                torch.ones_like(gt_depth),
                torch.where(is_int1, torch.full_like(gt_depth, 0.35), torch.full_like(gt_depth, 0.10)),
            )

            # 2D depth-discontinuity occlusion silhouette suppression (>4cm jump in 3x3 window -> x0.15)
            d_f = gt_depth.unsqueeze(0).unsqueeze(0)
            d_max = torch.nn.functional.max_pool2d(d_f, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
            d_pos = torch.where(gt_depth > 0.05, gt_depth, torch.full_like(gt_depth, 1e3)).unsqueeze(0).unsqueeze(0)
            d_min = -torch.nn.functional.max_pool2d(-d_pos, kernel_size=3, stride=1, padding=1).squeeze(0).squeeze(0)
            is_depth_edge = (d_max - d_min) > 0.04
            pix_conf = torch.where(is_depth_edge, pix_conf * 0.15, pix_conf)

        wvt = viewpoint_cam.world_view_transform.to(device=device, dtype=torch.float32)
        xyz = self._xyz.detach()
        xyz_cam = xyz @ wvt[:3, :3] + wvt[3, :3]
        z = xyz_cam[:, 2]

        fx = float(viewpoint_cam.fx.item() if torch.is_tensor(viewpoint_cam.fx) else viewpoint_cam.fx)
        fy = float(viewpoint_cam.fy.item() if torch.is_tensor(viewpoint_cam.fy) else viewpoint_cam.fy)
        cx = float(viewpoint_cam.cx.item() if torch.is_tensor(viewpoint_cam.cx) else viewpoint_cam.cx)
        cy = float(viewpoint_cam.cy.item() if torch.is_tensor(viewpoint_cam.cy) else viewpoint_cam.cy)

        z_safe = torch.clamp(z, min=1e-4)
        u = torch.round(fx * (xyz_cam[:, 0] / z_safe) + cx).long()
        v = torch.round(fy * (xyz_cam[:, 1] / z_safe) + cy).long()

        valid = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if subset_mask is not None:
            valid = valid & subset_mask
        if not torch.any(valid):
            return 0

        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        u_v, v_v, z_v = u[idx], v[idx], z[idx]
        d_gt = gt_depth[v_v, u_v]
        d_err = torch.abs(z_v - d_gt)
        depth_ok = (d_gt > 0.05) & (d_err < depth_tol)
        if not torch.any(depth_ok):
            return 0

        idx = idx[depth_ok]
        u_ok = u_v[depth_ok]
        v_ok = v_v[depth_ok]
        obs_id = inst_mask[v_ok, u_ok]
        if simple_projection:
            w_obs = torch.ones_like(d_err[depth_ok])
            scales_ok = None
        else:
            w_obs = pix_conf[v_ok, u_ok] * torch.exp(-d_err[depth_ok] / max(depth_tol, 1e-4))
            # View-angle weighting using each Gaussian's shortest-axis normal to suppress grazing-angle bleed
            scales_ok = self.get_scaling[idx]
            min_axis = torch.argmin(scales_ok, dim=1)
            rots_ok = build_rotation(self.get_rotation[idx])
            n_world = rots_ok[torch.arange(idx.numel(), device=device), :, min_axis]
            n_cam = n_world @ wvt[:3, :3]
            ray_cam = torch.nn.functional.normalize(xyz_cam[idx], dim=-1)
            cos_theta = torch.abs((n_cam * ray_cam).sum(dim=-1))
            w_obs = w_obs * torch.clamp(cos_theta, min=0.15, max=1.0)
        # Slightly lower background vote weight so foreground objects are not suppressed by sparse semantic frames
        w_obs = torch.where(obs_id == 0, w_obs * 0.6, w_obs)

        if max_obj_scale > 0 and scales_ok is not None:
            max_sc = scales_ok.max(dim=1).values
            obs_id = torch.where(max_sc > max_obj_scale, torch.zeros_like(obs_id), obs_id)

        if simple_projection:
            # Classic d072abb GPU Boyer-Moore majority voting (no Top-2 hysteresis, no rim/depth-edge/normal gating)
            cur_id = self._obj_id[idx]
            cur_v = self._obj_votes[idx]
            same = (obs_id == cur_id)
            zero = (cur_v <= 0)
            new_id = torch.where(same | (~zero), cur_id, obs_id)
            new_v = torch.where(same, torch.clamp(cur_v + 1.0, max=30.0), torch.where(zero, torch.ones_like(cur_v), torch.clamp(cur_v - 1.0, min=0.0)))
            self._obj_id[idx] = new_id
            self._obj_votes[idx] = new_v
            return int(idx.numel())

        id1 = self._obj_id[idx]
        v1 = self._obj_votes[idx]
        id2 = self._sec_id[idx]
        v2 = self._sec_votes[idx]

        hit1 = obs_id == id1
        hit2 = (~hit1) & (obs_id == id2)
        miss = (~hit1) & (~hit2)

        # Uninitialized splats immediately take obs_id in slot 1
        empty1 = (v1 <= 1e-6) & (id1 == 0)
        v1 = torch.where(hit1 | empty1, torch.clamp(v1 + w_obs, max=30.0), v1)
        id1 = torch.where(empty1, obs_id, id1)

        # Update slot 2 on hit2 or replace weaker slot 2 on miss
        v2 = torch.where(hit2 & (~empty1), torch.clamp(v2 + w_obs, max=30.0), v2)
        replace2 = miss & (~empty1) & (v2 <= w_obs)
        id2 = torch.where(replace2, obs_id, id2)
        v2 = torch.where(replace2, w_obs, torch.where(miss & (~empty1), torch.clamp(v2 - 0.5 * w_obs, min=0.0), v2))

        # Keep slot 1 >= slot 2
        swap = v2 > v1
        new_id1 = torch.where(swap, id2, id1)
        new_v1 = torch.where(swap, v2, v1)
        new_id2 = torch.where(swap, id1, id2)
        new_v2 = torch.where(swap, v1, v2)

        self._obj_id[idx] = new_id1
        self._obj_votes[idx] = new_v1
        self._sec_id[idx] = new_id2
        self._sec_votes[idx] = new_v2
        return int(idx.numel())

    @torch.no_grad()
    def split_semantic_boundary_gaussians(
        self, entropy_th=0.45, min_votes=2.5, min_scale=0.012, max_split=40000
    ):
        """Semantic -> Geometry coupling: split oversized Gaussians with high cross-view semantic entropy along their major axis."""
        n_curr = self._xyz.shape[0]
        if n_curr == 0 or self._sec_votes.numel() != n_curr:
            return 0, None

        total_v = self._obj_votes + self._sec_votes
        p1 = torch.clamp(self._obj_votes / torch.clamp(total_v, min=1e-6), 1e-5, 1.0 - 1e-5)
        entropy = -(p1 * torch.log(p1) + (1.0 - p1) * torch.log(1.0 - p1))

        scales = self.get_scaling
        max_sc, max_axis = torch.max(scales, dim=1)
        # Only split splats straddling two distinct semantic regions (at least one foreground)
        has_fg = (self._obj_id > 0) | (self._sec_id > 0)
        cand_mask = has_fg & (total_v >= min_votes) & (entropy >= entropy_th) & (max_sc >= min_scale)
        cand_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)
        if cand_idx.numel() == 0:
            return 0, None

        if cand_idx.numel() > max_split:
            score = entropy[cand_idx] * max_sc[cand_idx]
            _, topk = torch.topk(score, k=max_split)
            cand_idx = cand_idx[topk]

        selected_mask = torch.zeros(n_curr, dtype=torch.bool, device=self._xyz.device)
        selected_mask[cand_idx] = True

        # Split each boundary Gaussian into 2 children offset +-0.35 * s_max along its major axis
        rots = build_rotation(self.get_rotation[cand_idx])  # (K, 3, 3)
        k_arange = torch.arange(cand_idx.numel(), device=rots.device)
        major_dir = rots[k_arange, :, max_axis[cand_idx]]  # (K, 3)
        offset = (0.35 * max_sc[cand_idx]).unsqueeze(-1) * major_dir

        base_xyz = self._xyz[cand_idx]
        new_xyz = torch.cat([base_xyz + offset, base_xyz - offset], dim=0)

        # Shrink only the major axis to 0.58x to cleanly separate boundaries without opening holes
        child_sc = scales[cand_idx].clone()
        child_sc[k_arange, max_axis[cand_idx]] *= 0.58
        new_scaling = self.scaling_inverse_activation(child_sc.repeat(2, 1))
        new_rotation = self._rotation[cand_idx].repeat(2, 1)
        new_features_dc = self._features_dc[cand_idx].repeat(2, 1, 1)
        new_features_rest = self._features_rest[cand_idx].repeat(2, 1, 1)
        new_opacity = self._opacity[cand_idx].repeat(2, 1)
        new_trackable_mask = self.trackable_mask[cand_idx].repeat(2)

        n_new = new_xyz.shape[0]
        zeros_i = torch.zeros((n_new,), dtype=torch.int32, device=self._xyz.device)
        zeros_f = torch.zeros((n_new,), dtype=torch.float32, device=self._xyz.device)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_trackable_mask,
            new_obj_id=zeros_i, new_obj_votes=zeros_f,
            new_sec_id=zeros_i.clone(), new_sec_votes=zeros_f.clone(),
        )
        prune_filter = torch.cat([selected_mask, torch.zeros(n_new, dtype=torch.bool, device=self._xyz.device)])
        self.prune_points(prune_filter)

        # Return a boolean mask identifying the newly created child Gaussians (at the tail after pruning)
        n_after = self._xyz.shape[0]
        child_mask = torch.zeros(n_after, dtype=torch.bool, device=self._xyz.device)
        child_mask[n_after - n_new :] = True
        print(
            f"[GaussianModel] Semantic-boundary split: {cand_idx.numel():,} straddling splats -> "
            f"{n_new:,} children (total={n_after:,}).",
            flush=True,
        )
        return int(cand_idx.numel()), child_mask

    def save_ply_with_obj_id(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = self._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        f_rest = self._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        obj_id = (
            self._obj_id.detach().cpu().numpy().astype(np.int32)
            if self._obj_id.numel() == xyz.shape[0]
            else np.zeros((xyz.shape[0],), dtype=np.int32)
        )

        attr_names = self.construct_list_of_attributes()
        dtype_full = [(attribute, 'f4') for attribute in attr_names] + [('obj_id', 'i4')]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        float_attrs = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
        for i, name in enumerate(attr_names):
            elements[name] = float_attrs[:, i]
        elements['obj_id'] = obj_id
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el], text=False).write(path)

    def scale_anisotropy_loss(self, max_needle_ratio=5.0, max_scale_th=0.06):
        """Penalize needle-like spiky Gaussians (s_max / s_mid) and oversized splats while keeping flat surface discs."""
        if self._scaling.numel() == 0:
            return torch.tensor(0.0, device="cuda")
        scales = self.get_scaling
        s_sorted, _ = torch.sort(scales, dim=1)
        s_mid = s_sorted[:, 1]
        s_max = s_sorted[:, 2]
        needle_ratio = s_max / (s_mid + 1e-5)
        loss_needle = torch.relu(needle_ratio - max_needle_ratio).mean()
        loss_size = torch.relu(s_max - max_scale_th).mean()
        return 0.005 * loss_needle + 0.02 * loss_size

    def scale_flatness_loss(self, weight=0.4, min_thick=0.002):
        """2DGS-inspired minimum-axis flatness regularization to align splats onto real surfaces."""
        if self._scaling.numel() == 0:
            return torch.tensor(0.0, device="cuda")
        s_min = torch.min(self.get_scaling, dim=1).values
        return weight * torch.relu(s_min - min_thick).mean()

    @torch.no_grad()
    def accumulate_inst_grad(self):
        """Accumulate per-Gaussian instance-embedding gradient norm for native boundary splitting."""
        if self._inst_feat.grad is None or self.inst_grad_accum.numel() != self._xyz.shape[0]:
            return
        gn = torch.norm(self._inst_feat.grad.detach(), dim=-1, keepdim=True)
        nz = gn.squeeze(-1) > 1e-7
        if torch.any(nz):
            self.inst_grad_accum[nz] += gn[nz]
            self.inst_grad_denom[nz] += 1.0

    @torch.no_grad()
    def split_by_inst_grad(self, grad_quantile=0.93, min_hits=3, min_scale=0.012, max_split=25000):
        """Native semantic-gradient-driven boundary splitting along each Gaussian's principal axis."""
        n = self._xyz.shape[0]
        if n == 0 or self.inst_grad_accum.numel() != n:
            return 0
        hits = self.inst_grad_denom.squeeze(-1)
        scales = self.get_scaling
        max_sc, max_ax = torch.max(scales, dim=1)
        eligible = (hits >= min_hits) & (max_sc >= min_scale)
        if int(eligible.sum().item()) < 50:
            return 0
        avg_g = self.inst_grad_accum.squeeze(-1) / hits.clamp(min=1.0)
        thresh = torch.quantile(avg_g[eligible], grad_quantile)
        sel_mask = eligible & (avg_g >= thresh)
        n_sel = int(sel_mask.sum().item())
        if n_sel == 0:
            return 0
        if n_sel > max_split:
            sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1)
            topk = torch.topk(avg_g[sel_idx], k=max_split).indices
            sel_mask = torch.zeros(n, dtype=torch.bool, device=self._xyz.device)
            sel_mask[sel_idx[topk]] = True
            n_sel = max_split

        rots = build_rotation(self.get_rotation[sel_mask])  # (K, 3, 3)
        ax = max_ax[sel_mask]
        principal_dir = rots[torch.arange(n_sel, device=rots.device), :, ax]  # (K, 3)
        offset = principal_dir * (0.45 * max_sc[sel_mask].unsqueeze(-1))

        base_xyz = self._xyz[sel_mask]
        new_xyz = torch.cat([base_xyz + offset, base_xyz - offset], dim=0)
        new_scaling = self.scaling_inverse_activation(scales[sel_mask].repeat(2, 1) / 1.6)
        new_rotation = self._rotation[sel_mask].repeat(2, 1)
        new_features_dc = self._features_dc[sel_mask].repeat(2, 1, 1)
        new_features_rest = self._features_rest[sel_mask].repeat(2, 1, 1)
        new_opacity = self._opacity[sel_mask].repeat(2, 1)
        new_trackable_mask = self.trackable_mask[sel_mask].repeat(2)
        # Inherit parent's _inst_feat with tiny opposing perturbation so children separate cleanly
        parent_f = self._inst_feat[sel_mask].detach()
        noise = torch.randn_like(parent_f) * 0.02
        new_inst_feat = torch.cat([parent_f + noise, parent_f - noise], dim=0)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest, new_opacity,
            new_scaling, new_rotation, new_trackable_mask, new_inst_feat=new_inst_feat
        )
        prune_filter = torch.cat([sel_mask, torch.zeros(2 * n_sel, dtype=torch.bool, device=self._xyz.device)])
        self.prune_points(prune_filter)
        # Reset accumulated gradient stats after splitting
        self.inst_grad_accum.zero_()
        self.inst_grad_denom.zero_()
        print(f"[GaussianModel][ContrastiveSplit] Split {n_sel:,} high-semantic-grad boundary Gaussians (total={self._xyz.shape[0]:,})", flush=True)
        return n_sel

    @torch.no_grad()
    def carve_dynamic_ghosts(
        self, viewpoint_cam, depth_margin=0.14, surface_tol=0.07, min_hits=3, opacity_decay=0.35
    ):
        """Online free-space visibility carving: suppress and prune ghost Gaussians left behind by moved/removed dynamic objects."""
        n = self._xyz.shape[0]
        if n == 0 or self._free_space_hits.numel() != n:
            return 0
        device = self._xyz.device
        gt_depth = viewpoint_cam.original_depth_image.squeeze(0).to(device=device, dtype=torch.float32)
        H, W = gt_depth.shape[:2]

        wvt = viewpoint_cam.world_view_transform.to(device=device, dtype=torch.float32)
        xyz_cam = self._xyz.detach() @ wvt[:3, :3] + wvt[3, :3]
        z = xyz_cam[:, 2]

        fx = float(viewpoint_cam.fx.item() if torch.is_tensor(viewpoint_cam.fx) else viewpoint_cam.fx)
        fy = float(viewpoint_cam.fy.item() if torch.is_tensor(viewpoint_cam.fy) else viewpoint_cam.fy)
        cx = float(viewpoint_cam.cx.item() if torch.is_tensor(viewpoint_cam.cx) else viewpoint_cam.cx)
        cy = float(viewpoint_cam.cy.item() if torch.is_tensor(viewpoint_cam.cy) else viewpoint_cam.cy)

        z_safe = torch.clamp(z, min=1e-4)
        u = torch.round(fx * (xyz_cam[:, 0] / z_safe) + cx).long()
        v = torch.round(fy * (xyz_cam[:, 1] / z_safe) + cy).long()

        # Keep a 6px border margin to avoid edge depth artifacts
        valid = (z > 0.20) & (u >= 6) & (u < W - 6) & (v >= 6) & (v < H - 6)
        if not torch.any(valid):
            return 0

        idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        d_gt = gt_depth[v[idx], u[idx]]
        # Use local 5x5 min depth so foreground depth discontinuity edges never carve adjacent valid splats
        d_min = -torch.nn.functional.max_pool2d(
            -gt_depth.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2
        ).squeeze(0).squeeze(0)
        d_safe = d_min[v[idx], u[idx]]
        d_ok = (d_gt > 0.25) & (d_safe > 0.25)
        if hasattr(viewpoint_cam, "static_mask"):
            sm = viewpoint_cam.static_mask.squeeze(0).to(device=device, dtype=torch.float32)
            if sm.shape == gt_depth.shape:
                d_ok = d_ok & (sm[v[idx], u[idx]] > 0.5)
        if not torch.any(d_ok):
            return 0

        idx = idx[d_ok]
        z_ok = z[idx]
        d_ok_gt = d_gt[d_ok]
        d_ok_safe = d_safe[d_ok]

        on_surface = torch.abs(z_ok - d_ok_gt) <= surface_tol
        in_free_space = z_ok < (d_ok_safe - depth_margin)
        if torch.any(on_surface):
            self._free_space_hits[idx[on_surface]] = 0
        if torch.any(in_free_space):
            fs_idx = idx[in_free_space]
            self._free_space_hits[fs_idx] = torch.clamp(self._free_space_hits[fs_idx] + 1, max=20)

        ghost_mask = self._free_space_hits >= min_hits
        if not torch.any(ghost_mask):
            return 0
        op_lin = self.get_opacity.squeeze(-1)
        decayed = torch.clamp(op_lin[ghost_mask] * opacity_decay, min=1e-4, max=0.9999)
        self._opacity.data[ghost_mask, 0] = inverse_sigmoid(decayed)
        prune_mask = ghost_mask & (self.get_opacity.squeeze(-1) < 0.04)
        n_pruned = int(prune_mask.sum().item())
        if n_pruned > 0:
            self.prune_points(prune_mask)
        return n_pruned

    @torch.no_grad()
    def prune_floaters(self, min_opacity=0.02, max_scale=0.12, max_needle_ratio=10.0, min_needle_scale=0.015):
        """Remove transparent, oversized, and needle-like spiky floaters."""
        if self._xyz.shape[0] == 0:
            return 0
        n_before = self._xyz.shape[0]
        scales = self.get_scaling
        s_sorted, _ = torch.sort(scales, dim=1)
        s_mid = s_sorted[:, 1]
        s_max = s_sorted[:, 2]
        needle = (s_max > min_needle_scale) & ((s_max / (s_mid + 1e-6)) > max_needle_ratio)
        too_big = s_max > max_scale
        too_trans = (self.get_opacity < min_opacity).squeeze(-1)
        prune_mask = too_trans | too_big | needle
        if torch.any(prune_mask):
            self.prune_points(prune_mask)
        return n_before - self._xyz.shape[0]

    @torch.no_grad()
    def refine_obj_ids_bilateral_knn(self, k=7, sigma_p=0.025, sigma_c=0.12, agree_th=0.78, hole_th=0.65):
        """Geometry -> Semantics coupling: edge-preserving bilateral k-NN that fills surface holes without absorbing small objects."""
        from scipy.spatial import cKDTree

        n = self._xyz.shape[0]
        if n < k or self._obj_id.numel() != n:
            return
        xyz = self._xyz.detach().cpu().numpy().astype(np.float32)
        oid = self._obj_id.detach().cpu().numpy().astype(np.int32)
        v1 = self._obj_votes.detach().cpu().numpy().astype(np.float32)
        v2 = (
            self._sec_votes.detach().cpu().numpy().astype(np.float32)
            if self._sec_votes.numel() == n
            else np.zeros(n, dtype=np.float32)
        )
        # Per-splat semantic confidence in [0.1, 1.0]
        conf = np.clip(v1 / np.maximum(v1 + v2, 1e-4), 0.1, 1.0).astype(np.float32)
        # DC RGB color in [0, 1]
        sh_c0 = 0.28209479177387814
        rgb = np.clip(self._features_dc.detach().squeeze(1).cpu().numpy() * sh_c0 + 0.5, 0.0, 1.0).astype(np.float32)
        # Shortest-axis unit normals in world frame
        rots = build_rotation(self.get_rotation)
        min_axis = torch.argmin(self._scaling.detach(), dim=1)
        normals = rots[torch.arange(n, device=rots.device), :, min_axis].detach().cpu().numpy().astype(np.float32)

        tree = cKDTree(xyz)
        new_oid = oid.copy()
        n_smoothed = 0
        n_filled = 0
        inv_2sp2 = 1.0 / (2.0 * sigma_p * sigma_p)
        inv_2sc2 = 1.0 / (2.0 * sigma_c * sigma_c)
        chunk = 200000

        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            dists, nn = tree.query(xyz[s:e], k=k, workers=-1)  # (C, k)
            nbr_ids = oid[nn]  # (C, k)
            # Bilateral affinity: spatial * color * normal alignment * neighbor semantic confidence
            w_p = np.exp(-(dists * dists) * inv_2sp2)
            dc = rgb[nn] - rgb[s:e, None, :]
            w_c = np.exp(-np.sum(dc * dc, axis=-1) * inv_2sc2)
            ndot = np.abs(np.sum(normals[nn] * normals[s:e, None, :], axis=-1))
            w_n = np.clip(ndot, 0.0, 1.0) ** 2
            w = (w_p * w_c * w_n * conf[nn]).astype(np.float32)
            w[:, 0] = 0.0  # Exclude self from neighbor vote

            w_sum = np.sum(w, axis=1) + 1e-8
            eq = nbr_ids[:, :, None] == nbr_ids[:, None, :]  # (C, k, k)
            slot_w = np.sum(eq * w[:, None, :], axis=2)  # (C, k)
            best_slot = np.argmax(slot_w, axis=1)
            row_idx = np.arange(e - s)
            cand_id = nbr_ids[row_idx, best_slot]
            cand_ratio = slot_w[row_idx, best_slot] / w_sum

            cur_id = oid[s:e]
            cur_v1 = v1[s:e]
            cur_conf = conf[s:e]
            # 1) Hole filling for unassigned/low-vote background splats surrounded by coherent same-surface foreground
            fill_mask = (cur_id == 0) & (cur_v1 < 1.0) & (cand_id > 0) & (cand_ratio >= hole_th) & (w_sum > 0.25)
            # 2) Edge-preserving denoising ONLY for uncertain/isolated splats (never absorb confident small objects)
            is_uncertain = (cur_v1 < 2.5) | (cur_conf < 0.72)
            denoise_mask = is_uncertain & (cand_id != cur_id) & (cand_ratio >= agree_th) & (w_sum > 0.30) & (~fill_mask)

            out_chunk = cur_id.copy()
            out_chunk[fill_mask] = cand_id[fill_mask]
            out_chunk[denoise_mask] = cand_id[denoise_mask]
            new_oid[s:e] = out_chunk
            n_filled += int(fill_mask.sum())
            n_smoothed += int(denoise_mask.sum())

        if n_smoothed > 0 or n_filled > 0:
            self._obj_id = torch.from_numpy(new_oid).to(device=self._xyz.device, dtype=torch.int32)
        print(
            f"[GaussianModel] Bilateral k-NN (k={k}): denoised {n_smoothed:,} uncertain splats, filled {n_filled:,} surface holes.",
            flush=True,
        )

    @torch.no_grad()
    def smooth_obj_ids_knn(self, k=7, min_agree=5):
        """Lightweight 3D k-NN majority smoothing among Gaussians to remove isolated salt-and-pepper noise without bleeding."""
        from scipy.spatial import cKDTree

        if self._xyz.shape[0] < k or self._obj_id.numel() != self._xyz.shape[0]:
            return
        xyz = self._xyz.detach().cpu().numpy().astype(np.float32)
        oid = self._obj_id.detach().cpu().numpy().astype(np.int32)

        tree = cKDTree(xyz)
        _, nn = tree.query(xyz, k=k, workers=-1)
        nbr_ids = oid[nn]  # (N, k)

        # Fast mode check via sorting along neighbor axis
        nbr_sorted = np.sort(nbr_ids, axis=1)
        # Candidate majority is the median element (since min_agree > k/2)
        cand = nbr_sorted[:, k // 2]
        agree = (nbr_ids == cand[:, None]).sum(axis=1)
        update = (agree >= min_agree) & (cand != oid)
        n_changed = int(update.sum())
        if n_changed > 0:
            oid[update] = cand[update]
            self._obj_id = torch.from_numpy(oid).to(device=self._xyz.device, dtype=torch.int32)
        print(f"[GaussianModel] k-NN (k={k}, agree>={min_agree}) smoothed {n_changed:,} isolated splats.", flush=True)
