"""Differentiable Contrastive Instance Field (ProtoNCE) for Online 3DGS SLAM.

Maintains a quasi-orthogonal unit-sphere prototype bank on S^{D-1} for globally
consistent instance IDs (including background id=0), computes boundary-focused
contrastive cross-entropy on 1/4-resolution rendered instance feature maps, and
performs single-pass matrix-multiply instance readout for all 3D Gaussians.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class InstancePrototypeBank:
    def __init__(self, dim: int = 12, device: str = "cuda"):
        self.dim = int(dim)
        self.device = device
        self.protos = {}  # int obj_id -> (D,) unit torch.Tensor on device
        self.remap_lut = {}  # old_id -> root new_id
        # Always reserve prototype 0 for background
        self._register_id(0)

    def _resolve_id(self, oid: int) -> int:
        cur = int(oid)
        visited = set()
        while cur in self.remap_lut and cur not in visited:
            visited.add(cur)
            cur = self.remap_lut[cur]
        return cur

    @torch.no_grad()
    def _register_id(self, oid: int) -> torch.Tensor:
        oid = self._resolve_id(oid)
        if oid in self.protos:
            return self.protos[oid]
        if len(self.protos) == 0:
            v = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
            v[0] = 1.0
            self.protos[oid] = v
            return v
        # Farthest-point sampling on S^{D-1} from 48 random unit candidates
        existing = torch.stack(list(self.protos.values()), dim=0)  # (K, D)
        cands = F.normalize(torch.randn(48, self.dim, device=self.device), dim=-1)
        max_sim = (cands @ existing.T).abs().max(dim=1).values
        best_idx = int(torch.argmin(max_sim).item())
        self.protos[oid] = cands[best_idx]
        return self.protos[oid]

    @torch.no_grad()
    def apply_remap(self, remap_dict):
        if not remap_dict:
            return
        for old_k, new_k in remap_dict.items():
            o, n = int(old_k), int(new_k)
            if o != n and o > 0 and n > 0:
                self.remap_lut[o] = n
        # Path-compress and remove obsolete prototypes
        for k in list(self.remap_lut.keys()):
            self.remap_lut[k] = self._resolve_id(k)
        for old_id in list(self.protos.keys()):
            if old_id == 0:
                continue
            root = self._resolve_id(old_id)
            if root != old_id:
                if root not in self.protos:
                    self.protos[root] = self.protos[old_id]
                del self.protos[old_id]

    def _resolve_mask_np(self, inst_mask_np: np.ndarray) -> np.ndarray:
        if not self.remap_lut:
            return inst_mask_np
        out = inst_mask_np.copy()
        uniq = np.unique(out)
        for u in uniq:
            ui = int(u)
            if ui > 0:
                r = self._resolve_id(ui)
                if r != ui:
                    out[out == ui] = r
        return out

    def compute_loss(
        self,
        feat_map: torch.Tensor,
        inst_mask_np: np.ndarray,
        depth_valid_mask: torch.Tensor = None,
        num_samples: int = 1024,
        temp: float = 0.12,
    ) -> torch.Tensor:
        """Compute Dense 100%-pixel Prototype Alignment (L1 + Cosine, 3x weighted on boundaries)
        + Boundary-Focused ProtoNCE loss on rendered (D, H, W) unit-sphere feature map.
        """
        D, H, W = feat_map.shape
        mask_res = self._resolve_mask_np(inst_mask_np)
        if mask_res.shape[0] != H or mask_res.shape[1] != W:
            mask_ds = cv2.resize(mask_res.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
        else:
            mask_ds = mask_res.astype(np.int32)

        mask_t = torch.from_numpy(mask_ds).to(device=self.device, dtype=torch.int64)
        valid = torch.ones((H, W), dtype=torch.bool, device=self.device)
        if depth_valid_mask is not None:
            dv = depth_valid_mask.squeeze()
            if dv.shape[0] != H or dv.shape[1] != W:
                dv = F.interpolate(dv.float()[None, None], size=(H, W), mode="nearest").squeeze() > 0.5
            valid = valid & dv.bool()

        uniq_ids = [int(x) for x in torch.unique(mask_t[valid]).tolist()]
        if len(uniq_ids) < 2:
            return torch.tensor(0.0, device=self.device)
        for uid in uniq_ids:
            self._register_id(uid)

        # Build lookup table: obj_id -> prototype vector (D,)
        max_id = max(max(self.protos.keys()), int(mask_t.max().item())) + 1
        proto_lut = torch.zeros((max_id, D), dtype=torch.float32, device=self.device)
        for oid, pv in self.protos.items():
            if oid < max_id:
                proto_lut[oid] = pv

        # Detect 4-neighbor instance boundary pixels (dilated 1px) for 3x boundary weighting
        bnd = torch.zeros((H, W), dtype=torch.bool, device=self.device)
        bnd[1:, :] |= mask_t[1:, :] != mask_t[:-1, :]
        bnd[:-1, :] |= mask_t[:-1, :] != mask_t[1:, :]
        bnd[:, 1:] |= mask_t[:, 1:] != mask_t[:, :-1]
        bnd[:, :-1] |= mask_t[:, :-1] != mask_t[:, 1:]
        bnd = F.max_pool2d(bnd.float()[None, None], kernel_size=3, stride=1, padding=1).squeeze() > 0.5
        bnd = bnd & valid

        # 1) Dense 100%-pixel prototype alignment loss (covers every single visible Gaussian!)
        feat_hwc = feat_map.permute(1, 2, 0)  # (H, W, D)
        target_hwc = proto_lut[mask_t]  # (H, W, D)
        pix_w = torch.where(bnd, 3.0, 1.0) * valid.float()
        w_sum = pix_w.sum().clamp(min=1.0)

        l1_map = (feat_hwc - target_hwc).abs().mean(dim=-1)
        cos_map = 1.0 - (F.normalize(feat_hwc, dim=-1, eps=1e-6) * target_hwc).sum(dim=-1)
        loss_dense = ((l1_map + 0.5 * cos_map) * pix_w).sum() / w_sum

        # 2) Boundary-focused ProtoNCE contrastive loss against active frame prototypes
        bnd_idx = torch.nonzero(bnd.reshape(-1), as_tuple=False).squeeze(-1)
        if len(bnd_idx) > 16:
            n_b = min(len(bnd_idx), num_samples)
            sel = bnd_idx[torch.randperm(len(bnd_idx), device=self.device)[:n_b]]
            e_b = F.normalize(feat_hwc.reshape(-1, D)[sel], dim=-1, eps=1e-6)
            lbl_b = mask_t.reshape(-1)[sel]
            frame_ids = sorted(set([0] + uniq_ids))
            P_fr = torch.stack([self.protos[oid] for oid in frame_ids], dim=0)
            col_lut = torch.zeros(max_id, dtype=torch.long, device=self.device)
            for ci, oid in enumerate(frame_ids):
                col_lut[oid] = ci
            loss_nce = F.cross_entropy((e_b @ P_fr.T) / temp, col_lut[lbl_b])
            return loss_dense + 0.15 * loss_nce
        return loss_dense

    @torch.no_grad()
    def assign_gaussians(self, inst_feat: torch.Tensor, min_cos: float = 0.55, valid_ids=None) -> torch.Tensor:
        """Assign each 3D Gaussian to its nearest active prototype on S^{D-1} via single matmul."""
        n = inst_feat.shape[0]
        if n == 0 or len(self.protos) <= 1:
            return torch.zeros((n,), dtype=torch.int32, device=self.device)
        if valid_ids is not None:
            valid_set = set(int(x) for x in valid_ids) | {0}
            all_ids = sorted(oid for oid in self.protos.keys() if oid in valid_set)
        else:
            all_ids = sorted(self.protos.keys())
        if len(all_ids) <= 1:
            return torch.zeros((n,), dtype=torch.int32, device=self.device)
        id_tensor = torch.tensor(all_ids, dtype=torch.int32, device=self.device)
        P_all = torch.stack([self.protos[oid] for oid in all_ids], dim=0)  # (K, D)

        out = torch.zeros((n,), dtype=torch.int32, device=self.device)
        chunk = 200000
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            f = F.normalize(inst_feat[s:e].detach(), dim=-1, eps=1e-6)
            sims = f @ P_all.T  # (C, K)
            best_val, best_col = sims.max(dim=-1)
            assigned = id_tensor[best_col]
            assigned[best_val < min_cos] = 0
            out[s:e] = assigned
        return out

    @torch.no_grad()
    def lift_closed_form_from_keyframes(
        self,
        gaussians,
        cam_by_kf: dict,
        mask_by_kf: dict,
        pipe,
        render_fn,
        valid_ids=None,
        depth_tol: float = 0.045,
        bg_weight: float = 0.35,
        diff_blend: float = 0.25,
    ) -> torch.Tensor:
        """Exact closed-form visibility-weighted posterior lifting over all K active prototypes
        using 3DGS rendered depth, fused with the online differentiable contrastive field `_inst_feat`.
        Eliminates 12-d prototype superposition interference and returns exact per-Gaussian obj_id.
        """
        n = gaussians._xyz.shape[0]
        if n == 0 or len(mask_by_kf) == 0:
            return torch.zeros((n,), dtype=torch.int32, device=self.device)

        device = self.device
        xyz = gaussians._xyz.detach()
        from utils.general_utils import build_rotation
        rots = build_rotation(gaussians.get_rotation.detach())
        min_ax = torch.argmin(gaussians._scaling.detach(), dim=1)
        normals = rots[torch.arange(n, device=device), :, min_ax]

        # Ensure every valid finalized ID is registered before building active ID list
        if valid_ids is not None:
            for vid in valid_ids:
                if int(vid) >= 0:
                    self._register_id(int(vid))
            valid_set = set(self._resolve_id(int(x)) for x in valid_ids) | {0}
            all_ids = sorted(oid for oid in self.protos.keys() if oid in valid_set)
        else:
            all_ids = sorted(self.protos.keys())
        if len(all_ids) <= 1:
            return torch.zeros((n,), dtype=torch.int32, device=device)

        K = len(all_ids)
        id_tensor = torch.tensor(all_ids, dtype=torch.int32, device=device)
        max_id = max(all_ids) + 1
        id_to_col = torch.zeros(max_id, dtype=torch.long, device=device)  # unknown IDs map to col 0 (bg)
        for ci, oid in enumerate(all_ids):
            id_to_col[oid] = ci

        # Exact visibility-weighted posterior accumulator (N, K) in float16 (~140MB for 1.2M x 60)
        post = torch.zeros((n, K), dtype=torch.float16, device=device)
        bg_zero = torch.zeros(3, dtype=torch.float32, device=device)

        for kf_id, inst_mask_np in mask_by_kf.items():
            cam = cam_by_kf.get(kf_id)
            if cam is None:
                continue
            gt_depth = cam.original_depth_image.squeeze(0).to(device=device, dtype=torch.float32)
            H, W = gt_depth.shape[:2]

            mask_res = self._resolve_mask_np(inst_mask_np)
            if mask_res.shape[0] != H or mask_res.shape[1] != W:
                mask_ds = cv2.resize(mask_res.astype(np.int32), (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                mask_ds = mask_res.astype(np.int32)
            mask_t = torch.from_numpy(mask_ds).to(device=device, dtype=torch.long)
            mask_t = torch.where((mask_t >= 0) & (mask_t < max_id), mask_t, torch.zeros_like(mask_t))

            # Soft rim + depth-discontinuity attenuation (prevents cross-depth edge bleed)
            d_max_loc = F.max_pool2d(gt_depth[None, None], kernel_size=3, stride=1, padding=1).squeeze()
            d_pos = torch.where(gt_depth > 0.05, gt_depth, torch.full_like(gt_depth, 1e3))
            d_min_loc = -F.max_pool2d(-d_pos[None, None], kernel_size=3, stride=1, padding=1).squeeze()
            depth_edge = (d_max_loc - d_min_loc) > 0.05

            wvt = cam.world_view_transform.to(device=device, dtype=torch.float32)
            xyz_cam = xyz @ wvt[:3, :3] + wvt[3, :3]
            z = xyz_cam[:, 2]

            fx = float(cam.fx.item() if torch.is_tensor(cam.fx) else cam.fx)
            fy = float(cam.fy.item() if torch.is_tensor(cam.fy) else cam.fy)
            cx = float(cam.cx.item() if torch.is_tensor(cam.cx) else cam.cx)
            cy = float(cam.cy.item() if torch.is_tensor(cam.cy) else cam.cy)

            z_safe = torch.clamp(z, min=1e-4)
            u = torch.round(fx * (xyz_cam[:, 0] / z_safe) + cx).long()
            v = torch.round(fy * (xyz_cam[:, 1] / z_safe) + cy).long()
            valid = (z > 0.10) & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
            if not torch.any(valid):
                continue

            idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            u_v, v_v = u[idx], v[idx]
            d_gt = gt_depth[v_v, u_v]
            vis = (d_gt > 0.10) & (torch.abs(z[idx] - d_gt) <= depth_tol)
            if not torch.any(vis):
                continue

            idx = idx[vis]
            u_v, v_v = u_v[vis], v_v[vis]
            col = id_to_col[mask_t[v_v, u_v]]
            edge_w = torch.where(depth_edge[v_v, u_v], 0.15, 1.0)

            cam_c = cam.camera_center.to(device=device, dtype=torch.float32).reshape(1, 3)
            view_dir = F.normalize(cam_c - xyz[idx], dim=-1, eps=1e-6)
            cos_n = torch.abs((normals[idx] * view_dir).sum(dim=-1)).clamp(min=0.15)
            w = (torch.where(col > 0, 1.0, bg_weight) * cos_n * edge_w).to(torch.float16)
            # Skip zero-weight entries (e.g. bg_weight == 0.0)
            if bg_weight <= 0.0:
                fg_m = col > 0
                if not torch.any(fg_m):
                    continue
                idx = idx[fg_m]
                col = col[fg_m]
                w = w[fg_m]

            # Exact scatter-add into (N, K) posterior
            flat_idx = idx * K + col
            post.view(-1).index_add_(0, flat_idx, w)

        # Fuse normalized closed-form posterior with online differentiable contrastive field similarity
        P_all = torch.stack([self.protos[oid] for oid in all_ids], dim=0)  # (K, D)
        out = torch.zeros((n,), dtype=torch.int32, device=device)
        e_clean = torch.zeros((n, self.dim), dtype=torch.float32, device=device)
        chunk = 200000
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            p_cf = post[s:e].float()
            w_tot = p_cf.sum(dim=-1, keepdim=True)
            has_cf = w_tot.squeeze(-1) >= 0.8
            p_cf_norm = p_cf / w_tot.clamp(min=1e-6)

            f_diff = F.normalize(gaussians._inst_feat[s:e].detach(), dim=-1, eps=1e-6)
            s_diff = F.softmax((f_diff @ P_all.T) / 0.12, dim=-1)

            fused = torch.where(has_cf.unsqueeze(-1), p_cf_norm + diff_blend * s_diff, s_diff)
            best_val, best_col = fused.max(dim=-1)
            assigned = id_tensor[best_col]
            # Unobserved Gaussians stay background unless differentiable field is very confident
            assigned[(~has_cf) & (best_val < 0.85)] = 0
            out[s:e] = assigned
            e_clean[s:e] = P_all[best_col]

        gaussians._inst_feat.data.copy_(e_clean)
        return out

    def save(self, path: str):
        torch.save(
            {
                "dim": self.dim,
                "protos": {k: v.detach().cpu() for k, v in self.protos.items()},
                "remap_lut": dict(self.remap_lut),
            },
            path,
        )
