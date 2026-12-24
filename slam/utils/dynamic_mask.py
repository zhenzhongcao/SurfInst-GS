"""Dual-cue online dynamic mask generator for GS_ICP_SLAM.

Cue 1 (Semantic Prior):
    FP16 LRASPP-MobileNetV3-Large (~1.9 ms/frame on RTX 5090D) segments
    intrinsically dynamic classes (person, animals) from frame 0, preventing
    dynamic agents from dragging G-ICP tracking or spawning map Gaussians.

Cue 2 (Asymmetric Geometric Intrusion):
    Reprojects the current depth frame into a recent reference frame (t - lag)
    using the Pass-1 pose estimate and detects foreground moving intruders
    (z_curr < z_ref_min - margin) — catching arbitrary open-set moving objects
    such as flying balloons, carried boxes, or pushed chairs without semantic
    class assumptions, while never masking newly revealed static background.
"""

from collections import deque
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.segmentation import (
    lraspp_mobilenet_v3_large,
    LRASPP_MobileNet_V3_Large_Weights,
)


DYNAMIC_CLASS_IDS = (3, 8, 10, 12, 13, 15, 17)  # bird, cat, cow, dog, horse, person, sheep
PERSON_CLASS_ID = 15


class DynamicMasker:
    def __init__(
        self,
        H: int,
        W: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        person_prob_th: float = 0.18,
        sem_dilate_px: int = 23,
        geom_margin_m: float = 0.10,
        geom_dilate_px: int = 17,
        ref_lag_frames: int = 8,
    ):
        self.H = int(H)
        self.W = int(W)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.person_prob_th = float(person_prob_th)
        self.geom_margin_m = float(geom_margin_m)
        self.ref_lag_frames = int(ref_lag_frames)

        self.sem_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (sem_dilate_px, sem_dilate_px)
        )
        self.geom_open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.geom_dilate_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (geom_dilate_px, geom_dilate_px)
        )

        weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
        self.model = lraspp_mobilenet_v3_large(weights=weights).eval().cuda().half()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float16).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float16).view(1, 3, 1, 1)

        self.ds = 2
        v, u = torch.meshgrid(
            torch.arange(0, self.H, self.ds, device="cuda", dtype=torch.float32),
            torch.arange(0, self.W, self.ds, device="cuda", dtype=torch.float32),
            indexing="ij",
        )
        self.x_norm = (u - self.cx) / self.fx
        self.y_norm = (v - self.cy) / self.fy

        self.ref_buf = deque(maxlen=max(self.ref_lag_frames + 2, 8))
        self._frame_count = 0

        with torch.no_grad():
            dummy = torch.zeros((1, 3, self.H, self.W), device="cuda", dtype=torch.float16)
            _ = self.model(dummy)["out"]
        torch.cuda.synchronize()
        print("[DynamicMasker] Initialized FP16 LRASPP-MobileNetV3 + Geometric Intruder Filter.", flush=True)

    @torch.no_grad()
    def compute_semantic_static_mask(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """Return (H, W) float32 static mask (1.0=static, 0.0=semantic dynamic prior)."""
        x = torch.from_numpy(rgb_uint8).cuda(non_blocking=True).permute(2, 0, 1).unsqueeze(0).half() / 255.0
        x = (x - self.mean) / self.std
        logits = self.model(x)["out"]
        probs = torch.softmax(logits.float(), dim=1)[0]
        pred_cls = logits.argmax(dim=1)[0]

        dyn = probs[PERSON_CLASS_ID] > self.person_prob_th
        for cid in DYNAMIC_CLASS_IDS:
            if cid != PERSON_CLASS_ID:
                dyn = dyn | (pred_cls == cid)

        dyn_np = dyn.to(torch.uint8).cpu().numpy()
        if dyn_np.any():
            dyn_np = cv2.dilate(dyn_np, self.sem_kernel, iterations=1)
        return (1.0 - dyn_np.astype(np.float32))

    @torch.no_grad()
    def compute_geometric_static_mask(
        self,
        depth_m: np.ndarray,
        c2w_curr: np.ndarray,
        sem_static_mask: np.ndarray,
    ) -> np.ndarray:
        """Detect open-set foreground moving intruders via asymmetric depth consistency against frame t-lag."""
        if len(self.ref_buf) < self.ref_lag_frames:
            return np.ones((self.H, self.W), dtype=np.float32)

        ref_depth, ref_c2w, ref_static = self.ref_buf[0]
        T_ref_curr = np.linalg.inv(ref_c2w) @ c2w_curr
        R_rc = torch.from_numpy(T_ref_curr[:3, :3]).cuda().float()
        t_rc = torch.from_numpy(T_ref_curr[:3, 3]).cuda().float()

        d_curr = torch.from_numpy(depth_m[:: self.ds, :: self.ds]).cuda().float()
        sem_ds = torch.from_numpy(sem_static_mask[:: self.ds, :: self.ds] > 0.5).cuda()
        valid = (d_curr > 0.25) & (d_curr < 5.5) & sem_ds

        if int(valid.sum().item()) < 200:
            return np.ones((self.H, self.W), dtype=np.float32)

        X_c = self.x_norm * d_curr
        Y_c = self.y_norm * d_curr
        Z_c = d_curr
        pts_c = torch.stack([X_c, Y_c, Z_c], dim=-1)
        pts_r = pts_c @ R_rc.T + t_rc

        z_r = pts_r[..., 2]
        z_safe = torch.clamp(z_r, min=1e-4)
        u_r = torch.round(self.fx * (pts_r[..., 0] / z_safe) + self.cx).long()
        v_r = torch.round(self.fy * (pts_r[..., 1] / z_safe) + self.cy).long()

        in_fov = valid & (z_r > 0.25) & (u_r >= 6) & (u_r < self.W - 6) & (v_r >= 6) & (v_r < self.H - 6)
        if not torch.any(in_fov):
            return np.ones((self.H, self.W), dtype=np.float32)

        ref_valid_depth = torch.where(ref_depth > 0.25, ref_depth, torch.full_like(ref_depth, 100.0))
        ref_d_min = -F.max_pool2d(
            -ref_valid_depth.unsqueeze(0).unsqueeze(0), kernel_size=7, stride=1, padding=3
        ).squeeze(0).squeeze(0)

        u_clamp = torch.clamp(u_r, 0, self.W - 1)
        v_clamp = torch.clamp(v_r, 0, self.H - 1)
        d_ref_s = ref_depth[v_clamp, u_clamp]
        d_ref_min_s = ref_d_min[v_clamp, u_clamp]
        ref_ok = (d_ref_s > 0.25) & (d_ref_min_s > 0.25) & (d_ref_min_s < 50.0) & ref_static[v_clamp, u_clamp]

        intruder = in_fov & ref_ok & (z_r < (d_ref_min_s - self.geom_margin_m))
        intruder_np = intruder.to(torch.uint8).cpu().numpy()

        if intruder_np.sum() < 40:
            return np.ones((self.H, self.W), dtype=np.float32)

        intruder_np = cv2.morphologyEx(intruder_np, cv2.MORPH_OPEN, self.geom_open_kernel)
        if intruder_np.sum() < 30:
            return np.ones((self.H, self.W), dtype=np.float32)

        intruder_full = cv2.resize(intruder_np, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
        intruder_full = cv2.dilate(intruder_full, self.geom_dilate_kernel, iterations=1)

        sem_valid_cnt = max(int(((depth_m > 0.25) & (sem_static_mask > 0.5)).sum()), 1)
        if float(intruder_full.sum()) / float(sem_valid_cnt) > 0.45:
            return np.ones((self.H, self.W), dtype=np.float32)

        return (1.0 - intruder_full.astype(np.float32))

    def push_reference(self, depth_m: np.ndarray, c2w: np.ndarray, static_mask: np.ndarray):
        self._frame_count += 1
        d_gpu = torch.from_numpy(depth_m.astype(np.float32)).cuda(non_blocking=True)
        m_gpu = torch.from_numpy(static_mask > 0.5).cuda(non_blocking=True)
        self.ref_buf.append((d_gpu, c2w.copy(), m_gpu))


class StaticVisualOdometry:
    """Fast (~1.2 ms) static-masked LK optical-flow + PnP-RANSAC visual prior.

    Eliminates planar sliding drift (e.g., flat walls in Bonn) and dynamic
    occlusion shocks (e.g., TUM walking_xyz) when fused with map-to-frame G-ICP.
    """

    def __init__(self, H: int, W: int, fx: float, fy: float, cx: float, cy: float, depth_trunc: float = 5.0):
        self.H = int(H)
        self.W = int(W)
        self.fx = float(fx)
        self.fy = float(fy)
        self.cx = float(cx)
        self.cy = float(cy)
        self.depth_trunc = float(depth_trunc)
        self.K = np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.erode_k = np.ones((7, 7), np.uint8)
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
        # Long-horizon anchor (prevents frame-to-frame drift) + previous frame fallback
        self.anc = None
        self.prev = None

    def _extract(self, gray: np.ndarray, depth_m: np.ndarray, static_mask: np.ndarray, c2w: np.ndarray):
        mask = ((depth_m > 0.25) & (depth_m <= self.depth_trunc) & (static_mask > 0.5)).astype(np.uint8) * 255
        mask = cv2.erode(mask, self.erode_k)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=350, qualityLevel=0.01, minDistance=10, mask=mask)
        if pts is None or len(pts) < 20:
            return None
        uv = pts.reshape(-1, 2)
        u = np.round(uv[:, 0]).astype(int)
        v = np.round(uv[:, 1]).astype(int)
        z = depth_m[v, u]
        ok = (z > 0.25) & (z <= self.depth_trunc)
        if ok.sum() < 20:
            return None
        uv, z = uv[ok], z[ok]
        x = (uv[:, 0] - self.cx) / self.fx * z
        y = (uv[:, 1] - self.cy) / self.fy * z
        pts_c = np.stack([x, y, z], axis=-1)
        pts_w = (c2w[:3, :3] @ pts_c.T).T + c2w[:3, 3]
        return (gray, uv.reshape(-1, 1, 2).astype(np.float32), pts_w.astype(np.float64), c2w.copy())

    def _track_from(self, ref, gray: np.ndarray, static_mask: np.ndarray, init_c2w: np.ndarray):
        if ref is None:
            return None, 0
        ref_gray, ref_pts2d, ref_pts3d_w, _ = ref
        p1, st, _ = cv2.calcOpticalFlowPyrLK(ref_gray, gray, ref_pts2d, None, **self.lk_params)
        if p1 is None:
            return None, 0
        p0_b, st_b, _ = cv2.calcOpticalFlowPyrLK(gray, ref_gray, p1, None, **self.lk_params)
        if p0_b is None:
            return None, 0
        fb_err = np.linalg.norm(p0_b.reshape(-1, 2) - ref_pts2d.reshape(-1, 2), axis=1)
        uv1 = p1.reshape(-1, 2)
        in_b = (
            (st.ravel() == 1)
            & (st_b.ravel() == 1)
            & (fb_err < 1.5)
            & (uv1[:, 0] >= 4)
            & (uv1[:, 0] < self.W - 4)
            & (uv1[:, 1] >= 4)
            & (uv1[:, 1] < self.H - 4)
        )
        if in_b.sum() < 15:
            return None, 0
        u1 = np.round(uv1[in_b, 0]).astype(int)
        v1 = np.round(uv1[in_b, 1]).astype(int)
        idx_ok = np.where(in_b)[0][static_mask[v1, u1] > 0.5]
        if len(idx_ok) < 12:
            return None, 0
        w2c_init = np.linalg.inv(init_c2w)
        rvec0, _ = cv2.Rodrigues(w2c_init[:3, :3])
        tvec0 = w2c_init[:3, 3].reshape(3, 1)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            ref_pts3d_w[idx_ok],
            uv1[idx_ok],
            self.K,
            None,
            rvec=rvec0,
            tvec=tvec0,
            useExtrinsicGuess=True,
            iterationsCount=120,
            reprojectionError=2.2,
            confidence=0.995,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inl is None or len(inl) < 12:
            return None, 0
        inl = inl.ravel()
        _, rvec, tvec = cv2.solvePnP(
            ref_pts3d_w[idx_ok][inl],
            uv1[idx_ok][inl],
            self.K,
            None,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        R_w2c, _ = cv2.Rodrigues(rvec)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = tvec.ravel()
        cand = np.linalg.inv(w2c)
        if np.linalg.norm(cand[:3, 3] - init_c2w[:3, 3]) > 0.15:
            return None, 0
        return cand, int(len(inl))

    def init_first(self, rgb_uint8: np.ndarray, depth_m: np.ndarray, static_mask: np.ndarray, c2w: np.ndarray):
        gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
        feat = self._extract(gray, depth_m, static_mask, c2w)
        self.anc = feat
        self.prev = feat

    def estimate(self, rgb_uint8: np.ndarray, static_mask: np.ndarray, init_c2w: np.ndarray):
        """Return (pose_c2w_or_None, n_inliers, from_anchor_bool)."""
        gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
        pose, n_inl = self._track_from(self.anc, gray, static_mask, init_c2w)
        if pose is not None and n_inl >= 35:
            return pose, n_inl, True
        pose_p, n_inl_p = self._track_from(self.prev, gray, static_mask, init_c2w)
        if pose_p is not None and n_inl_p >= 20:
            return pose_p, n_inl_p, False
        return pose, n_inl, (pose is not None)

    def update(self, rgb_uint8: np.ndarray, depth_m: np.ndarray, static_mask: np.ndarray, final_c2w: np.ndarray, n_anc_inl: int):
        gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
        feat = self._extract(gray, depth_m, static_mask, final_c2w)
        if feat is not None:
            self.prev = feat
            need_anc = self.anc is None or n_anc_inl < 75
            if not need_anc:
                dt_anc = float(np.linalg.norm(final_c2w[:3, 3] - self.anc[3][:3, 3]))
                dR = self.anc[3][:3, :3].T @ final_c2w[:3, :3]
                drot_anc = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))))
                if dt_anc > 0.18 or drot_anc > 10.0:
                    need_anc = True
            if need_anc:
                self.anc = feat

