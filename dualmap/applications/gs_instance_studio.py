"""Interactive Instance-Level 3DGS Studio (Query, Segmentation, Editing).

Phase 1 MVP Studio powered by Viser (real-time WebGL 3D Gaussian Splatting) + MobileCLIP:
  - View Modes:
      * RGB (real 3DGS appearance)
      * Instance Segmentation (distinct per-instance colors)
      * Query Highlight (highlight queried object, dim background)
      * Similarity Heatmap (turbo colormap from MobileCLIP cosine similarity)
  - Open-Vocabulary Text Query:
      * Type any text prompt (e.g. "sofa", "lamp", "chair", "table") -> Top-K ranked instances
  - Real-Time Instance-Level Editing:
      * 3D Transform Gizmo (drag to translate / rotate any object in 3D)
      * Scale slider (updates position & Gaussian scales)
      * Recolor (RGB tint / override)
      * Hide / Show, Duplicate, Delete
      * Undo & Reset
      * Export Edited 3DGS PLY (bakes all transforms/colors/deletions into scene_edited.ply)
"""

import argparse
import copy
import os
import pickle
import time
from dataclasses import dataclass, field

import matplotlib
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
import viser
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float32)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply wxyz quaternions q1 (4,) or (N,4) with q2 (N,4)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    ).astype(np.float32)
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)


def build_covariances(scales: np.ndarray, quats_wxyz: np.ndarray) -> np.ndarray:
    """Build (N, 3, 3) 3DGS covariance matrices from linear scales and wxyz quats."""
    R = quat_wxyz_to_rotmat(quats_wxyz)
    M = R * scales[:, None, :]
    return np.matmul(M, np.swapaxes(M, 1, 2)).astype(np.float32)


@dataclass
class ObjectSplatState:
    obj_id: int
    uid: str
    class_name: str
    clip_ft: np.ndarray
    seg_color: np.ndarray  # (3,) float32 in [0, 1]
    centroid0: np.ndarray  # (3,) float32 original centroid
    # Local Gaussian arrays (relative to centroid0)
    xyz_local: np.ndarray  # (M, 3) float32
    raw_scale: np.ndarray  # (M, 3) float32 (log scale)
    raw_rot: np.ndarray  # (M, 4) float32 (wxyz)
    raw_opacity: np.ndarray  # (M,) float32 (logit)
    rgb_orig: np.ndarray  # (M, 3) float32 in [0, 1]
    rgb_curr: np.ndarray  # (M, 3) float32 in [0, 1]
    covariances: np.ndarray  # (M, 3, 3) float32
    opacities: np.ndarray  # (M, 1) float32 in [0, 1]
    # Live transform / edit state
    position: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    wxyz: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    scale: float = 1.0
    visible: bool = True
    deleted: bool = False
    has_visual_ft: bool = True
    online_clip_ft: np.ndarray | None = None
    handle: object = None


class GSInstanceStudio:
    def __init__(
        self,
        data_dir: str,
        port: int = 8080,
        min_opacity: float = 0.05,
        max_scale: float = 0.12,
        max_needle_ratio: float = 8.0,
        clip_model_name: str = "MobileCLIP-S2",
        clip_pretrained: str = "datacompdr",
        no_clip: bool = False,
    ):
        self.data_dir = data_dir
        self.port = port
        self.min_opacity = min_opacity
        self.max_scale = max_scale
        self.max_needle_ratio = max_needle_ratio
        self.cmap = matplotlib.colormaps.get_cmap("turbo")

        self.objects: dict[int, ObjectSplatState] = {}
        self.patches: dict[int, ObjectSplatState] = {}
        self.bg_state: ObjectSplatState | None = None
        self.interior_pt: np.ndarray = np.zeros(3, dtype=np.float32)
        self.next_obj_id: int = 1
        self.selected_obj_id: int | None = None
        self.view_mode: str = "RGB"
        self.hide_ceiling_z: float | None = None
        self.last_similarities: dict[int, float] = {}
        self.last_top_ids: list[int] = []
        self.undo_stack: list[dict] = []
        self.syncing_ui: bool = False

        self._load_scene()
        self.clip_model = None
        self.clip_tokenizer = None
        self.online_clip_model = None
        self.online_clip_tokenizer = None
        self.lama_model = None
        _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _default_lama = os.path.join(_repo_root, "model", "big-lama.pt")
        self.lama_path = os.environ.get(
            "SURFINST_LAMA_PATH",
            _default_lama if os.path.isfile(_default_lama) else "/home/czl/Code/DualMap/model/big-lama.pt",
        )
        self._did_native_refine = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        local_dir = ""
        online_model_name = "MobileCLIP-S2"
        online_pretrained = "datacompdr"
        meta_path = os.path.join(self.data_dir, "clip_meta.json")
        if os.path.exists(meta_path):
            import json
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            clip_model_name = meta.get("model_name", clip_model_name)
            clip_pretrained = meta.get("pretrained", clip_pretrained)
            local_dir = meta.get("local_dir", "")
            online_model_name = meta.get("online_model_name", online_model_name)
            online_pretrained = meta.get("online_pretrained", online_pretrained)
        if not no_clip:
            self._init_clip(
                clip_model_name,
                clip_pretrained,
                local_dir,
                online_model_name=online_model_name,
                online_pretrained=online_pretrained,
            )

    def _init_clip(
        self,
        model_name: str,
        pretrained: str,
        local_dir: str = "",
        online_model_name: str = "MobileCLIP-S2",
        online_pretrained: str = "datacompdr",
    ) -> None:
        self.is_siglip = "siglip" in f"{model_name} {local_dir}".lower()
        # Cross-machine auto-discovery: explicit local_dir -> SURFINST_SIGLIP_DIR -> repo/model/<model_name> -> HF Hub
        resolved_local = local_dir if (local_dir and os.path.isdir(local_dir)) else ""
        if not resolved_local and self.is_siglip:
            _repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            for cand in (
                os.environ.get("SURFINST_SIGLIP_DIR", ""),
                os.path.join(_repo_root, "model", model_name),
                os.path.join(_repo_root, "model", "ViT-SO400M-14-SigLIP2-378"),
            ):
                if cand and os.path.isdir(cand):
                    resolved_local = cand
                    break

        if resolved_local:
            spec = f"local-dir:{os.path.abspath(resolved_local)}"
            print(f"[Studio] Loading CLIP model {spec} on {self.device}...")
            model, _, _ = open_clip.create_model_and_transforms(spec)
            self.clip_model = model.to(self.device).eval()
            self.clip_tokenizer = open_clip.get_tokenizer(spec)
        elif os.path.isfile(pretrained) and pretrained.endswith(".pt"):
            import clip as openai_clip
            print(f"[Studio] Loading OpenAI CLIP checkpoint {pretrained} on {self.device}...")
            model, _ = openai_clip.load(pretrained, device=self.device, jit=False)
            self.clip_model = model.eval()
            self.clip_tokenizer = openai_clip.tokenize
        else:
            if pretrained == "local" or (isinstance(pretrained, str) and pretrained.startswith("hf-hub:")):
                hf_spec = pretrained if (isinstance(pretrained, str) and pretrained.startswith("hf-hub:")) else f"hf-hub:timm/{model_name}"
                print(f"[Studio] Local CLIP dir not found ({local_dir!r}); auto-loading {hf_spec} on {self.device}...")
                model, _, _ = open_clip.create_model_and_transforms(hf_spec)
                self.clip_model = model.to(self.device).eval()
                self.clip_tokenizer = open_clip.get_tokenizer(hf_spec)
            else:
                print(f"[Studio] Loading CLIP model {model_name} ({pretrained}) on {self.device}...")
                model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
                self.clip_model = model.to(self.device).eval()
                self.clip_tokenizer = open_clip.get_tokenizer(model_name)
        # Load lightweight online masked-crop encoder for Dual-Space Z-Score retrieval
        # (suppresses context-crop background leakage on small wall/edge fragments).
        has_online_fts = any(st.online_clip_ft is not None for st in self.objects.values())
        if self.is_siglip and has_online_fts:
            print(f"[Studio] Loading online encoder {online_model_name} ({online_pretrained}) for Dual-Space retrieval...")
            m_on, _, _ = open_clip.create_model_and_transforms(online_model_name, pretrained=online_pretrained)
            self.online_clip_model = m_on.to(self.device).eval()
            self.online_clip_tokenizer = open_clip.get_tokenizer(online_model_name)
        print("[Studio] CLIP ready.")

    def _load_scene(self) -> None:
        ply_path = os.path.join(self.data_dir, "scene_instances.ply")
        pkl_path = os.path.join(self.data_dir, "instances.pkl")
        print(f"[Studio] Loading {ply_path} ...")
        ply = PlyData.read(ply_path)
        v = ply["vertex"].data

        xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
        f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
        rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
        raw_op = np.asarray(v["opacity"], dtype=np.float32)
        op = sigmoid(raw_op)
        raw_sc = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
        sc = np.exp(raw_sc).astype(np.float32)
        rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
        rot = rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)
        obj_ids = np.asarray(v["obj_id"], dtype=np.int32)

        sc_sorted = np.sort(sc, axis=1)
        needle_ratio = sc_sorted[:, 2] / np.maximum(sc_sorted[:, 1], 1e-6)
        keep = op >= self.min_opacity
        if self.max_scale > 0:
            keep &= sc_sorted[:, 2] <= self.max_scale
        if self.max_needle_ratio > 0:
            keep &= ~((sc_sorted[:, 2] > 0.015) & (needle_ratio > self.max_needle_ratio))
        print(
            f"[Studio] Keeping {int(keep.sum()):,}/{len(xyz):,} Gaussians "
            f"(opacity>={self.min_opacity}, max_scale<={self.max_scale}, needle<={self.max_needle_ratio})."
        )
        xyz, rgb, raw_op, op, raw_sc, sc, rot, obj_ids = (
            xyz[keep],
            rgb[keep],
            raw_op[keep],
            op[keep],
            raw_sc[keep],
            sc[keep],
            rot[keep],
            obj_ids[keep],
        )
        covs = build_covariances(sc, rot)

        # Resolve room-interior reference point from trajectory cameras (or scene median)
        traj_path = os.path.join(self.data_dir, "traj_est.npy")
        if os.path.isfile(traj_path):
            try:
                traj = np.load(traj_path)
                if traj.ndim == 3 and traj.shape[1:] == (4, 4) and len(traj) > 0:
                    self.interior_pt = traj[:, :3, 3].mean(axis=0).astype(np.float32)
                else:
                    self.interior_pt = np.median(xyz, axis=0).astype(np.float32)
            except Exception:
                self.interior_pt = np.median(xyz, axis=0).astype(np.float32)
        else:
            self.interior_pt = np.median(xyz, axis=0).astype(np.float32)

        with open(pkl_path, "rb") as f:
            inst_list = pickle.load(f)

        # Background (obj_id == 0)
        bg_mask = obj_ids == 0
        self.bg_state = ObjectSplatState(
            obj_id=0,
            uid="background",
            class_name="background",
            clip_ft=np.zeros(512, dtype=np.float32),
            seg_color=np.array([0.55, 0.55, 0.58], dtype=np.float32),
            centroid0=np.zeros(3, dtype=np.float32),
            xyz_local=xyz[bg_mask],
            raw_scale=raw_sc[bg_mask],
            raw_rot=rot[bg_mask],
            raw_opacity=raw_op[bg_mask],
            rgb_orig=rgb[bg_mask],
            rgb_curr=rgb[bg_mask].copy(),
            covariances=covs[bg_mask],
            opacities=op[bg_mask, None],
            position=np.zeros(3, dtype=np.float32),
        )

        max_oid = 0
        for inst in inst_list:
            oid = int(inst["obj_id"])
            max_oid = max(max_oid, oid)
            m = obj_ids == oid
            if not np.any(m):
                continue
            pts_o = xyz[m]
            c0 = pts_o.mean(axis=0).astype(np.float32)
            # Use pure dual-view visual embedding when available so cross-instance text retrieval
            # is 100% same-modality (avoids per-instance VLM text-weight modality-gap bias).
            f_kf = inst.get("view_kf_ctx")
            f_gs = inst.get("view_gs_ctx")
            has_vis_ft = True
            if f_kf is not None and f_gs is not None:
                q_ft = 0.50 * np.asarray(f_kf, dtype=np.float32) + 0.50 * np.asarray(f_gs, dtype=np.float32)
                q_ft = q_ft / max(float(np.linalg.norm(q_ft)), 1e-8)
            elif f_kf is not None:
                q_ft = np.asarray(f_kf, dtype=np.float32)
            elif f_gs is not None:
                q_ft = np.asarray(f_gs, dtype=np.float32)
            else:
                q_ft = np.asarray(inst["clip_ft"], dtype=np.float32)
                # No dual-view visual embedding (e.g., tiny < min_gs text-only fallback in SigLIP2)
                has_vis_ft = False
            on_ft = (
                np.asarray(inst["online_clip_ft"], dtype=np.float32)
                if "online_clip_ft" in inst and inst["online_clip_ft"] is not None
                else None
            )
            self.objects[oid] = ObjectSplatState(
                obj_id=oid,
                uid=str(inst["uid"]),
                class_name=str(inst["class_name"]),
                clip_ft=q_ft.astype(np.float32),
                seg_color=np.asarray(inst["color"], dtype=np.float32),
                centroid0=c0,
                xyz_local=(pts_o - c0).astype(np.float32),
                raw_scale=raw_sc[m],
                raw_rot=rot[m],
                raw_opacity=raw_op[m],
                rgb_orig=rgb[m],
                rgb_curr=rgb[m].copy(),
                covariances=covs[m],
                opacities=op[m, None],
                position=c0.copy(),
                has_visual_ft=has_vis_ft,
                online_clip_ft=on_ft,
            )

        self.next_obj_id = max_oid + 1
        print(f"[Studio] Loaded background ({len(self.bg_state.xyz_local):,} splats) + {len(self.objects)} objects.")

    def _snapshot_state(self) -> dict:
        snap = {"objects": {}, "patch_ids": list(self.patches.keys())}
        for oid, st in self.objects.items():
            snap["objects"][oid] = {
                "position": st.position.copy(),
                "wxyz": st.wxyz.copy(),
                "scale": float(st.scale),
                "visible": bool(st.visible),
                "deleted": bool(st.deleted),
                "rgb_curr": st.rgb_curr.copy(),
            }
        return snap

    def _get_lama_model(self):
        if self.lama_model is not None:
            return self.lama_model
        if not os.path.exists(self.lama_path):
            print(f"[Studio] LaMa weights not found at {self.lama_path}; using geometric IDW patcher.")
            return None
        print(f"[Studio] Loading LaMa neural inpainter from {self.lama_path} on {self.device} ...")
        self.lama_model = torch.jit.load(self.lama_path, map_location=self.device).eval()
        print("[Studio] LaMa ready.")
        return self.lama_model

    @staticmethod
    def _build_plane_frame(n_vec: np.ndarray):
        n = np.asarray(n_vec, dtype=np.float32)
        n = n / max(float(np.linalg.norm(n)), 1e-8)
        world_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(n, world_z))) < 0.90:
            u = np.cross(world_z, n)
            u = u / max(float(np.linalg.norm(u)), 1e-8)
            v = np.cross(n, u)
            v = v / max(float(np.linalg.norm(v)), 1e-8)
        else:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            u = ref - float(np.dot(ref, n)) * n
            u = u / max(float(np.linalg.norm(u)), 1e-8)
            v = np.cross(n, u)
            v = v / max(float(np.linalg.norm(v)), 1e-8)
        return u.astype(np.float32), v.astype(np.float32), n.astype(np.float32)

    @staticmethod
    def _normal_to_quat_wxyz(n_vec: np.ndarray) -> np.ndarray:
        n = np.asarray(n_vec, dtype=np.float32)
        n = n / max(float(np.linalg.norm(n)), 1e-8)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        dot = float(np.clip(np.dot(z_axis, n), -1.0, 1.0))
        if dot > 0.999999:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        if dot < -0.999999:
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        cross = np.cross(z_axis, n)
        q = np.array([1.0 + dot, cross[0], cross[1], cross[2]], dtype=np.float32)
        return (q / max(float(np.linalg.norm(q)), 1e-8)).astype(np.float32)

    @staticmethod
    def _fit_plane_svd(pts: np.ndarray, ref_normal: np.ndarray | None = None):
        p0 = pts.mean(axis=0).astype(np.float32)
        _, _, vt = np.linalg.svd(pts - p0[None, :], full_matrices=False)
        n = vt[-1].astype(np.float32)
        n = n / max(float(np.linalg.norm(n)), 1e-8)
        if ref_normal is not None and float(np.dot(n, ref_normal)) < 0.0:
            n = -n
        return n, p0

    def _detect_support_plane_3d(self, st: ObjectSplatState, pts_w: np.ndarray):
        """Detect arbitrary 3D supporting plane (floor, wall, ceiling, tabletop) for an object."""
        p_min = np.percentile(pts_w, 2, axis=0).astype(np.float32)
        p_max = np.percentile(pts_w, 98, axis=0).astype(np.float32)
        p_center = 0.5 * (p_min + p_max)
        ext = np.maximum(p_max - p_min, 0.02)
        shell_pad = np.clip(0.55 * ext + 0.38, 0.45, 0.95).astype(np.float32)

        supp_xyz_list, supp_rgb_list, supp_op_list = [], [], []

        def collect_shell(xyz_arr: np.ndarray, rgb_arr: np.ndarray, op_arr: np.ndarray):
            if len(xyz_arr) == 0:
                return
            m = (
                (xyz_arr[:, 0] >= p_min[0] - shell_pad[0]) & (xyz_arr[:, 0] <= p_max[0] + shell_pad[0])
                & (xyz_arr[:, 1] >= p_min[1] - shell_pad[1]) & (xyz_arr[:, 1] <= p_max[1] + shell_pad[1])
                & (xyz_arr[:, 2] >= p_min[2] - shell_pad[2]) & (xyz_arr[:, 2] <= p_max[2] + shell_pad[2])
            )
            if np.any(m):
                supp_xyz_list.append(xyz_arr[m])
                supp_rgb_list.append(rgb_arr[m])
                supp_op_list.append(op_arr[m].reshape(-1))

        collect_shell(self.bg_state.xyz_local, self.bg_state.rgb_curr, self.bg_state.opacities)
        for oid, ost in self.objects.items():
            if oid == st.obj_id or ost.deleted or not ost.visible or len(ost.xyz_local) == 0:
                continue
            if np.linalg.norm(ost.position - p_center) > 4.5:
                continue
            R_o = quat_wxyz_to_rotmat(ost.wxyz)
            o_xyz = (ost.xyz_local * float(ost.scale)) @ R_o.T + ost.position
            collect_shell(o_xyz, ost.rgb_curr, ost.opacities)

        if not supp_xyz_list:
            return None
        supp_xyz = np.concatenate(supp_xyz_list, axis=0)
        supp_rgb = np.concatenate(supp_rgb_list, axis=0)
        supp_op = np.concatenate(supp_op_list, axis=0)
        if len(supp_xyz) < 30:
            return None

        in_obj_box = (
            (supp_xyz[:, 0] >= p_min[0] - 0.02) & (supp_xyz[:, 0] <= p_max[0] + 0.02)
            & (supp_xyz[:, 1] >= p_min[1] - 0.02) & (supp_xyz[:, 1] <= p_max[1] + 0.02)
            & (supp_xyz[:, 2] >= p_min[2] - 0.02) & (supp_xyz[:, 2] <= p_max[2] + 0.02)
        )
        shell_pts = supp_xyz[~in_obj_box] if int((~in_obj_box).sum()) >= 40 else supp_xyz

        rng = np.random.default_rng(42)
        pts_ransac = shell_pts[rng.choice(len(shell_pts), size=6000, replace=False)] if len(shell_pts) > 6000 else shell_pts
        candidates = []

        def add_cand(n_c: np.ndarray, p0_c: np.ndarray):
            n_c = n_c / max(float(np.linalg.norm(n_c)), 1e-8)
            for n_e, p0_e in candidates:
                if abs(float(np.dot(n_c, n_e))) > 0.97 and abs(float(np.dot(p0_c - p0_e, n_e))) < 0.06:
                    return
            candidates.append((n_c.astype(np.float32), p0_c.astype(np.float32)))

        rem = pts_ransac.copy()
        for _ in range(4):
            if len(rem) < 35:
                break
            tri = rng.integers(0, len(rem), size=(240, 3))
            p1, p2, p3 = rem[tri[:, 0]], rem[tri[:, 1]], rem[tri[:, 2]]
            normals = np.cross(p2 - p1, p3 - p1)
            norms = np.linalg.norm(normals, axis=1)
            ok = norms > 1e-4
            if not np.any(ok):
                break
            normals = normals[ok] / norms[ok, None]
            p1 = p1[ok]
            d_vals = -np.sum(normals * p1, axis=1)
            probe = rem if len(rem) <= 2000 else rem[rng.choice(len(rem), size=2000, replace=False)]
            counts = (np.abs(normals @ probe.T + d_vals[:, None]) < 0.032).sum(axis=1)
            bi = int(np.argmax(counts))
            if int(counts[bi]) < 20:
                break
            nb, db = normals[bi], float(d_vals[bi])
            inl = np.abs(rem @ nb + db) < 0.032
            if int(inl.sum()) < 25:
                break
            nr, p0r = self._fit_plane_svd(rem[inl], ref_normal=nb)
            add_cand(nr, p0r)
            rem = rem[np.abs((rem - p0r[None, :]) @ nr) >= 0.055]

        # Explicit horizontal candidate under object base
        z_obj_min = float(p_min[2])
        hm = (shell_pts[:, 2] >= z_obj_min - 0.24) & (shell_pts[:, 2] <= z_obj_min + 0.14)
        if int(hm.sum()) >= 25:
            h_pts = shell_pts[hm]
            z_med = float(np.percentile(h_pts[:, 2], 35))
            hi = np.abs(h_pts[:, 2] - z_med) < 0.045
            if int(hi.sum()) >= 20:
                nh, p0h = self._fit_plane_svd(h_pts[hi], ref_normal=np.array([0.0, 0.0, 1.0], dtype=np.float32))
                if abs(float(nh[2])) > 0.80:
                    add_cand(nh, p0h)

        # Explicit thin-object PCA candidate
        obj_mean = pts_w.mean(axis=0).astype(np.float32)
        _, sv, vt = np.linalg.svd(pts_w - obj_mean[None, :], full_matrices=False)
        std = sv / max(np.sqrt(len(pts_w)), 1.0)
        if std[2] < 0.08 and (std[2] / max(std[1], 1e-4)) < 0.25:
            npca = vt[2].astype(np.float32)
            near = np.abs((shell_pts - obj_mean[None, :]) @ npca) < 0.065
            if int(near.sum()) >= 25:
                np_r, p0_r = self._fit_plane_svd(shell_pts[near], ref_normal=npca)
                add_cand(np_r, p0_r)

        best_score = -1e9
        best_res = None
        for n_raw, p0_raw in candidates:
            inl_s = np.abs((shell_pts - p0_raw[None, :]) @ n_raw) < 0.035
            if int(inl_s.sum()) < 25:
                continue
            n_k, p0_k = self._fit_plane_svd(shell_pts[inl_s], ref_normal=n_raw)
            signed_int = float(np.dot(self.interior_pt - p0_k, n_k))
            signed_obj = float(np.dot(p_center - p0_k, n_k))
            if abs(signed_int) > 0.08:
                if signed_int < 0.0:
                    n_k = -n_k
            elif abs(signed_obj) > 0.04 and signed_obj < 0.0:
                n_k = -n_k

            w_obj = (pts_w - p0_k[None, :]) @ n_k
            w_min = float(np.percentile(w_obj, 2))
            w_max = float(np.percentile(w_obj, 98))
            behind_frac = float(np.mean(w_obj < -0.065))
            is_horiz_up = float(n_k[2]) > 0.85
            max_gap = 0.30 if is_horiz_up else 0.18
            contact_gap = abs(w_min)
            if behind_frac > 0.25 or w_min < -0.10 or contact_gap > max_gap:
                continue

            contact_frac = float(np.mean((w_obj >= -0.05) & (w_obj <= (0.22 if is_horiz_up else 0.14))))
            is_flush = ((w_max - w_min) < 0.22) and (contact_gap < 0.065)

            u_k, v_k, _ = self._build_plane_frame(n_k)
            rel_o = pts_w - p0_k[None, :]
            u_o, v_o = rel_o @ u_k, rel_o @ v_k
            u0_o, u1_o = float(np.percentile(u_o, 2)), float(np.percentile(u_o, 98))
            v0_o, v1_o = float(np.percentile(v_o, 2)), float(np.percentile(v_o, 98))
            plane_pts = shell_pts[np.abs((shell_pts - p0_k[None, :]) @ n_k) < 0.045]
            if len(plane_pts) < 25:
                continue
            rel_p = plane_pts - p0_k[None, :]
            u_p, v_p = rel_p @ u_k, rel_p @ v_k
            rw = 0.60
            iv = (v_p >= v0_o - 0.12) & (v_p <= v1_o + 0.12)
            iu = (u_p >= u0_o - 0.12) & (u_p <= u1_o + 0.12)
            ring_cov = 0.25 * (
                int(np.sum(iv & (u_p >= u0_o - rw) & (u_p < u0_o - 0.02)) >= 10)
                + int(np.sum(iv & (u_p > u1_o + 0.02) & (u_p <= u1_o + rw)) >= 10)
                + int(np.sum(iu & (v_p >= v0_o - rw) & (v_p < v0_o - 0.02)) >= 10)
                + int(np.sum(iu & (v_p > v1_o + 0.02) & (v_p <= v1_o + rw)) >= 10)
            )
            gap_sigma = 0.16 if is_horiz_up else 0.08
            s_gap = float(np.exp(-((contact_gap / gap_sigma) ** 2)))
            s_contact = min(1.0, contact_frac / 0.30)
            s_flush = 0.65 if is_flush else 0.0
            s_inlier = min(1.0, len(plane_pts) / max(0.18 * len(shell_pts), 120.0))
            s_gravity = 0.65 if (is_horiz_up and not is_flush) else 0.0
            s_contact_hi = float(np.clip((contact_frac - 0.40) / 0.30, 0.0, 1.0))
            score = 1.1 * s_gap + 0.6 * s_contact + 1.2 * s_contact_hi + s_flush + 0.9 * ring_cov + 0.8 * s_inlier + s_gravity - 2.0 * behind_frac
            if score > best_score:
                best_score = score
                best_res = (n_k, p0_k, supp_xyz, supp_rgb, supp_op)

        return best_res

    def _create_lama_hole_patch(self, st: ObjectSplatState, use_original_pose: bool = True) -> ObjectSplatState | None:
        """Scheme 3 (LaMa Neural Inpainting): arbitrary-plane ortho support map -> big-lama -> 3DGS discs."""
        import cv2
        from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, label

        lama = self._get_lama_model()
        if lama is None:
            return self._create_base_hole_patch(st, use_original_pose=use_original_pose)
        if self.bg_state is None or len(st.xyz_local) < 10:
            return None

        if use_original_pose:
            pts_w = st.xyz_local + st.centroid0[None, :]
        else:
            R_obj = quat_wxyz_to_rotmat(st.wxyz)
            pts_w = (st.xyz_local * float(st.scale)) @ R_obj.T + st.position

        det = self._detect_support_plane_3d(st, pts_w)
        if det is None:
            return self._create_base_hole_patch(st, use_original_pose=use_original_pose)
        n_vec, p0, supp_xyz, supp_rgb, supp_op = det
        u_vec, v_vec, n_vec = self._build_plane_frame(n_vec)

        rel_obj = pts_w - p0[None, :]
        u_obj, v_obj = rel_obj @ u_vec, rel_obj @ v_vec
        umin, vmin = float(np.percentile(u_obj, 2)), float(np.percentile(v_obj, 2))
        umax, vmax = float(np.percentile(u_obj, 98)), float(np.percentile(v_obj, 98))

        rel_s = supp_xyz - p0[None, :]
        u_s, v_s, w_s = rel_s @ u_vec, rel_s @ v_vec, rel_s @ n_vec

        margin = 0.80
        span_u = (umax - umin) + 2.0 * margin
        span_v = (vmax - vmin) + 2.0 * margin
        px_size = max(0.005, max(span_u, span_v) / 504.0)
        W = max(64, min(512, int(np.ceil(span_u / px_size / 8.0)) * 8))
        H = max(64, min(512, int(np.ceil(span_v / px_size / 8.0)) * 8))
        cu0 = 0.5 * (umin + umax) - 0.5 * W * px_size
        cv0 = 0.5 * (vmin + vmax) - 0.5 * H * px_size

        o_iu = np.clip(((u_obj - cu0) / px_size).astype(np.int32), 0, W - 1)
        o_iv = np.clip(((v_obj - cv0) / px_size).astype(np.int32), 0, H - 1)
        occ_obj = np.zeros((H, W), dtype=bool)
        occ_obj[o_iv, o_iu] = True
        occ_obj_solid = binary_fill_holes(binary_dilation(occ_obj, iterations=2))

        s_iu = np.floor((u_s - cu0) / px_size).astype(np.int32)
        s_iv = np.floor((v_s - cv0) / px_size).astype(np.int32)
        in_img = (s_iu >= 0) & (s_iu < W) & (s_iv >= 0) & (s_iv < H) & (w_s >= -0.25) & (w_s <= 0.14)
        in_obj = np.zeros(len(supp_xyz), dtype=bool)
        in_obj[in_img] = occ_obj_solid[s_iv[in_img], s_iu[in_img]]
        outer = in_img & (~in_obj)
        if int(outer.sum()) < 30:
            return self._create_base_hole_patch(st, use_original_pose=use_original_pose)

        w_surf = float(np.percentile(w_s[outer], 35))
        surf_ok = in_img & (np.abs(w_s - w_surf) < 0.045)
        fit_mask = surf_ok & (~in_obj)
        if int(fit_mask.sum()) < 20:
            fit_mask = outer
        fit_pts = supp_xyz[fit_mask]
        n_vec, p0 = self._fit_plane_svd(fit_pts, ref_normal=n_vec)
        inl = np.abs((fit_pts - p0[None, :]) @ n_vec) < 0.025
        if int(inl.sum()) >= 15:
            n_vec, p0 = self._fit_plane_svd(fit_pts[inl], ref_normal=n_vec)
        u_vec, v_vec, n_vec = self._build_plane_frame(n_vec)

        sx, sy = s_iu[surf_ok], s_iv[surf_ok]
        sc = supp_rgb[surf_ok]
        sw = np.clip(supp_op[surf_ok], 0.05, 1.0)
        acc_rgb = np.zeros((H, W, 3), dtype=np.float32)
        acc_w = np.zeros((H, W), dtype=np.float32)
        np.add.at(acc_w, (sy, sx), sw)
        for ch in range(3):
            np.add.at(acc_rgb[:, :, ch], (sy, sx), sc[:, ch] * sw)

        k_rgb = cv2.GaussianBlur(acc_rgb, (5, 5), 1.1)
        k_w = cv2.GaussianBlur(acc_w, (5, 5), 1.1)
        valid_px = k_w > 0.08
        ortho_rgb = np.zeros((H, W, 3), dtype=np.float32)
        ortho_rgb[valid_px] = np.clip(k_rgb[valid_px] / np.maximum(k_w[valid_px, None], 1e-6), 0.0, 1.0)

        empty_px = ~valid_px
        seed = binary_dilation(occ_obj_solid, iterations=4)
        comp_lbl, n_comp = label(empty_px)
        connected_empty = np.zeros((H, W), dtype=bool)
        if n_comp > 0:
            touching = np.unique(comp_lbl[seed & (comp_lbl > 0)])
            if len(touching) > 0:
                near_obj = distance_transform_edt(~occ_obj_solid) * px_size <= 0.20
                connected_empty = np.isin(comp_lbl, touching) & near_obj
        near_rim = distance_transform_edt(~occ_obj_solid) * px_size <= 0.05
        luma_ortho = 0.299 * ortho_rgb[:, :, 0] + 0.587 * ortho_rgb[:, :, 1] + 0.114 * ortho_rgb[:, :, 2]
        shadow_rim = near_rim & valid_px & (luma_ortho < 0.22)
        hole_mask = binary_dilation(occ_obj_solid | connected_empty | shadow_rim, iterations=5)

        outside_empty = (~valid_px) & (~hole_mask)
        if np.any(outside_empty) and np.any(valid_px):
            _, nearest_idx = distance_transform_edt(~valid_px, return_indices=True)
            ortho_rgb[outside_empty] = ortho_rgb[
                nearest_idx[0][outside_empty], nearest_idx[1][outside_empty]
            ]

        img_t = torch.from_numpy(ortho_rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy(hole_mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = lama(img_t, mask_t)
            if isinstance(pred, (tuple, list)):
                pred = pred[0]
            pred_np = pred.squeeze(0).permute(1, 2, 0).detach().cpu().numpy().astype(np.float32)
            if float(np.percentile(pred_np, 99)) > 10.0:
                pred_np = pred_np / 255.0
            pred_np = np.clip(pred_np, 0.0, 1.0)

        stride = 2
        sub_mask = np.zeros_like(hole_mask)
        sub_mask[::stride, ::stride] = hole_mask[::stride, ::stride]
        gy_idx, gx_idx = np.where(sub_mask)
        if len(gy_idx) == 0:
            return None

        gu = (cu0 + (gx_idx + 0.5) * px_size).astype(np.float32)
        gv = (cv0 + (gy_idx + 0.5) * px_size).astype(np.float32)
        patch_xyz = (p0[None, :] + gu[:, None] * u_vec[None, :] + gv[:, None] * v_vec[None, :]).astype(np.float32)
        rgb = pred_np[gy_idx, gx_idx].astype(np.float32)
        n = len(patch_xyz)

        dist_in = distance_transform_edt(hole_mask)
        alpha_vals = np.clip(dist_in[gy_idx, gx_idx] / 5.0, 0.35, 0.97).astype(np.float32)
        op = alpha_vals[:, None]
        raw_op = np.log(np.clip(alpha_vals, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - alpha_vals, 1e-4, 1.0)).astype(np.float32)

        q_plane = self._normal_to_quat_wxyz(n_vec)
        disc_r = px_size * stride * 1.18
        lin_sc = np.tile(np.array([disc_r, disc_r, 0.0014], dtype=np.float32), (n, 1))
        raw_sc = np.log(lin_sc).astype(np.float32)
        rot = np.tile(q_plane, (n, 1)).astype(np.float32)
        covs = build_covariances(lin_sc, rot)

        return ObjectSplatState(
            obj_id=0,
            uid=f"patch_{st.obj_id}",
            class_name="background_patch_lama",
            clip_ft=np.zeros(512, dtype=np.float32),
            seg_color=np.array([0.55, 0.55, 0.58], dtype=np.float32),
            centroid0=np.zeros(3, dtype=np.float32),
            xyz_local=patch_xyz,
            raw_scale=raw_sc,
            raw_rot=rot,
            raw_opacity=raw_op,
            rgb_orig=rgb,
            rgb_curr=rgb.copy(),
            covariances=covs,
            opacities=op,
            position=np.zeros(3, dtype=np.float32),
        )

    def _create_base_hole_patch(self, st: ObjectSplatState, use_original_pose: bool = True) -> ObjectSplatState | None:
        """Synthesize texture-aware flat disc Gaussians flush on the true 3D supporting plane (floor/wall/ceiling/table)."""
        from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label
        from scipy.spatial import cKDTree

        if self.bg_state is None or len(st.xyz_local) < 10:
            return None
        if use_original_pose:
            pts_w = st.xyz_local + st.centroid0[None, :]
        else:
            R_obj = quat_wxyz_to_rotmat(st.wxyz)
            pts_w = (st.xyz_local * float(st.scale)) @ R_obj.T + st.position

        det = self._detect_support_plane_3d(st, pts_w)
        if det is None:
            return None
        n_vec, p0, supp_xyz, supp_rgb, _ = det
        u_vec, v_vec, n_vec = self._build_plane_frame(n_vec)

        rel_obj = pts_w - p0[None, :]
        u_obj, v_obj = rel_obj @ u_vec, rel_obj @ v_vec
        umin, vmin = float(np.percentile(u_obj, 2)), float(np.percentile(v_obj, 2))
        umax, vmax = float(np.percentile(u_obj, 98)), float(np.percentile(v_obj, 98))

        rel_s = supp_xyz - p0[None, :]
        u_s, v_s, w_s = rel_s @ u_vec, rel_s @ v_vec, rel_s @ n_vec
        slab_m = (w_s >= -0.25) & (w_s <= 0.14)
        if int(slab_m.sum()) < 20:
            return None
        supp_xyz, supp_rgb = supp_xyz[slab_m], supp_rgb[slab_m]
        u_s, v_s, w_s = u_s[slab_m], v_s[slab_m], w_s[slab_m]

        # Build 2D local (u, v) grid covering object + 22cm oblique occlusion halo
        pad = 0.22
        step = 0.016
        span_u = max(umax - umin + 2 * pad, step)
        span_v = max(vmax - vmin + 2 * pad, step)
        if (span_u / step) * (span_v / step) > 26000:
            step = float(np.sqrt(span_u * span_v / 18000.0))
        us = np.arange(umin - pad, umax + pad + 1e-6, step, dtype=np.float32)
        vs = np.arange(vmin - pad, vmax + pad + 1e-6, step, dtype=np.float32)
        nu, nv = len(us), len(vs)
        if nu == 0 or nv == 0:
            return None

        # 1) Object solid (u, v) footprint
        iu = np.clip(((u_obj - us[0]) / step).astype(np.int32), 0, nu - 1)
        iv = np.clip(((v_obj - vs[0]) / step).astype(np.int32), 0, nv - 1)
        occ_obj = np.zeros((nv, nu), dtype=bool)
        occ_obj[iv, iu] = True
        occ_obj_solid = binary_fill_holes(binary_dilation(occ_obj, iterations=1))

        # 2) Anchor surface thickness using outer support points
        s_iu = np.floor((u_s - us[0]) / step).astype(np.int32)
        s_iv = np.floor((v_s - vs[0]) / step).astype(np.int32)
        in_grid = (s_iu >= 0) & (s_iu < nu) & (s_iv >= 0) & (s_iv < nv)
        in_obj = np.zeros(len(supp_xyz), dtype=bool)
        in_obj[in_grid] = occ_obj_solid[s_iv[in_grid], s_iu[in_grid]]
        init_ring = ~in_obj
        if int(init_ring.sum()) < 20:
            init_ring = np.ones(len(supp_xyz), dtype=bool)
        w_surf = float(np.percentile(w_s[init_ring], 35))
        surf_ok = np.abs(w_s - w_surf) < 0.045
        if int(surf_ok.sum()) < 20:
            surf_ok = np.ones(len(supp_xyz), dtype=bool)

        # 3) Detect empty plane cells connected to object footprint
        g_iu = s_iu[surf_ok & in_grid]
        g_iv = s_iv[surf_ok & in_grid]
        plane_occ = np.zeros((nv, nu), dtype=bool)
        plane_occ[g_iv, g_iu] = True
        plane_occ = binary_dilation(plane_occ, iterations=1)
        empty_plane = ~plane_occ
        seed = binary_dilation(occ_obj_solid, iterations=2)
        comp_lbl, n_comp = label(empty_plane)
        connected_empty = np.zeros((nv, nu), dtype=bool)
        if n_comp > 0:
            touching = np.unique(comp_lbl[seed & (comp_lbl > 0)])
            if len(touching) > 0:
                connected_empty = np.isin(comp_lbl, touching)
        hole_core = occ_obj_solid | connected_empty
        occ_patch = binary_dilation(hole_core, iterations=2)
        occ_excl = binary_dilation(occ_patch, iterations=2)

        in_excl = np.zeros(len(supp_xyz), dtype=bool)
        in_excl[in_grid] = occ_excl[s_iv[in_grid], s_iu[in_grid]]
        in_patch = np.zeros(len(supp_xyz), dtype=bool)
        in_patch[in_grid] = occ_patch[s_iv[in_grid], s_iu[in_grid]]

        ring = surf_ok & (~in_excl)
        if int(ring.sum()) < 25:
            ring = surf_ok & (~in_patch)
        if int(ring.sum()) < 15:
            ring = surf_ok
        if int(ring.sum()) < 10:
            return None

        ring_pts = supp_xyz[ring]
        ring_cols = supp_rgb[ring]

        # 2-pass robust SVD plane refinement on clean outer ring
        n_vec, p0 = self._fit_plane_svd(ring_pts, ref_normal=n_vec)
        res = np.abs((ring_pts - p0[None, :]) @ n_vec)
        inliers = res < 0.025
        if int(inliers.sum()) >= 15:
            n_vec, p0 = self._fit_plane_svd(ring_pts[inliers], ref_normal=n_vec)
            ring_pts = ring_pts[inliers]
            ring_cols = ring_cols[inliers]
        u_vec, v_vec, n_vec = self._build_plane_frame(n_vec)

        # Reject darkest 15% shadow splats from color sampling
        luma = 0.299 * ring_cols[:, 0] + 0.587 * ring_cols[:, 1] + 0.114 * ring_cols[:, 2]
        bright_ok = luma >= np.percentile(luma, 15)
        ring_pts_c = ring_pts[bright_ok] if int(bright_ok.sum()) >= 15 else ring_pts
        ring_cols_c = ring_cols[bright_ok] if int(bright_ok.sum()) >= 15 else ring_cols

        # Re-anchor (us, vs) onto refined plane origin
        gv_idx, gu_idx = np.where(occ_patch)
        if len(gv_idx) == 0:
            return None
        # Map local grid coords cleanly into world 3D on the refined plane
        # (shift each point along n_vec onto the refined plane)
        gu_val = us[gu_idx]
        gv_val = vs[gv_idx]
        # Note: us, vs were in pre-refinement (u, v); project directly onto refined plane via ring_pts UV
        ring_uv = np.column_stack([(ring_pts_c - p0[None, :]) @ u_vec, (ring_pts_c - p0[None, :]) @ v_vec])
        # Build patch centers directly in refined (u, v) coordinates
        rel_obj_r = pts_w - p0[None, :]
        u_o_r, v_o_r = rel_obj_r @ u_vec, rel_obj_r @ v_vec
        du_shift = float(np.percentile(u_o_r, 2)) - umin
        dv_shift = float(np.percentile(v_o_r, 2)) - vmin
        gu_r = (gu_val + du_shift).astype(np.float32)
        gv_r = (gv_val + dv_shift).astype(np.float32)
        patch_xyz = (p0[None, :] + gu_r[:, None] * u_vec[None, :] + gv_r[:, None] * v_vec[None, :]).astype(np.float32)
        patch_uv = np.column_stack([gu_r, gv_r])
        n = len(patch_xyz)

        k_nn = min(24, len(ring_pts_c))
        tree = cKDTree(ring_uv)
        dists, nn_idx = tree.query(patch_uv, k=k_nn, workers=-1)
        if k_nn == 1:
            dists = dists[:, None]
            nn_idx = nn_idx[:, None]
        w = np.exp(-(dists * dists) / (2.0 * 0.08 * 0.08)) / (dists + 0.015)
        w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)
        nbr_cols = ring_cols_c[nn_idx]
        rgb_raw = np.sum(nbr_cols * w[:, :, None], axis=1).astype(np.float32)

        rgb_grid = np.zeros((nv, nu, 3), dtype=np.float32)
        w_grid = np.zeros((nv, nu), dtype=np.float32)
        rgb_grid[gv_idx, gu_idx] = rgb_raw
        w_grid[gv_idx, gu_idx] = 1.0
        w_blur = np.maximum(gaussian_filter(w_grid, sigma=1.4), 1e-6)
        for ch in range(3):
            rgb_grid[:, :, ch] = gaussian_filter(rgb_grid[:, :, ch], sigma=1.4) / w_blur
        rgb = np.clip(rgb_grid[gv_idx, gu_idx], 0.0, 1.0).astype(np.float32)

        rng = np.random.default_rng(int(st.obj_id) + 1337)
        local_std = np.sqrt(np.sum(((nbr_cols - rgb_raw[:, None, :]) ** 2) * w[:, :, None], axis=1))
        noise = rng.normal(0.0, 0.18, size=rgb.shape).astype(np.float32) * np.clip(local_std, 0.0, 0.03)
        rgb = np.clip(rgb + noise, 0.0, 1.0).astype(np.float32)

        dist_in = distance_transform_edt(occ_patch)
        alpha_vals = np.clip(dist_in[gv_idx, gu_idx] / 2.5, 0.35, 0.96).astype(np.float32)
        op = alpha_vals[:, None]
        raw_op = np.log(np.clip(alpha_vals, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - alpha_vals, 1e-4, 1.0)).astype(np.float32)

        q_plane = self._normal_to_quat_wxyz(n_vec)
        lin_sc = np.tile(np.array([step * 1.25, step * 1.25, 0.0016], dtype=np.float32), (n, 1))
        raw_sc = np.log(lin_sc).astype(np.float32)
        rot = np.tile(q_plane, (n, 1)).astype(np.float32)
        covs = build_covariances(lin_sc, rot)

        return ObjectSplatState(
            obj_id=0,
            uid=f"patch_{st.obj_id}",
            class_name="background_patch",
            clip_ft=np.zeros(512, dtype=np.float32),
            seg_color=np.array([0.55, 0.55, 0.58], dtype=np.float32),
            centroid0=np.zeros(3, dtype=np.float32),
            xyz_local=patch_xyz,
            raw_scale=raw_sc,
            raw_rot=rot,
            raw_opacity=raw_op,
            rgb_orig=rgb,
            rgb_curr=rgb.copy(),
            covariances=covs,
            opacities=op,
            position=np.zeros(3, dtype=np.float32),
        )

    def _push_undo(self) -> None:
        self.undo_stack.append(self._snapshot_state())
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def _compute_display_colors_and_opacities(self, st: ObjectSplatState):
        n = len(st.xyz_local)
        if self.view_mode == "RGB":
            rgbs, ops = st.rgb_curr, st.opacities
        elif self.view_mode == "Instance Segmentation":
            rgbs, ops = np.broadcast_to(st.seg_color, (n, 3)).astype(np.float32).copy(), st.opacities
        elif self.view_mode == "Query Highlight":
            if st.obj_id in self.last_top_ids or st.obj_id == self.selected_obj_id:
                rgbs, ops = st.rgb_curr, st.opacities
            else:
                rgbs = (st.rgb_curr * 0.25 + 0.15).astype(np.float32)
                ops = (st.opacities * 0.25).astype(np.float32)
        elif self.view_mode == "Similarity Heatmap":
            if st.obj_id == 0 or st.obj_id not in self.last_similarities:
                rgbs = np.full((n, 3), 0.18, dtype=np.float32)
                ops = (st.opacities * 0.35).astype(np.float32)
            else:
                score = self.last_similarities[st.obj_id]
                c = np.asarray(self.cmap(score)[:3], dtype=np.float32)
                rgbs, ops = np.broadcast_to(c, (n, 3)).copy(), st.opacities
        else:
            rgbs, ops = st.rgb_curr, st.opacities
        if self.hide_ceiling_z is not None and st.obj_id not in self.last_top_ids:
            # Strip ALL ceiling panels & upper-wall slabs (> hide_ceiling_z in world Z) for crystal-clear dollhouse view!
            wz = st.xyz_local[:, 2] * float(st.scale) + float(st.position[2])
            if np.any(wz > self.hide_ceiling_z):
                ops = ops.copy()
                ops[wz > self.hide_ceiling_z] = 0.0
        return rgbs, ops

    def _refresh_handle(self, server: viser.ViserServer, st: ObjectSplatState, node_name: str | None = None) -> None:
        rgbs, ops = self._compute_display_colors_and_opacities(st)
        is_vis = st.visible and (not st.deleted)
        if node_name is None:
            node_name = "/scene/bg" if st.obj_id == 0 else f"/scene/obj_{st.obj_id}"
        if st.handle is None:
            st.handle = server.scene.add_gaussian_splats(
                node_name,
                centers=st.xyz_local,
                covariances=st.covariances,
                rgbs=rgbs,
                opacities=ops,
                position=tuple(st.position.tolist()),
                wxyz=tuple(st.wxyz.tolist()),
                scale=float(st.scale),
                visible=is_vis,
            )
        else:
            st.handle.rgbs = rgbs
            st.handle.opacities = ops
            st.handle.position = tuple(st.position.tolist())
            st.handle.wxyz = tuple(st.wxyz.tolist())
            st.handle.scale = float(st.scale)
            st.handle.visible = is_vis

    def _refresh_all(self, server: viser.ViserServer) -> None:
        if self.bg_state is not None:
            self._refresh_handle(server, self.bg_state, "/scene/bg")
        for pid, pst in self.patches.items():
            self._refresh_handle(server, pst, f"/scene/patch_{pid}")
        for st in self.objects.values():
            self._refresh_handle(server, st)

    def _pick_object_by_ray(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
        hit_radius: float = 0.045,
    ) -> tuple[int | None, float]:
        """Ray-cast against all active object Gaussian splats (respecting live transforms)."""
        d = ray_direction / max(float(np.linalg.norm(ray_direction)), 1e-8)
        best_oid = None
        best_t = float("inf")

        for oid, st in self.objects.items():
            if st.deleted or not st.visible or len(st.xyz_local) == 0:
                continue
            s = max(float(st.scale), 1e-5)
            R_obj = quat_wxyz_to_rotmat(st.wxyz)
            # Transform ray into object-local frame
            o_loc = ((ray_origin - st.position) @ R_obj) / s
            d_loc = d @ R_obj

            # Fast local AABB slab test (padded by hit_radius)
            pad = hit_radius / s
            bmin = st.xyz_local.min(axis=0) - pad
            bmax = st.xyz_local.max(axis=0) + pad
            inv_d = np.where(np.abs(d_loc) > 1e-8, 1.0 / np.where(np.abs(d_loc) > 1e-8, d_loc, 1.0), 1e8)
            t1 = (bmin - o_loc) * inv_d
            t2 = (bmax - o_loc) * inv_d
            tmin = float(np.max(np.minimum(t1, t2)))
            tmax = float(np.min(np.maximum(t1, t2)))
            if tmax < max(tmin, 0.0) or (tmin * s) > best_t:
                continue

            # Exact ray-to-Gaussian-center test (subsample if huge for <2ms latency)
            pts = st.xyz_local[::2] if len(st.xyz_local) > 30000 else st.xyz_local
            v = pts - o_loc[None, :]
            t = v @ d_loc
            front = t > (0.05 / s)
            if not np.any(front):
                continue
            v_f = v[front]
            t_f = t[front]
            perp_sq = np.sum((v_f - t_f[:, None] * d_loc[None, :]) ** 2, axis=1)
            hits = perp_sq < (pad * pad)
            if int(hits.sum()) >= 3:
                t_hit_world = float(np.percentile(t_f[hits], 10)) * s
                if t_hit_world < best_t:
                    best_t = t_hit_world
                    best_oid = oid

        return best_oid, best_t

    def _run_text_query(self, text: str) -> list[tuple[int, str, float]]:
        if self.clip_model is None or not text.strip():
            return []
        active = [st for st in self.objects.values() if not st.deleted]
        if getattr(self, "is_siglip", False):
            vis_active = [st for st in active if st.has_visual_ft]
            if vis_active:
                active = vis_active
        if not active:
            return []
        with torch.no_grad():
            q = text.strip()
            if getattr(self, "is_siglip", False):
                ql = q.lower()
                prompts = [f"a photo of a {ql}.", f"there is the {ql} in the scene."]
            else:
                prompts = [q]
            tokens = self.clip_tokenizer(prompts).to(self.device)
            text_ft = self.clip_model.encode_text(tokens).float()
            text_ft = F.normalize(text_ft, dim=-1).mean(dim=0, keepdim=True)
            text_ft = F.normalize(text_ft, dim=-1)
            text_dim = int(text_ft.shape[-1])
            active = [st for st in active if st.clip_ft is not None and np.asarray(st.clip_ft).reshape(-1).shape[0] == text_dim]
            if not active:
                return []
            obj_fts = torch.from_numpy(np.stack([np.asarray(st.clip_ft, dtype=np.float32).reshape(-1) for st in active], axis=0)).to(self.device)
            obj_fts = F.normalize(obj_fts.float(), dim=-1)
            sims_main = F.cosine_similarity(text_ft, obj_fts, dim=-1).cpu().numpy()

            # Dual-Space Z-Score Retrieval: fuse SigLIP2 dual-view visual score with
            # masked-crop online CLIP score so context-leaked edge/wall shards cannot hijack queries.
            used_dual = False
            if self.online_clip_model is not None and self.online_clip_tokenizer is not None:
                tok_on = self.online_clip_tokenizer([q]).to(self.device)
                txt_on = F.normalize(self.online_clip_model.encode_text(tok_on).float(), dim=-1)
                on_dim = int(txt_on.shape[-1])
                on_indices = [
                    i for i, st in enumerate(active)
                    if st.online_clip_ft is not None and np.asarray(st.online_clip_ft).reshape(-1).shape[0] == on_dim
                ]
                if len(on_indices) >= 2:
                    fts_on = torch.from_numpy(
                        np.stack([np.asarray(active[i].online_clip_ft, dtype=np.float32).reshape(-1) for i in on_indices], axis=0)
                    ).to(self.device)
                    fts_on = F.normalize(fts_on.float(), dim=-1)
                    sims_on_sub = F.cosine_similarity(txt_on, fts_on, dim=-1).cpu().numpy()
                    z_main = (sims_main - float(sims_main.mean())) / (float(sims_main.std()) + 1e-6)
                    z_on_sub = (sims_on_sub - float(sims_on_sub.mean())) / (float(sims_on_sub.std()) + 1e-6)
                    rank_scores = z_main.copy()
                    for k_sub, idx_a in enumerate(on_indices):
                        rank_scores[idx_a] = 0.50 * z_main[idx_a] + 0.50 * z_on_sub[k_sub]
                    used_dual = True
            if not used_dual:
                rank_scores = sims_main

        s_min, s_max = float(rank_scores.min()), float(rank_scores.max())
        denom = max(s_max - s_min, 1e-6)
        norm_scores = (rank_scores - s_min) / denom
        self.last_similarities = {
            st.obj_id: float(norm_scores[i]) for i, st in enumerate(active)
        }
        order = np.argsort(-rank_scores)
        disp_scores = norm_scores if used_dual else sims_main
        results = [(active[i].obj_id, active[i].class_name, float(disp_scores[i])) for i in order[:5]]
        # Highlight Top-1 plus any close high-confidence matches (e.g., multiple sofas in one room)
        if len(order) > 0:
            self.last_top_ids = [
                active[i].obj_id for i in order[:5] if float(norm_scores[i]) >= 0.88
            ] or [active[order[0]].obj_id]
        else:
            self.last_top_ids = []
        return results

    def export_edited(self, out_dir: str | None = None) -> str:
        out_dir = out_dir or self.data_dir
        os.makedirs(out_dir, exist_ok=True)
        parts_xyz, parts_fdc, parts_op, parts_sc, parts_rot, parts_oid = [], [], [], [], [], []
        out_instances = []

        def collect(st: ObjectSplatState):
            if st.deleted or not st.visible:
                return
            R_obj = quat_wxyz_to_rotmat(st.wxyz)
            xyz_w = (st.xyz_local * float(st.scale)) @ R_obj.T + st.position
            fdc_w = (st.rgb_curr - 0.5) / SH_C0
            sc_w = st.raw_scale + np.log(max(float(st.scale), 1e-5))
            rot_w = quat_mul_wxyz(st.wxyz, st.raw_rot)
            oid_w = np.full(len(xyz_w), st.obj_id, dtype=np.int32)
            parts_xyz.append(xyz_w.astype(np.float32))
            parts_fdc.append(fdc_w.astype(np.float32))
            parts_op.append(st.raw_opacity.astype(np.float32))
            parts_sc.append(sc_w.astype(np.float32))
            parts_rot.append(rot_w.astype(np.float32))
            parts_oid.append(oid_w)
            if st.obj_id > 0:
                out_instances.append(
                    {
                        "obj_id": st.obj_id,
                        "uid": st.uid,
                        "class_name": st.class_name,
                        "clip_ft": st.clip_ft,
                        "color": st.seg_color.tolist(),
                        "centroid": xyz_w.mean(axis=0).tolist(),
                        "bbox_min": xyz_w.min(axis=0).tolist(),
                        "bbox_max": xyz_w.max(axis=0).tolist(),
                        "num_gaussians": int(len(xyz_w)),
                    }
                )

        if self.bg_state is not None:
            collect(self.bg_state)
        for pst in self.patches.values():
            collect(pst)
        for st in self.objects.values():
            collect(st)

        xyz_all = np.concatenate(parts_xyz, axis=0)
        fdc_all = np.concatenate(parts_fdc, axis=0)
        op_all = np.concatenate(parts_op, axis=0)
        sc_all = np.concatenate(parts_sc, axis=0)
        rot_all = np.concatenate(parts_rot, axis=0)
        oid_all = np.concatenate(parts_oid, axis=0)

        dtype = [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
            ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
            ("opacity", "<f4"),
            ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
            ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
            ("obj_id", "<i4"),
        ]
        arr = np.zeros(len(xyz_all), dtype=dtype)
        arr["x"], arr["y"], arr["z"] = xyz_all[:, 0], xyz_all[:, 1], xyz_all[:, 2]
        arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"] = fdc_all[:, 0], fdc_all[:, 1], fdc_all[:, 2]
        arr["opacity"] = op_all
        arr["scale_0"], arr["scale_1"], arr["scale_2"] = sc_all[:, 0], sc_all[:, 1], sc_all[:, 2]
        arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"] = (
            rot_all[:, 0], rot_all[:, 1], rot_all[:, 2], rot_all[:, 3]
        )
        arr["obj_id"] = oid_all

        ply_out = os.path.join(out_dir, "scene_edited.ply")
        PlyData([PlyElement.describe(arr, "vertex")], text=False).write(ply_out)
        with open(os.path.join(out_dir, "instances_edited.pkl"), "wb") as f:
            pickle.dump(out_instances, f)
        print(f"[Studio] Exported {len(xyz_all):,} Gaussians to {ply_out}")
        return ply_out

    def run(self) -> None:
        server = viser.ViserServer(host="0.0.0.0", port=self.port)
        server.scene.set_up_direction("+z")

        print(f"[Studio] Uploading {len(self.objects)} object splats + background to Viser...")
        self._refresh_all(server)

        def build_dropdown_options() -> list[str]:
            opts = ["None (Background Only)"]
            for oid in sorted(self.objects.keys()):
                st = self.objects[oid]
                if not st.deleted:
                    tag = "" if st.visible else " [hidden]"
                    opts.append(f"#{oid}: {st.class_name} ({len(st.xyz_local):,}){tag}")
            return opts

        def parse_oid(label: str) -> int | None:
            if not label.startswith("#"):
                return None
            return int(label.split(":")[0][1:])

        gizmo = server.scene.add_transform_controls(
            "/gizmo", scale=0.45, visible=False
        )

        # ---- Scene Switcher Presets (3 showcase scenes + current --data_dir if custom) ----
        scene_presets = {}
        _candidates = [
            ("Replica office3 (Synthetic)", "/home/czl/Code/DualMap/output/gs_contrastive_office3", "Place the blue trash can on the white table."),
            ("Replica room0 (Synthetic)", "/home/czl/Code/DualMap/output/gs_contrastive_room0", "Pick up the blue cushion and place it on the small stool."),
            ("ScanNet++ 09c1414f1b (Real-World)", "/home/czl/Code/DualMap/output/surfinst_scannetpp_09c1414f1b_dslr", "带我去餐桌旁边"),
        ]
        init_scene_label = None
        cur_real = os.path.realpath(self.data_dir)
        for label, sdir, def_cmd in _candidates:
            if os.path.exists(os.path.join(sdir, "scene_instances.ply")):
                scene_presets[label] = (sdir, def_cmd)
                if os.path.realpath(sdir) == cur_real:
                    init_scene_label = label
        if init_scene_label is None:
            init_scene_label = f"Custom ({os.path.basename(self.data_dir.rstrip('/'))})"
            scene_presets[init_scene_label] = (self.data_dir, "去把抱枕拿到椅子上")

        # ---- GUI: Visualization ----
        with server.gui.add_folder("1. Visualization"):
            scene_dropdown = server.gui.add_dropdown(
                "Scene",
                options=list(scene_presets.keys()),
                initial_value=init_scene_label,
            )
            view_dropdown = server.gui.add_dropdown(
                "View Mode",
                options=["RGB", "Instance Segmentation", "Query Highlight", "Similarity Heatmap"],
                initial_value="RGB",
            )
            bg_visible_cb = server.gui.add_checkbox("Show Background", initial_value=True)

        # ---- GUI: Open-Vocabulary Query ----
        if self.online_clip_model is not None:
            query_folder_title = "2. Open-Vocabulary Query (SigLIP2 + MobileCLIP)"
        elif getattr(self, "is_siglip", False):
            query_folder_title = "2. Open-Vocabulary Query (SigLIP2)"
        else:
            query_folder_title = "2. Open-Vocabulary Query (MobileCLIP)"
        with server.gui.add_folder(query_folder_title):
            query_input = server.gui.add_text("Text Prompt", initial_value="sofa")
            query_btn = server.gui.add_button("Search")
            query_result_md = server.gui.add_markdown("_Enter a query and click Search._")

        # ---- GUI: Instance Selection & Editing ----
        with server.gui.add_folder("3. Instance Editing"):
            click_select_cb = server.gui.add_checkbox("Click-to-Select in 3D", initial_value=False)
            obj_dropdown = server.gui.add_dropdown(
                "Selected Object",
                options=build_dropdown_options(),
                initial_value="None (Background Only)",
            )
            scale_slider = server.gui.add_slider(
                "Scale", min=0.2, max=3.0, step=0.05, initial_value=1.0
            )
            recolor_rgb = server.gui.add_rgb("Recolor Tint", initial_value=(255, 80, 80))
            recolor_btn = server.gui.add_button("Apply Recolor")
            restore_color_btn = server.gui.add_button("Restore Original Color")
            toggle_vis_btn = server.gui.add_button("Hide / Show Selected")
            isolate_btn = server.gui.add_button("Isolate Selected (Show Only)")
            duplicate_btn = server.gui.add_button("Duplicate Selected (+0.5m X)")
            geo_patch_btn = server.gui.add_button("Geo-IDW Patch Holes (Fast)")
            lama_inpaint_btn = server.gui.add_button("HQ Inpaint Holes (LaMa Fast)")
            native_refine_btn = server.gui.add_button("3DGS Native Refine (LaMa + Opt)")
            delete_btn = server.gui.add_button("Delete Selected")

        # ---- GUI: History & Export ----
        with server.gui.add_folder("4. History & Export"):
            undo_btn = server.gui.add_button("Undo")
            reset_btn = server.gui.add_button("Reset All Edits")
            export_btn = server.gui.add_button("Export Edited PLY")
            status_md = server.gui.add_markdown(
                f"Loaded **{len(self.objects)}** instances from `{self.data_dir}`."
            )

        isolate_state = {"active_oid": None, "bg_visible": True, "obj_visible": {}}
        transform_undo = {"oid": None, "last_ts": 0.0}

        def exit_isolate(refresh: bool = True) -> bool:
            if isolate_state["active_oid"] is None:
                return False
            if self.bg_state is not None:
                self.bg_state.visible = bool(isolate_state["bg_visible"])
            for oid, st in self.objects.items():
                st.visible = bool(isolate_state["obj_visible"].get(oid, True))
            for pst in self.patches.values():
                pst.visible = True
            isolate_state["active_oid"] = None
            self.syncing_ui = True
            try:
                bg_visible_cb.value = bool(isolate_state["bg_visible"])
            finally:
                self.syncing_ui = False
            if refresh:
                self._refresh_all(server)
                obj_dropdown.options = build_dropdown_options()
            return True

        def maybe_push_transform_undo(oid: int) -> None:
            now = time.time()
            if transform_undo["oid"] != oid or (now - transform_undo["last_ts"]) > 0.8:
                self._push_undo()
            transform_undo["oid"] = oid
            transform_undo["last_ts"] = now

        def select_object(oid: int | None) -> None:
            self.selected_obj_id = oid
            self.syncing_ui = True
            try:
                if oid is None or oid not in self.objects or self.objects[oid].deleted:
                    gizmo.visible = False
                    scale_slider.value = 1.0
                    obj_dropdown.value = "None (Background Only)"
                else:
                    st = self.objects[oid]
                    gizmo.position = tuple(st.position.tolist())
                    gizmo.wxyz = tuple(st.wxyz.tolist())
                    gizmo.visible = True
                    scale_slider.value = float(st.scale)
                    for opt in obj_dropdown.options:
                        if opt.startswith(f"#{oid}:"):
                            obj_dropdown.value = opt
                            break
            finally:
                self.syncing_ui = False
            if self.view_mode == "Query Highlight":
                self._refresh_all(server)

        @scene_dropdown.on_update
        def _(_):
            new_dir, def_cmd = scene_presets[scene_dropdown.value]
            if os.path.realpath(new_dir) == os.path.realpath(self.data_dir):
                return
            status_md.content = f"Switching scene to **{scene_dropdown.value}**..."
            # Remove all existing scene handles cleanly
            if self.bg_state is not None and self.bg_state.handle is not None:
                self.bg_state.handle.remove()
            for st in self.objects.values():
                if st.handle is not None:
                    st.handle.remove()
            for pst in self.patches.values():
                if pst.handle is not None:
                    pst.handle.remove()
            self.objects = {}
            self.patches = {}
            self.bg_state = None
            self.undo_stack = []
            self.last_similarities = {}
            self.last_top_ids = []
            self.selected_obj_id = None
            self._did_native_refine = False
            isolate_state["active_oid"] = None

            self.data_dir = new_dir
            self._load_scene()
            self._refresh_all(server)
            obj_dropdown.options = build_dropdown_options()
            select_object(None)
            self.syncing_ui = True
            try:
                bg_visible_cb.value = True
            finally:
                self.syncing_ui = False
            rp = robot_plugin_ref["inst"]
            if rp is not None:
                rp.on_scene_switched(def_cmd)
            status_md.content = f"Loaded **{len(self.objects)}** instances from `{scene_dropdown.value}`."

        @view_dropdown.on_update
        def _(_):
            if self.syncing_ui:
                return
            self.view_mode = view_dropdown.value
            self._refresh_all(server)

        @bg_visible_cb.on_update
        def _(_):
            if self.syncing_ui:
                return
            if self.bg_state is not None:
                self.bg_state.visible = bg_visible_cb.value
                self._refresh_handle(server, self.bg_state)

        @obj_dropdown.on_update
        def _(_):
            if self.syncing_ui:
                return
            select_object(parse_oid(obj_dropdown.value))

        robot_plugin_ref = {"inst": None}

        def sync_robot_fpv_if_active(rebuild_nav: bool = True):
            rp = robot_plugin_ref["inst"]
            if rp is not None and rp.enabled and rp.initialized:
                rp.nav_map_dirty = True
                if rebuild_nav:
                    rp.rebuild_nav_map(spawn_robot=False)
                else:
                    rp.hud.sync_from_studio(self, rp.zf)
                    rp._push_hud(pitch_rad=0.24, phase_tag="Synced Edit", active_stage=rp.state.get("vis_stage") or "idle")

        @server.scene.on_click()
        def _(event: viser.SceneClickEvent):
            if event.ray_origin is None or event.ray_direction is None:
                return
            o = np.asarray(event.ray_origin, dtype=np.float64)
            d = np.asarray(event.ray_direction, dtype=np.float64)
            rp = robot_plugin_ref["inst"]
            if rp is not None and rp.is_click_nav_active():
                rp.handle_floor_click(o, d)
                return
            if not click_select_cb.value:
                return
            hit_oid, hit_dist = self._pick_object_by_ray(o.astype(np.float32), d.astype(np.float32))
            if hit_oid is not None:
                select_object(hit_oid)
                st = self.objects[hit_oid]
                status_md.content = (
                    f"Picked `#{hit_oid}` (**{st.class_name}**, d={hit_dist:.2f}m). "
                    "Uncheck *Click-to-Select* to drag Gizmo."
                )
            else:
                select_object(None)
                status_md.content = "Clicked background (deselected)."

        @click_select_cb.on_update
        def _(_):
            if click_select_cb.value:
                rp = robot_plugin_ref["inst"]
                if rp is not None and rp.enabled:
                    rp.cb_click_nav.value = False
                status_md.content = "Click-to-Select **ON**: click any object in 3D to select it."
            else:
                status_md.content = "Click-to-Select **OFF**: orbit camera or drag Gizmo freely."

        @query_btn.on_click
        def _(_):
            res = self._run_text_query(query_input.value)
            if not res:
                query_result_md.content = "_CLIP not loaded or no matches._"
                return
            lines = ["**Top-5 Matches:**"]
            for rank, (oid, cname, sim) in enumerate(res, 1):
                lines.append(f"{rank}. `#{oid}` **{cname}** (sim={sim:.3f})")
            query_result_md.content = "\n".join(lines)
            top_oid = res[0][0]
            select_object(top_oid)
            if self.view_mode == "RGB":
                view_dropdown.value = "Query Highlight"
                self.view_mode = "Query Highlight"
            self._refresh_all(server)

        @gizmo.on_update
        def _(_):
            if self.syncing_ui or self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            maybe_push_transform_undo(st.obj_id)
            st.position = np.asarray(gizmo.position, dtype=np.float32)
            st.wxyz = np.asarray(gizmo.wxyz, dtype=np.float32)
            if st.handle is not None:
                st.handle.position = tuple(st.position.tolist())
                st.handle.wxyz = tuple(st.wxyz.tolist())
            rp = robot_plugin_ref["inst"]
            if rp is not None and rp.enabled and rp.initialized:
                rp.nav_map_dirty = True

        @scale_slider.on_update
        def _(_):
            if self.syncing_ui or self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            maybe_push_transform_undo(st.obj_id)
            st.scale = float(scale_slider.value)
            if st.handle is not None:
                st.handle.scale = st.scale
            rp = robot_plugin_ref["inst"]
            if rp is not None and rp.enabled and rp.initialized:
                rp.nav_map_dirty = True

        @recolor_btn.on_click
        def _(_):
            if self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            self._push_undo()
            tint = np.asarray(recolor_rgb.value, dtype=np.float32) / 255.0
            # Blend 65% target tint with 35% original shading so 3D lighting stays natural
            st.rgb_curr = np.clip(0.35 * st.rgb_orig + 0.65 * tint[None, :], 0.0, 1.0).astype(np.float32)
            self._refresh_handle(server, st)
            status_md.content = f"Recolored `#{st.obj_id}` ({st.class_name})."

        @restore_color_btn.on_click
        def _(_):
            if self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            self._push_undo()
            st.rgb_curr = st.rgb_orig.copy()
            self._refresh_handle(server, st)
            status_md.content = f"Restored color of `#{st.obj_id}`."

        @toggle_vis_btn.on_click
        def _(_):
            if self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            self._push_undo()
            st.visible = not st.visible
            self._refresh_handle(server, st)
            obj_dropdown.options = build_dropdown_options()
            status_md.content = f"{'Shown' if st.visible else 'Hidden'} `#{st.obj_id}`."
            sync_robot_fpv_if_active()

        @isolate_btn.on_click
        def _(_):
            target_oid = self.selected_obj_id
            # Toggle off if already isolating the same object (or nothing selected while isolated)
            if isolate_state["active_oid"] is not None and (
                target_oid is None or target_oid == isolate_state["active_oid"]
            ):
                exit_isolate(refresh=True)
                status_md.content = "Exited isolate mode (restored scene visibility)."
                return

            if target_oid is None or target_oid not in self.objects or self.objects[target_oid].deleted:
                status_md.content = "Select an object first, then click **Isolate Selected (Show Only)**."
                return

            # Save pre-isolate visibility snapshot only when entering isolate mode
            if isolate_state["active_oid"] is None:
                isolate_state["bg_visible"] = self.bg_state.visible if self.bg_state is not None else True
                isolate_state["obj_visible"] = {oid: st.visible for oid, st in self.objects.items()}

            if self.bg_state is not None:
                self.bg_state.visible = False
            for oid, st in self.objects.items():
                st.visible = (oid == target_oid)
            for pst in self.patches.values():
                pst.visible = False
            isolate_state["active_oid"] = target_oid
            self.syncing_ui = True
            try:
                bg_visible_cb.value = False
            finally:
                self.syncing_ui = False
            self._refresh_all(server)
            obj_dropdown.options = build_dropdown_options()
            st = self.objects[target_oid]
            status_md.content = (
                f"Isolated `#{target_oid}` (**{st.class_name}**) — "
                "click **Isolate Selected** again to show all."
            )

        @duplicate_btn.on_click
        def _(_):
            if self.selected_obj_id is None:
                return
            src = self.objects.get(self.selected_obj_id)
            if src is None or src.deleted:
                return
            self._push_undo()
            new_oid = self.next_obj_id
            self.next_obj_id += 1
            dup = ObjectSplatState(
                obj_id=new_oid,
                uid=f"{src.uid}_dup_{new_oid}",
                class_name=f"{src.class_name}_copy",
                clip_ft=src.clip_ft.copy(),
                seg_color=src.seg_color.copy(),
                centroid0=src.centroid0.copy(),
                xyz_local=src.xyz_local.copy(),
                raw_scale=src.raw_scale.copy(),
                raw_rot=src.raw_rot.copy(),
                raw_opacity=src.raw_opacity.copy(),
                rgb_orig=src.rgb_orig.copy(),
                rgb_curr=src.rgb_curr.copy(),
                covariances=src.covariances.copy(),
                opacities=src.opacities.copy(),
                position=src.position + np.array([0.5, 0.0, 0.0], dtype=np.float32),
                wxyz=src.wxyz.copy(),
                scale=src.scale,
                visible=True,
                deleted=False,
                has_visual_ft=src.has_visual_ft,
                online_clip_ft=(src.online_clip_ft.copy() if src.online_clip_ft is not None else None),
            )
            self.objects[new_oid] = dup
            self._refresh_handle(server, dup)
            obj_dropdown.options = build_dropdown_options()
            select_object(new_oid)
            status_md.content = f"Duplicated `#{src.obj_id}` → `#{new_oid}`."
            sync_robot_fpv_if_active()

        @geo_patch_btn.on_click
        def _(_):
            targets = [
                st for st in self.objects.values()
                if st.deleted or float(np.linalg.norm(st.position - st.centroid0)) > 0.12
            ]
            if not targets:
                status_md.content = "Move or delete an object first, then click **Geo-IDW Patch Holes (Fast)**."
                return
            self._push_undo()
            t0 = time.time()
            n_done = 0
            n_splats = 0
            for st in targets:
                patch = self._create_base_hole_patch(st, use_original_pose=True)
                if patch is not None:
                    self.patches[st.obj_id] = patch
                    self._refresh_handle(server, patch, f"/scene/patch_{st.obj_id}")
                    n_done += 1
                    n_splats += len(patch.xyz_local)
            dt = time.time() - t0
            status_md.content = f"Geo-IDW patched **{n_done}** hole(s) ({n_splats} splats) in `{dt:.2f}s`."
            sync_robot_fpv_if_active()

        @lama_inpaint_btn.on_click
        def _(_):
            # Upgrade all existing moved/deleted object holes via LaMa neural inpainting
            targets = []
            for oid, st in self.objects.items():
                if st.deleted or float(np.linalg.norm(st.position - st.centroid0)) > 0.12:
                    targets.append(st)
            if not targets:
                status_md.content = "Move or delete an object first, then click **HQ Inpaint Holes (LaMa)**."
                return
            t0 = time.time()
            n_done = 0
            for st in targets:
                patch = self._create_lama_hole_patch(st, use_original_pose=True)
                if patch is not None:
                    self.patches[st.obj_id] = patch
                    self._refresh_handle(server, patch, f"/scene/patch_{st.obj_id}")
                    n_done += 1
            dt = time.time() - t0
            status_md.content = f"LaMa HQ Inpainted **{n_done}** hole(s) in `{dt:.2f}s`."
            sync_robot_fpv_if_active()

        @native_refine_btn.on_click
        def _(_):
            import json as _json
            import subprocess as _sp

            exit_isolate(refresh=True)
            targets = [
                st for st in self.objects.values()
                if st.deleted or float(np.linalg.norm(st.position - st.centroid0)) > 0.12
            ]
            if not targets:
                status_md.content = "Move or delete an object first, then click **3DGS Native Refine**."
                return

            status_md.content = f"Running 3DGS Native Refine on **{len(targets)}** hole(s) (~5-10s)..."
            t0 = time.time()

            # Remove temporary heuristic patches before exporting clean pre-refine scene
            for pid in list(self.patches.keys()):
                old_p = self.patches.pop(pid)
                if old_p.handle is not None:
                    old_p.handle.remove()

            tmp_dir = os.path.join(self.data_dir, ".refine_tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            pre_ply = self.export_edited(tmp_dir)
            out_ply = os.path.join(tmp_dir, "scene_refined.ply")
            holes_json = os.path.join(tmp_dir, "holes.json")

            holes_payload = []
            for st in targets:
                pts_w0 = st.xyz_local + st.centroid0[None, :]
                stride_h = max(1, len(pts_w0) // 4000)
                holes_payload.append(
                    {
                        "obj_id": int(st.obj_id),
                        "class_name": str(st.class_name),
                        "footprint_xyz": pts_w0[::stride_h].tolist(),
                    }
                )
            with open(holes_json, "w", encoding="utf-8") as f:
                _json.dump(holes_payload, f)

            cmd = [
                "/home/czl/miniconda3/envs/gsicpslam/bin/python",
                "/home/czl/Code/GS_ICP_SLAM/refine_edited_holes.py",
                "--in_ply", pre_ply,
                "--holes_json", holes_json,
                "--out_ply", out_ply,
                "--lama_path", self.lama_path,
                "--iters", "240",
            ]
            traj_file = os.path.join(self.data_dir, "traj_est.npy")
            if os.path.isfile(traj_file):
                cmd.extend(["--traj_path", traj_file])
            try:
                proc = _sp.run(cmd, capture_output=True, text=True, check=True)
                print(proc.stdout, flush=True)
            except _sp.CalledProcessError as exc:
                print(exc.stdout, exc.stderr, flush=True)
                status_md.content = f"3DGS Native Refine failed: `{exc.stderr[-200:]}`"
                return

            # Reload refined background + shadow-eroded support objects live into Viser
            ply = PlyData.read(out_ply)
            v = ply["vertex"].data
            xyz = np.stack([v["x"], v["y"], v["z"]], axis=1).astype(np.float32)
            f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1).astype(np.float32)
            rgb = np.clip(f_dc * SH_C0 + 0.5, 0.0, 1.0).astype(np.float32)
            raw_op = np.asarray(v["opacity"], dtype=np.float32)
            op = sigmoid(raw_op)
            raw_sc = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=1).astype(np.float32)
            sc = np.exp(raw_sc).astype(np.float32)
            rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1).astype(np.float32)
            rot = rot / np.maximum(np.linalg.norm(rot, axis=1, keepdims=True), 1e-8)
            oids = np.asarray(v["obj_id"], dtype=np.int32)
            covs = build_covariances(sc, rot)

            # Update background (includes newly optimized 3DGS hole Gaussians)
            bg_m = oids == 0
            if self.bg_state is not None and np.any(bg_m):
                self.bg_state.xyz_local = xyz[bg_m]
                self.bg_state.raw_scale = raw_sc[bg_m]
                self.bg_state.raw_rot = rot[bg_m]
                self.bg_state.raw_opacity = raw_op[bg_m]
                self.bg_state.rgb_orig = rgb[bg_m]
                self.bg_state.rgb_curr = rgb[bg_m].copy()
                self.bg_state.covariances = covs[bg_m]
                self.bg_state.opacities = op[bg_m, None]
                if self.bg_state.handle is not None:
                    self.bg_state.handle.remove()
                    self.bg_state.handle = None
                self._refresh_handle(server, self.bg_state, "/scene/bg")

            # Update any visible support objects whose shadow/rim splats were eroded cleanly
            for oid, ost in self.objects.items():
                if ost.deleted or not ost.visible:
                    continue
                om = oids == oid
                n_new_o = int(om.sum())
                if n_new_o > 0 and n_new_o != len(ost.xyz_local):
                    R_o = quat_wxyz_to_rotmat(ost.wxyz)
                    s_o = max(float(ost.scale), 1e-5)
                    xyz_loc = ((xyz[om] - ost.position[None, :]) @ R_o) / s_o
                    ost.xyz_local = xyz_loc.astype(np.float32)
                    ost.raw_scale = (raw_sc[om] - np.log(s_o)).astype(np.float32)
                    # Recover local rotation: q_local = q_obj^{-1} * q_world
                    q_inv = np.array([ost.wxyz[0], -ost.wxyz[1], -ost.wxyz[2], -ost.wxyz[3]], dtype=np.float32)
                    ost.raw_rot = quat_mul_wxyz(q_inv, rot[om])
                    ost.raw_opacity = raw_op[om]
                    ost.rgb_orig = rgb[om]
                    ost.rgb_curr = rgb[om].copy()
                    ost.covariances = build_covariances(np.exp(ost.raw_scale), ost.raw_rot)
                    ost.opacities = op[om, None]
                    if ost.handle is not None:
                        ost.handle.remove()
                        ost.handle = None
                    self._refresh_handle(server, ost)

            self._did_native_refine = True
            dt = time.time() - t0
            status_md.content = f"**3DGS Native Refine** finished **{len(targets)}** hole(s) in `{dt:.1f}s`!"
            sync_robot_fpv_if_active()

        @delete_btn.on_click
        def _(_):
            if self.selected_obj_id is None:
                return
            st = self.objects.get(self.selected_obj_id)
            if st is None or st.deleted:
                return
            self._push_undo()
            was_isolated = (isolate_state["active_oid"] == st.obj_id)
            st.deleted = True
            if was_isolated:
                exit_isolate(refresh=True)
            else:
                self._refresh_handle(server, st)
                obj_dropdown.options = build_dropdown_options()
            select_object(None)
            status_md.content = f"Deleted `#{st.obj_id}` ({st.class_name})."
            sync_robot_fpv_if_active()

        @undo_btn.on_click
        def _(_):
            if not self.undo_stack:
                status_md.content = "Nothing to undo."
                return
            snap = self.undo_stack.pop()
            obj_snap = snap["objects"]
            keep_patches = set(snap["patch_ids"])
            for pid in list(self.patches.keys()):
                if pid not in keep_patches:
                    self.patches[pid].deleted = True
                    self._refresh_handle(server, self.patches[pid], f"/scene/patch_{pid}")
                    del self.patches[pid]
            for oid, st in list(self.objects.items()):
                if oid not in obj_snap:
                    st.deleted = True
                    self._refresh_handle(server, st)
                    del self.objects[oid]
                else:
                    s = obj_snap[oid]
                    st.position = s["position"]
                    st.wxyz = s["wxyz"]
                    st.scale = s["scale"]
                    st.visible = s["visible"]
                    st.deleted = s["deleted"]
                    st.rgb_curr = s["rgb_curr"]
            self._refresh_all(server)
            obj_dropdown.options = build_dropdown_options()
            select_object(self.selected_obj_id)
            status_md.content = "Undid last edit."
            sync_robot_fpv_if_active()

        @reset_btn.on_click
        def _(_):
            self._push_undo()
            for pid in list(self.patches.keys()):
                old_p = self.patches.pop(pid)
                if old_p.handle is not None:
                    old_p.handle.remove()
            if self._did_native_refine:
                if self.bg_state is not None and self.bg_state.handle is not None:
                    self.bg_state.handle.remove()
                for st in self.objects.values():
                    if st.handle is not None:
                        st.handle.remove()
                self.objects = {}
                self._load_scene()
                self._did_native_refine = False
            else:
                for st in self.objects.values():
                    st.position = st.centroid0.copy()
                    st.wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                    st.scale = 1.0
                    st.visible = True
                    st.deleted = False
                    st.rgb_curr = st.rgb_orig.copy()
            isolate_state["active_oid"] = None
            if self.bg_state is not None:
                self.bg_state.visible = True
            self.syncing_ui = True
            try:
                bg_visible_cb.value = True
            finally:
                self.syncing_ui = False
            self._refresh_all(server)
            obj_dropdown.options = build_dropdown_options()
            select_object(self.selected_obj_id)
            status_md.content = "Reset all objects to original state."
            sync_robot_fpv_if_active()

        @export_btn.on_click
        def _(_):
            exit_isolate(refresh=True)
            out = self.export_edited()
            status_md.content = f"Exported to `{out}`."

        # Optional Section 5: Plug-in Embodied Robot Mode (disabled by default; zero startup overhead!)
        try:
            try:
                from embodied_robot_plugin import EmbodiedRobotPlugin
            except ImportError:
                from dualmap.applications.embodied_robot_plugin import EmbodiedRobotPlugin
            robot_plugin_ref["inst"] = EmbodiedRobotPlugin(
                self, server, click_select_cb, select_object, status_md, view_dropdown=view_dropdown
            )
        except Exception as _e:
            print(f"[Studio] Embodied Robot Plugin not loaded ({_e})")

        print(f"\n[Studio] Ready! Open http://localhost:{self.port} in your browser.\n")
        try:
            while True:
                rp = robot_plugin_ref["inst"]
                dt = rp.tick() if rp is not None else 1.0
                time.sleep(dt)
        except KeyboardInterrupt:
            print("[Studio] Shutting down.")


def main():
    parser = argparse.ArgumentParser(description="Interactive Instance-Level 3DGS Studio (Viser).")
    parser.add_argument(
        "--data_dir",
        default="/home/czl/Code/DualMap/output/gs_instance_room0",
        help="Directory containing scene_instances.ply and instances.pkl",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--min_opacity",
        type=float,
        default=0.05,
        help="Filter out near-transparent splats below this opacity for smoother WebGL FPS",
    )
    parser.add_argument("--max_scale", type=float, default=0.12, help="Filter oversized floaters (m)")
    parser.add_argument("--max_needle_ratio", type=float, default=8.0, help="Filter needle-like spiky splats (s_max/s_mid)")
    parser.add_argument("--no_clip", action="store_true", help="Skip loading MobileCLIP")
    args = parser.parse_args()

    studio = GSInstanceStudio(
        data_dir=args.data_dir,
        port=args.port,
        min_opacity=args.min_opacity,
        max_scale=args.max_scale,
        max_needle_ratio=args.max_needle_ratio,
        no_clip=args.no_clip,
    )
    studio.run()


if __name__ == "__main__":
    main()
