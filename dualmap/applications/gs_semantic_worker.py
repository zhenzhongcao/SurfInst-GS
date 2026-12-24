"""DualMap Online Semantic IPC Worker for GS_ICP_SLAM (Phase 2).

Runs in the `dualmap` conda environment and serves a lightweight TCP IPC endpoint.
Protocol (length-prefixed frames):
  [4B uint32 header_len][header_json bytes][4B uint32 payload_len][payload bytes]

Requests from GS_ICP_SLAM Mapper:
  1. {"type": "frame", "kf_idx": int, "H": int, "W": int, "intrinsics": 3x3, "c2w": 4x4}
     payload = rgb (H,W,3 uint8) + depth (H,W float32)
     -> Reply: {"type": "result", "kf_idx": int, "H": int, "W": int, "remap": {old_id: new_id}}
               payload = inst_mask (H,W int32)
  2. {"type": "finish", "output_dir": str}
     -> Runs LocalMapManager.end_process(), writes instances.pkl + instances_summary.json
     -> Reply: {"type": "done", "remap": {old_id: new_id}, "num_instances": int}
"""

import argparse
import colorsys
import json
import os
import pickle
import socket
import struct
import time

import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from utils.local_map_manager import LocalMapManager
from utils.object_detector import Detector
from utils.types import DataInput
from utils.visualizer import ReRunVisualizer


def distinct_rgb(idx: int) -> list:
    hue = (idx * 0.618033988749895) % 1.0
    sat = 0.75 if (idx % 2 == 0) else 0.90
    val = 0.92 if (idx % 3 != 0) else 0.78
    return [float(c) for c in colorsys.hsv_to_rgb(hue, sat, val)]


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Peer closed connection")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket):
    header_len = struct.unpack("!I", recv_exact(conn, 4))[0]
    header = json.loads(recv_exact(conn, header_len).decode("utf-8"))
    payload_len = struct.unpack("!I", recv_exact(conn, 4))[0]
    payload = recv_exact(conn, payload_len) if payload_len > 0 else b""
    return header, payload


def send_msg(conn: socket.socket, header: dict, payload: bytes = b"") -> None:
    h_bytes = json.dumps(header).encode("utf-8")
    conn.sendall(
        struct.pack("!I", len(h_bytes))
        + h_bytes
        + struct.pack("!I", len(payload))
        + payload
    )


class DualMapSemanticWorker:
    def __init__(self, config_dir: str, overrides: list = None):
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="runner_dataset", overrides=overrides or [])
        OmegaConf.set_struct(cfg, False)
        cfg.use_rerun = False
        cfg.use_parallel = False
        cfg.run_local_mapping_only = True
        cfg.save_detection = False
        cfg.visualize_detection = False
        cfg.save_local_map = False
        cfg.save_global_map = False
        self.cfg = cfg

        print("[SemanticWorker] Initializing DualMap Detector & LocalMapManager...", flush=True)
        self.visualizer = ReRunVisualizer(cfg)
        self.visualizer.set_use_rerun(False)
        self.detector = Detector(cfg)
        self.lmm = LocalMapManager(cfg)
        self.class_names = self.detector.obj_classes.get_classes_arr()

        self.uid_to_oid: dict[str, int] = {}
        self.next_oid: int = 1
        self.active_oids: set[int] = set()
        self.processed_frames: int = 0
        print("[SemanticWorker] Ready.")

    def _resolve_uid(self, uid_str: str) -> str:
        seen = set()
        cur = uid_str
        while cur in self.lmm.merge_history and cur not in seen:
            seen.add(cur)
            cur = self.lmm.merge_history[cur]
        return cur

    def _get_or_alloc_oid(self, uid_str: str) -> int:
        uid_str = self._resolve_uid(uid_str)
        if uid_str not in self.uid_to_oid:
            self.uid_to_oid[uid_str] = self.next_oid
            self.next_oid += 1
        return self.uid_to_oid[uid_str]

    def _collect_remaps(self) -> dict[str, int]:
        """Compute old_oid -> new_oid remap for merged or eliminated LocalObjects."""
        live_uids = {str(obj.uid) for obj in self.lmm.local_map}
        for uid in live_uids:
            self._get_or_alloc_oid(uid)

        remap: dict[str, int] = {}
        # 1. Explicit merges
        for old_uid, target_uid in list(self.lmm.merge_history.items()):
            final_uid = self._resolve_uid(target_uid)
            if old_uid in self.uid_to_oid:
                old_oid = self.uid_to_oid[old_uid]
                if final_uid in live_uids:
                    new_oid = self._get_or_alloc_oid(final_uid)
                else:
                    new_oid = 0
                if old_oid != new_oid and old_oid in self.active_oids:
                    remap[str(old_oid)] = int(new_oid)
                    self.active_oids.discard(old_oid)
                    if new_oid > 0:
                        self.active_oids.add(new_oid)

        # 2. Any previously active oid whose uid is no longer live (e.g. eliminated noise)
        live_oids = {self.uid_to_oid[u] for u in live_uids if u in self.uid_to_oid}
        for oid in list(self.active_oids):
            if oid not in live_oids:
                remap[str(oid)] = 0
                self.active_oids.discard(oid)

        self.active_oids.update(live_oids)
        return remap

    def process_frame(self, kf_idx: int, rgb: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, c2w: np.ndarray):
        t0 = time.time()
        H, W = rgb.shape[:2]
        data_input = DataInput(
            idx=kf_idx,
            time_stamp=float(kf_idx),
            color=rgb,
            depth=depth,
            color_name=f"kf_{kf_idx:06d}",
            intrinsics=intrinsics,
            pose=c2w,
        )

        self.detector.set_data_input(data_input)
        self.detector.process_detections()
        self.detector.calculate_observations()
        curr_obs = self.detector.get_curr_observations()
        self.detector.update_state()
        self.detector.update_data()

        self.lmm.set_curr_idx(kf_idx)
        self.lmm.process_observations(curr_obs)
        remap = self._collect_remaps()

        live_uids = {str(obj.uid) for obj in self.lmm.local_map}
        inst_mask = np.zeros((H, W), dtype=np.int32)
        # Paint largest masks first so smaller foreground objects stay on top
        paint_items = []
        for obs in curr_obs:
            uid = getattr(obs, "matched_obj_uid", None)
            mask = getattr(obs, "mask", None)
            if uid is None or mask is None or mask.size == 0:
                continue
            final_uid = self._resolve_uid(str(uid))
            if final_uid not in live_uids:
                continue
            oid = self._get_or_alloc_oid(final_uid)
            self.active_oids.add(oid)
            area = int(np.count_nonzero(mask))
            paint_items.append((area, oid, mask))

        paint_items.sort(key=lambda x: -x[0])
        for _, oid, mask in paint_items:
            m_bool = mask.astype(bool)
            if m_bool.shape == (H, W):
                inst_mask[m_bool] = oid

        self.processed_frames += 1
        dt_ms = (time.time() - t0) * 1000.0
        print(
            f"[SemanticWorker] KF {kf_idx:4d} | obs={len(curr_obs):2d} | "
            f"live_objs={len(self.lmm.local_map):2d} | remaps={len(remap)} | {dt_ms:.0f} ms",
            flush=True,
        )
        return inst_mask, remap

    def finalize_and_export(self, output_dir: str):
        print("[SemanticWorker] Running LocalMapManager.end_process()...", flush=True)
        self.lmm.end_process()
        final_remap = self._collect_remaps()

        os.makedirs(output_dir, exist_ok=True)
        instances = []
        for obj in self.lmm.local_map:
            uid_str = str(obj.uid)
            oid = self._get_or_alloc_oid(uid_str)
            cid = int(getattr(obj, "class_id", -1))
            cname = self.class_names[cid] if (0 <= cid < len(self.class_names)) else f"class_{cid}"
            clip_ft = np.asarray(obj.clip_ft, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(clip_ft))
            if norm > 1e-8:
                clip_ft = clip_ft / norm
            pts = np.asarray(obj.pcd.points, dtype=np.float32) if obj.pcd is not None else np.zeros((0, 3), dtype=np.float32)
            bbox_min = pts.min(axis=0).tolist() if len(pts) > 0 else [0.0, 0.0, 0.0]
            bbox_max = pts.max(axis=0).tolist() if len(pts) > 0 else [0.0, 0.0, 0.0]
            centroid = pts.mean(axis=0).tolist() if len(pts) > 0 else [0.0, 0.0, 0.0]

            instances.append(
                {
                    "obj_id": int(oid),
                    "uid": uid_str,
                    "class_id": cid,
                    "class_name": cname,
                    "clip_ft": clip_ft,
                    "color": distinct_rgb(oid),
                    "bbox_min": bbox_min,
                    "bbox_max": bbox_max,
                    "centroid": centroid,
                    "num_pcd_points": int(len(pts)),
                }
            )

        pkl_path = os.path.join(output_dir, "instances.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(instances, f)

        summary = [{k: v for k, v in inst.items() if k != "clip_ft"} for inst in instances]
        json_path = os.path.join(output_dir, "instances_summary.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        clip_meta = {
            "model_name": str(self.cfg.clip.model_name),
            "pretrained": str(self.cfg.clip.pretrained),
            "clip_length": int(self.cfg.clip.clip_length),
            "yolo": str(self.cfg.yolo.model_path),
            "sam": str(self.cfg.sam.model_path),
            "fastsam": str(self.cfg.fastsam.model_path),
        }
        with open(os.path.join(output_dir, "clip_meta.json"), "w", encoding="utf-8") as f:
            json.dump(clip_meta, f, indent=2)

        # Save denoised 3D reference point clouds (objects + layout background) for clean post-polish 3D binding
        ref_pts_list, ref_ids_list = [], []
        for obj in self.lmm.local_map:
            oid = self._get_or_alloc_oid(str(obj.uid))
            pts = np.asarray(obj.pcd.points, dtype=np.float32) if obj.pcd is not None else np.zeros((0, 3), dtype=np.float32)
            if len(pts) > 0:
                ref_pts_list.append(pts)
                ref_ids_list.append(np.full(len(pts), oid, dtype=np.int32))
        layout_pcd = self.detector.get_layout_pointcloud()
        if layout_pcd is not None and len(layout_pcd.points) > 0:
            lpts = np.asarray(layout_pcd.points, dtype=np.float32)
            ref_pts_list.append(lpts)
            ref_ids_list.append(np.zeros(len(lpts), dtype=np.int32))
        if ref_pts_list:
            np.savez(
                os.path.join(output_dir, "ref_pcds.npz"),
                pts=np.concatenate(ref_pts_list, axis=0),
                ids=np.concatenate(ref_ids_list, axis=0),
            )

        print(
            f"[SemanticWorker] Finalized {len(instances)} instances -> {pkl_path} "
            f"(final remaps: {len(final_remap)})",
            flush=True,
        )
        return final_remap, len(instances)

    def serve(self, host: str = "127.0.0.1", port: int = 19527, single_session: bool = True):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        print(f"[SemanticWorker] Listening on {host}:{port} ...", flush=True)
        try:
            while True:
                conn, addr = srv.accept()
                print(f"[SemanticWorker] Connected by {addr}", flush=True)
                with conn:
                    try:
                        while True:
                            header, payload = recv_msg(conn)
                            msg_type = header.get("type")
                            if msg_type == "frame":
                                kf_idx = int(header["kf_idx"])
                                H, W = int(header["H"]), int(header["W"])
                                K = np.asarray(header["intrinsics"], dtype=np.float32)
                                c2w = np.asarray(header["c2w"], dtype=np.float64)
                                rgb_bytes = H * W * 3
                                rgb = np.frombuffer(payload[:rgb_bytes], dtype=np.uint8).reshape(H, W, 3).copy()
                                depth = np.frombuffer(payload[rgb_bytes:], dtype=np.float32).reshape(H, W, 1).copy()
                                inst_mask, remap = self.process_frame(kf_idx, rgb, depth, K, c2w)
                                send_msg(
                                    conn,
                                    {
                                        "type": "result",
                                        "kf_idx": kf_idx,
                                        "H": H,
                                        "W": W,
                                        "remap": remap,
                                    },
                                    inst_mask.tobytes(),
                                )
                            elif msg_type == "finish":
                                out_dir = header.get("output_dir", "./output/gs_online")
                                final_remap, n_inst = self.finalize_and_export(out_dir)
                                send_msg(
                                    conn,
                                    {
                                        "type": "done",
                                        "remap": final_remap,
                                        "num_instances": n_inst,
                                    },
                                )
                                break
                            else:
                                print(f"[SemanticWorker] Unknown message type: {msg_type}", flush=True)
                    except ConnectionError:
                        print("[SemanticWorker] Client disconnected.", flush=True)
                if single_session:
                    break
        finally:
            srv.close()


PROFILE_OVERRIDES = {
    "fast": [],
    "hq": [
        "yolo.model_path=model/yolov8x-worldv2.pt",
        "sam.model_path=model/sam_b.pt",
        "fastsam.model_path=model/FastSAM-x.pt",
    ],
    "sam2": [
        "yolo.model_path=model/yolov8x-worldv2.pt",
        "sam.model_path=model/sam2.1_b.pt",
        "fastsam.model_path=model/FastSAM-x.pt",
    ],
    "sam2_l": [
        "yolo.model_path=model/yolov8x-worldv2.pt",
        "sam.model_path=model/sam2.1_l.pt",
        "fastsam.model_path=model/FastSAM-x.pt",
    ],
}


def main():
    parser = argparse.ArgumentParser(description="DualMap Online Semantic IPC Worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19527)
    parser.add_argument("--config_dir", default="/home/czl/Code/DualMap/config")
    parser.add_argument("--profile", choices=["fast", "hq", "sam2", "sam2_l"], default="fast", help="fast (real-time), hq, sam2 (SAM 2.1 Base), or sam2_l (SAM 2.1 Large)")
    parser.add_argument("--keep_alive", action="store_true", help="Keep accepting new sessions")
    args = parser.parse_args()

    overrides = PROFILE_OVERRIDES[args.profile]
    print(f"[SemanticWorker] Profile={args.profile} | overrides={overrides}", flush=True)
    worker = DualMapSemanticWorker(config_dir=args.config_dir, overrides=overrides)
    worker.serve(host=args.host, port=args.port, single_session=not args.keep_alive)


if __name__ == "__main__":
    main()
