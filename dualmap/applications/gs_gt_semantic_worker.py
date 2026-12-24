"""Online Real-Time Ground-Truth Semantic IPC Worker for GS_ICP_SLAM (Replica GT).

Drop-in replacement for `gs_semantic_worker.py` using the exact same TCP IPC protocol:
  - Loads Replica `mesh_semantic.ply` + `info_semantic.json` and builds a 3D cKDTree once.
  - On each incoming keyframe `(kf_idx, rgb, depth, intrinsics, c2w)` from GS_ICP_SLAM Mapper:
      * Unprojects depth pixels into world space (subsampled 2x for ~15ms latency, upsampled nearest)
      * Queries GT cKDTree -> produces exact GT 2D `inst_mask (H, W int32)` in real time!
      * Returns `inst_mask` to Mapper so `_obj_id` updates live (and renders live in Rerun with `--vis`)
  - On `finish`:
      * Encodes observed GT class names with MobileCLIP-S2 and writes `instances.pkl` & `instances_summary.json`.

Usage:
  python -m applications.gs_gt_semantic_worker \
    --gt_scene_dir /home/czl/Code/data/Replica-Dataset/Replica_original/room_0 \
    --port 19527 [--include_bg]
"""

import argparse
import json
import os
import pickle
import socket
import struct
import time

import cv2
import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from applications.gs_bind_replica_gt import distinct_rgb, load_replica_gt_instances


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


class GTSemanticWorker:
    def __init__(
        self,
        gt_scene_dir: str,
        include_bg: bool = False,
        max_dist: float = 0.08,
        pixel_step: int = 2,
        clip_model_name: str = "MobileCLIP-S2",
        clip_pretrained: str = "datacompdr",
    ):
        t0 = time.time()
        self.gt_scene_dir = gt_scene_dir
        self.include_bg = include_bg
        self.max_dist = max_dist
        self.pixel_step = max(1, int(pixel_step))
        self.clip_model_name = clip_model_name
        self.clip_pretrained = clip_pretrained

        print(f"[GTWorker] Loading Replica GT mesh from {gt_scene_dir} (include_bg={include_bg})...", flush=True)
        self.ref_xyz, self.ref_oid, self.clean_meta = load_replica_gt_instances(
            gt_scene_dir, include_bg=include_bg
        )
        self.tree = cKDTree(self.ref_xyz)
        self.seen_oids: set[int] = set()
        self.processed_frames = 0
        print(
            f"[GTWorker] Ready in {time.time() - t0:.1f}s "
            f"({len(self.ref_xyz):,} GT surface pts, {len(self.clean_meta)} GT instances).",
            flush=True,
        )

    def process_frame(self, kf_idx: int, depth: np.ndarray, K: np.ndarray, c2w: np.ndarray) -> np.ndarray:
        t0 = time.time()
        H, W = depth.shape[:2]
        s = self.pixel_step
        d_sub = depth[::s, ::s]
        Hs, Ws = d_sub.shape

        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        us = np.arange(0, W, s, dtype=np.float32)
        vs = np.arange(0, H, s, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)

        valid = (d_sub > 0.05) & np.isfinite(d_sub)
        mask_sub = np.zeros((Hs, Ws), dtype=np.int32)
        if np.any(valid):
            z = d_sub[valid]
            x = (uu[valid] - cx) * z / fx
            y = (vv[valid] - cy) * z / fy
            pts_cam = np.stack([x, y, z], axis=1)
            R = c2w[:3, :3].astype(np.float32)
            t = c2w[:3, 3].astype(np.float32)
            pts_w = pts_cam @ R.T + t[None, :]

            dists, nn_idx = self.tree.query(pts_w, k=1, workers=-1)
            oids = self.ref_oid[nn_idx].astype(np.int32)
            oids[dists > self.max_dist] = 0
            mask_sub[valid] = oids

            for oid in np.unique(oids):
                if oid > 0:
                    self.seen_oids.add(int(oid))

        if s > 1:
            inst_mask = cv2.resize(mask_sub.astype(np.uint16), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        else:
            inst_mask = mask_sub

        self.processed_frames += 1
        dt_ms = (time.time() - t0) * 1000.0
        if self.processed_frames % 10 == 1:
            print(
                f"[GTWorker] KF {kf_idx:4d} | seen_gt_objs={len(self.seen_oids):2d} | {dt_ms:.1f} ms",
                flush=True,
            )
        return inst_mask

    def finalize_and_export(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        active_oids = sorted(oid for oid in self.seen_oids if oid in self.clean_meta)
        unique_names = sorted({self.clean_meta[oid]["class_name"] for oid in active_oids})

        name_to_ft = {}
        if unique_names:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model, _, _ = open_clip.create_model_and_transforms(
                self.clip_model_name, pretrained=self.clip_pretrained
            )
            model = model.to(device).eval()
            tokenizer = open_clip.get_tokenizer(self.clip_model_name)
            with torch.no_grad():
                toks = tokenizer(unique_names).to(device)
                feats = F.normalize(model.encode_text(toks).float(), dim=-1).cpu().numpy()
            name_to_ft = {name: feats[i] for i, name in enumerate(unique_names)}

        instances = []
        for oid in active_oids:
            meta = self.clean_meta[oid]
            pts_m = self.ref_xyz[self.ref_oid == oid]
            bbox_min = pts_m.min(axis=0).tolist() if len(pts_m) > 0 else [0.0, 0.0, 0.0]
            bbox_max = pts_m.max(axis=0).tolist() if len(pts_m) > 0 else [0.0, 0.0, 0.0]
            centroid = pts_m.mean(axis=0).tolist() if len(pts_m) > 0 else [0.0, 0.0, 0.0]
            instances.append(
                {
                    "obj_id": int(oid),
                    "uid": f"gt_obj_{meta['gt_object_id']}",
                    "gt_object_id": int(meta["gt_object_id"]),
                    "class_id": int(meta["class_id"]),
                    "class_name": meta["class_name"],
                    "clip_ft": name_to_ft[meta["class_name"]].astype(np.float32),
                    "color": distinct_rgb(oid),
                    "bbox_min": bbox_min,
                    "bbox_max": bbox_max,
                    "centroid": centroid,
                    "num_pcd_points": int(len(pts_m)),
                }
            )

        pkl_path = os.path.join(output_dir, "instances.pkl")
        with open(pkl_path, "wb") as f:
            pickle.dump(instances, f)
        summary = [{k: v for k, v in inst.items() if k != "clip_ft"} for inst in instances]
        with open(os.path.join(output_dir, "instances_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"[GTWorker] Finalized {len(instances)} GT instances -> {pkl_path}", flush=True)
        return {}, len(instances)

    def serve(self, host: str = "127.0.0.1", port: int = 19527, single_session: bool = True):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        print(f"[GTWorker] Listening on {host}:{port} ...", flush=True)
        try:
            while True:
                conn, addr = srv.accept()
                print(f"[GTWorker] Connected by {addr}", flush=True)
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
                                depth = np.frombuffer(payload[rgb_bytes:], dtype=np.float32).reshape(H, W).copy()
                                inst_mask = self.process_frame(kf_idx, depth, K, c2w)
                                send_msg(
                                    conn,
                                    {
                                        "type": "result",
                                        "kf_idx": kf_idx,
                                        "H": H,
                                        "W": W,
                                        "remap": {},
                                    },
                                    inst_mask.tobytes(),
                                )
                            elif msg_type == "finish":
                                out_dir = header.get("output_dir", "./output/gs_online_gt")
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
                    except ConnectionError:
                        print("[GTWorker] Client disconnected.", flush=True)
                if single_session:
                    break
        finally:
            srv.close()


def main():
    parser = argparse.ArgumentParser(description="Online Real-Time Replica GT Semantic IPC Worker")
    parser.add_argument("--gt_scene_dir", default="/home/czl/Code/data/Replica-Dataset/Replica_original/room_0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19527)
    parser.add_argument("--include_bg", action="store_true", help="Include wall/floor/ceiling as GT instances")
    parser.add_argument("--max_dist", type=float, default=0.08)
    parser.add_argument("--pixel_step", type=int, default=2, help="Unprojection stride for fast real-time masking")
    parser.add_argument("--keep_alive", action="store_true")
    args = parser.parse_args()

    worker = GTSemanticWorker(
        gt_scene_dir=args.gt_scene_dir,
        include_bg=args.include_bg,
        max_dist=args.max_dist,
        pixel_step=args.pixel_step,
    )
    worker.serve(host=args.host, port=args.port, single_session=not args.keep_alive)


if __name__ == "__main__":
    main()
