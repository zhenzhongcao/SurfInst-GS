"""Asynchronous TCP IPC client for coupling GS_ICP_SLAM Mapper with DualMap SemanticWorker."""

import json
import queue
import socket
import struct
import threading
import time

import numpy as np
import torch


def _recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("SemanticWorker closed connection")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(conn):
    header_len = struct.unpack("!I", _recv_exact(conn, 4))[0]
    header = json.loads(_recv_exact(conn, header_len).decode("utf-8"))
    payload_len = struct.unpack("!I", _recv_exact(conn, 4))[0]
    payload = _recv_exact(conn, payload_len) if payload_len > 0 else b""
    return header, payload


def _send_msg(conn, header, payload=b""):
    h_bytes = json.dumps(header).encode("utf-8")
    conn.sendall(
        struct.pack("!I", len(h_bytes))
        + h_bytes
        + struct.pack("!I", len(payload))
        + payload
    )


class SemanticIPCClient:
    """Runs TCP I/O on a background thread so Mapper never blocks on DualMap inference."""

    def __init__(self, host="127.0.0.1", port=19527, connect_timeout=30.0):
        self.host = host
        self.port = int(port)
        self.conn = self._connect_with_retry(connect_timeout)
        self.send_q = queue.Queue()
        self.recv_q = queue.Queue()
        self.done_event = threading.Event()
        self.final_remap = {}
        self.final_num_instances = 0
        self.sent_count = 0
        self.recv_count = 0
        self.error = None

        self.worker_thread = threading.Thread(target=self._io_loop, daemon=True)
        self.worker_thread.start()

    def _connect_with_retry(self, timeout):
        t0 = time.time()
        while True:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((self.host, self.port))
                print(f"[SemanticIPC] Connected to DualMap SemanticWorker at {self.host}:{self.port}", flush=True)
                return sock
            except OSError:
                if time.time() - t0 > timeout:
                    raise TimeoutError(
                        f"Could not connect to DualMap SemanticWorker at {self.host}:{self.port} within {timeout}s"
                    )
                time.sleep(0.5)

    def enqueue_keyframe(self, kf_idx, cam, cam_intrinsic):
        # original_image is (3, H, W) float in [0, 1] RGB
        rgb = (
            torch.clamp(cam.original_image.detach().cpu(), 0.0, 1.0)
            .permute(1, 2, 0)
            .numpy()
            * 255.0
        ).astype(np.uint8)
        depth = cam.original_depth_image.detach().cpu().squeeze(0).numpy().astype(np.float32)
        if hasattr(cam, "static_mask"):
            sm = cam.static_mask.detach().cpu().squeeze(0).numpy()
            if sm.shape == depth.shape:
                depth = depth * (sm > 0.5).astype(np.float32)
        # world_view_transform is W2C^T -> W2C = wvt.T -> C2W = inv(W2C)
        w2c = cam.world_view_transform.detach().cpu().transpose(0, 1).numpy().astype(np.float64)
        c2w = np.linalg.inv(w2c)
        self.send_q.put(("frame", int(kf_idx), rgb, depth, cam_intrinsic.astype(np.float32), c2w))
        self.sent_count += 1

    def poll_results(self):
        out = []
        while True:
            try:
                out.append(self.recv_q.get_nowait())
            except queue.Empty:
                break
        return out

    def finish(self, output_dir):
        print(
            f"[SemanticIPC] Finishing... waiting for DualMap to drain "
            f"(sent={self.sent_count}, recv={self.recv_count})",
            flush=True,
        )
        self.send_q.put(("finish", output_dir))
        self.done_event.wait(timeout=600.0)
        remaining = self.poll_results()
        return remaining, self.final_remap

    def _io_loop(self):
        try:
            while True:
                item = self.send_q.get()
                kind = item[0]
                if kind == "frame":
                    _, kf_idx, rgb, depth, K, c2w = item
                    H, W = rgb.shape[:2]
                    header = {
                        "type": "frame",
                        "kf_idx": kf_idx,
                        "H": H,
                        "W": W,
                        "intrinsics": K.tolist(),
                        "c2w": c2w.tolist(),
                    }
                    payload = np.ascontiguousarray(rgb).tobytes() + np.ascontiguousarray(depth).tobytes()
                    _send_msg(self.conn, header, payload)
                    resp_h, resp_p = _recv_msg(self.conn)
                    if resp_h.get("type") == "result":
                        rH, rW = int(resp_h["H"]), int(resp_h["W"])
                        inst_mask = np.frombuffer(resp_p, dtype=np.int32).reshape(rH, rW).copy()
                        remap = {int(k): int(v) for k, v in resp_h.get("remap", {}).items()}
                        self.recv_q.put((int(resp_h["kf_idx"]), inst_mask, remap))
                        self.recv_count += 1
                elif kind == "finish":
                    _, output_dir = item
                    _send_msg(self.conn, {"type": "finish", "output_dir": output_dir})
                    resp_h, _ = _recv_msg(self.conn)
                    self.final_remap = {int(k): int(v) for k, v in resp_h.get("remap", {}).items()}
                    self.final_num_instances = int(resp_h.get("num_instances", 0))
                    self.done_event.set()
                    break
        except Exception as e:
            self.error = e
            print(f"[SemanticIPC] Error in IO thread: {e}", flush=True)
            self.done_event.set()
        finally:
            try:
                self.conn.close()
            except Exception:
                pass
