#!/usr/bin/env python3
"""Deterministic 1600x900 MP4 Demo Recorder for SurfInst-GS Embodied Robot Mode.

Drives GSInstanceStudio + EmbodiedRobotPlugin directly through the exact VLM task
keyframes, captures pristine full-bleed 1600x900 WebGL renders via headless Chrome +
Viser camera.get_render(), composites the crisp VLM Task Progress bar and
Robot First-Person RGB (CUDA 3DGS) + Aligned Top-Down Map HUD, and encodes a
web-ready H.264 MP4 (+faststart).

Usage:
  /home/czl/miniconda3/envs/dualmap/bin/python scripts/record_embodied_demos.py \
      --scene room0 --out docs/assets/videos/surfinst_gs_embodied_room0.mp4
"""
import argparse
import os
import socket
import subprocess
import sys
import time
import cv2
import numpy as np
import viser

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
APPS_DIR = os.path.join(REPO_ROOT, "dualmap", "applications")
if APPS_DIR not in sys.path:
    sys.path.insert(0, APPS_DIR)

from gs_instance_studio import GSInstanceStudio
from embodied_robot_plugin import EmbodiedRobotPlugin


SCENE_PRESETS = {
    "room0": {
        "data_dir": "/home/czl/Code/DualMap/output/gs_contrastive_room0",
        "prompt": "Pick up the blue cushion and place it on the small stool.",
        "badge": "SurfInst-GS  |  Embodied Mobile Manipulation  |  Replica room0",
    },
    "office3": {
        "data_dir": "/home/czl/Code/DualMap/output/gs_contrastive_office3",
        "prompt": "Place the blue trash can on the white table.",
        "badge": "SurfInst-GS  |  Embodied Mobile Manipulation  |  Replica office3",
    },
}


class _DummyVal:
    def __init__(self, val=False):
        self.value = val
        self.content = ""


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _launch_chrome(url: str, use_headless: bool = True):
    env = os.environ.copy()
    env.setdefault("DISPLAY", ":1")
    cmd = [
        "/usr/bin/google-chrome",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--ignore-gpu-blocklist",
        "--enable-webgl",
        # Headless Chrome reserves 143 px for top browser chrome -> 1600x1043 gives an EXACT 1600x900 (16:9, diff=0.0)
        # WebGL canvas so Viser GaussianSplats shader and Three.js OBB lines/meshes share the 100% identical projection!
        "--window-size=1600,1043",
        "--disable-gpu-sandbox",
        "--autoplay-policy=no-user-gesture-required",
        "--user-data-dir=/tmp/viser_rec_chrome_profile",
    ]
    if use_headless:
        cmd += ["--headless=new", "--use-gl=angle", "--use-angle=gl"]
    else:
        cmd += ["--app=" + url]
    if use_headless:
        cmd.append(url)
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _overlay_card(canvas: np.ndarray, img: np.ndarray, x: int, y: int,
                  border_color=(30, 41, 59), border_px: int = 2, shadow: int = 6):
    """Composite an RGB card onto canvas with a crisp dark border and subtle drop shadow."""
    H, W = canvas.shape[:2]
    ih, iw = img.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(W, x + iw + 2 * border_px)
    y1 = min(H, y + ih + 2 * border_px)
    # Soft drop shadow
    sx0 = min(W, x0 + shadow)
    sy0 = min(H, y0 + shadow)
    sx1 = min(W, x1 + shadow)
    sy1 = min(H, y1 + shadow)
    if sx1 > sx0 and sy1 > sy0:
        canvas[sy0:sy1, sx0:sx1] = (canvas[sy0:sy1, sx0:sx1].astype(np.float32) * 0.58).astype(np.uint8)
    # Border box
    canvas[y0:y1, x0:x1] = border_color
    # Content
    cx0, cy0 = x + border_px, y + border_px
    cx1, cy1 = min(W, cx0 + iw), min(H, cy0 + ih)
    canvas[cy0:cy1, cx0:cx1] = img[: cy1 - cy0, : cx1 - cx0]


def _draw_stage0_labels(canvas: np.ndarray, client, plugin: EmbodiedRobotPlugin):
    """Project crisp 2D callout badges for TARGET / DEST / Robot during Stage 0 global view
    (Viser CSS2D HTML labels are DOM overlays and not captured inside WebGL get_render)."""
    H, W = canvas.shape[:2]
    cam_pos = np.asarray(client.camera.position, dtype=np.float64)
    cam_look = np.asarray(client.camera.look_at, dtype=np.float64)
    fov = float(client.camera.fov)  # vertical FOV in radians
    fy = (0.5 * H) / max(np.tan(0.5 * fov), 1e-6)
    fx = fy
    cx, cy = 0.5 * W, 0.5 * H

    fwd = cam_look - cam_pos
    fwd_n = np.linalg.norm(fwd)
    if fwd_n < 1e-6:
        return
    fwd /= fwd_n
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(np.dot(fwd, up_hint)) > 0.98:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right /= (np.linalg.norm(right) + 1e-9)
    cam_up = np.cross(right, fwd)
    # Camera frame: +X right, +Y down, +Z forward
    R_w2c = np.stack([right, -cam_up, fwd], axis=0)

    def _proj(p3):
        pc = R_w2c @ (np.asarray(p3, dtype=np.float64) - cam_pos)
        if pc[2] <= 0.1:
            return None
        u = int(round(fx * pc[0] / pc[2] + cx))
        v = int(round(fy * pc[1] / pc[2] + cy))
        if 40 <= u < W - 40 and 120 <= v < H - 40:
            return (u, v)
        return None

    sh = plugin.state.get("stage_hud", {}).get("s0", {})
    oid_t = sh.get("best_oid")
    oid_d = sh.get("dest_oid")
    items = []
    if oid_t is not None and oid_t in plugin.studio.objects:
        st = plugin.studio.objects[oid_t]
        p = st.position.astype(np.float64) + np.array([0.0, 0.0, 0.35])
        items.append((p, f"TARGET: #{oid_t} {st.class_name}", (234, 179, 8), (15, 23, 42)))
    if oid_d is not None and oid_d in plugin.studio.objects:
        st = plugin.studio.objects[oid_d]
        p = st.position.astype(np.float64) + np.array([0.0, 0.0, 0.38])
        items.append((p, f"DEST: #{oid_d} {st.class_name}", (168, 85, 247), (255, 255, 255)))
    if plugin.robot is not None:
        p = plugin.robot.base_pos.astype(np.float64) + np.array([0.0, 0.0, 1.35])
        items.append((p, "Robot", (37, 99, 235), (255, 255, 255)))

    for p3, text, bg_rgb, fg_rgb in items:
        uv = _proj(p3)
        if uv is None:
            continue
        u, v = uv
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        pad_x, pad_y = 10, 6
        x0 = max(10, min(W - tw - 2 * pad_x - 10, u - (tw + 2 * pad_x) // 2))
        y0 = max(125, min(H - th - 2 * pad_y - 10, v - th - 2 * pad_y - 14))
        x1, y1 = x0 + tw + 2 * pad_x, y0 + th + 2 * pad_y
        # Leader line + dot
        cv2.line(canvas, (u, v), ((x0 + x1) // 2, y1), bg_rgb, 2, cv2.LINE_AA)
        cv2.circle(canvas, (u, v), 5, bg_rgb, -1, cv2.LINE_AA)
        cv2.circle(canvas, (u, v), 5, (255, 255, 255), 1, cv2.LINE_AA)
        # Pill background + crisp border
        cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x1 + 1, y1 + 1), (255, 255, 255), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), bg_rgb, -1)
        cv2.putText(canvas, text, (x0 + pad_x, y1 - pad_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, fg_rgb, 2, cv2.LINE_AA)


def _draw_footer_badge(canvas: np.ndarray, badge_text: str):
    H, W = canvas.shape[:2]
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    x0, y0 = 16, H - th - 24
    x1, y1 = x0 + tw + 22, H - 10
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (roi * 0.25 + np.array([15, 23, 42], dtype=np.float32) * 0.75).astype(np.uint8)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (56, 189, 248), 1)
    cv2.putText(canvas, badge_text, (x0 + 11, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 245, 249), 1, cv2.LINE_AA)


def record_scene(scene_key: str, out_path: str, fps: int = 20,
                 test_frame_path: str = "", use_headless: bool = True,
                 crf: int = 21, hold_end_sec: float = 2.2):
    cfg = SCENE_PRESETS[scene_key]
    data_dir = cfg["data_dir"]
    prompt = cfg["prompt"]
    badge = cfg["badge"]
    port = _pick_free_port()

    print(f"[Rec] Loading scene '{scene_key}' from {data_dir} on port {port} ...")
    studio = GSInstanceStudio(
        data_dir=data_dir,
        port=port,
        min_opacity=0.08,
        max_scale=0.085,
        max_needle_ratio=5.5,
    )
    server = viser.ViserServer(host="127.0.0.1", port=port)
    server.gui.configure_theme(control_layout="floating", show_logo=False)
    server.scene.set_up_direction("+z")
    studio._refresh_all(server)

    plugin = EmbodiedRobotPlugin(
        studio, server, _DummyVal(False), lambda oid: None, _DummyVal(""), view_dropdown=None
    )

    chrome = _launch_chrome(f"http://127.0.0.1:{port}", use_headless=use_headless)
    ffmpeg_proc = None
    try:
        print("[Rec] Waiting for Chrome WebGL client to connect...")
        t0 = time.time()
        client = None
        while time.time() - t0 < 35.0:
            clients = server.get_clients()
            if clients:
                client = next(iter(clients.values()))
                break
            time.sleep(0.25)
        if client is None:
            raise RuntimeError("Timed out waiting for Chrome to connect to Viser!")
        print(f"[Rec] Chrome connected (id={client.client_id}) after {time.time() - t0:.1f}s (aspect={client.camera.aspect:.6f}, target={16/9:.6f}). Letting splats upload...")
        time.sleep(3.5)

        # Enable robot plugin (keep Viser HTML HUD panels hidden; we composite native-res HUD cleanly in Python!)
        plugin.enabled = True
        plugin._lazy_init()
        plugin.robot.set_visible(True)
        if plugin.hud_panel is not None:
            plugin.hud_panel.visible = False
        if plugin.banner_panel is not None:
            plugin.banner_panel.visible = False
        plugin.cb_follow_cam.value = True
        plugin.cb_poly.value = True

        print(f"[Rec] Executing VLM task: {prompt!r}")
        plugin.cmd_in.value = prompt
        plugin.execute_vlm_command()
        with plugin.state["lock"]:
            plugin.state["playing"] = False
            kfs = list(plugin.state["keyframes"])
        print(f"[Rec] Plan ready: {len(kfs)} keyframes (~{len(kfs) / fps:.1f}s at {fps} FPS).")

        def _render_composite(idx: int, kf: dict, is_last: bool, settle_s: float) -> np.ndarray:
            target_stage = "done" if is_last else kf["stage"]
            prev_shot = plugin._cam_locked_stage
            plugin._set_visual_stage(target_stage)
            plugin._apply_keyframe(kf, trigger_events=True)
            plugin._update_follow_camera(stage=target_stage, snap=False, leg_t=kf.get("leg_t", 0.0))
            shot_changed = (plugin._cam_locked_stage != prev_shot)

            ev = kf.get("event")
            wait_t = settle_s
            if ev in ("view_semantic", "view_heatmap", "view_rgb", "attach", "place"):
                wait_t = max(wait_t, 0.90)
            elif shot_changed:
                wait_t = max(wait_t, 0.16)
            time.sleep(wait_t)

            # Flush one extra tiny render sync after heavy view switches so WebGL buffer is 100% settled
            if ev in ("view_semantic", "view_heatmap", "view_rgb"):
                _ = client.camera.get_render(height=225, width=400, transport_format="jpeg")
                time.sleep(0.18)

            frame = client.camera.get_render(height=900, width=1600, transport_format="jpeg")
            if frame.shape[0] != 900 or frame.shape[1] != 1600:
                frame = cv2.resize(frame, (1600, 900), interpolation=cv2.INTER_AREA)
            frame = np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)

            prog = 1.0 if is_last else float(idx) / max(len(kfs) - 1, 1)
            stg_p = 1.0 if is_last else float(kf.get("stage_prog", prog))
            phase_tag = "Done" if is_last else kf["phase"]

            # 1) Top VLM Task Progress Banner (920x94 -> balanced 1040x106 at x=450, y=14)
            banner = plugin.hud.render_banner(
                prompt_text=plugin.state.get("active_prompt", prompt),
                step_labels=plugin.state.get("step_labels", []),
                active_stage=target_stage,
                total_progress=prog,
                stage_progress=stg_p,
                phase_tag=phase_tag,
            )
            banner_res = cv2.resize(banner, (1040, 106), interpolation=cv2.INTER_AREA)
            _overlay_card(frame, banner_res, x=450, y=14, border_color=(30, 41, 59), border_px=2, shadow=5)

            # 2) Top-Left Robot FPV + Aligned Top-Down Map HUD (480x592 -> crisp 356x439 at x=14, y=14)
            hud_img = plugin.hud.compose(
                plugin.robot,
                pitch_rad=kf["pitch"],
                phase_tag=phase_tag,
                traj_3d=plugin.state["active_traj_3d"],
                target_3d=plugin.state["active_target_3d"],
                prompt_text=plugin.state.get("active_prompt", prompt),
                step_labels=plugin.state.get("step_labels", []),
                active_stage=target_stage,
                progress=prog,
            )
            if hud_img is not None:
                hud_res = cv2.resize(hud_img, (356, 439), interpolation=cv2.INTER_AREA)
                _overlay_card(frame, hud_res, x=14, y=14, border_color=(30, 41, 59), border_px=2, shadow=5)

            _draw_footer_badge(frame, badge)
            return frame

        if test_frame_path:
            # Render frame 0 (Stage 0 Semantic) AND first Stage 1 RGB frame for instant sanity check
            f0 = _render_composite(0, kfs[0], False, settle_s=0.90)
            cv2.imwrite(test_frame_path, cv2.cvtColor(f0, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            print(f"[Rec] Saved test frame 0 -> {test_frame_path} (mean={f0.mean():.1f}, std={f0.std():.1f})")
            # Advance to first s1 frame to also test RGB + robot rendering
            s1_idx = next((i for i, k in enumerate(kfs) if k["stage"] == "s1"), min(80, len(kfs) - 1))
            for i in range(1, s1_idx + 1):
                ev = kfs[i].get("event")
                if ev in ("view_semantic", "view_heatmap", "view_rgb", "attach", "place"):
                    plugin._apply_keyframe(kfs[i], trigger_events=True)
            f1 = _render_composite(s1_idx, kfs[s1_idx], False, settle_s=0.90)
            alt_path = test_frame_path.replace(".jpg", "_s1.jpg")
            cv2.imwrite(alt_path, cv2.cvtColor(f1, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            print(f"[Rec] Saved test frame s1 ({s1_idx}) -> {alt_path} (mean={f1.mean():.1f}, std={f1.std():.1f})")
            return

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        ffmpeg_cmd = [
            "/usr/bin/ffmpeg", "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", "1600x900",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", str(crf),
            "-preset", "medium",
            "-movflags", "+faststart",
            out_path,
        ]
        ffmpeg_proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

        t_start = time.time()
        last_frame = None
        for idx, kf in enumerate(kfs):
            is_last = (idx == len(kfs) - 1)
            frame = _render_composite(idx, kf, is_last=is_last, settle_s=0.045)
            ffmpeg_proc.stdin.write(frame.tobytes())
            last_frame = frame
            if idx % 30 == 0 or is_last:
                print(f"[Rec] {scene_key}: frame {idx + 1}/{len(kfs)} stage={kf['stage']} phase='{kf['phase']}' ({time.time() - t_start:.1f}s)")

        # Hold final "TASK DONE" frame cleanly before video loops
        n_hold = max(1, int(round(hold_end_sec * fps)))
        for _ in range(n_hold):
            ffmpeg_proc.stdin.write(last_frame.tobytes())

        ffmpeg_proc.stdin.close()
        ret = ffmpeg_proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")
        sz_mb = os.path.getsize(out_path) / (1024 * 1024)
        dur = (len(kfs) + n_hold) / float(fps)
        print(f"[Rec] DONE! Wrote {out_path} ({sz_mb:.2f} MB, {dur:.1f}s @ {fps} FPS, 1600x900).")
    finally:
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
            ffmpeg_proc.terminate()
        if chrome is not None and chrome.poll() is None:
            chrome.terminate()
            try:
                chrome.wait(timeout=3.0)
            except Exception:
                chrome.kill()
        try:
            if plugin.hud is not None:
                plugin.hud.cuda_fpv.close()
        except Exception:
            pass
        try:
            server.stop()
        except Exception:
            pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=list(SCENE_PRESETS.keys()), required=True)
    p.add_argument("--out", default="")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--crf", type=int, default=21)
    p.add_argument("--hold_end", type=float, default=2.2)
    p.add_argument("--test_frame", default="")
    p.add_argument("--no_headless", action="store_true")
    args = p.parse_args()
    out_path = args.out or os.path.join(REPO_ROOT, "docs", "assets", "videos", f"surfinst_gs_embodied_{args.scene}.mp4")
    record_scene(
        scene_key=args.scene,
        out_path=out_path,
        fps=args.fps,
        test_frame_path=args.test_frame,
        use_headless=(not args.no_headless),
        crf=args.crf,
        hold_end_sec=args.hold_end,
    )


if __name__ == "__main__":
    main()
