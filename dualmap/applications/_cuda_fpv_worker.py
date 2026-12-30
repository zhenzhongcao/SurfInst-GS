#!/usr/bin/env python3
"""Persistent CUDA 3DGS FPV rasterizer worker (runs in `gsicpslam` env with diff_gaussian_rasterization).

Protocol over stdin/stdout binary pipes:
  - b"SYNC" + uint32(len) + utf8(npz_path): load live scene (xyz, rgb, op, cov6) to CUDA -> replies b"OKOK"
  - b"CSET" + uint32(len) + utf8(npz_path): load carried object (xyz_local, rgb, op, cov3x3) -> replies b"OKOK"
  - b"CCLR": clear carried object -> replies b"OKOK"
  - b"REND" + int32(W) + int32(H) + float32(fx) + float32(fy) + int32(has_carried)
            + 16*float32(w2c) + [16*float32(T_carried) if has_carried]
            -> replies b"IMGR" + uint8[H*W*3] RGB
  - b"QUIT": exit cleanly.
"""
import math
import struct
import sys
import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin closed")
        buf.extend(chunk)
    return bytes(buf)


def _proj_matrix_t(znear: float, zfar: float, tanfovx: float, tanfovy: float, device) -> torch.Tensor:
    top = tanfovy * znear
    bottom = -top
    right = tanfovx * znear
    left = -right
    P = torch.zeros((4, 4), dtype=torch.float32, device=device)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P.transpose(0, 1).contiguous()


def _cov3x3_to_cov6(cov3: torch.Tensor) -> torch.Tensor:
    return torch.stack([
        cov3[:, 0, 0], cov3[:, 0, 1], cov3[:, 0, 2],
        cov3[:, 1, 1], cov3[:, 1, 2], cov3[:, 2, 2],
    ], dim=-1).contiguous()


def main():
    dev = torch.device("cuda")
    bg = torch.tensor([0.92, 0.92, 0.94], dtype=torch.float32, device=dev)
    sin = sys.stdin.buffer
    sout = sys.stdout.buffer

    scene = None  # (xyz, rgb, op, cov6, means2D)
    carried = None  # (xyz_local, rgb, op, cov3x3)

    # Signal ready
    sout.write(b"RDY!")
    sout.flush()

    while True:
        try:
            cmd = _read_exact(sin, 4)
        except EOFError:
            break

        if cmd == b"QUIT":
            break

        elif cmd == b"SYNC":
            plen = struct.unpack("<I", _read_exact(sin, 4))[0]
            path = _read_exact(sin, plen).decode("utf-8")
            d = np.load(path)
            xyz = torch.from_numpy(np.ascontiguousarray(d["xyz"], dtype=np.float32)).to(dev)
            rgb = torch.from_numpy(np.ascontiguousarray(d["rgb"], dtype=np.float32)).to(dev)
            op = torch.from_numpy(np.ascontiguousarray(d["op"], dtype=np.float32)).to(dev)
            cov6 = torch.from_numpy(np.ascontiguousarray(d["cov6"], dtype=np.float32)).to(dev)
            if op.ndim == 1:
                op = op[:, None]
            m2d = torch.zeros_like(xyz)
            scene = (xyz, rgb, op, cov6, m2d)
            sout.write(b"OKOK")
            sout.flush()

        elif cmd == b"CSET":
            plen = struct.unpack("<I", _read_exact(sin, 4))[0]
            path = _read_exact(sin, plen).decode("utf-8")
            d = np.load(path)
            c_xyz = torch.from_numpy(np.ascontiguousarray(d["xyz"], dtype=np.float32)).to(dev)
            c_rgb = torch.from_numpy(np.ascontiguousarray(d["rgb"], dtype=np.float32)).to(dev)
            c_op = torch.from_numpy(np.ascontiguousarray(d["op"], dtype=np.float32)).to(dev)
            c_cov3 = torch.from_numpy(np.ascontiguousarray(d["cov3"], dtype=np.float32)).to(dev)
            if c_op.ndim == 1:
                c_op = c_op[:, None]
            carried = (c_xyz, c_rgb, c_op, c_cov3)
            sout.write(b"OKOK")
            sout.flush()

        elif cmd == b"CCLR":
            carried = None
            sout.write(b"OKOK")
            sout.flush()

        elif cmd == b"REND":
            W, H, fx, fy, has_car = struct.unpack("<iiffi", _read_exact(sin, 20))
            w2c_np = np.frombuffer(_read_exact(sin, 64), dtype=np.float32).reshape(4, 4).copy()
            T_car_np = None
            if has_car:
                T_car_np = np.frombuffer(_read_exact(sin, 64), dtype=np.float32).reshape(4, 4).copy()

            if scene is None:
                out = np.full((H, W, 3), 235, dtype=np.uint8)
            else:
                with torch.no_grad():
                    xyz, rgb, op, cov6, m2d = scene
                    if has_car and carried is not None:
                        c_xyz, c_rgb, c_op, c_cov3 = carried
                        R = torch.from_numpy(T_car_np[:3, :3]).to(dev)
                        t = torch.from_numpy(T_car_np[:3, 3]).to(dev)
                        w_xyz = c_xyz @ R.T + t
                        w_cov3 = torch.matmul(torch.matmul(R.unsqueeze(0), c_cov3), R.T.unsqueeze(0))
                        w_cov6 = _cov3x3_to_cov6(w_cov3)
                        xyz = torch.cat([xyz, w_xyz], dim=0)
                        rgb = torch.cat([rgb, c_rgb], dim=0)
                        op = torch.cat([op, c_op], dim=0)
                        cov6 = torch.cat([cov6, w_cov6], dim=0)
                        m2d = torch.zeros_like(xyz)

                    tanfovx = float(W) / (2.0 * float(fx))
                    tanfovy = float(H) / (2.0 * float(fy))
                    viewmat = torch.from_numpy(w2c_np.T.copy()).to(dev)
                    proj_t = _proj_matrix_t(0.05, 100.0, tanfovx, tanfovy, dev)
                    full_proj = viewmat @ proj_t
                    campos = viewmat.inverse()[3, :3].contiguous()

                    settings = GaussianRasterizationSettings(
                        image_height=H,
                        image_width=W,
                        tanfovx=tanfovx,
                        tanfovy=tanfovy,
                        bg=bg,
                        scale_modifier=1.0,
                        viewmatrix=viewmat,
                        projmatrix=full_proj,
                        sh_degree=0,
                        campos=campos,
                        prefiltered=False,
                        debug=False,
                    )
                    rasterizer = GaussianRasterizer(raster_settings=settings)
                    res = rasterizer(
                        means3D=xyz,
                        means2D=m2d,
                        shs=None,
                        colors_precomp=rgb,
                        opacities=op,
                        scales=None,
                        rotations=None,
                        cov3D_precomp=cov6,
                    )
                    # GS_ICP_SLAM fork returns (depth_image, rendered_image, radii, is_used)
                    rendered = res[1] if (isinstance(res, (tuple, list)) and len(res) >= 2 and res[1].ndim == 3 and res[1].shape[0] == 3) else res[0]
                    out = np.ascontiguousarray(
                        (rendered.clamp(0.0, 1.0).permute(1, 2, 0).contiguous().cpu().numpy() * 255.0).astype(np.uint8)
                    )
            sout.write(b"IMGR")
            sout.write(out.tobytes())
            sout.flush()


if __name__ == "__main__":
    main()
