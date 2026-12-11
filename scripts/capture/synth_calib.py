"""Synthetic ChArUco views through a known camera (pinhole or fisheye), for testing
calib_rayban.py: each pixel's ray (the exact inverse of the model) is cast onto the board plane and
the printed board is looked up there, so wide fisheye views render as correctly as pinhole ones.

    python scripts/capture/synth_calib.py --model fisheye --out /tmp/rb_calib_take   # a take dir with video.hevc
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib_rayban import BoardSpec, cv, pixel_rays  # noqa: E402

SIZE = (720, 1280)  # the DAT HIGH stream, portrait
TRUTH = {
    # ~65 x 98 deg (h x v), barrel distortion: a plausible wide crop
    "pinhole": {"K": [[600.0, 0, 362.0], [0, 600.0, 636.0], [0, 0, 1]], "dist": [-0.18, 0.03, 4e-4, -2e-4, 0.0]},
    # ~86 x 150 deg equidistant-ish
    "fisheye": {"K": [[480.0, 0, 357.0], [0, 480.0, 642.0], [0, 0, 1]], "dist": [0.02, -0.01, 0.003, -0.001]},
}


class Renderer:
    def __init__(self, spec: BoardSpec, model: str, K, dist, size: Tuple[int, int] = SIZE, tex_px_per_mm: float = 4.0):
        c = cv()
        self.spec, self.model, self.size = spec, model, size
        self.K, self.dist = np.asarray(K, float), np.asarray(dist, float)
        W, H = size
        g = np.stack(np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64)), -1).reshape(-1, 2)
        self.rays = pixel_rays(model, self.K, self.dist, g)  # (H*W, 3)
        self.ppm = tex_px_per_mm
        tw = round(spec.cols * spec.square_mm * self.ppm)
        th = round(spec.rows * spec.square_mm * self.ppm)
        tex = spec.board().generateImage((tw, th), marginSize=0, borderBits=1).astype(np.float32)
        tex = 30 + tex / 255.0 * 195  # ink / paper
        self.tex = c.GaussianBlur(tex, (0, 0), 0.6 * self.ppm)  # pre-filter against aliasing

    def render(self, R, t, rng: Optional[np.random.Generator] = None, noise: float = 2.0) -> np.ndarray:
        """Grey frame of the board at pose (R, t): p_cam = R p_board + t (board frame: metres)."""
        c = cv()
        W, H = self.size
        R, t = np.asarray(R, float), np.asarray(t, float)
        n = R[:, 2]
        den = self.rays @ n
        s = (n @ t) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        pts = (s[:, None] * self.rays - t) @ R  # board coordinates (R^T (s r - t))
        ok = (s > 0) & (np.abs(den) > 1e-6)
        mx = (pts[:, 0] * 1e3 * self.ppm - 0.5).astype(np.float32)
        my = (pts[:, 1] * 1e3 * self.ppm - 0.5).astype(np.float32)
        bw, bh = self.spec.cols * self.spec.square_mm / 1e3, self.spec.rows * self.spec.square_mm / 1e3
        margin = 0.015
        paper = ok & (pts[:, 0] > -margin) & (pts[:, 0] < bw + margin) & (pts[:, 1] > -margin) & (pts[:, 1] < bh + margin)
        mx[~ok], my[~ok] = -1e4, -1e4
        img = c.remap(self.tex, mx.reshape(H, W), my.reshape(H, W), c.INTER_LINEAR, borderMode=c.BORDER_CONSTANT,
                      borderValue=225.0)
        img = np.where(paper.reshape(H, W), img, 110.0)
        img = c.GaussianBlur(img, (0, 0), 0.7)
        if rng is not None and noise:
            img = img + rng.normal(0, noise, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def rot(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def calibration_poses(spec: BoardSpec, model: str, K, dist, n: int = 40, seed: int = 0, size=SIZE) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Board poses a person would show the glasses: 0.25-0.45 m away, centred over a spread of the
    image, tilted up to ~40 deg."""
    rng = np.random.default_rng(seed)
    W, H = size
    cb = spec.centre_m()
    out = []
    # a jittered 4 x 6 grid of image targets, cycled
    tg = [((i + 0.5) / 4, (j + 0.5) / 6) for j in range(6) for i in range(4)]
    for k in range(n):
        fu, fv = tg[k % len(tg)]
        u = np.clip(fu + rng.uniform(-0.08, 0.08), 0.08, 0.92) * W
        v = np.clip(fv + rng.uniform(-0.05, 0.05), 0.06, 0.94) * H
        r = pixel_rays(model, K, dist, np.array([[u, v]]))[0]
        z = rng.uniform(0.25, 0.45)
        c = r * z / max(r[2], 0.3)
        R = rot(rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7), rng.uniform(-0.35, 0.35))
        # face the camera roughly: turn the board towards the ray to its centre by half the ray's angle
        axis = np.cross([0, 0, 1.0], r)
        ang = np.arcsin(min(1.0, np.linalg.norm(axis))) * 0.5
        if np.linalg.norm(axis) > 1e-9:
            a = axis / np.linalg.norm(axis) * ang
            Rf, _ = cv().Rodrigues(a)
            R = Rf @ R
        out.append((R, c - R @ cb))
    return out


def fixation_pose(spec: BoardSpec, T_head_cam, dist_m: float, vertex_m: float = 0.012, jitter=None):
    """The board on a wall, upright, its centre straight ahead of the eyes at dist_m from the lens
    front (+ vertex): (R, t) in the camera frame."""
    T = np.asarray(T_head_cam, float)
    R_ch = T[:3, :3].T
    c_head = np.array([0, 0, dist_m + vertex_m])
    if jitter is not None:
        c_head = c_head + jitter
    R = R_ch  # board axes = head axes (x right, y down, z forward)
    t = R_ch @ (c_head - T[:3, 3]) - R @ spec.centre_m()
    return R, t


def write_take(frames: List[np.ndarray], out: Path, fps: int = 30, item: str = "calibration") -> Path:
    """A take dir as the phone app writes it (video.hevc + frames.csv + take.json) from grey frames."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape
    raw = np.stack(frames).tobytes()
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(fps),
                        "-i", "-", "-c:v", "libx265", "-x265-params", "log-level=error:crf=14", "-pix_fmt", "yuv420p",
                        "-f", "hevc", str(out / "video.hevc")], input=raw, capture_output=True)
    if r.returncode:
        raise RuntimeError(f"libx265 encode failed: {r.stderr[-300:]!r}")
    t0 = 1_000_000_000
    rows = ["frame_index,pts_us,arrival_elapsed_ns,arrival_wall_ms,width,height,keyframe,bytes"]
    rows += [f"{i},{i * 33333},{t0 + i * 33_333_333 + 5_000_000},{1_765_000_000_000 + i * 33},{W},{H},{int(i == 0)},100"
             for i in range(len(frames))]
    (out / "frames.csv").write_text("\n".join(rows) + "\n")
    (out / "take.json").write_text(json.dumps({"format": "roplay-rayban-take/1", "take_id": out.name, "item": item,
                                               "task": "calibration", "video_quality": "HIGH", "fps": fps, "codec": "hevc"}))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(TRUTH), default="pinhole")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = BoardSpec()
    tr = TRUTH[a.model]
    rend = Renderer(spec, a.model, tr["K"], tr["dist"])
    rng = np.random.default_rng(1)
    frames = [rend.render(R, t, rng) for R, t in calibration_poses(spec, a.model, tr["K"], tr["dist"], a.n)]
    write_take(frames, Path(a.out))
    print(json.dumps({"out": a.out, "truth": tr, "model": a.model}))


if __name__ == "__main__":
    main()
