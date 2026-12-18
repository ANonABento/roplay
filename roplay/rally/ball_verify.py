"""A learned check on the colour tracker's whole-frame candidates (12-18, pp-detect2): is this blob a ball?

The colour rule (roplay.rally.stereo.orange_mask) finds the ball's pixels well, but 11 % of the live sightings on the
12-16 recordings were not a ball (the wooden counter's edge, faces, arms, a shirt logo), and a looser rule that would
keep a far, dim ball lets in more of them. This small CNN looks at each candidate of a whole-frame search -- a
PATCH x PATCH window of the frame at the tracker's decode scale around the blob, and the same window of the frame
before (a flying ball changes it) -- and scores it. Trained on the SAM-checked truth labels of the training runs
(scripts/pp_verify_data.py -> scripts/pp_verify_train.py); scored by scripts/pp_detect_score.py on the held-out runs.

StereoTracker(detect2={"verifier": path or "default", "verify_min": t}) uses it in _search_colour only (the CPU colour
path; the GPU path keeps no decoded frame on the CPU): candidates under t are dropped before the pairing. torch is
imported lazily (the colour tracker needs none); ~40 k parameters, one batched call per search frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

PATCH = 32  # decoded px (64 full-res px at the tracker's 1/2 scale)
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "ball_eye" / "verify_v1.pt"


def patches(L: np.ndarray, Lp: Optional[np.ndarray], uv_full: Sequence, scale: int) -> np.ndarray:
    """(N, PATCH, PATCH, 6) uint8: the window around each full-res pixel in L (decoded at 1/scale, RGB) and in Lp (the
    frame before; L again if None), edge-padded at the borders."""
    h, w = L.shape[:2]
    Lp = L if Lp is None or Lp.shape != L.shape else Lp
    half = PATCH // 2
    out = np.empty((len(uv_full), PATCH, PATCH, 6), np.uint8)
    for k, (u, v) in enumerate(uv_full):
        cu, cv = int(round((u + 0.5) / scale - 0.5)), int(round((v + 0.5) / scale - 0.5))
        x0, y0 = cu - half, cv - half
        if 0 <= x0 and 0 <= y0 and x0 + PATCH <= w and y0 + PATCH <= h:
            out[k, :, :, :3] = L[y0:y0 + PATCH, x0:x0 + PATCH]
            out[k, :, :, 3:] = Lp[y0:y0 + PATCH, x0:x0 + PATCH]
        else:
            ys = np.clip(np.arange(y0, y0 + PATCH), 0, h - 1)
            xs = np.clip(np.arange(x0, x0 + PATCH), 0, w - 1)
            out[k, :, :, :3] = L[ys][:, xs]
            out[k, :, :, 3:] = Lp[ys][:, xs]
    return out


def build():
    import torch.nn as nn

    def cbr(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Verify(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(cbr(9, 16), cbr(16, 16), nn.MaxPool2d(2), cbr(16, 32), nn.MaxPool2d(2),
                                   cbr(32, 48), nn.MaxPool2d(2), cbr(48, 64), nn.AdaptiveAvgPool2d(1))
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

        def forward(self, x):
            """x: (B, 6, P, P) float in [0, 1] (current, previous) -> logits (B,)."""
            cur, prev = x[:, :3], x[:, 3:]
            return self.head(self.f(__import__("torch").cat([cur - 0.5, prev - 0.5, (cur - prev) * 2.0], 1)))[:, 0]

    return Verify()


CONVS = (("f.0", 1), ("f.1", 1), ("f.3", 2), ("f.5", 2), ("f.7", 2))  # (conv block, max-pool before the next: 2)


def export_npz(pt_path, npz_path) -> None:
    """The trained torch checkpoint -> numpy weights (BatchNorm folded into each conv): the tracker then needs no
    torch (the Mac's venv has none; the Thor's CPU path neither)."""
    import torch

    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    sd = {k: v.numpy().astype(np.float32) for k, v in ck["model"].items() if v.dtype.is_floating_point}
    out = {"thresh": np.float32(ck.get("thresh", 0.5))}
    for name, _ in CONVS:
        w = sd[f"{name}.0.weight"]
        g, b, m, var = (sd[f"{name}.1.{k}"] for k in ("weight", "bias", "running_mean", "running_var"))
        s = g / np.sqrt(var + 1e-5)
        out[f"{name}.w"] = w * s[:, None, None, None]
        out[f"{name}.b"] = b - m * s
    for k in ("head.1.weight", "head.1.bias", "head.3.weight", "head.3.bias"):
        out[k] = sd[k]
    np.savez(npz_path, **out)


def _conv_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 'same' conv + ReLU, NHWC float32: im2col (a strided view of the padded input) and one matmul."""
    n, h, wd, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    s = xp.strides
    cols = np.lib.stride_tricks.as_strided(xp, (n, h, wd, 3, 3, c), (s[0], s[1], s[2], s[1], s[2], s[3]))
    k = w.transpose(2, 3, 1, 0).reshape(9 * c, -1)  # (o, c, 3, 3) -> (3*3*c, o), matching cols' (dy, dx, c) order
    y = cols.reshape(n * h * wd, 9 * c) @ k + b
    return np.maximum(y, 0.0, out=y).reshape(n, h, wd, -1)


class BallVerifier:
    """scores(L, Lp, blobs, scale) -> P(ball) per blob (stereo.Blob, full-res px). NumPy only (weights: the .npz that
    export_npz writes next to the torch checkpoint)."""

    def __init__(self, weights=None, thresh: Optional[float] = None):
        p = Path(weights or DEFAULT_WEIGHTS)
        z = np.load(p.with_suffix(".npz") if p.suffix == ".pt" else p)
        self.w = {k: z[k] for k in z.files}
        self.thresh = float(self.w["thresh"] if thresh is None else thresh)
        self.ms: List[float] = []

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (N, P, P, 6) uint8 -> logits (N,)."""
        x = x.astype(np.float32) / 255.0
        cur, prev = x[..., :3], x[..., 3:]
        y = np.concatenate([cur - 0.5, prev - 0.5, (cur - prev) * 2.0], -1)
        for name, pool in CONVS:
            if pool == 2:
                n, h, w, c = y.shape
                y = y.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))
            y = _conv_relu(y, self.w[f"{name}.w"], self.w[f"{name}.b"])
        y = y.mean(axis=(1, 2))
        y = np.maximum(y @ self.w["head.1.weight"].T + self.w["head.1.bias"], 0.0)
        return (y @ self.w["head.3.weight"].T + self.w["head.3.bias"])[:, 0]

    def scores(self, L, Lp, blobs, scale: int) -> np.ndarray:
        if not blobs:
            return np.zeros(0)
        import time

        t0 = time.perf_counter()
        p = 1.0 / (1.0 + np.exp(-self.forward(patches(L, Lp, [(b.u, b.v) for b in blobs], scale))))
        self.ms.append((time.perf_counter() - t0) * 1e3)
        return p
