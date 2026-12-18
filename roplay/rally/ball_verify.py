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


class BallVerifier:
    """scores(L, Lp, blobs, scale) -> P(ball) per blob (stereo.Blob, full-res px)."""

    def __init__(self, weights=None, thresh: Optional[float] = None, threads: int = 1):
        import torch

        self.torch = torch
        ck = torch.load(str(weights or DEFAULT_WEIGHTS), map_location="cpu", weights_only=False)
        self.net = build()
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.thresh = float(ck.get("thresh", 0.5) if thresh is None else thresh)
        if threads:
            torch.set_num_threads(threads)
        self.ms: List[float] = []

    def scores(self, L, Lp, blobs, scale: int) -> np.ndarray:
        if not blobs:
            return np.zeros(0)
        import time

        t0 = time.perf_counter()
        x = patches(L, Lp, [(b.u, b.v) for b in blobs], scale)
        torch = self.torch
        with torch.inference_mode():
            t = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0
            p = torch.sigmoid(self.net(t)).numpy()
        self.ms.append((time.perf_counter() - t0) * 1e3)
        return p
