"""The learned ball eye: a small fully-convolutional heatmap net (CenterNet-style, TrackNet's two-frame
idea) that finds a 40 mm ball -- orange or white, sharp or smeared by 5-9 m/s motion blur, partly
hidden -- in a head-stereo frame decoded at 1/2 (960x768). Trained on roplay.rally.ball_synth footage
(scripts/ball_eye_train.py); evaluated in scripts/ball_eye_eval.py; plugged into the robot's
StereoTracker (roplay.rally.stereo) as `detector=NetBallDetector(...)`, which then pairs, triangulates
and gates exactly as with the colour blobs.

Input: the frame and the one before it (the head is still during a rally: the moving ball stands out
of a static background), plus their difference. Output at stride 2: ball-centre heatmap, sub-cell
offset, log radius. ~0.2 M parameters. torch is imported lazily: the colour tracker needs none.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

STRIDE = 2
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "models" / "ball_eye" / "ballnet_v3.pt"  # v1 + far-range + still / plain fine-tunes


def build(width: int = 1):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def cbr(i, o, s=1, d=1):
        return nn.Sequential(nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    c1, c2, c3, c4 = 16 * width, 32 * width, 64 * width, 96 * width

    class BallNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.s1 = nn.Sequential(cbr(9, c1, 2), cbr(c1, c1))
            self.s2 = nn.Sequential(cbr(c1, c2, 2), cbr(c2, c2))
            self.s3 = nn.Sequential(cbr(c2, c3, 2), cbr(c3, c3))
            self.s4 = nn.Sequential(cbr(c3, c4, 2), cbr(c4, c4, d=2), cbr(c4, c4, d=4))
            self.l3, self.l2, self.l1 = nn.Conv2d(c3, c3, 1), nn.Conv2d(c2, c2, 1), nn.Conv2d(c1, c1, 1)
            self.u4, self.u3, self.u2 = nn.Conv2d(c4, c3, 1), nn.Conv2d(c3, c2, 1), nn.Conv2d(c2, c1, 1)
            self.d3, self.d2, self.d1 = cbr(c3, c3), cbr(c2, c2), cbr(c1, c1)
            self.head = nn.Sequential(nn.Conv2d(c1, c1, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c1, 4, 1))
            nn.init.constant_(self.head[-1].bias, 0.0)
            with torch.no_grad():
                self.head[-1].bias[0] = -4.6  # heatmap starts at ~1% (focal-loss init)

        def forward(self, cur, prev):
            """cur, prev: (B, 3, H, W) float in [0, 1]. Returns (B, 4, H/2, W/2): logit, du, dv, log r."""
            x = torch.cat([cur - 0.5, prev - 0.5, (cur - prev) * 2.0], 1)
            f1 = self.s1(x)
            f2 = self.s2(f1)
            f3 = self.s3(f2)
            f4 = self.s4(f3)
            up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="nearest")
            y = self.d3(self.l3(f3) + up(self.u4(f4), f3))
            y = self.d2(self.l2(f2) + up(self.u3(y), f2))
            y = self.d1(self.l1(f1) + up(self.u2(y), f1))
            return self.head(y)

    return BallNet()


def encode_targets(labels: Sequence, h: int, w: int, vis_pos: float = 0.35, vis_ign: float = 0.08):
    """Labels of one frame -> (heatmap (h', w'), weight mask, reg (3, h', w'), reg mask) at stride 2."""
    ho, wo = h // STRIDE, w // STRIDE
    hm = np.zeros((ho, wo), np.float32)
    wt = np.ones((ho, wo), np.float32)
    reg = np.zeros((3, ho, wo), np.float32)
    rm = np.zeros((ho, wo), np.float32)
    yy, xx = np.mgrid[0:ho, 0:wo].astype(np.float32)
    for lb in labels:
        x, y = lb.u / STRIDE, lb.v / STRIDE
        r = lb.r / STRIDE
        inside = 0 <= x < wo and 0 <= y < ho
        if lb.vis >= vis_pos and inside:
            sig = max(0.8, 0.35 * r)
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig * sig))
            hm = np.maximum(hm, g)
            j, i = int(x), int(y)
            hm[i, j] = 1.0
            reg[:, i, j] = (x - j, y - i, np.log(max(lb.r, 0.5)))
            rm[i, j] = 1.0
        elif lb.vis >= vis_ign and -r - 2 <= x < wo + r + 2 and -r - 2 <= y < ho + r + 2:
            near = (xx - x) ** 2 + (yy - y) ** 2 <= (r + 2) ** 2
            wt[near] = 0.0  # a mostly hidden ball: neither ball nor background
    return hm, wt, reg, rm


def losses(out, hm, wt, reg, rm):
    """CenterNet focal loss (alpha 2, beta 4) + L1 on offset / log r at the centres."""
    import torch

    logit = out[:, 0]
    p = torch.sigmoid(logit).clamp(1e-4, 1 - 1e-4)
    pos = (hm >= 1.0).float()
    neg = (1 - pos) * wt
    lp = -torch.log(p) * (1 - p) ** 2 * pos
    ln = -torch.log(1 - p) * p ** 2 * (1 - hm) ** 4 * neg
    npos = pos.sum().clamp(min=1.0)
    l_hm = (lp.sum() + ln.sum()) / npos
    l_reg = (torch.abs(out[:, 1:4] - reg) * rm[:, None]).sum() / npos
    return l_hm, l_reg


def decode(out, thresh: float = 0.3, k: int = 8):
    """(B, 4, h, w) -> per image a list of (u, v, r, score) at the input's scale. One device -> host copy."""
    import torch
    import torch.nn.functional as F

    hm = torch.sigmoid(out[:, 0:1].float())
    peak = (F.max_pool2d(hm, 3, 1, 1) == hm) & (hm > thresh)
    B, _, h, w = hm.shape
    flat = (hm * peak).view(B, -1)
    sc, idx = flat.topk(min(k, flat.shape[1]), 1)
    reg = out[:, 1:4].float().reshape(B, 3, -1).gather(2, idx[:, None, :].expand(B, 3, idx.shape[1]))
    pack = torch.cat([sc[:, None], idx[:, None].float(), reg], 1).cpu().numpy()  # (B, 5, k)
    res = []
    for b in range(B):
        dets = []
        for s, ii, du, dv, lr in pack[b].T:
            if s <= thresh:
                break
            i, j = divmod(int(ii), w)
            dets.append(((j + du) * STRIDE, (i + dv) * STRIDE, float(np.exp(lr)), float(s)))
        res.append(dets)
    return res


class NetBallDetector:
    """The learned detector behind StereoTracker's `detector` hook.

    find(L, R, Lp, Rp, scale) -> (left blobs, right blobs) in full-resolution pixels (stereo.Blob),
    from frames decoded at 1/scale and the pair before (None: the current frame is used, no motion
    cue). Both images go through the net in one batch (fp16 on CUDA)."""

    def __init__(self, weights=None, device: Optional[str] = None, half: bool = True, thresh: float = 0.35,
                 max_blobs: int = 6):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(weights or DEFAULT_WEIGHTS), map_location="cpu", weights_only=False)
        self.net = build(ck.get("width", 1))
        self.net.load_state_dict(ck["model"])
        self.net.eval().to(self.device)
        self.half = half and self.device.startswith("cuda")
        if self.half:
            self.net.half()
        self.thresh, self.max_blobs = thresh, max_blobs
        self.ms: List[float] = []

    def _tensor(self, imgs: Sequence[np.ndarray]):
        """uint8 HWC images -> (B, 3, H, W) on the device, through a pinned staging buffer (uint8 over the
        bus: 4x less than float), converted there."""
        torch = self.torch
        shape = (len(imgs),) + imgs[0].shape
        if getattr(self, "_pin", None) is None or tuple(self._pin.shape) != shape:
            self._pin = torch.empty(shape, dtype=torch.uint8, pin_memory=self.device.startswith("cuda"))
        buf = self._pin.numpy()
        for i, im in enumerate(imgs):
            buf[i] = im
        t = self._pin.to(self.device, non_blocking=True).permute(0, 3, 1, 2)
        t = t.half() if self.half else t.float()
        return t / 255.0  # a new device tensor (the staging buffer is reused)

    def detect(self, cur: Sequence[np.ndarray], prev: Sequence[Optional[np.ndarray]]):
        """Images at the detector scale (uint8 RGB, same size) -> per image [(u, v, r, score)] there."""
        torch = self.torch
        prev = [c if p is None else p for c, p in zip(cur, prev)]
        h, w = cur[0].shape[:2]
        ph, pw = (-h) % 16, (-w) % 16
        with torch.inference_mode():
            last = getattr(self, "_last", None)
            if last is not None and len(last[0]) == len(prev) and all(a is b for a, b in zip(last[0], prev)):
                c, p = self._tensor(cur), last[1]  # the frame before is already on the device (the tracker's case)
            else:
                cp = self._tensor(list(cur) + list(prev))
                c, p = cp[: len(cur)], cp[len(cur):]
            self._last = (list(cur), c)
            if ph or pw:
                c = torch.nn.functional.pad(c, (0, pw, 0, ph), mode="replicate")
                p = torch.nn.functional.pad(p, (0, pw, 0, ph), mode="replicate")
            out = self.net(c, p)
            return decode(out, self.thresh, self.max_blobs)

    def find(self, L, R, Lp, Rp, scale: int):
        from roplay.rally.stereo import Blob

        dets = self.detect([L, R], [Lp, Rp])
        to_full = lambda d: Blob(u=(d[0] + 0.5) * scale - 0.5, v=(d[1] + 0.5) * scale - 0.5, r_px=d[2] * scale, elong=1.0)
        return [to_full(d) for d in dets[0]], [to_full(d) for d in dets[1]]

    def find_roi(self, L, R, Lp, Rp, scale: int, ol: Tuple[int, int], orr: Tuple[int, int], size: int):
        """As find, on a size x size window of each view (top-left corners ol / orr, decoded pixels):
        with a track the ball is near its prediction -- ~14x fewer pixels than the whole frame."""
        from roplay.rally.stereo import Blob

        cut = lambda im, o: np.ascontiguousarray(im[o[1]:o[1] + size, o[0]:o[0] + size])
        cur = [cut(L, ol), cut(R, orr)]
        prev = [cut(Lp, ol) if Lp is not None else None, cut(Rp, orr) if Rp is not None else None]
        dets = self.detect(cur, prev)
        to_full = lambda d, o: Blob(u=(d[0] + o[0] + 0.5) * scale - 0.5, v=(d[1] + o[1] + 0.5) * scale - 0.5,
                                    r_px=d[2] * scale, elong=1.0)
        return [to_full(d, ol) for d in dets[0]], [to_full(d, orr) for d in dets[1]]

