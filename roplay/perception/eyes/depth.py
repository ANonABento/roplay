"""Depth sources for the eyes: the head's raw sensor depth (default) or a refined one, same frames out.

    src = make_depth("lingbot")          # $ROPLAY_EYES_DEPTH: sensor (default, no change) | lingbot | lingbot_all_holes | lingbot_full
    frames = src(frames)                 # HeadFrames with the depth replaced (uint16 mm, the colour grid)

`lingbot`: LingBot-Depth (Apache-2.0, robbyant/lingbot-depth-pretrain-vitl-14, ~300 M ViT-L) takes the colour
image + the raw depth (the G2 head's depth is registered to colour: pixel (u, v) is the same in both) and
predicts a complete metric depth; only the sensor's holes are filled from it (every real reading kept), only
where the model's own validity mask says so, each fill moved by the local sensor-minus-model offset. `lingbot_full`: the model's depth everywhere it is valid.
Code: $ROPLAY_LINGBOT_SRC (a checkout of github.com/robbyant/lingbot-depth: the `mdm` package); weights:
$ROPLAY_LINGBOT (model.pt or an HF repo id). Not wired into the live look: eyes_bench.py --depth.
`lingbot` fills small enclosed holes only (<= 1500 px, not touching the image border); `lingbot_all_holes` every
hole (this broke the table's bounds on 12-05: every item came out 'past the work table').
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from typing import Optional

import numpy as np


class LingBotDepth:
    def __init__(self, fill_only: bool = True, weights: Optional[str] = None, src: Optional[str] = None,
                 device: str = "cuda", resolution_level: int = 9, sigma_px: float = 6.0,
                 max_hole_px: int = 1500):
        import torch

        src = src or os.environ.get("ROPLAY_LINGBOT_SRC")
        if src and src not in sys.path:
            sys.path.append(src)
        from mdm.model.v2 import MDMModel

        self.torch = torch
        w = weights or os.environ.get("ROPLAY_LINGBOT") or "robbyant/lingbot-depth-pretrain-vitl-14"
        self.model = MDMModel.from_pretrained(w).to(device).eval()
        self.model.enable_pytorch_native_sdpa()  # torch SDPA, no xformers
        # tokens with no depth are dropped per image, so the blocks get a list (xformers' nested path); one
        # image per call here: the list's one tensor through the plain path is the same computation
        for blk in self.model.encoder.backbone.blocks:
            cls_fwd = type(blk).__mro__[1].forward  # NestedTensorBlock -> Block.forward (tensor path)

            def fwd(x, _b=blk, _f=cls_fwd):
                if isinstance(x, list) and len(x) == 1:
                    return [_f(_b, x[0])]
                return type(_b).forward(_b, x)

            blk.forward = fwd
        self.device = torch.device(device)
        self.fill_only = fill_only
        self.level = resolution_level
        self.sigma_px = sigma_px
        self.max_hole_px = max_hole_px
        self.K = None

    def _intrinsics(self, H: int, W: int):
        if self.K is None:
            from roplay.perception.eyes.scene import PROFILE, _Robot

            fx, fy, cx, cy = _Robot.get(PROFILE).P.cameras["head_color"].intrinsics[:4]
            K = np.array([[fx / W, 0, cx / W], [0, fy / H, cy / H], [0, 0, 1]], np.float32)
            self.K = self.torch.from_numpy(K)[None].to(self.device)
        return self.K

    def refine(self, rgb: np.ndarray, depth_mm: np.ndarray) -> np.ndarray:
        """uint16 mm in, uint16 mm out (0 = no reading)."""
        torch = self.torch
        H, W = depth_mm.shape
        img = torch.from_numpy(np.asarray(rgb, np.float32) / 255.0).permute(2, 0, 1)[None].to(self.device)
        dep = torch.from_numpy(depth_mm.astype(np.float32) / 1000.0)[None].to(self.device)
        with torch.inference_mode():
            out = self.model.infer(img, depth_in=dep, resolution_level=self.level, apply_mask=True,
                                   intrinsics=self._intrinsics(H, W))
        pred = out["depth"].squeeze().float().cpu().numpy()  # m, inf where the model's mask says invalid
        if pred.shape != (H, W):
            import cv2

            pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_NEAREST)
        ok = np.isfinite(pred) & (pred > 0.05) & (pred < 10.0)
        pmm = np.where(ok, pred * 1000.0, 0.0)
        if not self.fill_only:
            return np.round(pmm).astype(np.uint16)
        # holes only, the model's depth moved by the sensor-minus-model offset around each hole (Gaussian-weighted
        # over the valid readings nearby): on the 12-05 looks the model reads ~5 cm deep near the robot and ~1 cm
        # far off, so its raw depth would put a hole's fill centimetres behind its neighbours
        from scipy import ndimage

        both = (depth_mm > 0) & ok
        off = np.where(both, depth_mm.astype(float) - pmm, 0.0)
        wsum = ndimage.gaussian_filter(both.astype(float), self.sigma_px)
        offs = ndimage.gaussian_filter(off, self.sigma_px) / np.maximum(wsum, 1e-6)
        fill = ok & (depth_mm == 0) & (wsum > 0.02)  # a hole with readings near enough to correct it by
        if self.max_hole_px:
            # only small enclosed holes (item edges, dark spots): the big ones (the image's edge strips, the dark
            # arms) filled from the model moved the table's bounds on the 12-05 looks (every item 'past the table')
            lab, n = ndimage.label(depth_mm == 0)
            if n:
                size = np.bincount(lab.ravel())
                border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
                small = size <= self.max_hole_px
                small[border] = False
                small[0] = False
                fill &= small[lab]
        out = depth_mm.copy()
        out[fill] = np.clip(np.round(pmm[fill] + offs[fill]), 1, 65535).astype(np.uint16)
        return out

    def __call__(self, frames):
        d = self.refine(frames.color, frames.depth_median())
        return replace(frames, depths=[d])


def make_depth(kind: Optional[str] = None):
    """None for the raw sensor depth (no change), else a callable frames -> frames."""
    kind = (kind or os.environ.get("ROPLAY_EYES_DEPTH") or "sensor").lower()
    if kind == "sensor":
        return None
    if kind in ("lingbot", "lingbot_full", "lingbot_all_holes"):
        return LingBotDepth(fill_only=(kind != "lingbot_full"), max_hole_px=0 if kind == "lingbot_all_holes" else 1500)
    raise ValueError(f"unknown depth source {kind!r} (sensor | lingbot | lingbot_full)")
