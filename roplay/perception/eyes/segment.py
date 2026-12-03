"""Segmenters: 2-D masks for the object layer. One interface, several engines.

    seg = MlxSam3()                      # Mac (Apple Silicon), SAM 3 8-bit via mlx-vlm
    enc = seg.encode(rgb)                # once per look: the image encoding, reused below
    seg.boxes(enc, [(u0, v0, u1, v1)], points=[[(u, v), ...]])   # look(): one mask per geometry prompt
    seg.text(enc, "red can")             # find(phrase): every instance the phrase names

Engines: `MlxSam3` (Mac, development), the Thor's TensorRT SAM 3 (step 2, same calls), and
`ProjectionSegmenter` (no model: a region's own points drawn into the image; tests and fallback).
Masks are bool HxW at the input image's size; scores are 0..1.

SAM 3 has two heads on one image encoding: the tracker head (SAM-2 style: a box and/or points ->
the one thing there) for geometry prompts, and the detector head (open vocabulary: a phrase ->
every instance) for text. The MLX port's tracker head wants box/point coordinates normalised to
0..1 of the image (checked on live2 2026-12-01: pixel or feature-grid units give empty masks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import numpy as np

Box = Tuple[int, int, int, int]


@dataclass
class Mask:
    mask: np.ndarray  # HxW bool
    score: float  # 0..1
    box: Box  # tight box around the mask (u0, v0, u1, v1)
    label: str = ""  # the phrase that found it (text), "" for geometry prompts


def _tight_box(m: np.ndarray) -> Box:
    v, u = np.nonzero(m)
    return (int(u.min()), int(v.min()), int(u.max()), int(v.max())) if len(u) else (0, 0, 0, 0)


def _box_iou(a: Box, b: Box) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    i = iw * ih
    area = lambda x: (x[2] - x[0] + 1) * (x[3] - x[1] + 1)  # noqa: E731
    return i / max(1, area(a) + area(b) - i)


class Segmenter(Protocol):
    def encode(self, rgb: np.ndarray) -> Any: ...

    def boxes(self, enc: Any, boxes: Sequence[Box], points: Optional[Sequence[Sequence[Tuple[float, float]]]] = None
              ) -> List[Mask]: ...

    def text(self, enc: Any, phrase: str, threshold: float = 0.3) -> List[Mask]: ...


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


class MlxSam3:
    """SAM 3 on Apple Silicon (mlx-vlm, `mlx-community/sam3-8bit`). For development on saved looks;
    the robot runs the TensorRT engine behind the same calls."""

    def __init__(self, repo: str = "mlx-community/sam3-8bit"):
        from mlx_vlm.models.sam3.generate import Sam3Predictor
        from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
        from mlx_vlm.utils import get_model_path, load_model

        path = get_model_path(repo)
        self.model = load_model(path)
        self.proc = Sam3Processor.from_pretrained(str(path))
        self.pred = Sam3Predictor(self.model, self.proc, score_threshold=0.3)

    def encode(self, rgb: np.ndarray) -> dict:
        import mlx.core as mx
        from mlx_vlm.models.sam3.generate import _get_backbone_features
        from PIL import Image

        img = Image.fromarray(rgb)
        bb = _get_backbone_features(self.model, mx.array(self.proc.preprocess_image(img)["pixel_values"]))
        fpn = self.model.tracker_neck(bb)
        mx.eval(fpn)
        return {"bb": bb, "fpn": fpn, "size": img.size}

    def _resize(self, m: np.ndarray, size) -> np.ndarray:
        from PIL import Image

        W, H = size
        if m.shape == (H, W):
            return m > 0
        return np.array(Image.fromarray(m.astype(np.float32)).resize((W, H), Image.BILINEAR)) > 0

    def boxes(self, enc: dict, boxes: Sequence[Box], points=None) -> List[Mask]:
        import mlx.core as mx

        tm = self.model.tracker_model
        feat = enc["fpn"][2]
        B, Hf, Wf, D = feat.shape
        src = feat.reshape(B, Hf * Wf, D) + tm.no_memory_embedding
        pe = mx.broadcast_to(tm.prompt_encoder.get_dense_pe(), (B, Hf * Wf, D))
        W, H = enc["size"]
        out: List[Mask] = []
        def run(box, pts):
            sp, de = tm.prompt_encoder(points=pts, boxes=box)
            m, iou, _, obj = tm.mask_decoder(image_embeddings=src, image_pe=pe, sparse_prompt_embeddings=sp,
                                             dense_prompt_embeddings=de, multimask_output=False)
            mx.eval(m, iou, obj)
            mk = self._resize(np.array(m[0, 0]), enc["size"])
            score = float(_sigmoid(np.array(obj).ravel()[0])) * float(np.clip(np.array(iou).ravel()[0], 0, 1))
            return Mask(mk, score, _tight_box(mk))

        for i, (u0, v0, u1, v1) in enumerate(boxes):
            # the port's units differ: boxes 0..1 of the image, points in feature-grid cells (0..Wf)
            box = mx.array([[[u0 / W, v0 / H, u1 / W, v1 / H]]], dtype=mx.float32)
            pts = None
            if points is not None and points[i]:
                p = np.asarray(points[i], np.float32) / np.array([W, H], np.float32) * np.array([Wf, Hf], np.float32) - 0.5
                pts = (mx.array(p[None]), mx.ones((1, len(p)), dtype=mx.int32))
            m = run(box, pts)
            if pts is not None and (m.score < 0.3 or not m.mask.any()):
                m = run(box, None)  # the points didn't help: the box alone
            out.append(m)
        return out

    def text(self, enc: dict, phrase: str, threshold: float = 0.3) -> List[Mask]:
        from mlx_vlm.models.sam3.generate import _detect_with_backbone

        r = _detect_with_backbone(self.pred, enc["bb"], [phrase], enc["size"], threshold)
        out = []
        for i in range(len(r.scores)):
            mk = self._resize(np.asarray(r.masks[i]), enc["size"])
            if mk.any():
                out.append(Mask(mk, float(r.scores[i]), _tight_box(mk), phrase))
        return sorted(out, key=lambda m: -m.score)


class ProjectionSegmenter:
    """No model: each geometry prompt's mask is the region's own points drawn into the image (holes
    closed). Knows no words. For tests of the plumbing, and a last-resort fallback."""

    def __init__(self, view=None):
        self.view = view

    def encode(self, rgb: np.ndarray) -> dict:
        return {"shape": rgb.shape[:2]}

    def boxes(self, enc: dict, boxes: Sequence[Box], points=None) -> List[Mask]:
        from scipy import ndimage

        H, W = enc["shape"]
        out = []
        for b in boxes:
            m = np.zeros((H, W), bool)
            reg = max(self.view.regions, key=lambda r: _box_iou(r.box2d, b), default=None) if self.view else None
            if reg is not None and _box_iou(reg.box2d, b) < 0.5:
                reg = None
            if reg is not None:
                uv = self.view.color_uv(reg.points)
                ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
                m[uv[ok, 1], uv[ok, 0]] = True
                m = ndimage.binary_fill_holes(ndimage.binary_closing(np.pad(m, 2), iterations=2)[2:-2, 2:-2])
            out.append(Mask(m, 1.0 if m.any() else 0.0, _tight_box(m)))
        return out

    def text(self, enc: dict, phrase: str, threshold: float = 0.3) -> List[Mask]:
        return []
