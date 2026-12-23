"""Segmenters: 2-D masks for the object layer. One interface, several engines.

    seg = MlxSam3()                      # Mac (Apple Silicon), SAM 3 8-bit via mlx-vlm
    enc = seg.encode(rgb)                # once per look: the image encoding, reused below
    seg.boxes(enc, [(u0, v0, u1, v1)], points=[[(u, v), ...]])   # look(): one mask per geometry prompt
    seg.text(enc, "red can")             # find(phrase): every instance the phrase names

Engines: `MlxSam3` (Mac, development), `TorchSam3` (transformers' SAM 3 on torch: the Thor's CUDA,
or mps / cpu), and `ProjectionSegmenter` (no model: a region's own points drawn into the image; tests
and fallback). `make_segmenter()` picks one: ROPLAY_EYES_SEG=torch|mlx|projection, default mlx on
macOS, torch elsewhere. Masks are bool HxW at the input image's size; scores are 0..1.

SAM 3 has two heads on one image encoding: the tracker head (SAM-2 style: a box and/or points ->
the one thing there) for geometry prompts, and the detector head (open vocabulary: a phrase ->
every instance) for text. The MLX port's tracker head wants box/point coordinates normalised to
0..1 of the image (checked on live2 2026-12-01: pixel or feature-grid units give empty masks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Protocol, Sequence, Tuple

import os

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

    zoom_text = True  # an image model: its text head may run on a crop of the frame too (objects.find, 12-13)

    def __init__(self, repo: Optional[str] = None):  # default: configs/models.yaml (mlx-community/sam3-8bit)
        from mlx_vlm.models.sam3.generate import Sam3Predictor
        from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
        from mlx_vlm.utils import get_model_path, load_model

        from roplay.models import spec

        repo = repo or spec("segmenter", "mlx")["hf"]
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


def _nms(masks: List[Mask], iou_thresh: float = 0.5) -> List[Mask]:
    """Duplicate detections out (box IoU, best score first): mlx-vlm's `nms`, same threshold."""
    keep: List[Mask] = []
    for m in sorted(masks, key=lambda m: -m.score):
        if all(_det_box_iou(m.box, k.box) <= iou_thresh for k in keep):
            keep.append(m)
    return keep


def _det_box_iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-6)


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TorchSam3:
    """SAM 3 on torch via transformers (`Sam3Model` = the detector head for text, `Sam3TrackerModel`
    = the tracker head for boxes/points), behind the same three calls as `MlxSam3` with the same
    semantics: one ViT pass per look (the tracker reuses the detector's backbone output: one copy of
    the weights, one encoding), text scores sigmoid(logit) x sigmoid(presence) > threshold, masks at
    logit > 0 resized bilinear to the image, box NMS 0.5; geometry prompts single-mask, score
    sigmoid(object) x IoU, points dropped for the box alone when they don't help.

    Weights: `path` or $ROPLAY_SAM3, else `facebook/sam3` (gated on the Hub). Until access comes
    through, `scripts/sam3_mlx_to_hf.py` writes the same checkpoint from `mlx-community/sam3-bf16`.
    Device: cuda > mps > cpu; bf16 on cuda, float32 elsewhere. Preprocessing is done here (PIL
    bilinear to 1008 x 1008, mean/std 0.5, as the MLX port), so torchvision isn't needed."""

    SIDE = 1008
    TEXT_LEN = 32
    zoom_text = True  # an image model: its text head may run on a crop of the frame too (objects.find, 12-13)

    def __init__(self, path: Optional[str] = None, device: Optional[str] = None, dtype=None, head_dtype=None):
        import torch
        from transformers import AutoTokenizer, Sam3Model, Sam3TrackerModel

        from roplay.models import spec

        sam = spec("segmenter", "torch")  # $ROPLAY_SAM3, else facebook/sam3 (configs/models.yaml)
        self.path = path or os.environ.get(sam["path_env"]) or sam["hf"]
        self.device = device or os.environ.get("ROPLAY_SAM3_DEVICE") or default_device()
        if dtype is None:  # $ROPLAY_SAM3_DTYPE=fp32|bf16 (e.g. an fp32 reference run), else bf16 on cuda
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(
                os.environ.get("ROPLAY_SAM3_DTYPE", "").lower())
        if dtype is None:
            dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.dtype = dtype
        # the tracker head (geometry prompts; small: neck + prompt encoder + mask decoder) may run in fp32 on the
        # bf16 ViT's output: $ROPLAY_SAM3_HEAD=fp32. In bf16 its masks move with rounding alone (the same prompt
        # batched vs alone: mask IoU down to 0.33 on 12-05 looks); in fp32 batched == alone (IoU >= 0.9998).
        # Default: the ViT's dtype (today's behaviour).
        hd = head_dtype if head_dtype is not None else os.environ.get("ROPLAY_SAM3_HEAD", "")
        if isinstance(hd, torch.dtype):
            self.head_dtype = hd
        else:
            self.head_dtype = {"fp32": torch.float32, "float32": torch.float32, "bf16": torch.bfloat16,
                               "bfloat16": torch.bfloat16}.get(str(hd).lower(), dtype)
        b = os.environ.get("ROPLAY_SAM3_BATCH")  # box prompts in one call: default only with an fp32 head (see boxes)
        self.batch = (b != "0") if b is not None else (self.head_dtype == torch.float32)
        try:
            det = Sam3Model.from_pretrained(self.path, dtype=dtype)
            trk = Sam3TrackerModel.from_pretrained(self.path, dtype=self.head_dtype)
            self.tok = AutoTokenizer.from_pretrained(self.path)
        except OSError as e:
            raise OSError(f"SAM 3 weights not loadable from {self.path!r} ({e}). facebook/sam3 is gated: "
                          "request access, or run scripts/sam3_mlx_to_hf.py <dir> and set ROPLAY_SAM3=<dir>") from e
        # the detector's ViT output goes in (no 2nd copy), cast to the head's dtype
        trk.vision_encoder.backbone = _GivenBackbone(None if self.head_dtype == dtype else self.head_dtype)
        self.det = det.to(self.device).eval()
        self.trk = trk.to(self.device).eval()
        self._text: dict = {}

    def _pixels(self, rgb: np.ndarray):
        import torch
        from PIL import Image

        img = Image.fromarray(np.asarray(rgb, np.uint8)).convert("RGB").resize((self.SIDE, self.SIDE), Image.BILINEAR)
        x = (np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5
        return torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device, self.dtype)

    def encode(self, rgb: np.ndarray) -> dict:
        import torch

        H, W = rgb.shape[:2]
        pv = self._pixels(rgb)
        with torch.inference_mode():
            ve = self.det.get_vision_features(pixel_values=pv)
            self.trk.vision_encoder.backbone.out = ve
            emb = self.trk.get_image_embeddings(pv)
            self.trk.vision_encoder.backbone.out = None
            pe = self.trk.get_image_wide_positional_embeddings()
        return {"ve": ve, "emb": emb, "pe": pe, "size": (W, H)}

    def _up(self, logits, size):
        """Low-res mask logits (..., h, w) -> bool (N, H, W) at the image's size."""
        import torch.nn.functional as F

        W, H = size
        lg = logits.float().reshape(-1, 1, *logits.shape[-2:])
        if lg.shape[-2:] != (H, W):
            lg = F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False)
        return (lg[:, 0] > 0).cpu().numpy()

    def boxes(self, enc: dict, boxes: Sequence[Box], points=None) -> List[Mask]:
        """One mask per geometry prompt. Batched (default): the box-only prompts in one tracker call, the
        box + point prompts (grouped by point count) in another, and the ones whose points didn't help again
        as boxes alone: the same rule as one by one (`_boxes_each`), ~30 calls -> 2-3 per look. On by default
        with an fp32 head only (in bf16 the batch shape alone moves masks); $ROPLAY_SAM3_BATCH=0|1 overrides."""
        if not self.batch or not len(boxes):
            return self._boxes_each(enc, boxes, points)
        import torch

        W, H = enc["size"]
        k = np.array([self.SIDE / W, self.SIDE / H], np.float32)
        bx = np.asarray(boxes, np.float32).reshape(-1, 4) * np.r_[k, k]  # pixels of the 1008 x 1008 model input
        pts = [None if points is None or not points[i] else np.asarray(points[i], np.float32) * k
               for i in range(len(boxes))]
        out: List[Optional[Mask]] = [None] * len(boxes)

        def run(idx, with_pts):
            kw = dict(input_boxes=torch.from_numpy(bx[idx][None]).to(self.device, self.head_dtype))
            if with_pts:
                p = np.stack([pts[i] for i in idx])  # (n, npts, 2)
                kw["input_points"] = torch.from_numpy(p[None]).to(self.device, self.head_dtype)
                kw["input_labels"] = torch.ones((1, len(idx), p.shape[1]), dtype=torch.int32, device=self.device)
            with torch.inference_mode():
                r = self.trk(image_embeddings=enc["emb"], multimask_output=False, **kw)
            mks = self._up(r.pred_masks[0, :, 0], enc["size"])
            sc = (torch.sigmoid(r.object_score_logits.float()).reshape(-1) *
                  r.iou_scores.float().reshape(len(idx), -1)[:, 0].clamp(0, 1)).cpu().numpy()
            return [Mask(m, float(s), _tight_box(m)) for m, s in zip(mks, sc)]

        plain = [i for i in range(len(boxes)) if pts[i] is None]
        if plain:
            for i, m in zip(plain, run(plain, False)):
                out[i] = m
        for n in sorted({len(p) for p in pts if p is not None}):
            grp = [i for i in range(len(boxes)) if pts[i] is not None and len(pts[i]) == n]
            for i, m in zip(grp, run(grp, True)):
                out[i] = m
        again = [i for i in range(len(boxes)) if pts[i] is not None and (out[i].score < 0.3 or not out[i].mask.any())]
        if again:  # the points didn't help: the box alone
            for i, m in zip(again, run(again, False)):
                out[i] = m
        return out

    def _boxes_each(self, enc: dict, boxes: Sequence[Box], points=None) -> List[Mask]:
        import torch

        W, H = enc["size"]
        k = np.array([self.SIDE / W, self.SIDE / H], np.float32)
        out: List[Mask] = []

        def run(box, pts):
            kw = dict(input_boxes=torch.tensor([[box]], dtype=self.head_dtype, device=self.device))
            if pts is not None:
                kw["input_points"] = torch.tensor(pts[None, None], dtype=self.head_dtype, device=self.device)
                kw["input_labels"] = torch.ones((1, 1, len(pts)), dtype=torch.int32, device=self.device)
            with torch.inference_mode():
                r = self.trk(image_embeddings=enc["emb"], multimask_output=False, **kw)
            mk = self._up(r.pred_masks[0, 0, :1], enc["size"])[0]
            score = float(torch.sigmoid(r.object_score_logits.float()).ravel()[0]) * \
                float(r.iou_scores.float().ravel()[0].clamp(0, 1))
            return Mask(mk, score, _tight_box(mk))

        for i, (u0, v0, u1, v1) in enumerate(boxes):
            box = [u0 * k[0], v0 * k[1], u1 * k[0], v1 * k[1]]  # pixels of the 1008 x 1008 model input
            pts = None
            if points is not None and points[i]:
                pts = np.asarray(points[i], np.float32) * k
            m = run(box, pts)
            if pts is not None and (m.score < 0.3 or not m.mask.any()):
                m = run(box, None)  # the points didn't help: the box alone
            out.append(m)
        return out

    def _text_embeds(self, phrase: str):
        import torch

        if phrase not in self._text:
            t = self.tok([phrase], padding="max_length", max_length=self.TEXT_LEN, truncation=True, return_tensors="pt")
            ids, am = t["input_ids"].to(self.device), t["attention_mask"].to(self.device)
            with torch.inference_mode():
                emb = self.det.get_text_features(input_ids=ids, attention_mask=am, return_dict=True)  # the output object: forward reads its .pooler_output
            self._text[phrase] = (emb, am)
        return self._text[phrase]

    def text(self, enc: dict, phrase: str, threshold: float = 0.3) -> List[Mask]:
        import torch

        emb, am = self._text_embeds(phrase)
        with torch.inference_mode():
            r = self.det(vision_embeds=enc["ve"], text_embeds=emb, attention_mask=am)
        scores = torch.sigmoid(r.pred_logits[0].float())
        if r.presence_logits is not None:
            scores = scores * torch.sigmoid(r.presence_logits[0].float()).reshape(-1)[0]
        keep = torch.nonzero(scores > threshold).ravel()
        if not len(keep):
            return []
        W, H = enc["size"]
        bx = (r.pred_boxes[0, keep].float() * torch.tensor([W, H, W, H], device=scores.device)).clamp(0, max(H, W))
        mks = self._up(r.pred_masks[0, keep], enc["size"])
        cand = [Mask(m, float(s), tuple(float(x) for x in b), phrase)
                for m, s, b in zip(mks, scores[keep].cpu().numpy(), bx.cpu().numpy())]
        out = [Mask(m.mask, m.score, _tight_box(m.mask), phrase) for m in _nms(cand) if m.mask.any()]
        return sorted(out, key=lambda m: -m.score)


def _GivenBackbone(cast=None):
    """A stand-in for the tracker's copy of the ViT: returns the output it is handed (the detector's), its
    last hidden state cast to `cast` (the tracker head's dtype) when given."""
    import types

    import torch

    class Given(torch.nn.Module):
        out = None

        def forward(self, pixel_values, **kw):
            if self.out is None:
                raise RuntimeError("TorchSam3: the tracker's backbone output wasn't set (use encode())")
            if cast is None:
                return self.out
            return types.SimpleNamespace(last_hidden_state=self.out.last_hidden_state.to(cast),
                                         hidden_states=None, attentions=None)

    return Given()


def make_segmenter(kind: Optional[str] = None, **kw) -> Segmenter:
    """The segmenter for this machine: `kind` or $ROPLAY_EYES_SEG (torch | mlx | projection); default
    mlx on macOS, torch elsewhere (the Thor) -- configs/models.yaml's segmenter slot."""
    from roplay.models import choose
    from roplay.models.registry import registry

    kind = (kind or choose("segmenter")[0]).lower()
    reg = registry("segmenter")
    if kind not in reg:
        raise ValueError(f"unknown segmenter {kind!r} ({' | '.join(reg.names())})")
    return reg.load(kind, **kw)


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
        # (EYE-77) no words without a model: say so once, loudly -- find by name and the bin come back empty
        if not getattr(self, "_said_no_text", False):
            import logging

            logging.getLogger(__name__).warning("ProjectionSegmenter has no text prompts: %r (and every name, the bin, "
                                                "people) finds nothing on this look", phrase)
            self._said_no_text = True
        return []
