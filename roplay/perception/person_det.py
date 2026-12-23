"""A learned person detector for the head colour camera (follow-me; docs/research/nav_sim2_sim2-person.md).

    det = make_person_detector()            # None: off (ROPLAY_FOLLOW_DETECTOR unset) or no model / runtime here
    boxes = det.detect(rgb)                 # [PersonBox] in the image's pixels, score >= det.min_score
    det.ms                                  # the last call's time (the caller's fallback watches it)

The model is RF-DETR (Roboflow, Apache-2.0: nano / small / medium only -- the atto/femto/pico/XL/2XL sizes are PML 1.0,
not usable) exported to ONNX (`RFDETRNano().export(shape=(H, W))`, scripts/person_det_export.py notes). Its two
outputs: `dets` (1, Q, 4) boxes as normalised cx, cy, w, h and `labels` (1, Q, C) class logits; the person is COCO
category 1. RF-DETR's own predict stretches the image to the model's input (no letterbox): so do we.

Two engines behind the same `detect`:
- `TrtPersonDetector`: a TensorRT engine (fp16) with the image's resize / normalise and the score top-k on the GPU in
  torch (the Thor has 3 CPU cores for everything: only the 768 KB uint8 frame goes up, ~Q floats come back).
- `OrtPersonDetector`: ONNX Runtime (TensorRT / CUDA / CPU providers, whichever loads), numpy pre/post -- for the
  Mac, the tests and any box without TensorRT. Slower; the same numbers.
Nothing here imports navigation: the floor lifting and fusion are runtime/navigation/person_boxes.py.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

FLAG_ENV = "ROPLAY_FOLLOW_DETECTOR"  # "1": follow's person comes from this detector (+ depth); default off
MODEL_ENV = "ROPLAY_PERSON_DET_MODEL"  # path to the .onnx (an .engine beside it with the same stem is used if present)
MODELS = Path(os.environ.get("ROPLAY_MODELS", Path.home() / "roplay_models")) / "person"
DEFAULT_MODEL = MODELS / "rfdetr_small_512.onnx"
PERSON_CLASS = 1  # COCO category id in RF-DETR's logits (its class_names list is 0-based: 'person' at 0 -- not that)
MIN_SCORE = 0.5  # person score kept (eval 12-22, RF-DETR-S 512: recall 0.985 / 0 false per frame on set B; report)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class PersonBox:
    x0: float
    y0: float
    x1: float
    y1: float
    score: float

    @property
    def h(self) -> float:
        return self.y1 - self.y0


def flag_on(env=None) -> bool:
    return (os.environ if env is None else env).get(FLAG_ENV, "") == "1"


def decode(boxes: np.ndarray, logits: np.ndarray, size: Tuple[int, int], min_score: float = MIN_SCORE,
           person: int = PERSON_CLASS) -> List[PersonBox]:
    """RF-DETR outputs (Q, 4) normalised cx, cy, w, h and (Q, C) logits -> person boxes in an image of `size` (w, h),
    highest score first. Overlapping duplicates are rare for a DETR (one query per object): no NMS."""
    b = np.asarray(boxes, np.float32).reshape(-1, 4)
    lg = np.asarray(logits, np.float32).reshape(len(b), -1)
    s = 1.0 / (1.0 + np.exp(-lg[:, person]))
    keep = np.nonzero(s >= min_score)[0]
    keep = keep[np.argsort(-s[keep])]
    w, h = size
    out = []
    for i in keep:
        cx, cy, bw, bh = b[i]
        out.append(PersonBox(float((cx - bw / 2) * w), float((cy - bh / 2) * h), float((cx + bw / 2) * w),
                             float((cy + bh / 2) * h), float(s[i])))
    return out


def preprocess(rgb: np.ndarray, hw: Tuple[int, int]) -> np.ndarray:
    """HxWx3 uint8 RGB -> (1, 3, H, W) float32 normalised, stretched to the model's input (numpy; the ORT engine)."""
    import cv2

    x = cv2.resize(np.asarray(rgb), (hw[1], hw[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].copy()


class OrtPersonDetector:
    def __init__(self, onnx: Path, min_score: float = MIN_SCORE,
                 providers: Sequence[str] = ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                                             "CPUExecutionProvider")):
        import onnxruntime as ort

        have = set(ort.get_available_providers())
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1  # the Thor's 3 cores: the GPU does the work, not ORT's thread pool
        self.sess = ort.InferenceSession(str(onnx), so, providers=[p for p in providers if p in have])
        i = self.sess.get_inputs()[0]
        self.input, self.hw = i.name, (int(i.shape[2]), int(i.shape[3]))
        outs = [o.name for o in self.sess.get_outputs()]
        self.out_boxes, self.out_logits = ("dets", "labels") if {"dets", "labels"} <= set(outs) else outs[:2]
        self.min_score, self.ms, self.name = min_score, 0.0, f"ort:{Path(onnx).name}"

    def detect(self, rgb: np.ndarray) -> List[PersonBox]:
        t0 = time.perf_counter()
        b, lg = self.sess.run([self.out_boxes, self.out_logits], {self.input: preprocess(rgb, self.hw)})
        out = decode(b[0], lg[0], (rgb.shape[1], rgb.shape[0]), self.min_score)
        self.ms = (time.perf_counter() - t0) * 1000
        return out


class TrtPersonDetector:
    """TensorRT engine + torch on the GPU for the pre/post (module doc)."""

    def __init__(self, engine: Path, min_score: float = MIN_SCORE):
        import tensorrt as trt
        import torch

        self.torch, lg = torch, trt.Logger(trt.Logger.WARNING)
        self.eng = trt.Runtime(lg).deserialize_cuda_engine(Path(engine).read_bytes())
        self.ctx = self.eng.create_execution_context()
        dt = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int64: torch.int64, trt.int32: torch.int32}
        self.buf = {}
        for i in range(self.eng.num_io_tensors):
            n = self.eng.get_tensor_name(i)
            shp = tuple(max(1, d) for d in self.eng.get_tensor_shape(n))
            if self.eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.ctx.set_input_shape(n, shp)
                self.input, self.hw = n, (shp[2], shp[3])
            self.buf[n] = torch.zeros(tuple(self.ctx.get_tensor_shape(n)), dtype=dt[self.eng.get_tensor_dtype(n)],
                                      device="cuda")
            self.ctx.set_tensor_address(n, self.buf[n].data_ptr())
        outs = [n for n in self.buf if n != self.input]
        self.out_boxes, self.out_logits = ("dets", "labels") if {"dets", "labels"} <= set(outs) else outs[:2]
        self.mean = torch.tensor(MEAN, device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device="cuda").view(1, 3, 1, 1)
        self.stream = torch.cuda.Stream()
        self.min_score, self.ms, self.name = min_score, 0.0, f"trt:{Path(engine).name}"

    def detect(self, rgb: np.ndarray) -> List[PersonBox]:
        torch = self.torch
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        with torch.cuda.stream(self.stream), torch.no_grad():
            img = np.require(rgb, np.uint8, ["C", "W"])  # (a read-only / strided frame is copied: torch needs writable)
            x = torch.from_numpy(img).cuda(non_blocking=True).permute(2, 0, 1)[None].float()
            x = torch.nn.functional.interpolate(x / 255.0, size=self.hw, mode="bilinear", align_corners=False)
            self.buf[self.input].copy_(((x - self.mean) / self.std).to(self.buf[self.input].dtype))
            self.ctx.execute_async_v3(self.stream.cuda_stream)
            s = torch.sigmoid(self.buf[self.out_logits][0, :, PERSON_CLASS].float())
            keep = torch.nonzero(s >= self.min_score).flatten()
            b = self.buf[self.out_boxes][0, keep].float().cpu().numpy()
            sc = s[keep].cpu().numpy()
        out = []
        for (cx, cy, bw, bh), v in sorted(zip(b, sc), key=lambda q: -q[1]):
            out.append(PersonBox(float((cx - bw / 2) * w), float((cy - bh / 2) * h), float((cx + bw / 2) * w),
                                 float((cy + bh / 2) * h), float(v)))
        self.ms = (time.perf_counter() - t0) * 1000
        return out


def make_person_detector(env=None, model: Optional[Path] = None):
    """The detector the flag asks for, or None (flag off, no model file, or its runtime won't load: the caller keeps
    the depth rule). A TensorRT engine beside the ONNX (same stem, .engine) is preferred."""
    env = os.environ if env is None else env
    if not flag_on(env):
        return None
    onnx = Path(model or env.get(MODEL_ENV) or DEFAULT_MODEL)
    engine = onnx.with_suffix(".engine")
    tries = ([(TrtPersonDetector, engine)] if engine.exists() else []) + ([(OrtPersonDetector, onnx)] if onnx.exists()
                                                                         else [])
    for cls, path in tries:
        try:
            return cls(path)
        except (ImportError, OSError, RuntimeError, ValueError) as e:  # a missing runtime / bad file: next, then none
            log.warning("person detector %s did not load: %s", path, e)
    if not tries:
        log.warning("person detector on but no model at %s: follow keeps the depth rule", onnx)
    return None


# --- appearance embedding for re-id (OSNet x0.25, torchreid, MIT; weights: huggingface.co/kaiyangzhou/osnet, MSMT17) ---
REID_MODEL_ENV = "ROPLAY_PERSON_REID_MODEL"  # path to osnet_x0_25.onnx (input `images` (N, 3, 256, 128), output `feat`)
DEFAULT_REID = DEFAULT_MODEL.parent / "osnet_x0_25.onnx"
REID_HW = (256, 128)


class OrtEmbedder:
    """Person boxes -> unit 512-d appearance vectors (the crops resized to 256 x 128, ImageNet-normalised)."""

    def __init__(self, onnx: Path, providers: Sequence[str] = ("TensorrtExecutionProvider", "CUDAExecutionProvider",
                                                               "CPUExecutionProvider")):
        import onnxruntime as ort

        have = set(ort.get_available_providers())
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx), so, providers=[p for p in providers if p in have])
        self.input = self.sess.get_inputs()[0].name
        self.ms = 0.0

    def embed(self, rgb: np.ndarray, boxes: Sequence[PersonBox]) -> List[np.ndarray]:
        if not boxes:
            return []
        import cv2

        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        crops = []
        for b in boxes:
            x0, y0 = int(max(0, b.x0)), int(max(0, b.y0))
            x1, y1 = int(min(w, max(b.x1, x0 + 2))), int(min(h, max(b.y1, y0 + 2)))
            c = cv2.resize(np.asarray(rgb)[y0:y1, x0:x1], (REID_HW[1], REID_HW[0])).astype(np.float32) / 255.0
            crops.append(((c - MEAN) / STD).transpose(2, 0, 1))
        f = self.sess.run(None, {self.input: np.stack(crops)})[0]
        f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        self.ms = (time.perf_counter() - t0) * 1000
        return [v.astype(np.float32) for v in f]


def make_embedder(env=None, model: Optional[Path] = None):
    """The re-id embedder when the detector flag is on and the model is there, else None (re-id off: the tracker's
    motion gate alone, as before)."""
    env = os.environ if env is None else env
    if not flag_on(env):
        return None
    onnx = Path(model or env.get(REID_MODEL_ENV) or DEFAULT_REID)
    if not onnx.exists():
        log.warning("person re-id model missing at %s: motion gate only", onnx)
        return None
    try:
        return OrtEmbedder(onnx)
    except (ImportError, OSError, RuntimeError, ValueError) as e:
        log.warning("person re-id %s did not load: %s", onnx, e)
        return None
