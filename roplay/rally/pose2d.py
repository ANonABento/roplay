"""2-D whole-body pose (run 3, sim v2): RTMW-l (mmpose, Apache-2.0; 133 COCO-WholeBody keypoints incl. both
hands, 384x288 top-down, SimCC heads) run through TensorRT on this GPU (ONNX Runtime CPU fallback), plus a
person detector (torchvision Faster R-CNN, COCO; BSD-3 code). Weights: models/pose/rtmw_l/end2end.onnx (from
download.openmmlab.com, see PINGPONG_REPORT_SIMV2.md); torchvision's detector weights under
models/torch_home (TORCH_HOME) -- nothing outside the repo.

Licence note: the RTMW weights are released under Apache-2.0; its training mix ("cocktail14") includes
datasets with non-commercial terms. Fine for offline extraction; a review is needed before it ships in a
product (a COCO-WholeBody-only RTMPose is the cleaner candidate).

    from roplay.rally.pose2d import PoseModel, PersonDetector
    pm = PoseModel()                      # builds / loads the TensorRT engine once (~1 min)
    kp = pm(img_bgr, [box_xyxy, ...])     # (n, 133, 3): x, y, score in image pixels
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RTMW_ONNX = ROOT / "models/pose/rtmw_l/end2end.onnx"
IN_H, IN_W = 384, 288
SPLIT = 2.0
PAD = 1.25
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
MAX_B = 16


def _box_cs(box, aspect=IN_W / IN_H, pad=PAD):
    x0, y0, x1, y1 = box[:4]
    c = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    w, h = (x1 - x0), (y1 - y0)
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return c, np.array([w * pad, h * pad], np.float32)


def _affine(c, s, out_w=IN_W, out_h=IN_H):
    """2x3 affine: image -> crop (no rotation)."""
    sx, sy = out_w / s[0], out_h / s[1]
    return np.array([[sx, 0, out_w / 2 - c[0] * sx], [0, sy, out_h / 2 - c[1] * sy]], np.float32)


class PoseModel:
    def __init__(self, onnx_path: Path = RTMW_ONNX, backend: str = "auto"):
        self.onnx_path = Path(onnx_path)
        self.backend = None
        if backend in ("auto", "trt"):
            try:
                self._init_trt()
                self.backend = "trt"
            except Exception as e:  # noqa: BLE001 -- fall back to the CPU runtime
                if backend == "trt":
                    raise
                print("pose2d: TensorRT unavailable (", e, ") -> onnxruntime CPU")
        if self.backend is None:
            import onnxruntime as ort

            self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])
            self.backend = "ort"

    def _init_trt(self):
        import tensorrt as trt
        import torch

        eng = self.onnx_path.with_suffix(f".b{MAX_B}.engine")
        logger = trt.Logger(trt.Logger.WARNING)
        rt = trt.Runtime(logger)
        if not eng.exists():
            builder = trt.Builder(logger)
            net = builder.create_network(0)
            parser = trt.OnnxParser(net, logger)
            if not parser.parse(self.onnx_path.read_bytes()):
                raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            cfg = builder.create_builder_config()
            cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
            prof = builder.create_optimization_profile()
            prof.set_shape("input", (1, 3, IN_H, IN_W), (8, 3, IN_H, IN_W), (MAX_B, 3, IN_H, IN_W))
            cfg.add_optimization_profile(prof)
            blob = builder.build_serialized_network(net, cfg)
            if blob is None:
                raise RuntimeError("engine build failed")
            eng.write_bytes(bytes(blob))
        self.engine = rt.deserialize_cuda_engine(eng.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.torch = torch

    def _infer(self, x: np.ndarray):
        if self.backend == "ort":
            sx, sy = self.sess.run(None, {"input": x})
            return sx, sy
        torch = self.torch
        outs_x, outs_y = [], []
        for k in range(0, len(x), MAX_B):
            xb = torch.from_numpy(x[k:k + MAX_B]).cuda().contiguous()
            b = xb.shape[0]
            self.ctx.set_input_shape("input", tuple(xb.shape))
            ox = torch.empty((b, 133, int(IN_W * SPLIT)), device="cuda", dtype=torch.float32)
            oy = torch.empty((b, 133, int(IN_H * SPLIT)), device="cuda", dtype=torch.float32)
            for name, t in (("input", xb), ("simcc_x", ox), ("simcc_y", oy)):
                self.ctx.set_tensor_address(name, t.data_ptr())
            self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            outs_x.append(ox.cpu().numpy())
            outs_y.append(oy.cpu().numpy())
        return np.concatenate(outs_x), np.concatenate(outs_y)

    def __call__(self, img_bgr: np.ndarray, boxes: Sequence) -> np.ndarray:
        """Keypoints (n, 133, 3): x, y (image px), score (SimCC peak, ~0..1) for each box (x0, y0, x1, y1)."""
        import cv2

        if len(boxes) == 0:
            return np.zeros((0, 133, 3), np.float32)
        crops, inv = [], []
        rgb = img_bgr[:, :, ::-1]
        for b in boxes:
            c, s = _box_cs(np.asarray(b, np.float32))
            A = _affine(c, s)
            crop = cv2.warpAffine(rgb, A, (IN_W, IN_H), flags=cv2.INTER_LINEAR)
            crops.append(((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1))
            inv.append(cv2.invertAffineTransform(A))
        sx, sy = self._infer(np.ascontiguousarray(np.stack(crops), dtype=np.float32))
        x = sx.argmax(-1) / SPLIT
        y = sy.argmax(-1) / SPLIT
        score = np.minimum(sx.max(-1), sy.max(-1))
        out = np.zeros((len(boxes), 133, 3), np.float32)
        for i, A in enumerate(inv):
            pts = np.stack([x[i], y[i], np.ones_like(x[i])], -1) @ A.T
            out[i, :, :2] = pts
            out[i, :, 2] = score[i]
        return out


class PersonDetector:
    """torchvision Faster R-CNN (ResNet-50 FPN v2, COCO) on the GPU: person boxes (x0, y0, x1, y1, score)."""

    def __init__(self, min_score: float = 0.6):
        os.environ.setdefault("TORCH_HOME", str(ROOT / "models/torch_home"))
        import torch
        import torchvision

        w = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.net = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=w).cuda().eval().half()
        self.min_score = min_score
        self.torch = torch

    def __call__(self, img_bgr: np.ndarray, scale: float = 0.5) -> np.ndarray:
        import cv2

        torch = self.torch
        small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(small[:, :, ::-1].copy()).cuda().permute(2, 0, 1).half() / 255.0
        with torch.no_grad():
            r = self.net([x])[0]
        keep = (r["labels"] == 1) & (r["scores"] >= self.min_score)
        b = r["boxes"][keep].float().cpu().numpy() / scale
        s = r["scores"][keep].float().cpu().numpy()
        return np.concatenate([b, s[:, None]], 1) if len(b) else np.zeros((0, 5), np.float32)
