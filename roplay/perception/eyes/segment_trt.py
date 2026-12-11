"""SAM 3 with its image encoder (the 446 M-parameter ViT, ~95 % of a look's SAM 3 compute) as a TensorRT
engine; everything after it (FPN neck, text head, tracker head) stays TorchSam3's torch code, so the three
calls (`encode / boxes / text`) and their semantics are the same.

    seg = TrtSam3()                 # ROPLAY_EYES_SEG=trt; engine: $ROPLAY_SAM3_TRT (scripts/sam3_trt.py build)

The engine is built per GPU + TensorRT version (scripts/sam3_trt.py: export -> ONNX, build -> .engine). It
takes the 1008 x 1008 pixel tensor (fp16) and returns the ViT's last hidden state (1, 5184, 1024). Strongly
typed (TensorRT 10.12+ / 11 have no fp16 builder flag): the precision is the ONNX's (fp16 or bf16).
"""

from __future__ import annotations

import os
from typing import Optional

from roplay.perception.eyes.segment import TorchSam3


class _TrtBackbone:
    """The ViT as a TensorRT engine, called like the torch backbone (returns .last_hidden_state)."""

    def __init__(self, engine_path: str, device: str = "cuda"):
        import tensorrt as trt
        import torch

        self.trt, self.torch = trt, torch
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not load {engine_path} (built for another GPU / TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        dt = {trt.DataType.HALF: torch.float16, trt.DataType.BF16: torch.bfloat16, trt.DataType.FLOAT: torch.float32}
        self.in_dtype = dt[self.engine.get_tensor_dtype(self.inp)]
        self.out_dtype = dt[self.engine.get_tensor_dtype(self.out)]
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out))
        self.device = device

    def __call__(self, pixel_values):
        import types

        torch = self.torch
        x = pixel_values.to(self.device, self.in_dtype).contiguous()
        y = torch.empty(self.out_shape, dtype=self.out_dtype, device=self.device)
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.out, y.data_ptr())
        stream = torch.cuda.current_stream(x.device)
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT SAM 3 encoder: execute failed")
        return types.SimpleNamespace(last_hidden_state=y, hidden_states=None, attentions=None)


def _module(trt_bb: _TrtBackbone, dtype):
    """An nn.Module stand-in for det.vision_encoder.backbone: the engine's output cast to the torch side's
    dtype (the neck and heads run as in TorchSam3)."""
    import torch

    class TrtViT(torch.nn.Module):
        def forward(self, pixel_values, **kw):
            o = trt_bb(pixel_values)
            o.last_hidden_state = o.last_hidden_state.to(dtype)
            return o

    return TrtViT()


class TrtSam3(TorchSam3):
    """TorchSam3 with the ViT swapped for a TensorRT engine ($ROPLAY_SAM3_TRT or `engine`). The torch ViT's
    weights are dropped from the GPU (~0.9 GB)."""

    def __init__(self, path: Optional[str] = None, device: Optional[str] = None, dtype=None, head_dtype=None,
                 engine: Optional[str] = None):
        super().__init__(path=path, device=device, dtype=dtype, head_dtype=head_dtype)
        import torch

        self.engine_path = engine or os.environ.get("ROPLAY_SAM3_TRT")
        if not self.engine_path or not os.path.exists(self.engine_path):
            raise OSError(f"TensorRT SAM 3 engine not found ({self.engine_path!r}): build it with "
                          "scripts/sam3_trt.py export + build, and set ROPLAY_SAM3_TRT=<engine>")
        bb = _TrtBackbone(self.engine_path, self.device)
        self.det.vision_encoder.backbone = _module(bb, self.dtype)
        self.trt = bb
        torch.cuda.empty_cache()
