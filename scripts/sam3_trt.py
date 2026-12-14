"""SAM 3's image encoder (the ViT) -> ONNX -> TensorRT engine, for roplay/perception/eyes/segment_trt.py.

    python scripts/sam3_trt.py export ~/sam3_trt/vit_fp16.onnx [--dtype fp16|bf16|fp32]
    python scripts/sam3_trt.py build  ~/sam3_trt/vit_fp16.onnx ~/sam3_trt/vit_fp16.engine [--workspace-gb 4]
    python scripts/sam3_trt.py check  ~/sam3_trt/vit_fp16.engine      # engine vs torch fp32 on one real look

The ONNX takes pixel_values (1, 3, 1008, 1008) in the export dtype and returns last_hidden_state
(1, 5184, 1024). TensorRT 11 builds strongly typed networks (no fp16 flag): the ONNX's dtype is the
engine's precision. Weights: $ROPLAY_SAM3 (an HF checkpoint dir) else facebook/sam3 (gated).

Thor (aarch64, JetPack 7 / TensorRT 10.x or 11.x): copy the ONNX (+ its .data), run `build` there with the
Thor's own TensorRT (trtexec works too: trtexec --onnx=vit_fp16.onnx --saveEngine=vit_fp16.engine
--stronglyTyped). An engine is tied to the GPU and the TensorRT version it was built with.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIDE = 1008


def _det(dtype):
    import torch
    from transformers import Sam3Model

    path = os.environ.get("ROPLAY_SAM3") or "facebook/sam3"
    return Sam3Model.from_pretrained(path, dtype=dtype).to("cuda").eval()


def export(out: str, dtype_name: str, dynamo: bool = False, ln32: bool = True) -> None:
    import torch

    dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    det = _det(dt)
    vit = det.vision_encoder.backbone

    class ViT(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m(pixel_values).last_hidden_state

    if ln32:
        # LayerNorm in fp32 inside the fp16 / bf16 graph (Cast -> LN -> Cast): the ViT has a few tokens with
        # huge activations, and a strongly typed TensorRT engine computes an fp16 LN's variance in fp16 (x^2
        # overflows past |x| ~ 256): per-token errors up to 200 % there, masks moved on 1 of 26 looks
        import torch.nn.functional as F

        def ln_fp32(self, x):
            return F.layer_norm(x.float(), self.normalized_shape, self.weight.float() if self.weight is not None else None,
                                self.bias.float() if self.bias is not None else None, self.eps).to(x.dtype)

        n = 0
        for mod in vit.modules():
            if isinstance(mod, torch.nn.LayerNorm):
                mod.forward = ln_fp32.__get__(mod)
                n += 1
        print(f"{n} LayerNorms in fp32")
    m = ViT(vit).eval()
    x = torch.zeros(1, 3, SIDE, SIDE, dtype=dt, device="cuda")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with torch.inference_mode():
        torch.onnx.export(m, (x,), out, input_names=["pixel_values"], output_names=["last_hidden_state"],
                          opset_version=18, dynamo=dynamo, external_data=True,
                          **({} if dynamo else dict(do_constant_folding=True)))
    print(f"exported {out} ({dtype_name}) in {time.time() - t0:.0f} s")


def build(onnx_path: str, engine_path: str, workspace_gb: float) -> None:
    import tensorrt as trt

    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    net = b.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, log)
    t0 = time.time()
    if not parser.parse_from_file(onnx_path):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    ser = b.build_serialized_network(net, cfg)
    if ser is None:
        raise SystemExit("TensorRT build failed")
    Path(engine_path).write_bytes(bytes(ser))
    print(f"built {engine_path} ({len(bytes(ser)) / 1e6:.0f} MB) in {time.time() - t0:.0f} s, TensorRT {trt.__version__}")


def check(engine_path: str, look: str) -> None:
    import torch
    from PIL import Image

    from roplay.perception.eyes.segment_trt import _TrtBackbone

    img = Image.open(Path(look) / "head_color.jpg").convert("RGB").resize((SIDE, SIDE), Image.BILINEAR)
    x = torch.from_numpy((np.asarray(img, np.float32) / 255.0 - 0.5) / 0.5).permute(2, 0, 1)[None].cuda()
    det = _det(torch.float32)
    with torch.inference_mode():
        ref = det.vision_encoder.backbone(x).last_hidden_state.float()
    del det
    torch.cuda.empty_cache()
    bb = _TrtBackbone(engine_path)
    y = bb(x).last_hidden_state.float()
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        bb(x)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), y.flatten(), dim=0).item()
    rel = ((ref - y).norm() / ref.norm()).item()
    print(f"engine vs torch fp32: cosine {cos:.6f}, rel err {rel:.4f}, max abs {(ref - y).abs().max().item():.3f}, "
          f"finite {bool(torch.isfinite(y).all())}; {np.median(ts) * 1000:.1f} ms (median of 20)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export")
    p.add_argument("onnx")
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--dynamo", action="store_true", help="torch.export-based exporter (the legacy one fails on bf16)")
    p.add_argument("--ln16", action="store_true", help="LayerNorm in the export dtype too (default: fp32; see export)")
    p = sub.add_parser("build")
    p.add_argument("onnx")
    p.add_argument("engine")
    p.add_argument("--workspace-gb", type=float, default=4.0)
    p = sub.add_parser("check")
    p.add_argument("engine")
    p.add_argument("--look", default=str(Path.home() / "roplay_agents/looks1205/20261205_124507/20261205_124558_149_look"))
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(a.onnx, a.dtype, a.dynamo, ln32=not a.ln16)
    elif a.cmd == "build":
        build(a.onnx, a.engine, a.workspace_gb)
    else:
        check(a.engine, a.look)
    return 0


if __name__ == "__main__":
    sys.exit(main())
