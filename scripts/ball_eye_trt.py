"""The ball net exported to ONNX and built as TensorRT fp16 engines; latency on this GPU vs torch fp16, and the
engines' outputs vs torch (12-06, stage 4). Shapes: the whole frame at 1/2 (2 x 3 x 768 x 960), the tracking
window (2 x 3 x 256 x 256), and the far region's full-resolution crop (2 x 3 x 512 x 1024, the size
roplay.rally.ball_eye's far box takes in the twin's stereo views).

    PYTHONPATH=. python scripts/ball_eye_trt.py --out out/ball_eye/trt_1206.json

ONNX files go to out/ball_eye/ (ballnet_v3_<h>x<w>.onnx); engines are machine-specific (built here for the
RTX 5090 Laptop: on the Thor rebuild them there with `trtexec --onnx=... --fp16` or this script).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

SHAPES = {"whole_768x960": (768, 960), "window_256": (256, 256), "far_crop_512x1024": (512, 1024)}


def export(net, h, w, path: Path, half: bool = False):
    """half: an fp16 graph (on CUDA) -- TensorRT 11 has no FP16 builder flag; precision comes from the types."""
    import torch

    x = torch.zeros(2, 3, h, w)
    if half:
        x = x.cuda().half()
    torch.onnx.export(net, (x, x), str(path), input_names=["cur", "prev"], output_names=["out"], opset_version=17, dynamo=False)


def build_engine(onnx_path: Path, fp16: bool = True):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if fp16 and hasattr(trt.BuilderFlag, "FP16"):  # TensorRT <= 10; 11: an fp16 ONNX instead (export(half=True))
        cfg.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("engine build failed")
    rt = trt.Runtime(logger)
    return rt.deserialize_cuda_engine(blob), int(blob.nbytes)


def bench_trt(engine, h, w, reps):
    import torch

    import tensorrt as trt

    ctx = engine.create_execution_context()
    dt = lambda n: torch.float16 if engine.get_tensor_dtype(n) == trt.DataType.HALF else torch.float32
    cur = torch.rand(2, 3, h, w, device="cuda").to(dt("cur"))
    prev = torch.rand(2, 3, h, w, device="cuda").to(dt("prev"))
    out = torch.empty(tuple(engine.get_tensor_shape("out")), device="cuda", dtype=dt("out"))
    for name, t in (("cur", cur), ("prev", prev), ("out", out)):
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(20):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1e3
    return ms, cur, prev, out, ctx, stream


def bench_torch(net, h, w, reps):
    import torch

    c = torch.rand(2, 3, h, w, device="cuda").half()
    with torch.inference_mode():
        for _ in range(20):
            net(c, c)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            net(c, c)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--out", default="out/ball_eye/trt_1206.json")
    a = ap.parse_args()
    import torch

    from roplay.rally.ball_net import DEFAULT_WEIGHTS, build

    ck = torch.load(str(a.weights or DEFAULT_WEIGHTS), map_location="cpu", weights_only=False)
    net = build(ck.get("width", 1))
    net.load_state_dict(ck["model"])
    net.eval()
    res = {"gpu": torch.cuda.get_device_name(0), "weights": str(a.weights or DEFAULT_WEIGHTS)}
    try:
        import tensorrt as trt

        res["tensorrt"] = trt.__version__
    except ImportError:
        trt = None
        res["tensorrt"] = None
    net_h = build(ck.get("width", 1))
    net_h.load_state_dict(ck["model"])
    net_h = net_h.eval().cuda().half()
    for name, (h, w) in SHAPES.items():
        row = {"shape": [2, 3, h, w]}
        onnx_path = Path("out/ball_eye") / f"ballnet_v3_{h}x{w}.onnx"
        export(net, h, w, onnx_path)
        row["onnx"] = str(onnx_path)
        row["onnx_bytes"] = onnx_path.stat().st_size
        row["torch_fp16_ms"] = round(bench_torch(net_h, h, w, a.reps), 3)
        # onnxruntime (CPU) agreement with torch fp32 on one random input
        import onnxruntime as ort

        x = np.random.default_rng(0).random((2, 3, h, w), dtype=np.float32)
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        y_ort = sess.run(None, {"cur": x, "prev": x[::-1].copy()})[0]
        with torch.no_grad():
            y_t = net(torch.from_numpy(x), torch.from_numpy(x[::-1].copy())).numpy()
        row["onnx_vs_torch_max_abs"] = float(np.abs(y_ort - y_t).max())
        if trt is not None:
            try:
                src = onnx_path
                if not hasattr(trt.BuilderFlag, "FP16"):
                    src = onnx_path.with_name(onnx_path.stem + "_fp16.onnx")
                    export(net_h, h, w, src, half=True)
                    row["onnx_fp16"] = str(src)
                t0 = time.time()
                eng, nbytes = build_engine(src)
                row["trt_build_s"] = round(time.time() - t0, 1)
                row["trt_engine_bytes"] = nbytes
                ms, cur, prev, out, ctx, stream = bench_trt(eng, h, w, a.reps)
                row["trt_fp16_ms"] = round(ms, 3)
                cur.copy_(torch.from_numpy(x).cuda())
                prev.copy_(torch.from_numpy(x[::-1].copy()).cuda())
                ctx.execute_async_v3(stream)
                torch.cuda.synchronize()
                yo = out.float().cpu().numpy()
                p_t, p_e = 1 / (1 + np.exp(-y_t[:, 0])), 1 / (1 + np.exp(-yo[:, 0]))
                row["trt_vs_torch_heatmap_max_abs"] = float(np.abs(p_t - p_e).max())
            except Exception as e:  # noqa: BLE001
                row["trt_error"] = f"{type(e).__name__}: {e}"
        res[name] = row
        print(name, json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
