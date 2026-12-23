"""Opponent-cue models on a Blackwell GPU: TensorRT fp16 engine build + latency (12-22, pp-predict).

The cue chain the robot would run on the head camera's left view: a person detector (YOLOX-nano HumanArt, Apache-2.0
code) on the opponent's region, then a top-down pose model (RTMPose-m body / RTMW-m whole body with hands, Apache-2.0
code; the weights' training sets carry their own terms: see docs/research/pp_1222_pp-predict.md) on the person crop --
or the one-stage RTMO-s on the region. Each ONNX is built into an fp16 engine and timed with CUDA events: one inference
(batch 1, or batch 2 for both views), warm, p50 / p90 over --iters. For a loaded GPU, run a second process with an fp16
matmul loop beside it (the ball tracker's GPU work's stand-in) and time again.

    python scripts/pp_cue_trt_bench.py yolox_nano.onnx rtmpose_m.onnx rtmw_m.onnx rtmo_s.onnx --out bench.json

Runs where TensorRT's Python API and cuda-python are installed (the Spark / the Thor); not on the Mac.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def build(onnx_path: str, batch: int, fp16: bool = True, cache_dir: Path = None):
    import tensorrt as trt

    cache = (cache_dir or Path(onnx_path).parent) / f"{Path(onnx_path).stem}_b{batch}_{'fp16' if fp16 else 'fp32'}.plan"
    logger = trt.Logger(trt.Logger.WARNING)
    rt = trt.Runtime(logger)
    if cache.exists():
        return rt.deserialize_cuda_engine(cache.read_bytes()), 0.0
    t0 = time.time()
    builder = trt.Builder(logger)
    data = Path(onnx_path).read_bytes()
    typed = fp16 and not hasattr(trt.BuilderFlag, "FP16")  # TensorRT 11: precision comes from the ONNX's own types
    if typed:
        import onnx
        from onnxconverter_common import float16

        m = float16.convert_float_to_float16(onnx.load_from_string(data), keep_io_types=True)
        data = m.SerializeToString()
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if typed else 0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(data):
        raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if fp16 and not typed:
        cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    for i in range(net.num_inputs):
        inp = net.get_input(i)
        shp = [batch if d < 0 and k == 0 else d for k, d in enumerate(inp.shape)]
        shp = [d if d > 0 else 640 for d in shp]  # a free spatial size: the RTMO / YOLOX default
        prof.set_shape(inp.name, shp, shp, shp)
    cfg.add_optimization_profile(prof)
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError(f"engine build failed for {onnx_path}")
    cache.write_bytes(bytes(plan))
    return rt.deserialize_cuda_engine(plan), time.time() - t0


def _check(err):
    e = err[0] if isinstance(err, tuple) else err
    if int(e) != 0:
        raise RuntimeError(f"CUDA error {e}")
    return err[1] if isinstance(err, tuple) and len(err) > 1 else None


def time_engine(engine, batch: int, iters: int) -> dict:
    import tensorrt as trt
    from cuda.bindings import runtime as cr

    ctx = engine.create_execution_context()
    stream = _check(cr.cudaStreamCreate())
    bufs = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shp = list(engine.get_tensor_shape(name))
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            shp = [batch if d < 0 and k == 0 else (d if d > 0 else 640) for k, d in enumerate(shp)]
            ctx.set_input_shape(name, shp)
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shp = [max(1, d) for d in ctx.get_tensor_shape(name)]
        nbytes = int(np.prod(shp)) * np.dtype(trt.nptype(engine.get_tensor_dtype(name))).itemsize
        ptr = _check(cr.cudaMalloc(max(nbytes, 4)))
        bufs.append(ptr)
        ctx.set_tensor_address(name, ptr)
    start, stop = _check(cr.cudaEventCreate()), _check(cr.cudaEventCreate())
    for _ in range(20):
        ctx.execute_async_v3(stream)
    _check(cr.cudaStreamSynchronize(stream))
    ms = []
    for _ in range(iters):
        _check(cr.cudaEventRecord(start, stream))
        ctx.execute_async_v3(stream)
        _check(cr.cudaEventRecord(stop, stream))
        _check(cr.cudaEventSynchronize(stop))
        ms.append(_check(cr.cudaEventElapsedTime(start, stop)))
    for p in bufs:
        cr.cudaFree(p)
    return {"p50_ms": round(float(np.median(ms)), 3), "p90_ms": round(float(np.percentile(ms, 90)), 3),
            "max_ms": round(float(np.max(ms)), 3), "iters": iters}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--batch", type=int, action="append", default=None)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = {}
    for p in a.onnx:
        for b in a.batch or [1]:
            try:
                eng, build_s = build(p, b)
                r = time_engine(eng, b, a.iters)
                r["build_s"] = round(build_s, 1)
            except (RuntimeError, AttributeError, ValueError, ImportError) as e:  # a model the parser / this TensorRT cannot take: reported, the others still run
                r = {"error": f"{type(e).__name__}: {e}"[:300]}
            out[f"{Path(p).stem}_b{b}"] = r
            print(Path(p).stem, b, r, flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
