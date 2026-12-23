"""The ball tracker's per-pair time, CPU path vs GPU pass, base rules vs detect2 (12-18, pp-detect3): the Thor's 25 ms
bar (docs/research/ping_pong_robot_day.md track_ms_p90) on a GPU host, plus how far the GPU pass's sightings are from
the CPU path's on the same pairs (the decode differs: nvJPEG full size + 2x2 box vs libjpeg's scaled IDCT).

    python scripts/pp_detect_gpu_bench.py <stereo dir (index.jsonl + jpgs)> --head T_head_table.npy [--loops 3]
        [--variants cpu_base,gpu_base,cpu_d2,gpu_d2,cpu_d4,gpu_d4] [--out bench.json]
(d4: pp-detect4's detect2 + multi-ball rules, D4)

--head: the run's head pose in the table frame (4x4 .npy; roplay.rally.robot_rig.head_pose_table needs the robot
model, which a GPU host may not have: compute it where the model is). Each variant replays the pairs `loops` times in
order with a fresh tracker each loop (the first loop also warms up caches; its times are dropped).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALIB = ROOT / "docs" / "research" / "pp_detect_truth_calib.json"


D4 = "1,multi,still_span,bounce_slack"  # (pp-detect4) detect2 + the multi-ball rules (ROPLAY_BALL_DETECT2 string)


def make(variant: str, T: np.ndarray):
    from roplay.rally.stereo import DETECT2_ON, StereoRig, StereoTracker, detect2_options

    rig = StereoRig.from_calib(json.loads(CALIB.read_text()))
    path, rules = variant.split("_")
    d2 = dict(DETECT2_ON) if rules == "d2" else detect2_options(D4) if rules == "d4" else {}
    return StereoTracker(rig, T, transport_s=0.0, gpu=(path == "gpu"), detect2=d2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stereo")
    ap.add_argument("--head", required=True)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--variants", default="cpu_base,gpu_base,cpu_d2,gpu_d2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--contend", type=int, default=0, help="N: an N x N fp16 matmul loop on the GPU meanwhile "
                    "(a stand-in for Edge-LLM generating; pp7-gputrack's bench --contend)")
    a = ap.parse_args(argv)
    from roplay.rally.stereo_robot import recorded_pairs

    T = np.load(a.head)
    pairs = list(recorded_pairs(a.stereo))
    if a.contend:  # another process's GPU load (Edge-LLM generating): back-to-back matmuls on their own stream
        import threading

        import torch

        def burn():
            s = torch.cuda.Stream()
            x = torch.randn(a.contend, a.contend, device="cuda", dtype=torch.float16)
            with torch.cuda.stream(s):
                while True:
                    y = x @ x
                    s.synchronize()
                    del y

        threading.Thread(target=burn, daemon=True).start()
    res, seen = {}, {}
    for v in a.variants.split(","):
        ms, obs = [], []
        for loop in range(a.loops):
            tr = make(v, T)
            if v.startswith("gpu") and tr.gpu is None:
                raise SystemExit(f"{v}: no GPU pass (CUDA torch / torchvision?)")
            lo = []
            for s, lb, rb in pairs:
                t0 = time.perf_counter()
                o = tr.submit(s, lb, rb)
                dt = (time.perf_counter() - t0) * 1e3
                if loop > 0:
                    ms.append(dt)
                lo.append(None if o is None else np.asarray(o.pos_table_m, float))
            obs = lo
        g = getattr(tr, "gpu", None)
        res[v] = {"pairs": len(pairs), "ms_p50": round(float(np.median(ms)), 2), "ms_p90": round(float(np.percentile(ms, 90)), 2),
                  "ms_p99": round(float(np.percentile(ms, 99)), 2), "ms_mean": round(float(np.mean(ms)), 2),
                  "found": int(sum(x is not None for x in obs)),
                  "verify_ms_p50": round(float(np.median(g.verify_ms)), 2) if g is not None and getattr(g, "verify_ms", None) else None,
                  "verify_calls": len(g.verify_ms) if g is not None and getattr(g, "verify_ms", None) else 0,
                  "gpu_overflows": getattr(g, "overflows", None), "gpu_fused": getattr(g, "fused", None)}
        seen[v] = obs
        print(v, res[v], flush=True)
    for x, y in (("cpu_base", "gpu_base"), ("cpu_d2", "gpu_d2"), ("cpu_d4", "gpu_d4"), ("gpu_d2", "gpu_d4")):
        if x in seen and y in seen:
            A, B = seen[x], seen[y]
            both = [(p, q) for p, q in zip(A, B) if p is not None and q is not None]
            d = [float(np.linalg.norm(p - q)) for p, q in both]
            res[f"{x}_vs_{y}"] = {"both": len(both), f"only_{x}": sum(p is not None and q is None for p, q in zip(A, B)),
                                  f"only_{y}": sum(p is None and q is not None for p, q in zip(A, B)),
                                  "dist_p50_cm": round(100 * float(np.median(d)), 2) if d else None,
                                  "dist_p90_cm": round(100 * float(np.percentile(d, 90)), 2) if d else None}
            print(f"{x} vs {y}", res[f"{x}_vs_{y}"], flush=True)
    try:
        import torch

        res["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        res["torch"] = torch.__version__
    except Exception:  # noqa: BLE001
        pass
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
