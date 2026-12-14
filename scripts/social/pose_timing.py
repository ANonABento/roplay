"""Each pose model alone on the same frames (one stored event-bench view): time per frame (the model in its worker,
and the whole call with the pipe) and the worker's resident memory. One model at a time, nothing else of ours
running. Writes results/social/pose_timing_1210.json.

    PYTHONPATH=. .venv/bin/python scripts/social/pose_timing.py [--key 111_02_v0] [--frames 150]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import numpy as np

from roplay.social.event_bench import OUT, _frames, make_source, rss_mb

SOURCES = ("mediapipe:lite", "mediapipe:full", "mediapipe:heavy", "rtmpose-s", "rtmpose-m", "rtmw-l")
RESULT = Path(__file__).resolve().parents[2] / "results" / "social" / "pose_timing_1210.json"
WARMUP = 5  # frames not timed (the first calls build caches)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", default="111_02_v0")
    ap.add_argument("--frames", type=int, default=150)
    a = ap.parse_args()
    imgs = [img for _, img in _frames(OUT / f"{a.key}.npz")][: a.frames]
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    out = {"machine": f"{cpu or platform.processor()}, CPU only", "key": a.key, "frames": len(imgs), "sources": {}}
    for name in SOURCES:
        src = make_source(name)
        try:
            model, wall = [], []
            for k, img in enumerate(imgs):
                pf = src.detect(img, k * 0.1)
                if k >= WARMUP:
                    model.append(pf.model_ms)
                    wall.append(pf.wall_ms)
            out["sources"][name] = {"model_ms_median": round(float(np.median(model)), 1),
                                    "model_ms_p90": round(float(np.percentile(model, 90)), 1),
                                    "call_ms_median": round(float(np.median(wall)), 1),
                                    "worker_rss_mb": round(rss_mb(src.proc.pid), 0), "start_s": round(src.start_s, 2)}
            print(name, out["sources"][name], flush=True)
        finally:
            src.close()
    RESULT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
