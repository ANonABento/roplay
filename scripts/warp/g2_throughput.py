"""Raw MuJoCo Warp step throughput of the full G2 twins (pick twin at a saved look, rally robot) vs CPU mj_step,
and what the per-step cost is made of (noslip, solver iterations, contacts, constraints) -- section 2/4 of
docs/research/mujoco_warp_5090.md. Robot at rest, controls held, graph-captured 50-step chunks.

    $PY scripts/warp/g2_throughput.py --out results/warp/g2_throughput.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).parent))
from feature_check import pick_twin, rally_robot  # noqa: E402


def warp_ms_per_step(m, d, n: int, k: int = 50) -> float:
    import mujoco_warp as mjw

    dc = mujoco.MjData(m)
    mujoco.mj_copyData(dc, m, d)
    mujoco.mj_forward(m, dc)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, dc, nworld=n, nconmax=max(64, 3 * dc.ncon), njmax=max(256, 3 * dc.nefc))
    mjw.step(mw, dw)
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(k):
            mjw.step(mw, dw)
    wp.capture_launch(cap.graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(4):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    assert not np.isnan(dw.qpos.numpy()).any()
    return (time.perf_counter() - t0) / (4 * k) * 1e3


def cpu_ms_per_step(m, d, k: int = 500) -> float:
    dc = mujoco.MjData(m)
    mujoco.mj_copyData(dc, m, d)
    t0 = time.perf_counter()
    for _ in range(k):
        mujoco.mj_step(m, dc)
    return (time.perf_counter() - t0) / k * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/warp/g2_throughput.json")
    a = ap.parse_args()
    wp.config.quiet = True
    out = {}
    for name, build, ns in (("pick_side25_1643", lambda: pick_twin("data/robot/a1/cube_right_1641/scene.yaml",
                                                                   "data/robot/a1/cube_right_1641/start_joints.json"),
                             (1, 8, 64, 256, 1024)),
                            ("rally_robot_G2", rally_robot, (1, 64, 1024, 4096))):
        m, d = build()
        cpu = cpu_ms_per_step(m, d)
        rows = []
        for n in ns:
            ms = warp_ms_per_step(m, d, n)
            rows.append({"n": n, "ms_per_step": round(ms, 3), "world_steps_per_s": round(n / ms * 1e3),
                         "x_cpu_1core": round(n / ms * cpu, 2)})
            print(name, rows[-1], flush=True)
        out[name] = {"cpu_ms_per_step": round(cpu, 4), "warp": rows}
        if name.startswith("pick"):
            knobs = {}
            for label, f in (("as built (noslip 10)", lambda mm: None),
                             ("noslip 0", lambda mm: setattr(mm.opt, "noslip_iterations", 0)),
                             ("solver iterations 10", lambda mm: (setattr(mm.opt, "iterations", 10), setattr(mm.opt, "ls_iterations", 10))),
                             ("contacts off", lambda mm: setattr(mm.opt, "disableflags", mm.opt.disableflags | int(mujoco.mjtDisableBit.mjDSBL_CONTACT))),
                             ("constraints off", lambda mm: setattr(mm.opt, "disableflags", mm.opt.disableflags | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)))):
                mm = copy.deepcopy(m)
                f(mm)
                knobs[label] = {n: round(warp_ms_per_step(mm, d, n), 3) for n in (1, 64)}
                print(name, label, knobs[label], flush=True)
            out[name]["knobs_ms_per_step"] = knobs
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
