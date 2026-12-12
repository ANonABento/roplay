"""Character controller M4: the idle layer in the twin. For each scene (open, the demo table) and start (the factory's
reference pose, the demo crouch) and speed class: the box and the breath rehearsed (RealGestures.idle_plan), how long
each takes, the closest gap, and the worst yield -- the way home from the breath's peak along the rehearsed rows (the
M2 rewind, brake.from_rest) -- plus what `leave()` costs per tick.

    python scripts/analysis/charctl_m4_idle_twin.py > results/charctl/m4_idle_twin.json
"""

from __future__ import annotations

import json
import sys
import time
import types

import numpy as np

CLASSES = ("vendor_limits", "envelope", "near")
COST_CALLS = 10000  # leave() calls timed


def main() -> int:
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture import clip_phases as C
    from roplay.factory.gesture import worlds as W
    from roplay.factory.planner.skill import PROFILE
    from roplay.runtime.g2 import idle as ID
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.runtime.g2.real_gestures import RealGestures, Stopped
    from roplay.social.idle_layer import IdleLayer

    P = load_profile(PROFILE)
    robot = types.SimpleNamespace(profile=P, now=time.monotonic)
    rg = RealGestures(robot, types.SimpleNamespace(activity=""), W.REGISTRY if hasattr(W, "REGISTRY") else ".",
                      scene=None, char_cfg=C.load_config(), policy=types.SimpleNamespace(), rest_pose=lambda: None)
    rg._load = lambda: None
    spec = ID.IdleSpec.from_config(rg.char)
    starts = {"reference": {**W.neutral_pose(), **W.start_joints(W.REFERENCE, P)}, "demo_crouch": _snapshot_joints(SNAPSHOT)}
    rows = []
    for world in ("open", "table"):
        meas = W.table_meas(world, 0)
        for sname, joints in starts.items():
            home = {j: float(joints[j]) for j in ID.names_for(joints, P)}
            for klass in CLASSES:
                t0 = time.perf_counter()
                row = {"world": world, "start": sname, "class": klass}
                try:
                    p = rg.idle_plan(home, meas, klass)
                except ID.IdleRefused as e:
                    rows.append({**row, "ok": False, "why": str(e), "s": round(time.perf_counter() - t0, 2)})
                    continue
                peak = float(np.argmax(np.abs(p.played.q - p.played.q[0]).max(axis=1)))
                rw = rg.rewind_plan(Stopped(p.fast, p.fast_s(peak), p.rehearsed_at, ""))
                rows.append({**row, "ok": True, "s": round(time.perf_counter() - t0, 2), **p.info,
                             "yield_home_from_peak_s": round(rw.duration_s, 3) if rw is not None else 0.0,
                             "inside_box": not ID.out_of_box(p.played.names, p.played.q, home, spec,
                                                             float(rg.cfg["start_tol_rad"]))})
    lay = IdleLayer(rg, robot, spec=spec)
    t0 = time.perf_counter()
    for _ in range(COST_CALLS):
        lay.leave()
    cost_us = (time.perf_counter() - t0) / COST_CALLS * 1e6
    print(json.dumps({"spec": spec.__dict__, "rows": rows, "leave_cost_us_per_tick": round(cost_us, 2)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
