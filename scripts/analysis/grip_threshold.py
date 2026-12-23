"""Run 8: the torsional friction at which each grip keeps the paddle -- offline, from the twin's saved grip load traces
(rally_eval --grip-slip --grip-trace DIR; roplay.rally.grip_slip.GripSlip.save_trace).

Each grip axis is its own 1-DOF stick-slip (roplay.rally.grip_slip), so only the "friction" axis (the pivot about the
pads' normal) depends on the unknown torsional friction. Its turn is re-run for a grid of capacity scales at once
(numba kernel, vectorised over the scales), open loop: the turned paddle's effect on later hits is not fed back
(in the twin it shifts the ball's contact slightly). Checked against the online result at scale 1 (printed).

    PYTHONPATH=. python scripts/analysis/grip_threshold.py OUT/trace/<cell> ... > thresholds.json
Per cell (all its seeds): the smallest scale (x the trace's own capacity) at which the friction axis never turned
past 30 deg (kept), past 5 deg, and past 1 deg; plus the turn at each scale of the grid.
"""

import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from roplay.rally.grip_slip import SUB_S, replay  # noqa: E402

SCALES = np.round(np.exp(np.linspace(math.log(0.125), math.log(16.0), 57)), 4)

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]


@njit(cache=True)
def _friction_axis(t, tau_a, hit_tick, hit_dw, I, caps):
    K = caps.shape[0]
    th = np.zeros(K)
    w = np.zeros(K)
    th_max = np.zeros(K)
    hi = 0
    for k in range(t.shape[0]):
        while hi < hit_tick.shape[0] and hit_tick[hi] <= k:
            for j in range(K):
                w[j] += hit_dw[hi]
            hi += 1
        if k == 0:
            continue
        dt = t[k] - t[k - 1]
        if dt <= 0.0:
            continue
        n = max(1, int(math.ceil(dt / SUB_S)))
        h = dt / n
        drive = -tau_a[k]
        for j in range(K):
            cap = caps[j]
            for _ in range(n):
                if w[j] == 0.0:
                    if abs(drive) <= cap:
                        break
                    w[j] = (drive - math.copysign(cap, drive)) / I * h
                else:
                    w1 = w[j] + (drive - math.copysign(cap, w[j])) / I * h
                    w[j] = 0.0 if w1 * w[j] < 0 else w1
                th[j] += w[j] * h
            if abs(th[j]) > th_max[j]:
                th_max[j] = abs(th[j])
    return th_max, th


def friction_sweep(tr, scales=SCALES):
    i = [k for k in range(len(tr["kind"])) if str(tr["kind"][k]) == "friction"]
    if not i:
        return None
    i = i[0]
    a, I, cap = np.asarray(tr["a"][i], float), float(tr["I"][i]), float(tr["cap"][i])
    t = np.asarray(tr["t"], float)
    tau_a = np.asarray(tr["tau"], float) @ a
    hit_t = np.asarray(tr["hit_t"], float)
    hit_tick = np.searchsorted(t, hit_t, side="right")  # applied at the first tick after the hit's last tick
    hit_dw = (np.asarray(tr["hit_L"], float).reshape(-1, 3) @ a) / I
    th_max, th = _friction_axis(t, tau_a, hit_tick.astype(np.int64), hit_dw, I, cap * np.asarray(scales, float))
    return {"cap_Nm": cap, "name": str(tr["names"][i]), "max_deg": np.degrees(th_max), "final_deg": np.degrees(th)}


def first_ok(scales, worst, lim):
    ok = [s for s, v in zip(scales, worst) if v <= lim]
    # the smallest scale from which every larger scale also holds
    for k in range(len(scales)):
        if all(v <= lim for v in worst[k:]):
            return float(scales[k])
    return None


def main():
    out = {}
    t0 = time.time()
    for d in sys.argv[1:]:
        files = sorted(glob.glob(str(Path(d) / "*.npz")))
        if not files:
            continue
        rows = []
        for f in files:
            tr = dict(np.load(f))
            r = friction_sweep(tr)
            if r is None:
                continue
            rows.append(r)
        if not rows:
            out[Path(d).name] = {"friction_axis": None}
            continue
        worst = np.max([r["max_deg"] for r in rows], axis=0)
        check = None
        if len(files) and len(rows):  # the exact (all axes, scalar) replay at scale 1 of the first seed, as a check
            ex = replay(dict(np.load(files[0])), 1.0)
            check = {"exact_turn_max_deg": ex["turn_max_deg"], "kernel_friction_max_deg": round(float(rows[0]["max_deg"][list(SCALES).index(1.0)] if 1.0 in list(SCALES) else np.interp(1.0, SCALES, rows[0]["max_deg"])), 3),
                     "axes_max_deg": ex["axes_max_deg"]}
        out[Path(d).name] = {"cap_Nm_at_1x": rows[0]["cap_Nm"], "axis": rows[0]["name"], "seeds": len(rows),
                             "kept_from_scale": first_ok(SCALES, worst, 30.0), "under5deg_from_scale": first_ok(SCALES, worst, 5.0),
                             "under1deg_from_scale": first_ok(SCALES, worst, 1.0),
                             "worst_max_deg": {str(s): round(float(v), 2) for s, v in zip(SCALES, worst)}, "check": check}
    out["_wall_s"] = round(time.time() - t0, 1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
