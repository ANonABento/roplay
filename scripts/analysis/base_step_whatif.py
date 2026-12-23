"""What-if (numbers only, nothing wired to the base): would a base side-step between shots return more balls?

From a twin scorecard run's balls: the return rate against the ball's lateral aim on the robot's half (`target_y`,
table frame), in bins. A side-step of up to d metres, made after the person's shot is read and finished before the
stroke's run-up, moves the robot toward the ball: the ball then plays like one aimed min(|y - y_best|, d) nearer the
robot's best lane. The estimate is the mean binned return rate after that shift vs before (an EMPIRICAL model: the
arm's own reach and timing per lane, as the twin measured them; the stroke is planned from a still base, as today).

The distance a step covers: a rest-to-rest move (trapezoid) at the base's speed limit and an ASSUMED acceleration, in
the time between reading the shot and the stroke's start:
  T = (the ball's flight from the person's bat to the contact, at its speed) - READ_S - RUNUP_S.
    python scripts/analysis/base_step_whatif.py out/ping_pong/scorecard/s3_R_l15_b045 --out results/...json
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

BIN_M = 0.05  # lateral bins of the person's aim (m)
MIN_BIN = 15  # balls a bin needs to count (else its neighbour's rate)
FLIGHT_M = 2.9  # m from the person's bat (behind their end line) to the robot's contact window: table 2.74 + ~0.2
READ_S = 0.15  # s from the person's hit to a settled track and a decision (twin: first plan ~3-5 frames at 30 Hz)
RUNUP_S = 0.30  # s: the low-cap stroke's run-up + chain lead before contact (lowcap: RAMP / HOLD / CHAIN_LEAD)
BASE_SPEEDS = {"now": 0.3, "after the nav braking test": 0.7}  # m/s (brief 12-14)
BASE_ACCELS = (0.5, 1.0)  # m/s^2: ASSUMED (no measured G2 base acceleration in the repo)


def step_distance(T: float, v: float, a: float) -> float:
    """Rest-to-rest distance in T s at speed v, acceleration a (triangle or trapezoid)."""
    if T <= 0:
        return 0.0
    if T <= 2 * v / a:
        return a * T * T / 4
    return v * (T - v / a)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="scorecard dirs (their Bsleeve_*_c1.5.json)")
    ap.add_argument("--cap", default="1.5")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    ys, ok, speeds = [], [], []
    for r in a.runs:
        for f in glob.glob(f"{r}/Bsleeve_*_c{a.cap}.json"):
            for s in json.loads(Path(f).read_text())["seeds"]:
                for b in s["balls"]:
                    if b.get("target_y") is None:
                        continue
                    ys.append(float(b["target_y"]))
                    ok.append(bool(b["returned"]))
                    speeds.append(float(b.get("speed") or 5.5))
    ys, ok, speeds = np.array(ys), np.array(ok), np.array(speeds)
    edges = np.arange(np.floor(ys.min() / BIN_M) * BIN_M, ys.max() + BIN_M, BIN_M)
    idx = np.clip(np.digitize(ys, edges) - 1, 0, len(edges) - 2)
    n = np.bincount(idx, minlength=len(edges) - 1)
    rate = np.where(n > 0, np.bincount(idx, ok, minlength=len(edges) - 1) / np.maximum(n, 1), np.nan)
    good = n >= MIN_BIN
    centres = (edges[:-1] + edges[1:]) / 2
    rate_s = np.interp(centres, centres[good], rate[good])  # thin bins: their neighbours' rate
    best = float(centres[good][np.argmax(rate[good])])

    def f(y):
        return np.interp(y, centres, rate_s)

    T = np.median(FLIGHT_M / speeds) - READ_S - RUNUP_S
    rows = []
    for label, v in BASE_SPEEDS.items():
        for acc in BASE_ACCELS:
            d = step_distance(float(T), v, acc)
            y2 = ys - np.clip(ys - best, -d, d)
            rows.append({"base": label, "v_m_s": v, "accel_m_s2_ASSUMED": acc, "step_m": round(d, 3),
                         "returns_now": round(float(f(ys).mean()), 3), "returns_with_step": round(float(f(y2).mean()), 3)})
    for d in (0.05, 0.10, 0.20, 0.30):  # sensitivity: if a step of d were possible
        y2 = ys - np.clip(ys - best, -d, d)
        rows.append({"base": f"sensitivity: step {d:.2f} m", "step_m": d, "returns_now": round(float(f(ys).mean()), 3),
                     "returns_with_step": round(float(f(y2).mean()), 3)})
    out = {"runs": a.runs, "balls": int(len(ys)), "observed_return_rate": round(float(ok.mean()), 3),
           "best_lane_y_m": round(best, 3), "time_for_the_step_s": round(float(T), 3),
           "rate_by_lane": [{"y": round(float(c), 3), "n": int(k), "rate": None if not k else round(float(r), 3)}
                            for c, k, r in zip(centres, n, rate)], "rows": rows,
           "assumed": {"FLIGHT_M": FLIGHT_M, "READ_S": READ_S, "RUNUP_S": RUNUP_S, "BASE_ACCELS": BASE_ACCELS}}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
