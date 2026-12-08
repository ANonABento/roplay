"""Robot-day speed-cap ramp: check one step's stop tests against the twin's stop model (Mac, read-only).

    .venv/bin/python scripts/speed_ramp_check.py --cap 0.5 data/robot/a1/stop_test_*.json

Each stop (roplay/runtime/g2/stop_test.py output: speed, travel_mrad, halt_ms, lag per stop) is compared
with a lag + braking stop (roplay.robot.speed_cap.StopModel) at the profile's `speed_caps.tracking_lag_s` and
`envelope_decel_rad_s2` (configs/robots/agibot_g2_omnipicker.yaml): the arm must brake at least as hard as the
governor's envelope commands. (The separation assumes a longer stop still, `stop_brake_rad_s2` /
`stop_even_decel_rad_s2`; this check is not loosened to it.) ABORT (exit 1) when any stop:
- travels more than (1 + tol) x the predicted stop angle, or takes longer than (1 + tol) x the predicted time
  (the time and travel rules skip a stop that travelled under TINY_STOP_RAD, 2 mrad: a near-standstill stop's halt
  time and travel ratio are noise -- user's decisions 12-08; its lag and hand rules still apply, and it is left out
  of the braking estimate);
- trails its command by more than half the rehearsal tube (100 mrad, RealG2 TUBE_RAD); with --lag-vs-plan (a
  stop test run with --lookahead, whose command runs ahead of its plan: docs/research/arm_lookahead.md) the
  arm's distance behind the PLAN (`lag_plan`) is held to that rule instead -- the user's call, off by default;
- moves the hand / elbow further than --max-hand-m after the stop (at the NEAR cap: 50 mm; hand_m /
  elbow_m when the stop recorded them, else the conservative lever x joint travel);
or when the stops don't scale (a slower stop travelling clearly further than a faster one).
Otherwise prints the numbers for the profile (`speed_caps.measured_stops`, `tracking_lag_s`, and the lowest
braking seen, `brake_accel_rad_s2`, for `envelope_decel_rad_s2` / `stop_brake_rad_s2`) -- by hand, after the
user's go: this script writes nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.robot.speed_cap import StopModel  # noqa: E402

TUBE_RAD = 0.10
TRAVEL_SLACK_RAD = 0.002  # encoder / settle noise on top of the travel rule (12-08)
SCALE_MIN_RAD = 0.005  # the scaling rule ignores pairs where the slower stop travelled less (noise, 12-08)
LAG_MIN_SPEED = 0.2  # rad/s: lag / speed from slower stops is turnaround noise (12-08)
BRAKE_MIN_SPEED = 0.2  # rad/s: slower stops say nothing about braking (12-08)
TINY_STOP_RAD = 0.002  # a stop travelling less than this: out of the time + travel rules and the braking estimate (12-08)


def check(stops, cap: float, model: StopModel, tol: float, max_hand_m: float, lag_vs_plan: bool = False):
    """(problems, summary) for one ramp step's stops. `lag_vs_plan`: the tube rule on `lag_plan` (a lookahead
    stop test) instead of `lag`; every other rule keeps the lag behind what was sent (the arm's physics)."""
    bad, rows, over = [], [], []
    for s in stops:
        v = float(s["speed"])
        travel = float(s["travel_mrad"]) / 1e3
        halt = float(s["halt_ms"]) / 1e3
        ang = v * model.tracking_lag_s + v * v / (2 * model.brake_accel_rad_s2)  # (lag + braking only)
        t_pred = model.stop_time_s(v)
        hand = max(float(s.get("hand_m", 0.0)), float(s.get("elbow_m", 0.0))) or model.lever_m_per_rad * travel
        rows.append((v, travel, halt, float(s.get("lag", 0.0)), hand))
        over.append((v, max(0.0, travel - float(s.get("lag", 0.0)))))  # past the last command: what braking adds
        tag = f"stop at {v:.2f} rad/s"
        if v > cap * 1.02:
            bad.append(f"{tag}: faster than the step's cap {cap}")
        # the arm may first close what it trailed by (lag) -- at a turnaround that exceeds the speed-based angle
        # (12-08: 0.01 rad/s, 2.7 mrad behind, 4.1 travelled); +TRAVEL_SLACK_RAD for the encoder / settle noise
        allowed = (1 + tol) * max(ang, float(s.get("lag", 0.0))) + TRAVEL_SLACK_RAD
        if travel > allowed and travel >= TINY_STOP_RAD:
            bad.append(f"{tag}: travelled {travel * 1e3:.1f} mrad > allowed {allowed * 1e3:.1f} "
                       f"({(1 + tol):.2f} x max(predicted {ang * 1e3:.1f}, lag {float(s.get('lag', 0.0)) * 1e3:.1f}) + slack)")
        if halt > (1 + tol) * t_pred and travel >= TINY_STOP_RAD:
            bad.append(f"{tag}: halted in {halt * 1e3:.0f} ms > {(1 + tol):.2f} x predicted {t_pred * 1e3:.0f}")
        if lag_vs_plan and "lag_plan" in s:
            if float(s["lag_plan"]) > TUBE_RAD / 2:
                bad.append(f"{tag}: trailed its PLAN by {float(s['lag_plan']) * 1e3:.0f} mrad (tube {TUBE_RAD * 1e3:.0f})")
        elif float(s.get("lag", 0.0)) > TUBE_RAD / 2:
            bad.append(f"{tag}: trailed its command by {float(s['lag']) * 1e3:.0f} mrad (tube {TUBE_RAD * 1e3:.0f})")
        if hand > max_hand_m:
            bad.append(f"{tag}: hand/elbow moved {hand * 1e3:.0f} mm after the stop (limit {max_hand_m * 1e3:.0f})")
    rows.sort()
    # scaling on the overshoot past the last command (travel - lag), not the raw travel: near a turnaround the
    # command is slow while the trailing arm still closes its lag (12-08, 1.0 step: 13.7 mrad at 0.09 rad/s)
    over.sort()
    for (v0, d0), (v1, d1) in zip(over, over[1:]):
        if v1 > 1.2 * v0 and d0 > 1.3 * d1 + 1e-3 and d0 >= SCALE_MIN_RAD:
            bad.append(f"stops don't scale: {d0 * 1e3:.1f} mrad past the command at {v0:.2f} rad/s vs "
                       f"{d1 * 1e3:.1f} at {v1:.2f}")
    if not rows:
        bad.append("no stops recorded")
        return bad, {}
    worst_hand = max(r[4] for r in rows)
    worst_halt = max(r[2] for r in rows)
    lag_s = max((r[3] / r[0] for r in rows if r[0] >= LAG_MIN_SPEED), default=model.tracking_lag_s)
    brakes = [v * v / (2 * (d - v * lag_s)) for v, d, *_ in rows if d - v * lag_s > 1e-4 and d >= TINY_STOP_RAD and v >= BRAKE_MIN_SPEED]
    summary = {"measured_stops_row": [cap, round(worst_hand, 4), round(worst_halt, 3)],
               "tracking_lag_s": round(lag_s, 3),
               "brake_accel_rad_s2": round(min(brakes), 1) if brakes else None,
               "stops": len(rows)}
    return bad, summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cap", type=float, required=True, help="the ramp step's cap (rad/s)")
    ap.add_argument("--tol", type=float, default=0.20, help="measured over predicted: abort above 1 + tol")
    ap.add_argument("--max-hand-m", type=float, default=0.05, help="hand/elbow travel after a stop (NEAR: 50 mm)")
    ap.add_argument("--profile", default="agibot_g2_omnipicker")
    ap.add_argument("--lag-vs-plan", action="store_true",
                    help="tube rule on the arm's lag behind the PLAN (lookahead stop tests' lag_plan); default: the command")
    a = ap.parse_args(argv)
    s = load_profile(a.profile).speed_caps
    model = StopModel(s.envelope_decel_rad_s2, s.tracking_lag_s, s.lever_m_per_rad)  # as strict as before 12-06
    stops = [st for f in a.files for st in json.loads(Path(f).read_text()).get("stops", [])]
    bad, summary = check(stops, a.cap, model, a.tol, a.max_hand_m, a.lag_vs_plan)
    if any("lag_plan" in st for st in stops):
        summary["lag_plan_max_mrad"] = round(max(float(st.get("lag_plan", 0.0)) for st in stops) * 1e3, 1)
        summary["lag_max_mrad"] = round(max(float(st.get("lag", 0.0)) for st in stops) * 1e3, 1)
    for b in bad:
        print("ABORT:", b)
    print(json.dumps(summary))
    print("PASS: the step's stops are within the twin's prediction" if not bad else
          "ABORT the ramp: back to the last passed cap; nothing goes in the profile")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
