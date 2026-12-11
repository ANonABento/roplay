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
THE ROLLOUT (12-08, user-approved; on whenever `<file>_trace.json` exists, --no-rollout for the old rule): with a
trace, a stop's expected travel and time come from what the arm still had to do, not from one speed. After a hold
the arm executes the commands already sent in its dead time, then brakes (rollout_stop: each joint's PD + dead-time
fit, ARM_SO, from the arm's measured state at the hold, driven by the trace's commands, then braking at the
profile's envelope decel, as the old rule's). The travel and time rules compare against it with the same 1 + tol
and TRAVEL_SLACK_RAD (the time: seen_ms + the rollout's), and the scaling rule orders those stops by the rollout's
travel. A stop without a hold row it can be matched to (or joints without a fit), and every file without a trace,
keeps the old lag + braking rule. The summary adds measured / rollout travel (median, max: > 1 = optimistic) and
the braking each joint showed after the rollout (`rollout_brake_rad_s2`, lowest; for the profile by hand).
scripts/analysis/stop_rollout_check.py has the 12-08 validation and a check on known dynamics.
A stop's SPEED in the speed rules (predicted travel and time, scaling, the braking estimate, lag / speed) is the
arm's measured `arm_speed` when the stop test recorded it (stop_test.py since 12-08), else `speed` (the command's,
older files). With --lookahead the command leads the arm by ~78 ms and its speed at a turnaround says nothing about
the arm's (12-08: 0.02 rad/s recorded, the arm at ~1.5). The cap rule takes the faster of the two.
--from-trace: for stops without `arm_speed`, reconstruct it from the --track samples in the file's
`<name>_trace.json` (g2math.arm_speed_fit over the readings just before each hold; the hold's own reading is the
held rows' command, which the Servo set to the arm). Offline backfill only: the JSONs are not changed.
Otherwise prints the numbers for the profile (`speed_caps.measured_stops`, `tracking_lag_s`, and the lowest
braking seen, `brake_accel_rad_s2`, for `envelope_decel_rad_s2` / `stop_brake_rad_s2`) -- by hand, after the
user's go: this script writes nothing.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "roplay" / "runtime" / "g2"))  # (last: g2math only, nothing shadowed)

from g2math import arm_speed_fit, joint_vel_fit  # noqa: E402  (pure: no GDK)
from roplay.embodiment.profile import load_profile  # noqa: E402
from roplay.robot.speed_cap import StopModel  # noqa: E402

TUBE_RAD = 0.10
TRAVEL_SLACK_RAD = 0.002  # encoder / settle noise on top of the travel rule (12-08)
SCALE_MIN_RAD = 0.005  # the scaling rule ignores pairs where the slower stop travelled less (noise, 12-08)
LAG_MIN_SPEED = 0.2  # rad/s: lag / speed from slower stops is turnaround noise (12-08)
BRAKE_MIN_SPEED = 0.2  # rad/s: slower stops say nothing about braking (12-08)
TINY_STOP_RAD = 0.002  # a stop travelling less than this: out of the time + travel rules and the braking estimate (12-08)

# The stop rollout (12-08, user-approved): the arm's response to its command, per joint, as a joint PD with a dead
# time (SO+D: q'' = wn^2 (c(t - dead) - q) - 2 zeta wn q'; scripts/analysis/arm_lag_fit.py). (wn rad/s, zeta, dead s).
# Right joints 1 / 2 / 4: arm_resp_20261208.npz (docs/research/arm_lag_fit_1208.json: RMS 1.03 / 0.88 / 1.12 mrad,
# 97 % of the tracking error); every other joint: arm_resp_1128 (docs/research/arm_lag_fit.json). The first-order
# fit (FO+D) fits the bench as well but has no momentum: at a lookahead turnaround it predicted 2.6x too little.
ARM_SO = {
    "idx61_arm_r_joint1": (25.52, 0.655, 0.0258), "idx62_arm_r_joint2": (26.52, 0.650, 0.0315),
    "idx63_arm_r_joint3": (25.61, 0.541, 0.0275), "idx64_arm_r_joint4": (48.65, 0.653, 0.0502),
    "idx65_arm_r_joint5": (27.38, 0.595, 0.0218), "idx66_arm_r_joint6": (30.99, 0.616, 0.0447),
    "idx67_arm_r_joint7": (22.37, 0.480, 0.0244),
    "idx21_arm_l_joint1": (24.75, 0.602, 0.0278), "idx22_arm_l_joint2": (29.02, 0.709, 0.0330),
    "idx23_arm_l_joint3": (29.37, 0.579, 0.0303), "idx24_arm_l_joint4": (31.51, 0.548, 0.0342),
    "idx25_arm_l_joint5": (29.86, 0.627, 0.0293), "idx26_arm_l_joint6": (22.85, 0.566, 0.0371),
    "idx27_arm_l_joint7": (22.87, 0.493, 0.0323),
}
TICK_S = 0.01  # the stop test's Servo tick (100 Hz): the last command before a hold went out one tick before it
ROLL_DT = 1e-3  # s: the rollout's integration step
SETTLE_BAND = 0.001  # rad: settled = first within this of the furthest point (g2common.Servo.SETTLE_BAND)


def stop_speed(s) -> float:
    """A stop's speed for the speed rules: the arm's measured `arm_speed` when recorded, else `speed` (the
    command's: stop tests before 12-08)."""
    a = s.get("arm_speed")
    return float(a) if a is not None else float(s["speed"])


def arm_speeds_from_trace(stops, trace: dict, window_s: float | None = None) -> list[tuple[float | None, str]]:
    """(arm_speed or None, how) per stop, from a stop test's --track samples (`*_trace.json`: rows of
    t, held, plan x J, cmd x J, q x J; every 2nd tick). The holds are the rows where `held` turns on, in order;
    a held row's command is the arm's reading the hold was taken at (the Servo resets its command to it) and its t
    the hold tick's (the clock freezes there). The speed: g2math.arm_speed_fit over the readings within the window
    before that, plus that reading. A stop whose hold row is missing (the STOP's tick not logged) is fitted on the
    readings before the end of the trace, at one tick (10 ms) after the last; a hold whose `lag_plan` doesn't
    match the trace's (> 2 mrad apart) gets None (misaligned)."""
    rows, J = trace["rows"], len(trace["joints"])
    holds = [i for i in range(1, len(rows)) if rows[i][1] and not rows[i - 1][1]]
    kw = {} if window_s is None else {"window_s": window_s}
    out = []
    for k, s in enumerate(stops):
        if k < len(holds):
            h = rows[holds[k]]
            t_at, q_at = h[0], h[2 + J:2 + 2 * J]
            pre = [(r[0], r[2 + 2 * J:2 + 3 * J]) for r in rows[:holds[k]] if not r[1]]
            if "lag_plan" in s:
                lp = max(abs(a - b) for a, b in zip(h[2:2 + J], q_at))
                if abs(lp - float(s["lag_plan"])) > 0.002:
                    out.append((None, f"hold row {k} misaligned (lag_plan {lp * 1e3:.1f} vs {float(s['lag_plan']) * 1e3:.1f} mrad)"))
                    continue
            v = arm_speed_fit(pre + [(t_at, q_at)], t_at, **kw)
            out.append((v, "trace: readings before the hold + the hold's own"))
        elif k == len(holds) and not rows[-1][1]:
            t_at = rows[-1][0] + 0.01
            pre = [(r[0], r[2 + 2 * J:2 + 3 * J]) for r in rows if not r[1]]
            v = arm_speed_fit(pre, t_at, **kw)
            out.append((v, "trace: no hold row (assumed 1 tick after the trace ends); readings before it only"))
        else:
            out.append((None, "no hold row in the trace"))
    return out


def _holds(trace: dict) -> list[int]:
    """The trace rows where `held` turns on (one per recorded hold, in order)."""
    rows = trace["rows"]
    return [i for i in range(1, len(rows)) if rows[i][1] and not rows[i - 1][1]]


def _interp(t: float, ts: list, xs: list) -> float:
    """Linear between samples, held at the ends."""
    if t <= ts[0]:
        return xs[0]
    if t >= ts[-1]:
        return xs[-1]
    k = bisect.bisect_right(ts, t) - 1
    w = (t - ts[k]) / (ts[k + 1] - ts[k])
    return xs[k] + w * (xs[k + 1] - xs[k])


def rollout_stop(trace: dict, hold_row: int, decel: float, arm=None) -> dict | None:
    """The predicted stop after the hold at trace row `hold_row`, or None (a joint without a response fit, or
    too few readings before the hold).

    From the hold on, the arm still executes the commands it was sent before it (each joint's dead time of them);
    only then does the held pose reach it. So, per joint: start from the arm's measured state at the hold (the
    hold's reading -- the held row's command, which the Servo reset to it -- and the joint's velocity fitted over
    the readings just before it, g2math.joint_vel_fit), drive the joint's PD + dead-time response (`arm`, default
    ARM_SO) with the commands actually sent in its last dead time before the hold (the trace's, linear between
    them as in the fit's model, arm_lag_fit.sim; the last one, one tick before the hold, extrapolated through the
    last three samples) until the last of them has reached it, then brake from the
    resulting state at `decel` (rad/s^2: the profile's envelope decel, the old rule's braking). Travel: the
    furthest any joint gets from the hold's reading (as the Servo measures it); time: when that worst-joint
    distance first comes within SETTLE_BAND of its furthest (the Servo's `settle_ms`, from the hold on).
    Returns {travel_rad, time_s, v0 (per joint, rad/s), joint_travel_rad}."""
    arm = ARM_SO if arm is None else arm
    rows, names = trace["rows"], trace["joints"]
    J = len(names)
    if any(n not in arm for n in names):
        return None
    h = rows[hold_row]
    t_h, q0 = float(h[0]), [float(x) for x in h[2 + J:2 + 2 * J]]
    pre = [r for r in rows[:hold_row] if not r[1]]
    if len(pre) < 3:
        return None
    v0 = joint_vel_fit([(r[0], r[2 + 2 * J:2 + 3 * J]) for r in pre] + [(t_h, q0)], t_h)
    if v0 is None:
        return None
    ts = [float(r[0]) for r in pre]
    t_last = t_h - TICK_S
    trajs, ends = [], []
    for j, n in enumerate(names):
        wn, zeta, dead = arm[n]
        cs = [float(r[2 + J + j]) for r in pre]
        tt, cc = ts, cs
        if t_last > ts[-1] + 1e-6:  # the last command sent wasn't logged: the parabola through the last three
            tt, cc = ts + [t_last], cs + [_quad(ts[-3:], cs[-3:], t_last)]
        x, v, xs = 0.0, v0[j], [0.0]
        for i in range(max(0, int(round((dead - TICK_S) / ROLL_DT)))):  # until the last command sent arrives
            u = _interp(t_h + i * ROLL_DT - dead, tt, cc) - q0[j]  # (linear between commands, as the fit's model)
            v += (wn * wn * (u - x) - 2.0 * zeta * wn * v) * ROLL_DT
            x += v * ROLL_DT
            xs.append(x)
        ends.append((x, v))
        a = float(decel[n]) if isinstance(decel, dict) else float(decel)  # then brake at the decel
        sgn = 1.0 if v >= 0 else -1.0
        nb = int(abs(v) / a / ROLL_DT)
        xs += [x + v * (k * ROLL_DT) - sgn * a * (k * ROLL_DT) ** 2 / 2 for k in range(1, nb + 1)]
        xs.append(x + sgn * v * v / (2 * a))
        trajs.append(xs)
    L = max(len(x) for x in trajs)
    dist = [max(abs(x[min(i, len(x) - 1)]) for x in trajs) for i in range(L)]
    peak = max(dist)
    t_peak = next(i for i, d in enumerate(dist) if d >= peak - SETTLE_BAND) * ROLL_DT
    return {"travel_rad": peak, "time_s": t_peak, "v0": v0, "end": ends,
            "joint_travel_rad": [max(abs(y) for y in x) for x in trajs]}


def brake_fits(trace: dict, hold_row: int, ro: dict, min_speed: float = BRAKE_MIN_SPEED) -> dict:
    """Per joint, the constant decel (rad/s^2) that would make the rollout's braking end where the arm really did
    (its furthest reading in the trace's held rows past the rollout's end state, in the direction it was moving):
    v^2 / 2 (measured - rollout end). Only joints still moving >= min_speed at the rollout's end, holds with >= 3
    held rows (a STOP's trace ends at its hold), and a measured run-on > 1 mrad. For the summary: the profile's
    braking stays as it is until the user changes it."""
    rows, names = trace["rows"], trace["joints"]
    J = len(names)
    q0 = rows[hold_row][2 + J:2 + 2 * J]
    held = []
    for r in rows[hold_row:]:
        if not r[1]:
            break
        held.append(r[2 + 2 * J:2 + 3 * J])
    out = {}
    if len(held) < 3:
        return out
    for j, n in enumerate(names):
        x, v = ro["end"][j]
        if abs(v) < min_speed:
            continue
        sgn = 1.0 if v >= 0 else -1.0
        run = max(sgn * (q[j] - q0[j]) for q in held) - sgn * x
        if run > 1e-3:
            out[n] = v * v / (2 * run)
    return out


def _quad(ts, xs, t: float) -> float:
    """The parabola through three samples, at t."""
    (ta, tb, tc), (a, b, c) = ts, xs
    return (a * (t - tb) * (t - tc) / ((ta - tb) * (ta - tc)) + b * (t - ta) * (t - tc) / ((tb - ta) * (tb - tc))
            + c * (t - ta) * (t - tb) / ((tc - ta) * (tc - tb)))


def _rollout_unlogged_hold(trace: dict, s: dict, decel, arm=None, tol: float = 0.003):
    """A STOP whose hold tick wasn't logged (the trace ends with the swing still running): the hold is placed 1, 2
    or 3 ticks after the last row, its reading / plan / last command extrapolated (a parabola through the last
    three rows); the candidate whose lag (and lag_plan) match the stop's recorded ones within `tol` is used, else
    None (the old rule)."""
    rows, J = trace["rows"], len(trace["joints"])
    if len(rows) < 3 or any(r[1] for r in rows[-3:]):
        return None, "no hold row in the trace"
    ts = [float(r[0]) for r in rows[-3:]]
    best = None
    for m in (1, 2, 3):
        t_h = ts[-1] + m * TICK_S
        col = lambda c, t: [_quad(ts, [float(r[c + j]) for r in rows[-3:]], t) for j in range(J)]  # noqa: E731
        q0, plan, c_last = col(2 + 2 * J, t_h), col(2, t_h), col(2 + J, t_h - TICK_S)
        miss = abs(max(abs(a - b) for a, b in zip(c_last, q0)) - float(s.get("lag", 0.0)))
        if "lag_plan" in s:
            miss = max(miss, abs(max(abs(a - b) for a, b in zip(plan, q0)) - float(s["lag_plan"])))
        if miss <= tol and (best is None or miss < best[0]):
            best = (miss, m, [t_h, True] + plan + q0 + q0)
    if best is None:
        return None, "no hold row in the trace (none placed after it matches the recorded lag)"
    tr = dict(trace, rows=rows + [best[2]])
    r = rollout_stop(tr, len(rows), decel, arm)
    if r is None:
        return None, "no response fit for its joints, or too few readings"
    r["brake_fit"] = {}
    return r, f"rollout (hold row not logged: placed {best[1]} tick(s) after the trace, lag within {best[0] * 1e3:.1f} mrad)"


def rollouts_from_trace(stops, trace: dict, decel: float, arm=None) -> list[tuple[dict | None, str]]:
    """(rollout or None, how) per stop, from its stop test's --track trace (rollout_stop). The k-th hold row is
    the k-th stop; a stop without one, whose `lag_plan` doesn't match the trace's at that hold (> 2 mrad apart:
    misaligned, as arm_speeds_from_trace), or without a response fit for its joints gets None: the check then
    judges it by the old lag + braking rule."""
    rows, J = trace["rows"], len(trace["joints"])
    holds = _holds(trace)
    out = []
    for k, s in enumerate(stops):
        if k == len(holds) and rows and not rows[-1][1]:  # the STOP's tick wasn't logged: the trace just ends
            r, how = _rollout_unlogged_hold(trace, s, decel, arm)
            out.append((r, how))
            continue
        if k >= len(holds):
            out.append((None, "no hold row in the trace"))
            continue
        h = rows[holds[k]]
        if "lag_plan" in s:
            lp = max(abs(a - b) for a, b in zip(h[2:2 + J], h[2 + J:2 + 2 * J]))
            if abs(lp - float(s["lag_plan"])) > 0.002:
                out.append((None, f"hold row {k} misaligned (lag_plan {lp * 1e3:.1f} vs "
                                  f"{float(s['lag_plan']) * 1e3:.1f} mrad)"))
                continue
        r = rollout_stop(trace, holds[k], decel, arm)
        if r is not None:
            r["brake_fit"] = brake_fits(trace, holds[k], r)
        out.append((r, "rollout") if r is not None else (None, "no response fit for its joints, or too few readings"))
    return out


def check(stops, cap: float, model: StopModel, tol: float, max_hand_m: float, lag_vs_plan: bool = False):
    """(problems, summary) for one ramp step's stops. `lag_vs_plan`: the tube rule on `lag_plan` (a lookahead
    stop test) instead of `lag`; every other rule keeps the lag behind what was sent (the arm's physics).
    The speed rules use stop_speed() (the arm's measured speed when recorded, else the command's).
    A stop carrying a `rollout` (rollout_stop: main attaches it from the file's trace) is judged on it instead:
    travel <= (1 + tol) x the rollout's travel + TRAVEL_SLACK_RAD; halt_ms <= (1 + tol) x (seen_ms + the rollout's
    time: the arm was commanded as usual until the hold was seen); the scaling rule orders those stops by the
    rollout's travel (the expected overshoot) and compares their measured travel. Without one: the old rule."""
    bad, rows, over, over_roll = [], [], [], []
    for s in stops:
        v = stop_speed(s)
        travel = float(s["travel_mrad"]) / 1e3
        halt = float(s["halt_ms"]) / 1e3
        ro = s.get("rollout")
        hand = max(float(s.get("hand_m", 0.0)), float(s.get("elbow_m", 0.0))) or model.lever_m_per_rad * travel
        rows.append((v, travel, halt, float(s.get("lag", 0.0)), hand))
        has_arm = s.get("arm_speed") is not None
        tag = f"stop at {v:.2f} rad/s" + (f" (arm; command {float(s['speed']):.2f})" if has_arm else "")
        if max(v, float(s["speed"])) > cap * 1.02:  # the cap: arm and command both
            bad.append(f"{tag}: faster than the step's cap {cap}")
        if ro is not None:  # the rollout: the commands already sent, through the arm's response, then braking
            pred = float(ro["travel_rad"])
            t_pred = float(s.get("seen_ms", 0.0)) / 1e3 + float(ro["time_s"])
            over_roll.append((pred, travel))
            allowed = (1 + tol) * pred + TRAVEL_SLACK_RAD
            if travel > allowed and travel >= TINY_STOP_RAD:
                bad.append(f"{tag}: travelled {travel * 1e3:.1f} mrad > allowed {allowed * 1e3:.1f} "
                           f"({(1 + tol):.2f} x rollout {pred * 1e3:.1f} + slack)")
            if halt > (1 + tol) * t_pred and travel >= TINY_STOP_RAD:
                bad.append(f"{tag}: halted in {halt * 1e3:.0f} ms > {(1 + tol):.2f} x rollout {t_pred * 1e3:.0f} "
                           f"(seen {float(s.get('seen_ms', 0.0)):.0f} + {float(ro['time_s']) * 1e3:.0f})")
        else:
            ang = v * model.tracking_lag_s + v * v / (2 * model.brake_accel_rad_s2)  # (lag + braking only)
            t_pred = model.stop_time_s(v)
            over.append((v, max(0.0, travel - float(s.get("lag", 0.0)))))  # past the last command: what braking adds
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
    # rollout stops: the expected overshoot is the rollout's travel (it already holds the lag being closed); a stop
    # expected to go clearly less far than another that went clearly further doesn't scale (same thresholds)
    over_roll.sort()
    for (p0, d0), (p1, d1) in zip(over_roll, over_roll[1:]):
        if p1 > 1.2 * p0 and d0 > 1.3 * d1 + 1e-3 and d0 >= SCALE_MIN_RAD:
            bad.append(f"stops don't scale: {d0 * 1e3:.1f} mrad where the rollout expected {p0 * 1e3:.1f} vs "
                       f"{d1 * 1e3:.1f} where it expected {p1 * 1e3:.1f}")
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
    ratios = sorted(d / p for p, d in over_roll if p > 0 and d >= TINY_STOP_RAD)
    if ratios:  # measured / rollout travel: > 1 the model was optimistic
        summary.update(rollout_stops=len(over_roll), rollout_ratio_median=round(ratios[len(ratios) // 2], 2),
                       rollout_ratio_max=round(ratios[-1], 2))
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
    ap.add_argument("--from-trace", action="store_true",
                    help="stops without arm_speed: reconstruct it from <file>_trace.json (offline backfill)")
    ap.add_argument("--no-rollout", action="store_true",
                    help="judge every stop by the old lag + braking rule, even with a trace (comparison only)")
    a = ap.parse_args(argv)
    s = load_profile(a.profile).speed_caps
    model = StopModel(s.envelope_decel_rad_s2, s.tracking_lag_s, s.lever_m_per_rad)  # as strict as before 12-06
    stops = []
    for f in a.files:
        fs = json.loads(Path(f).read_text()).get("stops", [])
        tr = Path(f[:-5] + "_trace.json") if f.endswith(".json") else None
        if a.from_trace and any(st.get("arm_speed") is None for st in fs):
            if tr is None or not tr.exists():
                print(f"{f}: no {tr} for --from-trace: its stops keep the command's speed")
            else:
                for st, (v, how) in zip(fs, arm_speeds_from_trace(fs, json.loads(tr.read_text()))):
                    if st.get("arm_speed") is None and v is not None:
                        st["arm_speed"], st["arm_speed_src"] = v, "trace"
                    print(f"{Path(f).name} {st['kind']:5s}: command {float(st['speed']):.2f} rad/s, arm "
                          f"{'-' if v is None else f'{v:.2f}'} ({how})")
        if not a.no_rollout and tr is not None and tr.exists():
            for st, (ro, how) in zip(fs, rollouts_from_trace(fs, json.loads(tr.read_text()), model.brake_accel_rad_s2)):
                if ro is not None:
                    st["rollout"] = ro
                print(f"{Path(f).name} {st['kind']:5s}: travelled {float(st['travel_mrad']):6.1f} mrad in "
                      f"{float(st['halt_ms']):4.0f} ms; " + (
                          f"rollout {ro['travel_rad'] * 1e3:6.1f} mrad in {float(st.get('seen_ms', 0.0)) + ro['time_s'] * 1e3:4.0f}"
                          if ro is not None else f"old rule ({how})"))
        elif not a.no_rollout:
            print(f"{f}: no trace: the old lag + braking rule")
        stops += fs
    bad, summary = check(stops, a.cap, model, a.tol, a.max_hand_m, a.lag_vs_plan)
    fits = {}
    for st in stops:
        for n, x in ((st.get("rollout") or {}).get("brake_fit") or {}).items():
            fits[n] = min(fits.get(n, x), x)
    if fits:  # the lowest braking each joint showed after the rollout (for the profile, by hand: as brake_accel)
        summary["rollout_brake_rad_s2"] = {n: round(x, 1) for n, x in sorted(fits.items())}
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
