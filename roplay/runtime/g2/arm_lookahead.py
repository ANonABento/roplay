"""Command lookahead for the real arm's tracking lag (docs/research/arm_lookahead.md). Off unless switched on.

The real G2 arm trails its command by a near-constant TIME (12-08, right joints 1 / 2 / 4: dead time + a
second-order joint, ~77-80 ms at low frequency; 27 mrad behind at 0.4 rad/s, 147 at 1.67). A path streamed
tick by tick that was planned in advance (a rehearsed replay, a timed move) can be commanded that much early:
at tick t the arm is sent q_plan(t + tau) instead of q_plan(t), so the arm itself is near q_plan(t).

    ROPLAY_LOOKAHEAD unset / 0 / off   off: every stream is bit-identical to before (the default)
    ROPLAY_LOOKAHEAD=1 (or on)         every joint TAU_UNIFORM early (one time shift: each command is a
                                       pose ON the planned path, only reached earlier)
    ROPLAY_LOOKAHEAD=joint             each joint its own fitted delay (TAU_FIT); poses leave the path by
                                       up to (speed x the spread of the delays)
    ROPLAY_LOOKAHEAD=0.06              every joint 60 ms early (any value in (0, TAU_MAX])

What `advance` does to a planned stream (one row per servo tick; the caller sends C and tube-checks P):
- a move from rest to rest whose plan uses its speed / accel limits (every time-optimal move: timing.stream,
  the rehearsal's own commands) gets a PRE-ROLL: its commands start n = ceil(tau / dt) ticks before its plan
  does, i.e. each joint is a pure time shift of its own planned samples (the same steps, the same changes of
  step), and the commands hold the end point for the last n ticks while the plan arrives (no overshoot of the
  goal). The stream is n ticks (~80 ms) longer. The lead can't be had for free: commanding a saturated plan
  early without starting earlier would mean moving faster or accelerating harder than the plan;
- where the plan has room (a slow stretch at the start, a sine below its cap) the lead WARPS in instead: it
  fades in over RAMP_S (and back out before an end that isn't at rest), same length as the plan;
- either way every tick of C is checked (per joint: no step over the plan's fastest nor the cap, no change of
  step over the plan's own within a few ticks (or the slowest class's accel), every value inside the plan's own
  range, the end exactly
  the plan's end; every link point under the link limit when given). A stream that fails goes out as planned.
- pauses / STOP are untouched: the Servo holds where the arm is, as without lookahead.

Pure python + numpy (imported only by `advance`): it runs next to g2common on the Thor (stop_test.py) too.
"""

from __future__ import annotations

import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

ENV = "ROPLAY_LOOKAHEAD"
TAU_MAX = 0.15  # s: no setting asks for more
# The fitted low-frequency delay (dead time + 2 zeta / wn of the dead-time + second-order fit), per arm joint, s.
# 12-08 (arm_resp_20261208.npz, right joints 1, 2, 4: scripts/analysis/arm_lag_fit.py --resp ... --stops ...);
# the rest from 11-28 (arm_resp_1128_{left,right}.npz). The 12-08 stop tests (joints 1 + 4 at 0.25-1.67 rad/s)
# agree: a shared fit to their lags gives 75-81 ms. Joints 1, 2, 4 moved 3-6 ms between 11-28 and 12-08: that is
# the fits' noise, about the spread between joints, which is why the default is one shared delay.
TAU_FIT = {
    "idx61_arm_r_joint1": 0.077, "idx62_arm_r_joint2": 0.080, "idx63_arm_r_joint3": 0.070,
    "idx64_arm_r_joint4": 0.077, "idx65_arm_r_joint5": 0.065, "idx66_arm_r_joint6": 0.085,
    "idx67_arm_r_joint7": 0.067,
    "idx21_arm_l_joint1": 0.077, "idx22_arm_l_joint2": 0.082, "idx23_arm_l_joint3": 0.070,
    "idx24_arm_l_joint4": 0.069, "idx25_arm_l_joint5": 0.071, "idx26_arm_l_joint6": 0.087,
    "idx27_arm_l_joint7": 0.075,
}
TAU_UNIFORM = 0.078  # s: the 12-08 joints' median (77 / 80 / 77 ms) and the stop tests' shared fit (75-81)
RAMP_S = (0.25, 0.5, 1.0, 2.0)  # s: the lead's fade in / out lengths tried, shortest first
REST_RAD_S = 0.01  # a stream whose last step is slower than this (every joint) ends at rest
TOL = 1e-9


def setting(value: Optional[str] = None) -> Optional[str]:
    """The switch, normalised: None (off), "uniform", "joint" or a number of seconds as text."""
    v = (os.environ.get(ENV, "") if value is None else value).strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return None
    if v in ("1", "on", "true", "yes", "uniform"):
        return "uniform"
    if v in ("joint", "per_joint", "per-joint"):
        return "joint"
    try:
        s = float(v)
    except ValueError as e:
        raise ValueError(f"{ENV}={v!r}: use 0 / 1 / joint / seconds (<= {TAU_MAX})") from e
    if not 0.0 <= s <= TAU_MAX:
        raise ValueError(f"{ENV}={v}: a lead in [0, {TAU_MAX}] s")
    return None if s == 0.0 else repr(s)


def taus(names: Sequence[str], value: Optional[str] = None, lead: Optional[float] = None) -> Optional[List[float]]:
    """The lead per joint (s) for `names` under the switch (env, or `value`), or None when it is off. Joints
    without a fit (not an arm joint: torso, head) get no lead. `lead`: the uniform mode's lead (s; RealG2 passes
    the profile's speed_caps.lookahead_lead_s), default TAU_UNIFORM (the stop test, standalone on the Thor)."""
    s = setting(value)
    if s is None:
        return None
    if s == "uniform":
        u = TAU_UNIFORM if lead is None else min(max(float(lead), 0.0), TAU_MAX)
        return [u if n in TAU_FIT else 0.0 for n in names]
    if s == "joint":
        return [TAU_FIT.get(n, 0.0) for n in names]
    return [float(s) if n in TAU_FIT else 0.0 for n in names]


def smoothstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3.0 - 2.0 * x)


def warp(t: float, tau: float, ramp: float, t_end: Optional[float] = None, end_at_rest: bool = True) -> float:
    """The plan time commanded at time t: t + tau x (the lead's fade in over `ramp`), never past `t_end`; with
    `end_at_rest` False the lead also fades out over the last `ramp` before t_end (ends on the plan's time)."""
    w = smoothstep(t / ramp) if ramp > 0 else 1.0
    if t_end is not None and not end_at_rest:
        w = min(w, smoothstep((t_end - t) / ramp) if ramp > 0 else 1.0)
    tc = t + tau * w
    return tc if t_end is None else min(tc, t_end)


def advance(Q, dt: float, tau: Sequence[float], cap_step: Optional[float] = None,
            acc_step: Optional[float] = None, link: Optional[Tuple[Callable, float]] = None):
    """(C, P, info) for the planned stream Q ((N, J), one row per tick, row 0 the pose the robot is commanded at
    now): C the commands to send, P the plan at the same ticks (what the tube checks; the caller's stage marks
    go by it: plan row k is tick k + info["preroll"]). Each joint j is sent `tau[j]` s ahead of P. Off (C = P =
    Q, info["why"] says why) when nothing can be advanced within the checks.

    Tried in order, the first whose every tick passes the checks below:
    1. "warp": the lead fades in over RAMP_S (and out again before an end that isn't at rest); same length as
       Q. The command moves faster than the plan while the lead grows, so it only passes where the plan has
       speed / accel room (a time-optimal move at its limits has none).
    2. "preroll": a move from rest to rest starts its commands n = ceil(max tau / dt) ticks before its plan
       (the plan holds its start for n ticks, the commands hold the end point for the last ones): every joint
       is a pure time shift of its own planned samples, so the steps and their changes are the plan's own.
       The stream is n ticks longer (~80 ms).
    Checks on C: per joint, no step over the plan's fastest step (nor `cap_step`, the robot's rule, rad per
    tick), no change of step over the larger of the plan's own nearby (within the lead + 2 ticks: a led tick never
    accelerates harder than its stretch of the plan, so a slow class's accel holds on what is sent) and `acc_step`
    (rad per tick^2: the least any tick may have, e.g. the slowest class's accel), every value inside
    the plan's own range per joint (no overshoot of the goal), the end exactly the plan's end, and with `link`
    ((steps(Q) -> m per row pair, m/s), timing.link_for) no link-point step over the larger of the limit and
    the plan's own. info: mode ("warp" / "preroll" / None), tau, ramp_s, preroll, lead_ticks, why."""
    import numpy as np

    Q = np.asarray(Q, float)
    tau = np.asarray(tau, float)
    info: Dict[str, object] = {"mode": None, "tau": [float(x) for x in tau], "ramp_s": None, "preroll": 0,
                               "lead_ticks": 0, "why": None}
    if Q.ndim != 2 or len(Q) < 3 or not np.any(tau > 0):
        info["why"] = "nothing to advance"
        return Q.copy(), Q.copy(), info
    n = len(Q)
    t = np.arange(n) * dt
    t_end = t[-1]
    rest = REST_RAD_S * dt
    start_at_rest = bool(np.max(np.abs(Q[1] - Q[0])) <= rest)
    end_at_rest = bool(np.max(np.abs(Q[-1] - Q[-2])) <= rest)
    vb = float(np.max(np.abs(np.diff(Q, axis=0))))
    if cap_step is not None:
        vb = min(vb, cap_step)
    floor = 0.0 if acc_step is None else float(acc_step)
    lb = None
    if link is not None:
        lb = max(link[1] * dt, float(np.max(link[0](Q))))
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    lead = int(round(float(np.max(tau)) / dt))
    near = int(math.ceil(float(np.max(tau)) / dt - 1e-9)) + 2  # ticks: how far a led tick is from its plan tick (+ interp)

    def local_acc(P):  # per tick of P: the plan's own largest change of step (worst joint) within `near` ticks
        a = np.abs(np.diff(P, 2, axis=0)).max(axis=1)
        pad = np.concatenate([np.zeros(near), a, np.zeros(near)])
        win = np.lib.stride_tricks.sliding_window_view(pad, 2 * near + 1)
        return np.maximum(win.max(axis=1), floor)

    def sstep(x):
        x = np.clip(x, 0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)

    def warp(ramp: float):  # the module's warp() for every tick at once
        w = sstep(t / ramp)
        if not end_at_rest:
            w = np.minimum(w, sstep((t_end - t) / ramp))
        out = Q.copy()
        for j in np.flatnonzero(tau > 0):
            out[:, j] = np.interp(np.minimum(t + tau[j] * w, t_end), t, Q[:, j])
        out[-1] = Q[-1]
        return out, Q.copy()

    def preroll():
        k = int(math.ceil(float(np.max(tau)) / dt - 1e-9))
        tt = np.arange(n + k) * dt
        P = np.vstack([np.repeat(Q[:1], k, axis=0), Q])
        C = P.copy()
        for j in np.flatnonzero(tau > 0):  # plan time of tick i is (i - k) dt; joint j is sent tau_j ahead of it
            C[:, j] = np.interp(np.clip(tt - k * dt + tau[j], 0.0, t_end), t, Q[:, j])
        C[-1] = Q[-1]
        return C, P, k

    def check(C, P) -> Optional[str]:
        d = np.abs(np.diff(C, axis=0))
        if d.max() > vb + TOL:
            return f"step {d.max() / dt:.3f} rad/s > {vb / dt:.3f}"
        a = np.abs(np.diff(C, 2, axis=0)).max(axis=1)
        ab = local_acc(P)  # (P: the plan at C's ticks)
        if len(a) and np.any(a > ab + TOL):
            i = int(np.argmax(a - ab))
            return f"accel {a[i] / dt / dt:.2f} rad/s^2 > {ab[i] / dt / dt:.2f} (the plan's own there)"
        if np.any(C < lo - TOL) or np.any(C > hi + TOL) or np.any(C[-1] != Q[-1]):
            return "outside the plan's range or off its end"
        if lb is not None and float(np.max(link[0](C))) > lb + TOL:
            return f"link step {float(np.max(link[0](C))) / dt:.3f} m/s > {lb / dt:.3f}"
        return None

    whys = []
    for ramp in RAMP_S:
        if ramp != RAMP_S[0] and 2 * ramp > t_end:
            break
        C, P = warp(ramp)
        why = check(C, P)
        if why is None:
            info.update(mode="warp", ramp_s=ramp, lead_ticks=lead)
            return C, P, info
        whys.append(f"warp {ramp:g} s: {why}")
    if start_at_rest and end_at_rest:
        C, P, k = preroll()
        why = check(C, P)
        if why is None:
            info.update(mode="preroll", preroll=k, lead_ticks=lead)
            return C, P, info
        whys.append(f"preroll: {why}")
    else:
        whys.append("preroll: the move doesn't start and end at rest")
    info["why"] = "not advanced: " + "; ".join(whys[-2:])
    return Q.copy(), Q.copy(), info


def sine_command(t: float, q0: float, amp: float, period: float, tau: float, ease_s: float = 1.0,
                 ramp_s: float = 2.0) -> Tuple[float, float]:
    """The stop test's swing (q0 + ease x amp x sin): (plan at t, command = plan `tau` early). The lead fades
    in over `ramp_s` after the swing's own ease-in (`ease_s`), so the command never jumps and stays under
    (1 + 1.5 tau / ramp_s) x the plan's speed there (checked by the stop test before it moves)."""

    def plan(x: float) -> float:
        return q0 + min(1.0, max(0.0, x) / ease_s) * amp * math.sin(2 * math.pi * x / period)

    w = smoothstep((t - ease_s) / ramp_s) if ramp_s > 0 else 1.0
    return plan(t), plan(t + tau * w)
