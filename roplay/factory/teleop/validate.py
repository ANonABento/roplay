"""The checks a raw teleop recording must pass before it becomes training data, and the numbers they use.

Every check returns problems (the episode is rejected, with the measured value and the limit in the words) and
warnings (kept, but the operator should know). Nothing is repaired silently: the only change the intake makes
to an accepted episode is cutting the idle time at both ends (`motion_window`), and it says how much.

    limits = default_limits(profile, fps=30)
    rep = Report("ep_0007")
    check_meta(rec, limits, profile, rep); check_joint_stream(rec, limits, rep); ...

What is checked, and why it would hurt a student:
- meta: the format, the robot, a task line, the operator's verdict, the required cameras;
- timing per stream: timestamps increase, the measured rate is the nominal one and at least the training rate,
  no hole longer than `max_gap_periods`, few dropped samples (a hole is filled by interpolation or a repeated
  image: the action then belongs to a frame the model never saw);
- stale samples: joint rows or camera frames that repeat while the command moves (a frozen reader);
- sync: every stream covers the motion; the measured joints follow the commands by the arm's own lag; a camera's
  image starts to change when the arm starts to move, within `max_camera_lag_periods` (late camera timestamps
  teach the model to act on old images). Timed only at starts from rest (`motion_starts`): there nothing but the
  arm can be moving the image. An episode with no such start is "not measurable", a warning;
- motion: commands and measurements stay inside the robot's safe ranges and under the speed cap the student will
  be held to (the registry's guard refuses a faster step, so a faster demo cannot be reproduced); the grippers
  stay in their command range;
- idle: no pause longer than `max_idle_s` inside the motion and not too much idle overall (one frame does not say
  that a pause is over: docs/research/skill_factory_runner.md, the overfit test), and a sane length.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from roplay.factory.teleop.recording import FORMAT, Recording


class IntakeLimits(BaseModel):
    """The intake's numbers. `default_limits` fills the ones the robot profile decides; the rest are stated
    choices (not fitted to data: there are no teleop episodes yet), each overridable per job in
    `stage_options.teacher.limits`."""

    model_config = ConfigDict(extra="forbid")

    fps: float = Field(gt=0)  # the training rate: every stream must be at least this fast
    cameras: List[str]  # robot cameras every episode must have
    # --- from the robot profile ---
    max_joint_vel_rad_s: float = Field(gt=0)  # the cap the student will run under (control.max_joint_vel_rad_s)
    arm_lag_s: float = Field(gt=0)  # command -> motion lag of the arm (lookahead.lead_s)
    servo_period_s: float = Field(gt=0)  # one servo tick (1 / control.joint_servo_rate_hz)
    # --- stated choices ---
    rate_tol: float = 0.05  # measured median rate within this fraction of the nominal one
    gap_periods: float = 1.5  # a step longer than this many nominal periods counts as dropped samples
    max_gap_periods: float = 3.0  # the longest hole allowed in a stream, in training frames (1 / fps)
    max_drop_frac: float = 0.01  # dropped samples / expected samples, per stream
    max_stale_frac: float = 0.01  # repeated samples while the command moves / samples, per stream
    max_camera_lag_periods: float = 1.5  # |image start after the arm's start|, in camera periods
    lag_search_s: float = 0.5  # lags searched each way (a camera: this long after the arm's start)
    min_lag_corr: float = 0.3  # under this peak correlation the command lag is "not measurable" (a warning)
    # a start times a camera only after this many camera periods with the arm and the grippers still. Half of it is
    # how early an image may be looked for (3 periods: twice the allowed lag, so a camera just over the limit on
    # the early side is still inside the search); the other half is the still stretch that must come before it
    start_rest_periods: float = 6.0
    # a start times a camera only if the image's "changing" step lines up with the joints' "moving" step at least
    # this well. Between what a camera that sees the arm start gave in the twin (0.95-1.00, head and driven wrist,
    # 60 starts) and what one that mostly saw the lid gave (0.23-0.55, the other wrist): a stated choice
    min_start_corr: float = 0.75
    command_lag_factor: float = 3.0  # measured joints may trail commands by up to this many arm lags
    speed_tol: float = 0.05  # over the cap by more than this fraction = too fast
    speed_window_s: float = 0.1  # speeds are displacement over this window (timestamp jitter makes shorter ones noisy)
    idle_speed_rad_s: float = 0.01  # every commanded joint slower than this, grippers unchanged = idle
    keep_idle_s: float = 0.5  # idle kept before the first and after the last motion
    max_idle_s: float = 2.0  # the longest pause allowed inside the motion
    max_idle_frac: float = 0.3  # idle time / length, inside the motion window
    min_s: float = 3.0  # shortest and longest episode (the motion window)
    max_s: float = 90.0
    stale_image_level: float = 0.02  # a frame changing less than this (mean grey levels) from the one before repeats it
    stale_speed_rad_s: float = 0.05  # ... judged only while some joint moves faster than this
    # gripper commands may leave [open, closed] by this fraction of the range; a measured gripper position that moves
    # less than it in one speed window counts as not moving (sync: fingers pushed a little by what they touch)
    grip_tol: float = 0.02
    require_verdict: bool = True  # an episode without the operator's ok / not ok is rejected


def default_limits(profile, fps: float, cameras: Optional[Sequence[str]] = None, **overrides: Any) -> IntakeLimits:
    """The limits for a robot: speed cap, arm lag and servo period from its profile; `overrides` on top."""
    c = profile.control
    lead = getattr(getattr(profile, "lookahead", None), "lead_s", None)
    base = {"fps": fps, "cameras": list(cameras) if cameras is not None else [],
            "max_joint_vel_rad_s": float(c.max_joint_vel_rad_s),
            "arm_lag_s": float(lead) if lead else 1.0 / float(c.joint_servo_rate_hz),
            "servo_period_s": 1.0 / float(c.joint_servo_rate_hz)}
    return IntakeLimits.model_validate({**base, **overrides})


@dataclass
class Report:
    """One episode's verdict: `ok` iff no problem was found."""

    name: str
    problems: List[Dict[str, str]] = field(default_factory=list)
    warnings: List[Dict[str, str]] = field(default_factory=list)
    measures: Dict[str, Any] = field(default_factory=dict)
    window: Optional[Tuple[float, float]] = None  # the motion window kept (s on the recording's clock)

    @property
    def ok(self) -> bool:
        return not self.problems

    def problem(self, check: str, why: str) -> None:
        self.problems.append({"check": check, "why": why})

    def warn(self, check: str, why: str) -> None:
        self.warnings.append({"check": check, "why": why})

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "problems": self.problems, "warnings": self.warnings,
                "measures": self.measures, "window": list(self.window) if self.window else None}


# --- meta ---------------------------------------------------------------------------------------------------------
def check_meta(rec: Recording, lim: IntakeLimits, profile, rep: Report) -> None:
    m = rec.meta
    if m.format != FORMAT:
        rep.problem("meta", f"format {m.format!r}, expected {FORMAT!r}")
    if m.embodiment_id != profile.embodiment_id:
        rep.problem("meta", f"recorded on {m.embodiment_id!r}, this job's robot is {profile.embodiment_id!r}")
    if not m.task.strip():
        rep.problem("meta", "no task line")
    if m.operator_ok is None and lim.require_verdict:
        rep.problem("verdict", "the operator did not mark the episode ok / not ok")
    for cam in lim.cameras:
        if cam not in rec.videos:
            rep.problem("cameras", f"no {cam} stream (required: {', '.join(lim.cameras)})")
    rep.measures.update(task=m.task, operator_ok=m.operator_ok, layout=m.layout, device=m.device)


# --- timing -------------------------------------------------------------------------------------------------------
def usable_clock(t: np.ndarray, what: str, rep: Report) -> bool:
    """A stream's timestamps can be measured at all: enough of them, finite, strictly increasing."""
    t = np.asarray(t, np.float64)
    if len(t) < 3:
        rep.problem(f"{what} timing", f"only {len(t)} samples")
    elif not np.all(np.isfinite(t)):
        rep.problem(f"{what} timing", "timestamps are not all finite")
    elif np.any(np.diff(t) <= 0):
        rep.problem(f"{what} timing", f"timestamps go back or repeat {int(np.sum(np.diff(t) <= 0))} times")
    else:
        return True
    return False


def check_stream_timing(t: np.ndarray, nominal_hz: float, lim: IntakeLimits, what: str, rep: Report,
                        window: Optional[Tuple[float, float]] = None) -> None:
    """Timestamps of one stream (already `usable_clock`): at the nominal rate, at least the training rate, without
    long holes. window: only steps inside it count for holes and drops (the idle ends are cut anyway)."""
    dt = np.diff(np.asarray(t, np.float64))
    period = 1.0 / nominal_hz
    steady = dt[dt <= lim.gap_periods * period]  # (holes are counted below, not as a slow rate; the mean, not the
    #   median: a free-running camera read on another clock alternates short and long steps)
    rate = 1.0 / float(steady.mean()) if len(steady) else 1.0 / float(dt.mean())
    rep.measures[f"{what}_rate_hz"] = round(rate, 2)
    if abs(rate - nominal_hz) > lim.rate_tol * nominal_hz:
        rep.problem(f"{what} timing", f"measured {rate:.1f} Hz, the recorder says {nominal_hz:g} Hz "
                                      f"(allowed {100 * lim.rate_tol:.0f} % off)")
    if rate < lim.fps * (1 - lim.rate_tol):
        rep.problem(f"{what} timing", f"{rate:.1f} Hz is slower than the {lim.fps:g} Hz training rate")
    if window is not None:
        keep = (t[1:] >= window[0]) & (t[:-1] <= window[1])
        dt = dt[keep]
        if not len(dt):
            return
    holes = dt[dt > lim.gap_periods * period]
    dropped = int(np.sum(np.round(holes / period) - 1)) if len(holes) else 0
    expected = len(dt) + dropped
    longest = float(dt.max())
    rep.measures[f"{what}_dropped"] = dropped
    rep.measures[f"{what}_longest_gap_s"] = round(longest, 4)
    if longest > lim.max_gap_periods / lim.fps:
        rep.problem(f"{what} drops", f"a hole of {longest * 1e3:.0f} ms (allowed {lim.max_gap_periods / lim.fps * 1e3:.0f} "
                                     f"ms = {lim.max_gap_periods:g} training frames)")
    if dropped > lim.max_drop_frac * expected:
        rep.problem(f"{what} drops", f"{dropped} of {expected} samples dropped ({100 * dropped / expected:.1f} %, "
                                     f"allowed {100 * lim.max_drop_frac:.0f} %)")


# --- motion -------------------------------------------------------------------------------------------------------
def windowed_speed(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    """(N, J) |displacement over the window ending at each sample| / window, rad/s (0 before one window is in)."""
    t, x = np.asarray(t, np.float64), np.asarray(x, np.float64)
    past = np.stack([np.interp(t - window_s, t, x[:, j]) for j in range(x.shape[1])], axis=1)
    v = np.abs(x - past) / window_s
    v[t - t[0] < window_s] = 0.0
    return v


def idle_mask(rec: Recording, lim: IntakeLimits) -> np.ndarray:
    """(N,) True where nothing is being commanded to move: every joint command slower than the idle speed and
    every gripper command as it was one window ago."""
    v = windowed_speed(rec.t, rec.command, lim.speed_window_s).max(axis=1)
    g = rec.gripper_command
    past = np.stack([np.interp(rec.t - lim.speed_window_s, rec.t, g[:, j]) for j in range(g.shape[1])], axis=1)
    grip_moves = np.abs(g - past).max(axis=1) > 0 if g.shape[1] else np.zeros(len(rec.t), bool)
    return (v < lim.idle_speed_rad_s) & ~grip_moves


def spans(mask: np.ndarray, t: np.ndarray) -> List[Tuple[float, float]]:
    """[(start, end)] times of the runs where mask is True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((float(t[i]), float(t[j])))
            i = j + 1
        else:
            i += 1
    return out


def motion_window(rec: Recording, lim: IntakeLimits, rep: Report) -> Optional[Tuple[float, float]]:
    """The part of the episode that is kept: from `keep_idle_s` before the first commanded motion to `keep_idle_s`
    after the last, inside the recording. Also checks the length and the pauses inside it."""
    idle = idle_mask(rec, lim)
    moving = np.flatnonzero(~idle)
    if not len(moving):
        rep.problem("idle", "nothing was commanded to move in the whole episode")
        return None
    t = rec.t
    t0 = max(float(t[0]), float(t[moving[0]]) - lim.keep_idle_s)
    t1 = min(float(t[-1]), float(t[moving[-1]]) + lim.keep_idle_s)
    length = t1 - t0
    rep.measures.update(recorded_s=round(float(t[-1] - t[0]), 2), kept_s=round(length, 2),
                        cut_start_s=round(t0 - float(t[0]), 2), cut_end_s=round(float(t[-1]) - t1, 2))
    if not lim.min_s <= length <= lim.max_s:
        rep.problem("length", f"{length:.1f} s of motion (allowed {lim.min_s:g}-{lim.max_s:g} s)")
    inside = (t >= t[moving[0]]) & (t <= t[moving[-1]])
    pauses = [(a, b) for a, b in spans(idle & inside, t)]
    longest = max((b - a for a, b in pauses), default=0.0)
    idle_s = sum(b - a for a, b in pauses)
    rep.measures.update(longest_pause_s=round(longest, 2), idle_frac=round(idle_s / max(length, 1e-9), 3))
    if longest > lim.max_idle_s:
        a, b = max(pauses, key=lambda p: p[1] - p[0])
        rep.problem("idle", f"a pause of {longest:.1f} s at {a - t0:.1f} s into the episode (allowed {lim.max_idle_s:g} s)")
    if idle_s > lim.max_idle_frac * length:
        rep.problem("idle", f"{100 * idle_s / length:.0f} % of the episode is idle (allowed {100 * lim.max_idle_frac:.0f} %)")
    return t0, t1


def check_joint_stream(rec: Recording, lim: IntakeLimits, profile, rep: Report,
                       window: Optional[Tuple[float, float]] = None) -> None:
    """Shapes, names, finite values, safe ranges, the speed cap, the gripper range, stale rows."""
    from roplay.robot.safety import position_violations  # (read only: the same rule the robot applies)

    N, J = rec.position.shape
    if rec.command.shape != (N, J) or len(rec.t) != N or len(rec.names) != J:
        rep.problem("joints", f"shapes disagree: t {len(rec.t)}, position {rec.position.shape}, command "
                              f"{rec.command.shape}, {len(rec.names)} names")
        return
    unknown = [n for n in rec.names if n not in profile.joints]
    if unknown:
        rep.problem("joints", f"joints the robot does not have: {', '.join(unknown[:4])}")
        return
    for what, x in (("position", rec.position), ("command", rec.command), ("gripper_position", rec.gripper_position),
                    ("gripper_command", rec.gripper_command)):
        if not np.all(np.isfinite(x)):
            rep.problem("joints", f"{what} has values that are not finite")
            return
    sel = np.ones(N, bool) if window is None else (rec.t >= window[0]) & (rec.t <= window[1])
    # commands: the robot's own safe ranges (limit margin, per-joint caps, the wrist sum rules), as its servo checks
    # them; the first sample that breaks one, in words. Measurements: the joints' reported limits (a joint
    # commanded to the edge of its safe range reads a little past it)
    lo = np.array([profile.safe_range(n)[0] for n in rec.names])
    hi = np.array([profile.safe_range(n)[1] for n in rec.names])
    idx = {n: i for i, n in enumerate(rec.names)}
    bad = np.any((rec.command < lo) | (rec.command > hi), axis=1)
    for rule in profile.safety_rules.sum_abs_max:
        if all(j in idx for j in rule.joints):
            bad |= np.abs(rec.command[:, [idx[j] for j in rule.joints]]).sum(axis=1) > rule.max
    bad &= sel
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        why = position_violations(profile, dict(zip(rec.names, map(float, rec.command[k]), strict=True)))
        rep.problem("range", f"commands outside the safe ranges in {int(bad.sum())} samples, first at "
                             f"{rec.t[k] - rec.t[0]:.2f} s: {'; '.join(why[:2]) or 'a safety rule'}")
    rlo = np.array([profile.joints[n][0] for n in rec.names])
    rhi = np.array([profile.joints[n][1] for n in rec.names])
    out = ((rec.position < rlo) | (rec.position > rhi)) & sel[:, None]
    if out.any():
        k, j = (int(x) for x in np.argwhere(out)[0])
        rep.problem("range", f"measured {rec.names[j]} = {rec.position[k, j]:+.3f} rad is past the joint's limits "
                             f"[{rlo[j]:+.3f}, {rhi[j]:+.3f}] ({int(out.any(axis=1).sum())} samples): not a reading "
                             f"of this robot")
    # the speed cap, on what was commanded and on what the arm did
    cap = lim.max_joint_vel_rad_s * (1 + lim.speed_tol)
    for what, x in (("commanded", rec.command), ("measured", rec.position)):
        v = windowed_speed(rec.t, x, lim.speed_window_s)
        v[~sel] = 0.0
        top = float(v.max()) if v.size else 0.0
        rep.measures[f"top_{what}_speed_rad_s"] = round(top, 3)
        if top > cap:
            k, j = np.unravel_index(int(v.argmax()), v.shape)
            rep.problem("speed", f"{what} {rec.names[j]} at {top:.2f} rad/s, {rec.t[k] - rec.t[0]:.2f} s in (cap "
                                 f"{lim.max_joint_vel_rad_s:g} rad/s + {100 * lim.speed_tol:.0f} %): the student is "
                                 f"held to the cap and could not reproduce it")
    for g, name in enumerate(rec.gripper_names):
        spec = profile.end_effectors.get(name)
        if spec is None:
            rep.problem("grippers", f"gripper {name!r} is not on the robot")
            continue
        a, b = sorted((spec.open_command, spec.closed_command))
        slack = lim.grip_tol * (b - a)
        c = rec.gripper_command[sel, g]
        if c.size and (c.min() < a - slack or c.max() > b + slack):
            rep.problem("grippers", f"{name} commanded {c.min():.3f} .. {c.max():.3f}, its range is {a:g} .. {b:g}")
    # stale rows: the measured joints repeat exactly while the command is moving (a frozen state reader)
    # ("moves" = has been moving for as long as the arm may trail its command: after a stop the arm rightly reads
    # the same for that long)
    now = np.abs(np.gradient(rec.command, rec.t, axis=0)).max(axis=1) > lim.idle_speed_rad_s
    back = max(1, int(round(lim.command_lag_factor * lim.arm_lag_s * rec.meta.joints.rate_hz)))
    run = np.cumsum(np.concatenate([[0], now.astype(int)]))
    moving = sel & (run[1:] - run[np.maximum(np.arange(N) + 1 - back, 0)] >= np.minimum(back, np.arange(N) + 1))
    same = np.concatenate([[False], np.all(rec.position[1:] == rec.position[:-1], axis=1)])
    stale = int(np.sum(same & moving))
    rep.measures["joints_stale"] = stale
    if stale > lim.max_stale_frac * max(int(moving.sum()), 1):
        rep.problem("joints stale", f"{stale} of {int(moving.sum())} joint readings repeat the one before while the "
                                    f"command moves (allowed {100 * lim.max_stale_frac:.0f} %)")


# --- sync ---------------------------------------------------------------------------------------------------------
def best_lag(t_a: np.ndarray, a: np.ndarray, t_b: np.ndarray, b: np.ndarray, search_s: float,
             step_s: float) -> Tuple[float, float]:
    """(lag s, correlation): how much later signal b is than signal a, by the peak of their normalised
    cross-correlation over lags within +- search_s (positive: b trails a). Both are put on one grid of step_s."""
    t0, t1 = max(t_a[0], t_b[0]), min(t_a[-1], t_b[-1])
    if t1 - t0 < 4 * search_s:
        return 0.0, 0.0
    grid = np.arange(t0, t1, step_s)
    x, y = np.interp(grid, t_a, a), np.interp(grid, t_b, b)
    x, y = x - x.mean(), y - y.mean()
    sx, sy = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    if sx < 1e-12 or sy < 1e-12:
        return 0.0, 0.0
    n = int(round(search_s / step_s))
    core = slice(n, len(grid) - n)
    best = (0.0, -1.0)
    for k in range(-n, n + 1):
        ys = y[n + k:len(grid) - n + k]
        xs = x[core]
        c = float(np.dot(xs, ys) / (np.linalg.norm(xs) * np.linalg.norm(ys) + 1e-12))
        if c > best[1]:
            best = (k * step_s, c)
    return best


def check_command_lag(rec: Recording, lim: IntakeLimits, rep: Report) -> None:
    """The measured joints must follow the commands, by about the arm's own lag: a command stream stamped on
    another clock (or measured joints recorded as commands) shows up here."""
    travel = np.ptp(rec.command, axis=0)
    j = int(travel.argmax())
    if travel[j] < 10 * lim.idle_speed_rad_s * lim.speed_window_s:
        return
    vc = np.gradient(rec.command[:, j], rec.t)
    vm = np.gradient(rec.position[:, j], rec.t)
    lag, corr = best_lag(rec.t, vc, rec.t, vm, lim.lag_search_s, lim.servo_period_s)
    rep.measures.update(command_lag_s=round(lag, 3), command_lag_corr=round(corr, 2))
    if corr < lim.min_lag_corr:
        rep.warn("command lag", f"the measured {rec.names[j]} does not follow its command clearly (correlation "
                                f"{corr:.2f}): lag not checked")
        return
    hi = lim.command_lag_factor * lim.arm_lag_s
    if not -lim.servo_period_s - 1e-9 <= lag <= hi + 1e-9:
        rep.problem("command lag", f"the measured {rec.names[j]} trails its command by {lag * 1e3:.0f} ms (expected 0 "
                                   f"to {hi * 1e3:.0f} ms: the arm's lag is {lim.arm_lag_s * 1e3:.0f} ms)")


def gripper_moving(rec: Recording, lim: IntakeLimits, profile) -> np.ndarray:
    """(N,) True where a gripper is being moved: its command differs from one speed window ago, or its measured
    position moved by more than `grip_tol` of its range in that time (fingers still closing after the command)."""
    N = len(rec.t)
    out = np.zeros(N, bool)
    for g, name in enumerate(rec.gripper_names):
        spec = profile.end_effectors.get(name)
        span = abs(spec.closed_command - spec.open_command) if spec is not None else 0.0
        for x, tol in ((rec.gripper_command[:, g], 0.0), (rec.gripper_position[:, g], lim.grip_tol * span)):
            out |= np.abs(x - np.interp(rec.t - lim.speed_window_s, rec.t, x)) > tol
    return out


def camera_arm(profile, cam: str) -> Optional[str]:
    """The arm a camera rides on (its mount is that arm's flange), or None (the head camera: it watches)."""
    spec = profile.cameras.get(cam)
    parent = getattr(getattr(spec, "mount", None), "parent", None)
    return next((name for name, arm in profile.arms.items() if arm.flange_frame == parent), None)


def joint_speed(rec: Recording, joints: Optional[Sequence[str]] = None) -> np.ndarray:
    """(N,) the fastest measured joint at each sample, rad/s (of `joints`; default: every recorded joint)."""
    cols = [i for i, n in enumerate(rec.names) if joints is None or n in joints]
    if not cols:
        return np.zeros(len(rec.t))
    return np.abs(np.gradient(rec.position[:, cols], rec.t, axis=0)).max(axis=1)


def motion_starts(rec: Recording, lim: IntakeLimits, profile, rest_s: float,
                  joints: Optional[Sequence[str]] = None) -> List[float]:
    """The moments the arm starts from rest, where a camera can be timed against the joints. For `rest_s` before
    each, every measured joint was slower than `idle_speed_rad_s` and no gripper was being moved: nothing the
    robot does was moving the scene, so the image change that follows is the arm's. (Later in a motion the image
    also moves with whatever the arm pushed, and with the fingers: a lid swinging shut read as 40-110 ms of camera
    lag when the whole episode was correlated.) A start is the first sample with a joint at `idle_speed_rad_s`,
    the validator's own line between still and moving; the arm must then keep moving for `lag_search_s`. A start
    made by a gripper, a shorter nudge, or one too close to the end of the recording to search after is not
    used. joints: only starts of these joints count (the arm a camera rides on); the rest is still every joint's."""
    t = rec.t
    speed, mine = joint_speed(rec), joint_speed(rec, joints)
    grip = gripper_moving(rec, lim, profile)
    out = []
    for a, b in spans((speed < lim.idle_speed_rad_s) & ~grip, t):
        k = int(np.searchsorted(t, b)) + 1  # the first sample that is not still
        if b - a < rest_s or k >= len(t) or grip[k] or t[k] + 2 * lim.lag_search_s > t[-1]:
            continue
        if mine[(t >= t[k]) & (t <= t[k] + lim.lag_search_s)].min() >= lim.idle_speed_rad_s:
            out.append(float(t[k]))
    return out


def start_lag(t_a: np.ndarray, a: np.ndarray, t_b: np.ndarray, b: np.ndarray, start: float, rest_s: float,
              search_s: float, step_s: float) -> Tuple[Optional[float], float]:
    """(lag s, correlation) of b behind a at one start from rest. a and b are "is it moving" signals in 0..1 (0
    still, 1 moving: `moving`), so both are a step at the start whatever the shapes of the speed and of the image
    change behind them, and the lag is where the steps line up: the peak of their correlation over a = [start -
    rest_s / 2, start + search_s] and b shifted by -rest_s / 2 .. +search_s (b is never read before the rest).
    (None, correlation): no start of b's to line up. Either the peak is at an end of the search (b was moving
    before the search began, or starts later than it goes), or b was not still for rest_s / 2 before its own step
    (the picture changed with nothing moving: a video encoder's key frame does that, and so does whatever is still
    swinging from the last move), or b does not cover the stretch."""
    half = rest_s / 2
    if t_b[0] > start - rest_s or t_b[-1] < start + 2 * search_s:
        return None, 0.0
    core = np.arange(start - half, start + search_s, step_s)
    x = np.interp(core, t_a, a)
    x = x - x.mean()
    lo, hi = -int(round(half / step_s)), int(round(search_s / step_s))
    best = (lo, 0.0)
    for k in range(lo, hi + 1):
        y = np.interp(core + k * step_s, t_b, b)
        y = y - y.mean()
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        if c > best[1]:
            best = (k, c)
    if best[0] in (lo, hi):
        return None, best[1]
    lag = best[0] * step_s
    before = b[(t_b >= start + lag - half) & (t_b <= start + lag - float(np.median(np.diff(t_b))))]
    return (None if len(before) and before.max() >= 1.0 else lag), best[1]


def moving(x: np.ndarray, level: float) -> np.ndarray:
    """x as "is it moving": 0 at rest, 1 from `level` up (the validator's line between still and moving for that
    signal), in proportion between."""
    return np.clip(np.asarray(x, np.float64) / level, 0.0, 1.0)


def check_camera(rec: Recording, cam: str, energy: np.ndarray, lim: IntakeLimits, rep: Report, profile) -> None:
    """One camera against the joints. energy: (F,) mean absolute change of each frame from the one before (grey
    levels; intake.scan_camera). Checks that the image starts to change when the arm starts to move: the lag is
    the median, over the episode's starts from rest (`motion_starts`), of how far the image's "changing" step
    (`stale_image_level`) is behind the joints' "moving" step (`idle_speed_rad_s`), `start_lag`. A constant error
    in the camera's timestamps shows at every start; what else moves in the scene later cannot show at one. No
    start the camera follows clearly (`min_start_corr`): not measurable, a warning.
    A camera on an arm (`camera_arm`) is timed by that arm's starts only: its whole image moves the moment its arm
    does, while of the other arm it may see nothing until something is pushed into view (the twin's other wrist
    camera read +130 ms at a start it did not see). The head camera is timed by any start; whether it sees the
    arm start is not in the recording."""
    t = rec.camera_t[cam]
    if len(energy) != len(t):
        rep.problem(f"{cam} frames", f"{len(energy)} frames in the video, {len(t)} timestamps")
        return
    if len(t) < 4:
        return
    period = 1.0 / rec.meta.cameras[cam].rate_hz if cam in rec.meta.cameras else float(np.median(np.diff(t)))
    rest_s = lim.start_rest_periods * period
    te = (t[1:] + t[:-1]) / 2  # a frame difference belongs to the middle of the two frames
    rides = camera_arm(profile, cam)
    joints = list(profile.arms[rides].joints) if rides else None
    arm = moving(joint_speed(rec, joints), lim.idle_speed_rad_s)
    image = moving(energy[1:], lim.stale_image_level)
    starts = motion_starts(rec, lim, profile, rest_s, joints)
    found = [start_lag(rec.t, arm, te, image, s, rest_s, lim.lag_search_s, lim.servo_period_s) for s in starts]
    lags = [lag for lag, corr in found if lag is not None and corr >= lim.min_start_corr]
    rep.measures[f"{cam}_lag_starts"] = len(lags)
    if not lags:
        rep.measures[f"{cam}_lag_s"] = None
        why = (f"the image does not clearly start to change at any of the arm's {len(starts)} starts from rest (the "
               f"camera may not see the arm start, the image was already changing before it, or its timestamps are "
               f"more than {rest_s / 2 * 1e3:.0f} ms early or {lim.lag_search_s * 1e3:.0f} ms late)" if starts else
               f"the {rides + ' arm, which this camera rides on,' if rides else 'arm'} never starts from "
               f"{rest_s:.2f} s of rest and then keeps moving for {lim.lag_search_s:g} s"
               + ("" if rides else " (hold still before the first move)"))
        rep.warn(f"{cam} sync", f"camera lag not measurable: {why}")
        return
    lag = float(np.median(lags))
    rep.measures[f"{cam}_lag_s"] = round(lag, 3)
    if abs(lag) > lim.max_camera_lag_periods * period:
        rep.problem(f"{cam} sync", f"the image starts to change {lag * 1e3:+.0f} ms from the arm's start (median of "
                                   f"{len(lags)} starts from rest; allowed "
                                   f"{lim.max_camera_lag_periods * period * 1e3:.0f} ms): camera timestamps are off")


def check_frozen_cameras(rec: Recording, energies: Dict[str, np.ndarray], lim: IntakeLimits, rep: Report,
                         window: Optional[Tuple[float, float]] = None) -> None:
    """Frames that repeat the one before while the arm moves. Counted per camera as a measure (a camera alone may
    truly see no change: a wrist camera on an arm that is not moving, a slow move far from the head). A verdict
    only for one synchronous frame table (recording.from_frame_table), where a dropped camera frame cannot show in
    the timestamps: a frame that repeats on EVERY camera at once while the arm moves faster than
    `stale_speed_rad_s` is a frozen capture."""
    speed = np.abs(np.gradient(rec.position, rec.t, axis=0)).max(axis=1)
    frozen: Dict[str, np.ndarray] = {}
    for cam, e in energies.items():
        t = rec.camera_t[cam]
        if len(e) != len(t):
            continue  # (check_camera reported it)
        judged = np.interp(t, rec.t, speed) > lim.stale_speed_rad_s
        if window is not None:
            judged &= (t >= window[0]) & (t <= window[1])
        f = (np.asarray(e) <= lim.stale_image_level) & judged
        f[0] = False
        frozen[cam] = f
        rep.measures[f"{cam}_repeated_frames"] = int(f.sum())
    if rec.synchronous and frozen and len({len(f) for f in frozen.values()}) == 1:
        every = np.logical_and.reduce(list(frozen.values()))
        total = max(len(every), 1)
        if every.sum() > lim.max_stale_frac * total:
            rep.problem("cameras stale", f"{int(every.sum())} of {total} frames repeat on every camera at once while "
                                         f"the arm moves (allowed {100 * lim.max_stale_frac:.0f} %)")
