"""A stop that decelerates along the rehearsed path, and the way back along it (character controller plan 12-12 §2.2,
§2.4; M2).

The user (12-12): "if i say stop, i expect the robot to fully stop". Before M2 a stop word held the arm on the tick it
was heard (RealG2.servo: "arm STOPPED by the reflex hook"), from full gesture speed to nothing in one 10 ms tick.
Now the gesture player brakes. It keeps moving along the same rehearsed rows it was playing, slowing its progress
along them until it stops, so each joint decelerates within its vendor acceleration (profile.vendor_joint_limits).
Then it holds there. Slowing down along a cleared path sweeps only space the rehearsal already swept (plan §2.2): every
braking row lies between two rehearsed rows, at a speed no joint's rehearsed speed exceeds, and still goes through
every per-tick check of RealG2.servo (limits, speed, link point, the tube, the gate, the vendor's contact trip).

The way out of a stop (`exit_rows`, `from_rest`): back along the path already played (time reversed: the same space,
the same speeds) to the last join pose (a piece's first row, where the pieces of a chained gesture meet at rest:
roplay.runtime.g2.chain; a whole plan's start), starting from rest under the same acceleration. A rewind that is itself
stopped keeps going the same way (forward along the rewind) the next time.

Pure functions: rows in, rows out. The player streams them; nothing here talks to a robot.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

# A commanded step may exceed a joint's vendor acceleration by this share (rounding of the rows' second differences),
# = real_g2.SPEED_TOL, the share a requested step may exceed its speed rule by. Never more.
ACC_TOL = 0.01
# How long a brake may take at most, in multiples of the slowest vendor stop: a joint at its vendor speed stops in
# vel / accel at its vendor acceleration (profile gesture_envelope: arm 4.7 / 17.4 = 0.27 s, the slowest). The path's
# own curvature also takes part of the acceleration, so a brake is allowed twice that time; one that needs more is not
# made (the player holds at once, as before M2).
BRAKE_STOP_MULT = 2.0
# The progress a brake or a ramp picks each tick is searched in steps of 1/STEPS of a plan row (a row is at most one
# 100 Hz tick of the rehearsed motion: 1/200 of it is under 0.25 mrad at the arm's 4.7 rad/s vendor speed, far inside
# the 10 mrad start tolerance, robot_play.yaml start_tol_rad).
STEPS = 200
# The paces a rewind tries, as shares of the rehearsed plan's own pace, fastest first (`from_rest`). A tenth is the
# slowest: still 10x the NEAR class's 0.4 rad/s for an arm at 4.7 rad/s (profile speed classes), never a crawl that
# keeps the person waiting more than a few seconds over a join-to-stop path of a second or two.
PACES = (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)


def accel_caps(profile, names: Sequence[str]) -> Optional[np.ndarray]:
    """Each joint's vendor acceleration (rad/s^2, profile.vendor_joint_limits) in `names` order. None when a joint
    has none: no brake is made, and the player holds at once (as before M2)."""
    from roplay.embodiment.profile import vendor_joint_limits

    lim = vendor_joint_limits(profile)
    if not lim or any(n not in lim for n in names):
        return None
    return np.array([float(lim[n].accel_rad_s2) for n in names])


def bound(acc: np.ndarray, Q: np.ndarray, dt: float) -> np.ndarray:
    """The acceleration each joint may be asked while braking or rewinding along plan rows `Q`: its vendor
    acceleration, or what the rehearsed plan itself asks of it where that is more (twin 12-12: the chained bow's waist
    joints peak at 1.06x their vendor acceleration in its own timing, the wave's shoulder at 1.001x; a slowed-down or
    reversed copy of such a path cannot ask less than the path's own curvature does at full speed). Never more than
    either: the brake asks no joint for more than the vendor allows or the rehearsal already did."""
    return np.maximum(acc, accel_over(Q, dt))


def max_brake_ticks(profile, names: Sequence[str], dt: float) -> int:
    """The longest brake allowed, in ticks (BRAKE_STOP_MULT x the slowest vendor stop over `names`)."""
    from roplay.embodiment.profile import vendor_joint_limits

    lim = vendor_joint_limits(profile)
    stop_s = max((float(lim[n].vel_rad_s) / float(lim[n].accel_rad_s2) for n in names if n in lim), default=0.0)
    return max(1, int(math.ceil(BRAKE_STOP_MULT * stop_s / float(dt))))


def at(Q: np.ndarray, s: float) -> np.ndarray:
    """The path `Q` (rows) at parameter `s` (row units), linear between rows, clamped to its ends."""
    n = len(Q)
    if s <= 0.0:
        return Q[0].copy()
    if s >= n - 1:
        return Q[-1].copy()
    i = int(math.floor(s))
    f = s - i
    return Q[i] + f * (Q[i + 1] - Q[i])


def accel_over(rows: np.ndarray, dt: float) -> np.ndarray:
    """Each joint's largest |second difference| / dt^2 over `rows` (zeros under three rows)."""
    if len(rows) < 3:
        return np.zeros(rows.shape[1] if rows.ndim == 2 else 0)
    return np.abs(np.diff(rows, n=2, axis=0)).max(axis=0) / (float(dt) ** 2)


def within(rows: np.ndarray, dt: float, acc: np.ndarray) -> bool:
    return bool(np.all(accel_over(rows, dt) <= acc * (1.0 + ACC_TOL) + 1e-9))


def at_many(Q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`at` for many parameters at once: (len(s), joints)."""
    s = np.clip(np.asarray(s, float), 0.0, len(Q) - 1.0)
    i = np.minimum(np.floor(s).astype(int), len(Q) - 2) if len(Q) > 1 else np.zeros(len(s), int)
    f = (s - i)[:, None]
    return Q[i] + f * (Q[np.minimum(i + 1, len(Q) - 1)] - Q[i])


def _step(Q: np.ndarray, s: float, prev: np.ndarray, cur: np.ndarray, dt: float, acc: np.ndarray,
          biggest: bool, top: float = 1.0) -> Optional[float]:
    """The progress (rows, in (0, 1], STEPS-fine) for the next tick from `cur` at parameter `s` (`prev`: the tick
    before) whose second difference keeps every joint within `acc`: the smallest (a brake) or the `biggest` (a ramp
    from rest), or None when none does. Never more than `top` (at most a row a tick: no joint faster than the
    rehearsed plan)."""
    d = np.arange(1, STEPS + 1) / STEPS
    d = d[d <= top + 1e-12]
    R = at_many(Q, s + d)
    ok = np.all(np.abs(R - 2.0 * cur + prev) <= acc * (float(dt) ** 2) * (1.0 + ACC_TOL) + 1e-12, axis=1)
    if not ok.any():
        return None
    return float(d[np.flatnonzero(ok)[-1 if biggest else 0]])


def brake(Q: np.ndarray, k: int, before: np.ndarray, dt: float, acc: np.ndarray, max_ticks: int
          ) -> Optional[Tuple[np.ndarray, float]]:
    """(the rows to stream to stop, the path parameter where it stops) when the rows of `Q` before row `k` are
    streamed (row k-1 last; `before`: the row streamed before that, or the start) and the stop is asked now. Each tick
    the progress along Q is the least that keeps every joint within `acc` (`_step`; a plan already decelerating at its
    own limit is followed until it can be slowed more), until stopping on the next tick does too; at Q's end (it ends
    at rest: rehearsed) it stops there. None: no stop within `max_ticks` (the player holds at once, as before M2)."""
    if k <= 0:
        return np.zeros((0, Q.shape[1])), 0.0  # nothing streamed yet: nothing to brake
    end = float(len(Q) - 1)
    s, prev, cur, rows = float(k - 1), np.asarray(before, float), Q[k - 1], []
    lim = acc * (float(dt) ** 2) * (1.0 + ACC_TOL) + 1e-12
    for _ in range(int(max_ticks)):
        if np.all(np.abs(prev - cur) <= lim):  # still on the next tick is within reach: stop here
            return np.asarray(rows, float).reshape(-1, Q.shape[1]), s
        if s >= end:
            return None
        d = _step(Q, s, prev, cur, dt, acc, biggest=False)
        if d is None:
            return None
        s = min(end, s + d)
        prev, cur = cur, at(Q, s)
        rows.append(cur)
    return None


def exit_rows(Q: np.ndarray, s: float, joins: Sequence[int], start: Optional[np.ndarray], forward: bool) -> np.ndarray:
    """The path out of a stop at parameter `s` of plan rows `Q` (module doc): back along the rows played to the last
    join at or before `s` (`joins`: the rows pieces begin at; none or 0: the plan's start, `start` its pose), or with
    `forward` (a rewind stopped part-way) on along Q to its end. First row: the stopped pose."""
    here = at(Q, s)
    if forward:
        return np.vstack([here[None], Q[int(math.floor(s)) + 1:]])
    j = max((int(x) for x in joins if int(x) <= s), default=0)
    back = Q[j:int(math.floor(s)) + 1][::-1]
    tail = [start[None]] if j == 0 and start is not None else []
    return np.vstack([here[None], back, *tail])


def from_rest(P: np.ndarray, dt: float, acc: np.ndarray, max_ticks: int) -> Optional[np.ndarray]:
    """Rows that follow path `P` from rest at P[0] to rest at P[-1]: each tick the most progress, at most PACES[i] of
    a row a tick, that keeps every joint within `acc` (`_step`), at the first pace of PACES that arrives at rest. A
    rewind's path ends where the played path began; a join is not always quite at rest (twin 12-12: the chained bow's
    waist still moves where its stroke begins), and arriving there at the plan's own pace would ask more than `acc` to
    stop: a slower pace sweeps the same space. None: no pace does (or it takes longer than len(P) / pace + `max_ticks`
    ticks)."""
    if len(P) < 2:
        return P[1:].copy()
    for pace in PACES:
        if (R := _follow(P, dt, acc, pace, int(len(P) / pace) + int(max_ticks))) is not None:
            return R
    return None


def _follow(P: np.ndarray, dt: float, acc: np.ndarray, pace: float, max_ticks: int) -> Optional[np.ndarray]:
    """`from_rest` at one pace."""
    end = float(len(P) - 1)
    s, prev, cur, rows = 0.0, P[0], P[0], []
    lim = acc * (float(dt) ** 2) * (1.0 + ACC_TOL) + 1e-12
    for _ in range(max_ticks):
        if s >= end:
            return np.asarray(rows, float) if np.all(np.abs(prev - cur) <= lim) else None
        d = _step(P, s, prev, cur, dt, acc, biggest=True, top=pace)
        if d is None:
            return None
        s = min(end, s + d)
        prev, cur = cur, at(P, s)
        rows.append(cur)
    return None


def row_dict(names: Sequence[str], row: np.ndarray) -> Dict[str, float]:
    return {n: float(x) for n, x in zip(names, row)}
