"""Anticipation (12-18, pp-anticipate; ROPLAY_RALLY_ANTICIPATE=1, default off): the robot reads the person's body before
the hit (roplay.rally.opponent.IntentReader), drifts its ready pose -- and its base -- toward where the ball will go,
and once the ball flies the planner corrects from wherever it got to. A person's split step and early lean: commit
in proportion to how sure the read is, move smoothly, never jerk back and forth.

The policy (one stroke):
  arm     the waiting blade's target y = Y_GAIN x the read's mean side (P(left) - P(right)) x the opponent's width,
          rounded to 0.1 m, once the read's confidence is >= COMMIT_P; a long / fast read (P(long) or P(smash) high)
          moves it DX_BACK back too. One rest-to-rest glide (a bell-shaped speed profile at the cap's minimum time, as
          the intent drift) from the ready pose to the same arm shape moved there (least joint motion: _near_ik), at
          most MAX_RETARGETS changes per stroke and only for a change >= 0.1 m (no dithering). The glide must be at
          rest by GLIDE_END_AFTER_HIT s after the hit -- the planner's first plan starts from rest where it ends, so a
          later drift would cost the stroke its run-up -- else it is shortened in FIT_STEP steps (a partial lean) or
          dropped (fit_glide).
  base    the same side, BASE_SHARE of the arm's shift, and DX_BACK back for long / fast reads. BaseMover: each target a
          minimum-jerk move from the base's present state under its caps (smooth starts, stops and re-targets), a new
          target only past BASE_DEADBAND, braking smoothly to rest once the ball flies (the plan is made for a still
          base). The base is slow: at 0.3 m/s / 0.5 m/s^2 after the 0.15 s command latency it covers ~2-6 cm in the
          last 0.3-0.5 s before a hit.

Twin: rally_eval --opponent pose (the opponent with a body, roplay.rally.opponent) + this env flag. The robot path has
no base command in the rally yet (scripts/play_rally_robot.py): BaseMover's commands are what such a hook would send
(base frame vy / vx, under base_limits.Limits.ceiling()); nothing here commands a robot.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from roplay.rally.opponent import Belief, IntentReader
from roplay.rally.shot_class import BaseLimits

ENV = "ROPLAY_RALLY_ANTICIPATE"
COMMIT_P = 0.6  # the read's confidence before the arm commits a side
Y_GAIN = 1.0  # x the expected side x the opponent's width
DX_BACK = 0.08  # m back (toward the robot) for a long / fast read
LONG_P, SMASH_P = 0.7, 0.5
MAX_RETARGETS = 2  # arm targets per stroke (a commit + one correction)
BASE_SHARE = 0.5  # of the arm's sideways shift the base takes
BASE_DEADBAND = 0.03  # m: a base target change smaller than this is ignored
GLIDE_END_AFTER_HIT = 0.10  # s: a ready-pose drift must be at rest this soon after the person's hit
FIT_STEP = 0.05  # m: a drift that does not fit in time is shortened in these steps (a partial lean)

def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return (e.get(ENV) or "").strip().lower() in ("1", "on", "true", "yes")


def _quintic(p0, v0, a0, pf, T):
    """Minimum-jerk (quintic) coefficients from (p0, v0, a0) to (pf, 0, 0) in T s (vector-valued)."""
    p0, v0, a0, pf = (np.asarray(x, float) for x in (p0, v0, a0, pf))
    c0, c1, c2 = p0, v0, a0 / 2
    d = pf - p0 - v0 * T - a0 * T * T / 2
    dv = -v0 - a0 * T
    da = -a0
    c3 = (20 * d - 8 * dv * T + da * T * T) / (2 * T ** 3)
    c4 = (-30 * d + 14 * dv * T - 2 * da * T * T) / (2 * T ** 4)
    c5 = (12 * d - 6 * dv * T + da * T * T) / (2 * T ** 5)
    return np.array([c0, c1, c2, c3, c4, c5])


def _eval(C, s):
    p = C[0] + s * (C[1] + s * (C[2] + s * (C[3] + s * (C[4] + s * C[5]))))
    v = C[1] + s * (2 * C[2] + s * (3 * C[3] + s * (4 * C[4] + s * 5 * C[5])))
    a = 2 * C[2] + s * (6 * C[3] + s * (12 * C[4] + s * 20 * C[5]))
    return p, v, a


@dataclass
class BaseMover:
    """A smooth 2D base move (table frame x, y offsets from the spot), re-targetable: each target is a minimum-jerk
    (quintic) move from the base's present position, speed and acceleration -- a person's bell-shaped reach (Flash &
    Hogan 1985), continuous in acceleration through every re-target (no stop-and-go) -- the shortest one under the
    base's speed and acceleration caps; commands take effect `latency` s late."""
    lim: BaseLimits = field(default_factory=BaseLimits.ours)
    dt: float = 0.01
    pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    acc: np.ndarray = field(default_factory=lambda: np.zeros(2))
    target: np.ndarray = field(default_factory=lambda: np.zeros(2))
    t: float = 0.0
    log: List[tuple] = field(default_factory=list)  # (t, x, y, vx, vy, ax, ay)
    _queue: List[tuple] = field(default_factory=list)  # (t_effective, target or None = stop)
    _move: Optional[tuple] = None  # (t0, T, coefficients)

    def set_target(self, now: float, tgt) -> bool:
        tgt = np.asarray(tgt, float)
        pending = self._queue[-1][1] if self._queue and self._queue[-1][1] is not None else self.target
        if np.linalg.norm(tgt - pending) < BASE_DEADBAND:
            return False
        self._queue.append((now + self.lim.latency_s, tgt))
        return True

    def stop(self, now: float) -> None:
        """Brake smoothly to rest (the ball flies: the plan wants a still base), from now (a stop is the vendor's own
        brake: no command latency)."""
        self._queue = [(now, None)]

    def _plan(self, tgt) -> None:
        """The quickest quintic to tgt (None: to rest, wherever that is) under the caps."""
        p0, v0, a0 = self.pos.copy(), self.vel.copy(), self.acc.copy()
        for T in np.arange(0.2, 8.0, 0.05):
            pf = p0 + v0 * T / 2 + a0 * T * T / 12 if tgt is None else tgt  # (to rest: the quintic's natural end)
            C = _quintic(p0, v0, a0, pf, T)
            s = np.linspace(0, T, 25)
            _, v, a = _eval(C, s[:, None])
            if np.linalg.norm(v, axis=1).max() <= self.lim.v + 1e-6 and np.linalg.norm(a, axis=1).max() <= self.lim.acc + 1e-6:
                self._move, self.target = (self.t, T, C), pf
                return
        self._move, self.target = (self.t, 8.0, _quintic(p0, v0, a0, p0, 8.0)), p0

    def step_to(self, now: float) -> None:
        while self.t < now - 1e-9:
            while self._queue and self._queue[0][0] <= self.t + 1e-12:
                self._plan(self._queue.pop(0)[1])
            if self._move is not None:
                t0, T, C = self._move
                s = min(self.t + self.dt - t0, T)
                self.pos, self.vel, self.acc = _eval(C, s)
                if s >= T:
                    self._move, self.vel, self.acc = None, np.zeros(2), np.zeros(2)
            self.t += self.dt
            self.log.append((self.t, *self.pos, *self.vel, *self.acc))

    def smoothness(self) -> Dict[str, float]:
        """Path, peak speed, RMS jerk, and stop-and-go: speed reversals per axis after moving >= 5 cm/s."""
        if len(self.log) < 3:
            return {"path_m": 0.0, "peak_ms": 0.0, "rms_jerk": 0.0, "reversals": 0}
        L = np.array(self.log)
        P, V, A = L[:, 1:3], L[:, 3:5], L[:, 5:7]
        J = np.diff(A, axis=0) / self.dt
        rev = 0
        for k in range(2):
            moving, sgn = False, 0
            for v in V[:, k]:
                if abs(v) >= 0.05:
                    s = 1 if v > 0 else -1
                    if moving and s != sgn:
                        rev += 1
                    moving, sgn = True, s
        return {"path_m": round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 3),
                "peak_ms": round(float(np.linalg.norm(V, axis=1).max()), 3),
                "rms_jerk": round(float(np.sqrt((J ** 2).sum(1).mean())), 3), "reversals": int(rev)}


@dataclass
class Decision:
    t: float
    dy: float  # m: the ready blade's target y offset from its middle
    dx: float  # m: ... x offset (- = back toward the robot)
    belief: Belief


class Anticipator:
    """One stroke at a time: `new_stroke()`, then `observe(cues, tau, now)` per body frame, `decide(now)` -> a new
    arm target (dy, dx) when the policy commits / corrects (else None), `base_target()` for the base. Twin and the
    fast benchmark (scripts/pp_anticipate_sim.py) use the same object."""

    def __init__(self, reader: IntentReader, y_wide: float, step: float = 0.10, max_shift: float = 0.30,
                 base: Optional[BaseMover] = None):
        self.reader, self.y_wide, self.step, self.max_shift = reader, y_wide, step, max_shift
        self.base = base
        self.decisions: List[Decision] = []
        self.stats: Dict[str, int] = {}
        self.new_stroke()

    def _bump(self, k: str) -> None:
        self.stats[k] = self.stats.get(k, 0) + 1

    def new_stroke(self) -> None:
        self.reader.reset()
        self.cur = (0.0, 0.0)  # the shift the arm is going to (what was applied)
        self.last_want = (0.0, 0.0)  # what the policy last asked for (a shortened move is not asked again)
        self.n_targets = 0
        self.belief: Optional[Belief] = None
        self.frozen = False
        self.t_hit: Optional[float] = None

    def observe(self, cues, tau: float, t_frame: Optional[float] = None) -> Belief:
        """One body frame: its cues, the stroke's phase (tau s before the hit; on the robot an estimate from the
        swing's phase) and when it was taken (robot time: gives the hit time the glides must finish by)."""
        self.belief = self.reader.update(np.asarray(cues, float), tau)
        if t_frame is not None:
            self.t_hit = t_frame + tau
        return self.belief

    def deadline(self) -> float:
        """A drift must be at rest by then: the planner's first plan starts from rest where the drift ends, ~0.1 s
        after the hit at the earliest (3 tracked frames + the plan's latency) -- a later drift delays the stroke."""
        return math.inf if self.t_hit is None else self.t_hit + GLIDE_END_AFTER_HIT

    def want(self) -> tuple:
        b = self.belief
        if b is None or b.confidence < COMMIT_P:
            return self.last_want
        side = float(b.p_dir[2] - b.p_dir[0])  # expected side in [-1, 1]
        dy = float(np.clip(round(Y_GAIN * side * self.y_wide / self.step) * self.step, -self.max_shift, self.max_shift))
        dx = -DX_BACK if (b.p_long >= LONG_P or b.p_smash >= SMASH_P) else 0.0
        return dy, dx

    def decide(self, now: float) -> Optional[tuple]:
        """A new wanted shift (dy, dx) when the policy commits / changes its mind (else None). The caller fits it
        (fit_glide) and reports what it applied (`applied`)."""
        if self.frozen or self.n_targets >= MAX_RETARGETS:
            return None
        dy, dx = self.want()
        if abs(dy - self.last_want[0]) < self.step - 1e-9 and abs(dx - self.last_want[1]) < 1e-9:
            return None
        self.last_want = (dy, dx)
        return dy, dx

    def applied(self, now: float, dy: float, dx: float) -> None:
        if abs(dy - self.cur[0]) < 1e-9 and abs(dx - self.cur[1]) < 1e-9:
            return
        self.cur = (dy, dx)
        self.n_targets += 1
        self.decisions.append(Decision(now, dy, dx, self.belief))
        self._bump("arm target" if self.n_targets == 1 else "arm correction")
        if self.base is not None:
            self.base.set_target(now, self.base_target())

    def base_target(self) -> np.ndarray:
        dy, dx = self.cur
        return np.array([dx, BASE_SHARE * dy])

    def ball_flies(self, now: float) -> None:
        """The ball is tracked: no more reads (the plan takes over); the base brakes to rest."""
        self.frozen = True
        if self.base is not None:
            self.base.stop(now)

    def between_strokes(self, now: float) -> None:
        """After the robot's own hit: the base eases back to its spot, the next stroke's read starts fresh."""
        if self.base is not None:
            self.base.set_target(now, np.zeros(2))
        self.new_stroke()


# ============================================================ the ready pose moved sideways and / or back
def shifted_ready_xy(rally, dy: float, dx: float):
    """The ready pose with its blade moved dy (sideways) and dx (forward +, back -) in the table frame, solved from the
    ready pose and cleared by the gate (FAST_MARGIN); None if it can't be. dy only = rally_play.shifted_ready."""
    from roplay.rally import rally_play as rp
    from roplay.rally.swing import FAST_MARGIN

    q0 = rp.ready_pose(rally)
    key = (round(dy, 3), round(dx, 3))
    cache = rally.__dict__.setdefault("_shifted_xy", {})
    if key not in cache:
        pos0, R0 = rally.kin.fk(q0)
        p = rally.table.to_table(pos0) + np.array([dx, dy, 0.0])
        n = R0[:, 2]  # the ready pose's own face, kept (base frame)
        # the least joint motion that moves the blade there (damped least squares from the ready pose): the same arm
        # shape, so the drift is short and the stroke's library still fits (a full IK from the ready pose lands in
        # another shape: 0.5-0.75 rad of joint travel for a 10 cm shift, 12-18)
        q = _near_ik(rally, q0, rally.table.to_base(p), n)
        if q is None:
            ok, q, *_ = rally.kin.solve(rally.table.to_base(p), rally.table.dir_to_base(rp.READY_FACE), q0, rounds=3)
            q = q if ok else None
        cache[key] = q if q is not None and rally.gate.pose(q, FAST_MARGIN).ok else None
    return cache[key]


def _near_ik(rally, q0: Dict[str, float], p_base: np.ndarray, n_base: np.ndarray, iters: int = 40,
             tol_m: float = 0.004, tol_n: float = 0.03) -> Optional[Dict[str, float]]:
    """Damped least squares on (blade position, face normal) from q0, numeric Jacobian; joint limits clipped."""
    names = list(rally.names)
    prof = rally.kin.profile
    lo = np.array([prof.safe_range(j)[0] for j in names])
    hi = np.array([prof.safe_range(j)[1] for j in names])
    x = np.array([q0[j] for j in names], float)

    def f(xv):
        pos, R = rally.kin.fk(dict(zip(names, xv)))
        return np.concatenate([pos, R[:, 2]])

    goal = np.concatenate([np.asarray(p_base, float), np.asarray(n_base, float)])
    for _ in range(iters):
        y = f(x)
        e = goal - y
        if np.linalg.norm(e[:3]) < tol_m and np.linalg.norm(e[3:]) < tol_n:
            return dict(zip(names, x.tolist()))
        J = np.zeros((6, len(x)))
        for i in range(len(x)):
            d = np.zeros(len(x))
            d[i] = 1e-4
            J[:, i] = (f(x + d) - y) / 1e-4
        W = np.diag([1, 1, 1, 0.3, 0.3, 0.3])
        A = J.T @ W @ J + 1e-4 * np.eye(len(x))
        dq = np.linalg.solve(A, J.T @ W @ e)
        m = np.abs(dq).max()
        if m > 0.1:
            dq *= 0.1 / m
        x = np.clip(x + dq, lo, hi)
    return None


def _shifts_toward(dy: float, dx: float, step: float):
    """(dy, dx) from the wanted shift down to none: the side shift shortened a step at a time, then the back step
    dropped."""
    n = int(round(abs(dy) / step))
    for dxx in ((dx, 0.0) if abs(dx) > 1e-9 else (0.0,)):
        for k in range(n, -1, -1):
            yield (math.copysign(k * step, dy) if k else 0.0), dxx


def _pose_for(rally, dy: float, dx: float):
    if abs(dy) < 1e-9 and abs(dx) < 1e-9:
        from roplay.rally import rally_play as rp

        return rp.ready_pose(rally)
    return shifted_ready_xy(rally, dy, dx)


def ready_for(rally, dy: float, dx: float, step: float = FIT_STEP):
    """(pose, dy, dx) for the nearest feasible waiting pose toward (dy, dx) (the arm's reach / the gate end a shift
    before the policy's); the ready pose itself at the end."""
    for d, dxx in _shifts_toward(dy, dx, step):
        q = _pose_for(rally, d, dxx)
        if q is not None:
            return q, d, dxx
    return None, 0.0, 0.0


def fit_glide(rally, lim, q_from: Dict[str, float], dy: float, dx: float, t0: float, deadline: float,
              step: float = FIT_STEP):
    """(pose, duration, dy, dx): the largest shift toward (dy, dx) whose rest-to-rest glide from q_from, starting at
    t0, is at rest by `deadline`; None if not even the ready pose fits (then the arm stays where it is)."""
    for d, dxx in _shifts_toward(dy, dx, step):
        q = _pose_for(rally, d, dxx)
        if q is None:
            continue
        dur = arm_glide_s(lim, q_from, q)
        if t0 + dur <= deadline + 1e-9:
            return q, dur, d, dxx
    return None


def arm_glide_s(lim, q_from: Dict[str, float], q_to: Dict[str, float]) -> float:
    """The intent drift's glide time between two waiting poses (rest to rest at the cap's minimum time, >= 0.15 s)."""
    dist = max(abs(q_to[j] - q_from[j]) for j in q_to)
    return max(0.15, lim.min_time(dist))


def min_jerk(s: float) -> float:
    s = min(1.0, max(0.0, s))
    return s ** 3 * (10 - 15 * s + 6 * s * s)
