"""Shot difficulty classes for the rally scorecard (12-18, pp-anticipate): judge returns fairly.

Every incoming ball gets one class from what the robot's body could have done with it, not from what it did:

  need      the least arm cap (rad/s) a return needs: a contact point on the ball's path that the swing library
            reaches, the push (along the face normal) that lands the ball on the person's half (spin-aware ball
            model), and the move there from the waiting pose in the time left -- roplay.rally.cap_analysis's upper
            bound (perfect prediction, no jerk limit), here also with the BASE: the robot may slide its base within
            its caps (roplay.runtime.navigation.base_limits: 0.3 m/s, 0.5 m/s^2; smooth.LAT_CMD 0.15 s command
            latency) from the moment it may know the shot.
  ratio     need / the arm cap in force: the share of the robot's speed the ball asks for.

  class     easy       ratio <= EASY from the stance (base still), committing CAPSTUDY commit_s (0.27 s) after the
                       person's hit (3 frames + pipeline + plan + arm lag: a robot reading the ball, no anticipation)
            medium     ratio <= MEDIUM, same
            hard       returnable at the cap only at the edge (ratio > MEDIUM), or only with base motion, or only
                       if the robot read the stroke before the ball flew (the person's body made it legible)
            outplayed  not returnable at the cap even by the best robot: base + arm moving from the earliest moment
                       the shot was legible (the stroke's body cues, else the ball's flight), or no contact point
                       on its path in reach at all. A good shot beat the robot; NOT a robot failure.
            over_rule  faster than the profile's max_safe_ball_speed_ms (6.5 m/s): the robot's own safety rule holds
                       the arm. Reported apart (the user's rule, not physics); excluded from the fair rate like
                       outplayed.

The scorecard keeps the old overall return rate and adds: returns by class, the fair rate = returns / (balls - outplayed
- over_rule), and whether each return landed on the person's half (metrics.is_clean_return: the first table / net touch
after the hit is their half). Definition and thresholds: docs/research/pp_anticipate_1218.md (the user may move them).

    clf = ShotClassifier(rally, lib, q_ready, cap=1.5, acc=17.4, prm=prm)
    v = clf.classify(shot, legible_s=0.2)   # the stroke was legible 0.2 s before the hit
    v.cls, v.ratio_stance, v.ratio_best
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.cap_analysis import CapStudy, min_push, move_cap, speed_along

CLASSES = ("easy", "medium", "hard", "outplayed", "over_rule")
EASY, MEDIUM = 0.5, 0.8  # share of the arm cap a return needs from the stance (base still, reacting to the ball)
COMMIT_BALL_S = 0.27  # CapStudy.commit_s: the robot reacting to the ball's flight
SHIFT_GRID = 5  # base shifts tried per axis (a 5 x 5 grid inside the reach disc)


@dataclass(frozen=True)
class BaseLimits:
    """The wheeled base during play, from the navigation stack's numbers (never written here): our ceiling until the
    robot-day stop tests (base_limits.CEIL_VX / ACCEL), the command latency measured on the robot (smooth.LAT_CMD).
    The person stands across the table (> 1.2 m), but the near-person ceiling stays (the user's 12-18 rule)."""
    v: float = 0.3
    acc: float = 0.5
    latency_s: float = 0.15

    @classmethod
    def ours(cls) -> "BaseLimits":
        try:
            from roplay.runtime.navigation.base_limits import ACCEL, CEIL_VX
            from roplay.runtime.navigation.smooth import LAT_CMD
            return cls(float(CEIL_VX), float(ACCEL), float(LAT_CMD))
        except Exception:  # (the navigation package's imports are heavy on some hosts: its numbers, as of 12-18)
            return cls()

    def reach(self, t: float) -> float:
        """Farthest the base gets from rest in t s (latency, then accelerate, cruise); it need not stop (it may still
        roll at contact: an upper bound, like the arm's)."""
        t = t - self.latency_s
        if t <= 0:
            return 0.0
        ta = self.v / self.acc
        if t <= ta:
            return 0.5 * self.acc * t * t
        return 0.5 * self.v * ta + self.v * (t - ta)


@dataclass
class ShotVerdict:
    cls: str
    speed: float  # launch speed, m/s
    spin: float  # |w| rad/s
    placement_y: float  # m: the ball's y at the contact line relative to the waiting blade (+ = the robot's left)
    t_contact: float = math.nan  # s after the hit of the easiest contact (stance)
    need_stance: float = math.inf  # least arm cap, base still, reacting to the ball
    need_base: float = math.inf  # ... with the base sliding from the same moment
    need_best: float = math.inf  # ... base + arm from the earliest legible moment
    ratio_stance: float = math.inf
    ratio_best: float = math.inf
    legible_s: float = 0.0  # s before the hit the shot was legible (0: only the ball's flight told it)
    base_needed_m: float = 0.0  # base travel the best return used
    reason: str = ""

    def row(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 3) if isinstance(v, float) and math.isfinite(v) else (None if isinstance(v, float) else v))
                for k, v in d.items()}


@dataclass
class ShotClassifier:
    rally: object
    lib: object
    q_ready: Dict[str, float]
    cap: float = 1.5  # the arm cap in force (rad/s; twin parameter)
    acc: float = 17.4  # rad/s^2 (the scorecard base's)
    prm: bp.BallParams = field(default_factory=bp.BallParams)
    base: BaseLimits = field(default_factory=BaseLimits.ours)
    max_ball_speed: Optional[float] = None  # the profile's rule (None: rally.cfg.max_safe_ball_speed_ms)
    sample_dt: float = 0.016

    def __post_init__(self):
        self.study = CapStudy(self.rally, self.lib, self.q_ready, prm=self.prm, commit_s=COMMIT_BALL_S, acc=self.acc,
                              sample_dt=self.sample_dt)
        self.names = list(self.lib.names)
        self.qr = np.array([self.q_ready[j] for j in self.names])
        if self.max_ball_speed is None:
            self.max_ball_speed = float(getattr(self.rally.cfg, "max_safe_ball_speed_ms", 6.5))

    # --- the ball's contact candidates: (t, p, v, w, faces, push per face) along its path after the bounce --------
    def candidates(self, shot):
        w = np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)
        ts, ps, vs, ws, bounces = bp.fly(shot.start, shot.vel, w, 1.6, self.prm, max_bounces=2)
        if not bounces or ps[bounces[0]][0] > 0:
            return [], ts, ps
        end = bounces[1] if len(bounces) > 1 else len(ts)
        step = max(1, int(round(self.sample_dt / (ts[1] - ts[0]))))
        lib, out = self.lib, []
        for i in range(bounces[0] + 1, end, step):
            p, v = ps[i], vs[i]
            if v[0] >= 0 or p[2] < 0.10:
                continue
            out.append((float(ts[i]), p, v, ws[i]))
        if not out:
            return [], ts, ps
        # pushes are independent of where the robot stands: one ball-model pass per (point, face)
        rows = []
        for t, p, v, wi in out:
            need = min_push(p, v, wi, lib.normals, self.prm)
            rows.append((t, p, v, wi, need))
        return rows, ts, ps

    def _cap_at(self, rows, t_commit: float, reach_fn, q_start: Optional[np.ndarray] = None,
                b0: Optional[np.ndarray] = None):
        """Least arm cap over contact candidates, base shifts within reach_fn(t - t_commit) of b0 (table xy), the
        arm from q_start (default: the ready pose) committing at t_commit (s after the hit)."""
        lib = self.lib
        qs = self.qr if q_start is None else q_start
        b0 = np.zeros(2) if b0 is None else np.asarray(b0, float)
        best = (math.inf, 0.0, math.nan)
        g = np.linspace(-1.0, 1.0, SHIFT_GRID)
        unit = np.array([(a, b) for a in g for b in g if a * a + b * b <= 1.0 + 1e-9])
        cache = self.__dict__.setdefault("_along", {})
        for k, (t, p, v, wi, need) in enumerate(rows):
            fs = np.flatnonzero(np.isfinite(need))
            if not len(fs) or t - t_commit <= 0:
                continue
            R = reach_fn(t - t_commit)
            shifts = b0[None] + (unit * R if R > 1e-4 else np.zeros((1, 2)))
            for b in shifts:
                pb = p - np.array([b[0], b[1], 0.0])
                Q, ok = lib.lookup_many(np.repeat(pb[None], len(fs), 0), fs)
                if not ok.any():
                    continue
                d = np.max(np.abs(Q[ok] - qs[None]), axis=1)
                for f, qq, dd in zip(fs[ok], Q[ok], d):
                    c_move = move_cap(float(dd), t - t_commit, self.acc)
                    if c_move >= best[0]:
                        continue
                    # the push's cap at this point and face: the arm's lever along the face normal there (a few cm of
                    # base shift barely changes it: computed once per (shot point, face), at the first pose found)
                    key = (id(rows), k, int(f))
                    if key not in cache:
                        J = self.study._jac(dict(zip(self.names, qq)))
                        along = speed_along(J, lib.normals[f], 1.0)
                        cache[key] = need[f] / along if along > 1e-6 else math.inf
                    c = max(cache[key], c_move)
                    if c < best[0]:
                        best = (c, float(np.hypot(*(b - b0))), t)
        return best

    def classify(self, shot, legible_s: float = 0.0, ready_y: Optional[float] = None) -> ShotVerdict:
        """legible_s: how long before the person's hit their body gave the shot away (the twin's opponent model
        knows it per stroke; 0 = only the ball's flight). ready_y: the waiting blade's y (default: the ready pose's)."""
        w = 0.0 if shot.spin is None else float(np.linalg.norm(shot.spin))
        sp = float(np.linalg.norm(shot.vel))
        self._along = {}
        rows, ts, ps = self.candidates(shot)
        self.last_rows = rows  # (the fast anticipation benchmark scores other robot states on the same candidates)
        if ready_y is None:
            ready_y = float(self.study.ready_blade[1])
        yc = next((float(ps[i][1]) for i in range(1, len(ps)) if ps[i - 1][0] > self.study.ready_blade[0] >= ps[i][0]),
                  float(ps[-1][1]))
        v = ShotVerdict("outplayed", sp, w, yc - ready_y, legible_s=float(legible_s))
        if sp > self.max_ball_speed + 1e-9:
            v.cls, v.reason = "over_rule", f"launch {sp:.1f} m/s > the robot's {self.max_ball_speed} m/s rule"
            return v
        if not rows:
            v.reason = "no contact point after the bounce (in the ball model)"
            return v
        zero = lambda t: 0.0
        c_st, _, t_st = self._cap_at(rows, COMMIT_BALL_S, zero)
        c_b, _, _ = self._cap_at(rows, COMMIT_BALL_S, self.base.reach)
        t_best = min(COMMIT_BALL_S, -float(legible_s)) if legible_s > 0 else COMMIT_BALL_S
        c_best, b_m, _ = self._cap_at(rows, t_best, self.base.reach)
        v.need_stance, v.need_base, v.need_best = c_st, c_b, c_best
        v.t_contact, v.base_needed_m = t_st, b_m
        v.ratio_stance, v.ratio_best = c_st / self.cap, c_best / self.cap
        if not math.isfinite(c_best) or c_best > self.cap + 1e-9:
            v.cls = "outplayed"
            v.reason = "no point in reach" if not math.isfinite(c_best) else \
                f"needs {c_best:.2f} rad/s even moving from {t_best:+.2f} s with the base (cap {self.cap})"
        elif c_st <= EASY * self.cap:
            v.cls, v.reason = "easy", ""
        elif c_st <= MEDIUM * self.cap:
            v.cls, v.reason = "medium", ""
        else:
            v.cls = "hard"
            v.reason = "edge of the cap" if c_st <= self.cap else ("base needed" if c_b <= self.cap else "read needed")
        return v


# ============================================================ the scorecard's numbers
def by_class(rows: Sequence[dict]) -> Dict[str, dict]:
    """{class: {n, returned, rate, touched, landed_far}} + "all" + the fair rate. rows: metrics.ball_rows with a
    "class" key (rows without one count under "?")."""
    out: Dict[str, dict] = {}
    for c in list(CLASSES) + ["?"]:
        rs = [r for r in rows if (r.get("class") or "?") == c]
        if not rs:
            continue
        n, ret = len(rs), sum(bool(r["returned"]) for r in rs)
        out[c] = {"n": n, "returned": ret, "rate": round(ret / n, 3),
                  "touched": round(sum(bool(r.get("touched")) for r in rs) / n, 3)}
    n = len(rows)
    ret = sum(bool(r["returned"]) for r in rows)
    fair = [r for r in rows if r.get("class") not in ("outplayed", "over_rule")]
    out["all"] = {"n": n, "returned": ret, "rate": round(ret / max(n, 1), 3)}
    out["fair"] = {"n": len(fair), "returned": sum(bool(r["returned"]) for r in fair),
                   "rate": round(sum(bool(r["returned"]) for r in fair) / max(len(fair), 1), 3),
                   "excluded_outplayed": sum(r.get("class") == "outplayed" for r in rows),
                   "excluded_over_rule": sum(r.get("class") == "over_rule" for r in rows)}
    return out


def table_md(summary: Dict[str, dict]) -> List[str]:
    lines = ["| class | balls | returned | rate | touched |", "|---|---|---|---|---|"]
    for c in list(CLASSES) + ["?", "all", "fair"]:
        s = summary.get(c)
        if s:
            touched = f"{100 * s['touched']:.0f} %" if "touched" in s else ""
            lines.append(f"| {c} | {s['n']} | {s['returned']} | {100 * s['rate']:.1f} % | {touched} |")
    return lines
