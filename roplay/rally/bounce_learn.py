"""The table bounce learned from the session's own balls (12-18, pp9-bounce): its restitution, and what is left of the
ball-vs-table height after the calibration (stereo_refine's yaw, the ballcheck's correction).

Each tracked flight's table bounces are found in its sightings: the arcs before and after (gravity, x / y straight,
up to 8 sightings each within 0.3 s) met at the bounce time -> the ball centre's height there and the bounce's
KZ = -vz after / vz before (reported; 12-17 / 12-16 replays after the yaw fix: robot-half bounces at +2.1 / +0.6 cm,
naive KZ 0.83 / 0.85 at |vz| ~3 m/s).

- restitution: the model's e = table_e0 - table_e_slope |vz|. The naive KZ is not that e: the gravity-only arcs carry
  topspin's Magnus pull and the drag (fed to the spin predictor as table_e0 = KZ + slope |vz| ~0.90, the replays'
  contact z bias went -1.8 -> -7.2 / -1.0 -> -4.9 cm). Each bounce's e0 is measured with the predictor's own physics
  instead (model_e0: the spin fit of the sightings around it, per table_e0 on a grid; replays: 1.01 / 0.99, the
  default 0.98 holds) -- deferred to when no ball is in flight (`process`, 7-20 ms a bounce). The learned e0 pools the
  prior (the BallParams default, worth PRIOR_N bounces) and the bounces' median, bounded so e at REF_VZ stays within
  KZ_BOUNDS; written into the predictor's BallParams in place (the spin EKF uses it from its next fit on).
- height: the robot-half bounces' centre minus the ball's radius, a running median over the last DZ_WINDOW once
  DZ_MIN_N are in, bounded to +-DZ_MAX_M; subtracted from every sighting's z before the predictor sees it.

`LearnedBall(tracker, learner)`: a tracker wrapper (poll / seen / everything else passed through) doing both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

G = 9.81
BALL_R = 0.020
KZ_BOUNDS = (0.5, 0.95)
REF_VZ = 3.0  # m/s: the |vz| the KZ bounds are read at (the morning's hand feeds: 2.4-4.0)
PRIOR_N = 5.0  # the default's weight, in bounces
DZ_MIN_N = 3
DZ_WINDOW = 15
DZ_MAX_M = 0.03
ARC_N = 8
ARC_S = 0.3
ARC_RMS_M = 0.03
TRACK_GAP_S = 0.15  # a sighting this long after the previous starts a new track


def _arc(t, X, t0):
    tt = t - t0
    A = np.c_[np.ones(len(tt)), tt]
    cx = np.linalg.lstsq(A, X[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, X[:, 1], rcond=None)[0]
    cz = np.linalg.lstsq(A, X[:, 2] + 0.5 * G * tt ** 2, rcond=None)[0]
    rms = float(np.sqrt(np.mean((X[:, 2] - (A @ cz - 0.5 * G * tt ** 2)) ** 2)))
    return cx, cy, cz, rms


def find_bounce(t: np.ndarray, X: np.ndarray, i: int) -> Optional[dict]:
    """The bounce between sightings i-1 and i (i: the first after it), or None. {t, p, kz, vz}."""
    pre = [k for k in range(max(0, i - ARC_N), i) if t[i - 1] - t[k] < ARC_S]
    post = [k for k in range(i, min(len(t), i + ARC_N)) if t[k] - t[i] < ARC_S]
    if len(pre) < 4 or len(post) < 4:
        return None
    t0 = t[i]
    a, b = _arc(t[pre], X[pre], t0), _arc(t[post], X[post], t0)
    if a[3] > ARC_RMS_M or b[3] > ARC_RMS_M:
        return None
    dv = a[2][1] - b[2][1]
    if abs(dv) < 1e-6:
        return None
    tb = -(a[2][0] - b[2][0]) / dv
    if not (t[i - 1] - t0 - 0.02 <= tb <= 0.02):
        return None
    vz0, vz1 = a[2][1] - G * tb, b[2][1] - G * tb
    if vz0 > -0.5 or vz1 < 0.3:
        return None
    p = np.array([a[0][0] + a[0][1] * tb, a[1][0] + a[1][1] * tb, a[2][0] + a[2][1] * tb - 0.5 * G * tb * tb])
    if not (abs(p[0]) < 1.40 and abs(p[1]) < 0.80 and -0.15 < p[2] < 0.15):
        return None
    return {"t": float(t0 + tb), "p": p, "kz": float(-vz1 / vz0), "vz": float(-vz0),
            "ts": t[pre + post].copy(), "xs": X[pre + post].copy()}


E0_GRID = np.arange(0.78, 1.0601, 0.04)


def model_e0(b: dict, prm, sig_m: float = 0.015) -> Optional[float]:
    """The bounce's restitution as the predictor's own physics sees it (ball_physics: drag, Magnus, the spin-aware
    bounce): the spin fit (spin_fit.fit_track) of the sightings around the bounce for each table_e0 on a grid, the one
    with the least residual (parabola through its neighbours). The naive arcs' KZ (gravity only) reads low: topspin's
    Magnus pull and the drag are in it (12-17 replay: arcs 0.83, this ~the default's)."""
    from roplay.rally.spin_fit import fit_track

    ts, xs = b["ts"], b["xs"]
    sig = np.full(len(ts), sig_m)
    cost, x0 = [], None
    for e0 in E0_GRID:
        q = prm.replace(table_e0=float(e0))
        x, rms = fit_track(ts, xs, sig, q, x0=x0, iters=6 if x0 is None else 4, staged=x0 is None)
        x0 = x
        cost.append(rms)
    cost = np.array(cost)
    k = int(np.argmin(cost))
    if k in (0, len(cost) - 1):
        return float(E0_GRID[k]) if cost[k] < 0.03 else None
    a, c0, c = cost[k - 1], cost[k], cost[k + 1]
    den = a - 2 * c0 + c
    off = 0.5 * (a - c) / den if den > 1e-12 else 0.0
    return float(E0_GRID[k] + off * (E0_GRID[1] - E0_GRID[0])) if c0 < 0.03 else None


@dataclass
class BounceLearner:
    e0_prior: float = 0.98
    e_slope: float = 0.02
    learn_kz: bool = True
    learn_dz: bool = True
    bounces: List[dict] = field(default_factory=list)
    _t: List[float] = field(default_factory=list)
    _x: List[np.ndarray] = field(default_factory=list)
    _done: set = field(default_factory=set)

    def feed(self, stamp: float, pos_raw: np.ndarray) -> Optional[dict]:
        """One sighting (table frame, before this learner's height correction). A new bounce found, or None."""
        if self._t and (stamp - self._t[-1] > TRACK_GAP_S or stamp <= self._t[-1]):
            self._t, self._x, self._done = [], [], set()
        self._t.append(float(stamp))
        self._x.append(np.asarray(pos_raw, float))
        if len(self._t) > 4 * ARC_N:
            del self._t[0], self._x[0]
        t, X = np.array(self._t), np.array(self._x)
        n = len(t)
        # a bounce is judged once ARC_N sightings after it are in: the first-after-bounce index ARC_N back from the
        # newest (and its neighbours: sightings drop out), where the ball is low
        best = None
        for i in range(max(4, n - ARC_N - 2), n - ARC_N + 1):
            if min(X[i - 1, 2], X[i, 2]) > 0.15:
                continue
            b = find_bounce(t, X, i)
            if b is not None and (best is None or abs(b["t"] - t[i]) < abs(best["t"] - t[i])):
                best = b
        if best is None or (self.bounces and abs(best["t"] - self.bounces[-1]["t"]) < 0.1):
            return None
        self.bounces.append(best)
        return best

    # --- what's learned -------------------------------------------------------------------------------
    def process(self, prm, max_n: int = 1) -> int:
        """Measure up to max_n found bounces' e0 with the predictor's physics (model_e0; call when no ball is in
        flight). Returns how many were measured."""
        n = 0
        for b in self.bounces:
            if n >= max_n:
                break
            if "e0" not in b:
                b["e0"] = model_e0(b, prm) if prm is not None else None
                n += 1
        return n

    def e0(self) -> float:
        lo, hi = (KZ_BOUNDS[0] + self.e_slope * REF_VZ, KZ_BOUNDS[1] + self.e_slope * REF_VZ)
        if not self.learn_kz or not self.bounces:
            return float(np.clip(self.e0_prior, lo, hi))
        e = np.array([b["e0"] for b in self.bounces if b.get("e0") is not None])
        e = e[(e > 0.3) & (e < 1.2)]  # a mis-paired bounce
        if not len(e):
            return float(np.clip(self.e0_prior, lo, hi))
        est = (PRIOR_N * self.e0_prior + len(e) * float(np.median(e))) / (PRIOR_N + len(e))
        return float(np.clip(est, lo, hi))

    def kz_at(self, vz: float = REF_VZ) -> float:
        return self.e0() - self.e_slope * vz

    def dz(self) -> float:
        if not self.learn_dz:
            return 0.0
        z = [b["p"][2] - BALL_R for b in self.bounces if b["p"][0] < 0.0][-DZ_WINDOW:]
        if len(z) < DZ_MIN_N:
            return 0.0
        return float(np.clip(np.median(z), -DZ_MAX_M, DZ_MAX_M))

    def report(self) -> dict:
        near = [b for b in self.bounces if b["p"][0] < 0.0]
        return {"bounces": len(self.bounces), "robot_half": len(near), "table_e0": round(self.e0(), 4),
                "kz_at_3ms": round(self.kz_at(), 3), "dz_cm": round(self.dz() * 100, 2),
                "e0_measured": sum(1 for b in self.bounces if b.get("e0") is not None),
                "kz_naive_p50": None if not self.bounces else round(float(np.median([b["kz"] for b in self.bounces])), 3)}


class LearnedBall:
    """A tracker whose sightings pass through a BounceLearner: each one feeds it (raw), comes out with the learned
    height correction taken off its z, and the predictor's BallParams (`prm`, set after the rally is built) gets the
    learned table_e0 whenever a bounce is found. Everything else (seen, proc_ms, the RenderedStereo's .tracker, ...)
    is the wrapped tracker's."""

    def __init__(self, inner, learner: Optional[BounceLearner] = None, prm=None):
        self.inner = inner
        self.learner = learner or BounceLearner()
        self.prm = prm
        if prm is not None:
            self.learner.e0_prior, self.learner.e_slope = float(prm.table_e0), float(prm.table_e_slope)

    def attach(self, prm) -> None:
        """The predictor's BallParams (rally.ball_prm): its table_e0 is the prior, and is written to in place."""
        self.prm = prm
        if prm is not None:
            self.learner.e0_prior, self.learner.e_slope = float(prm.table_e0), float(prm.table_e_slope)

    IDLE_S = 0.5  # no sighting this long: no ball in flight, the deferred restitution work may run

    def poll(self, now: float):
        from dataclasses import replace

        out = []
        for o in self.inner.poll(now):
            p = np.asarray(o.pos_table_m, float)
            self.learner.feed(float(o.stamp_s), p)
            self._last = now
            dz = self.learner.dz()
            out.append(replace(o, pos_table_m=p - np.array([0.0, 0.0, dz])) if dz else o)
        if not out and now - getattr(self, "_last", -1e9) > self.IDLE_S and self.prm is not None:
            if self.learner.process(self.prm):
                self.prm.table_e0 = self.learner.e0()
        return out

    @property
    def tracker(self):
        return getattr(self.inner, "tracker", self.inner)

    def __getattr__(self, name):
        return getattr(self.inner, name)
