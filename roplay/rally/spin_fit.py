"""Spin-aware ball prediction: a batch least-squares fit of the whole track since the last hit through
roplay.rally.ball_physics (drag, Magnus, spin-aware table bounce), estimating the spin from the curve.

The 6-state EKF (roplay.rally.ekf) knows no spin and a fixed bounce (Kz, Kxy); a topspin ball dips
and kicks long, backspin floats and checks. Spin is seen only through its Magnus pull (w x v), so the
fit estimates the two observable parts: topspin / backspin about the axis z x v_h, and sidespin about
z (spin about the flight direction bends nothing). A Gaussian prior (`spin_sigma`) keeps a short
track's spin small. Tübingen (Tebbe et al., ICRA 2020, arXiv 1905.07967) found this Magnus fit the
most accurate of their three spin estimators.

    ekf = SpinAwareEKF(prm)          # a BallEKF: same update / reset / reversal logic
    ekf.update(obs) ...
    ekf.path(1.2)                    # (ts, ps, vs, bounces) from ekf.t, through the fitted spin
    ekf.spin                         # rad/s, table frame (None until fitted)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.ekf import BallEKF

MIN_OBS = 4  # frames before the fit replaces the EKF's path
MAX_OBS = 30  # the most recent frames used (1 s at 30 Hz)
SPIN_SIGMA = 120.0  # rad/s prior (casual rallies: 10-30 rev/s; DeepMind's amateur data: median ~55 rad/s)
FIT_DT = 0.004  # integration step in the fit (s)
WARM_ITERS = 2  # LM iterations per new frame from the last fit (cold start: staged, 6 a stage)


@dataclass
class Fit:
    t0: float
    p0: np.ndarray
    v0: np.ndarray
    spin: np.ndarray  # rad/s, table frame
    rms: float  # residual RMS, m
    n: int


def _spin_basis(v: np.ndarray) -> np.ndarray:
    """(2, 3): topspin axis for a ball flying along v, and z (sidespin)."""
    return np.array([bp.topspin_axis(v), [0.0, 0.0, 1.0]])


def fit_track(ts: np.ndarray, zs: np.ndarray, sig: np.ndarray, prm: bp.BallParams, spin_sigma: float = SPIN_SIGMA,
              iters: int = 6, x0: Optional[np.ndarray] = None, staged: bool = True,
              spin_mean: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Levenberg-Marquardt fit of x = [p0 (3), v0 (3), s_top, s_side] at ts[0] to positions zs (n, 3) with
    per-frame sigma sig (n,). Returns (x, rms in m). The bounce makes the cost kinked in the bounce time,
    so a cold start fits the first frames, then more (staged), each from the last answer. spin_mean:
    the prior's centre (s_top, s_side) rad/s -- zero unless the game says what's coming (an attack)."""
    mean = np.zeros(2) if spin_mean is None else np.asarray(spin_mean, float)
    ts = np.asarray(ts, float) - float(ts[0])
    zs = np.asarray(zs, float)
    sig = np.asarray(sig, float)
    n = len(ts)
    if x0 is None:
        k = min(n, 6)  # a parabola through the first frames (no bounce yet, usually)
        A = np.column_stack([np.ones(k), ts[:k]])
        coef = np.linalg.lstsq(A, zs[:k] + 0.5 * bp.G * np.outer(ts[:k] ** 2, [0, 0, 1]), rcond=None)[0]
        x = np.concatenate([coef[0], coef[1], mean])
        stages = sorted({m for m in (6, 10, 15, 22) if m < n} | {n}) if staged else [n]
    else:
        x = np.array(x0, float)
        stages = [n]
    for m in stages:
        x = _lm(x, ts[:m], zs[:m], sig[:m], prm, spin_sigma, iters, mean)
    return x, _rms(x, ts, zs, prm)


def _positions(X: np.ndarray, ts: np.ndarray, prm: bp.BallParams) -> np.ndarray:
    W = np.array([x[6:8] @ _spin_basis(x[3:6]) for x in X])
    return bp.fly_batch(X[:, :3], X[:, 3:6], W, ts, prm, dt=FIT_DT)


def _rms(x, ts, zs, prm) -> float:
    return float(np.sqrt(np.mean((_positions(x[None], ts, prm)[0] - zs) ** 2)))


def _lm(x, ts, zs, sig, prm, spin_sigma, iters, mean=np.zeros(2)):
    w_obs = 1.0 / sig[:, None]
    eps = np.array([1e-4] * 3 + [1e-3] * 3 + [1.0, 1.0])

    def cost_of(P0, xx):
        return float(np.sum(((P0 - zs) * w_obs) ** 2) + np.sum(((xx[6:8] - mean) / spin_sigma) ** 2))

    lam = 1e-3
    for _ in range(iters):
        X = np.repeat(x[None], 9, 0)
        X[1:] += np.diag(eps)
        P = _positions(X, ts, prm)  # (9, n, 3)
        cost = cost_of(P[0], x)
        r = np.concatenate([((P[0] - zs) * w_obs).ravel(), (x[6:8] - mean) / spin_sigma])
        J = np.vstack([((P[1:] - P[0]) * w_obs[None]).reshape(8, -1).T / eps,
                       np.hstack([np.zeros((2, 6)), np.eye(2) / spin_sigma])])
        H, g = J.T @ J, J.T @ r
        for _ in range(6):
            dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            xn = x + dx
            if cost_of(_positions(xn[None], ts, prm)[0], xn) < cost:
                x, lam = xn, max(lam / 3, 1e-6)
                break
            lam *= 10
        else:
            break
        if np.abs(dx[:6]).max() < 1e-5 and np.abs(dx[6:]).max() < 0.5:
            break
    return x


class SpinAwareEKF(BallEKF):
    """BallEKF whose prediction (`path`, `state_at`) comes from a spin-aware fit of the track since the
    last reset / reversal, once MIN_OBS frames are in. The filter itself still runs (its velocity sigma
    gates planning; its reset / reversal logic segments tracks)."""

    def __init__(self, prm: Optional[bp.BallParams] = None, spin_sigma: float = SPIN_SIGMA,
                 spin_mean: Optional[Tuple[float, float]] = None):
        """spin_mean: the spin prior's centre (topspin, sidespin) rad/s; None = zero (no game knowledge)."""
        super().__init__()
        self.prm = prm or bp.BallParams()
        self.spin_sigma = spin_sigma
        self.spin_mean = None if spin_mean is None else np.asarray(spin_mean, float)
        self.obs: List[Tuple[float, np.ndarray, float]] = []
        self._fit: Optional[Fit] = None
        self._fit_n = -1

    def reset(self) -> None:
        prm, ss, sm = self.prm, self.spin_sigma, self.spin_mean
        super().reset()
        self.__init__(prm, ss, sm)

    def update(self, obs) -> None:
        n_before = self.n_updates
        live_before = self.live
        super().update(obs)
        if not live_before or self.n_updates <= 1 or self.n_updates < n_before:  # new track / reversal / reset
            self.obs = []
            self._fit, self._fit_n = None, -1
        if self.t is not None and abs(self.t - obs.stamp_s) < 1e-9:
            self.obs.append((float(obs.stamp_s), np.asarray(obs.pos_table_m, float),
                             float(np.sqrt(np.trace(np.asarray(obs.cov_m2, float)) / 3))))
            self.obs = self.obs[-MAX_OBS:]

    @property
    def fit(self) -> Optional[Fit]:
        if len(self.obs) < MIN_OBS:
            return None
        if self._fit_n != len(self.obs):
            ts = np.array([o[0] for o in self.obs])
            zs = np.array([o[1] for o in self.obs])
            sg = np.array([o[2] for o in self.obs])
            x0 = None
            if self._fit is not None:  # warm start from the last fit, moved to the new first frame
                p, v, _, _ = self._fly(self._fit, ts[0])
                x0 = np.concatenate([p, v, self._fit_s])
            x, rms = fit_track(ts, zs, sg, self.prm, self.spin_sigma, x0=x0, iters=6 if x0 is None else WARM_ITERS,
                               spin_mean=self.spin_mean)
            spin = x[6:8] @ _spin_basis(x[3:6])
            self._fit, self._fit_s, self._fit_n = Fit(float(ts[0]), x[:3], x[3:6], spin, rms, len(ts)), x[6:8], len(self.obs)
        return self._fit

    @property
    def spin(self) -> Optional[np.ndarray]:
        f = self.fit
        return None if f is None else f.spin

    def _fly(self, f: Fit, t: float):
        """Fitted (p, v, w, bounces since t0) at time t (>= f.t0)."""
        ts, ps, vs, ws, b = bp.fly(f.p0, f.v0, f.spin, max(0.0, t - f.t0), self.prm, dt=0.002, max_bounces=3)
        return ps[-1], vs[-1], ws[-1], len(b)

    def state_at(self, t: float):
        f = self.fit
        if f is None:
            return super().state_at(t)
        p, v, _, _ = self._fly(f, t)
        return p, v

    def path(self, horizon: float):
        """(times from self.t, positions, velocities, bounce indices) -- the EKF's contract."""
        f = self.fit
        if f is None:
            return super().path(horizon)
        p, v, w, nb = self._fly(f, self.t)
        ts, ps, vs, ws, b = bp.fly(p, v, w, horizon, self.prm, dt=0.002, max_bounces=2)
        self.path_spin = ws
        return ts, ps, vs, b
