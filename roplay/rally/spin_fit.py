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
# 12-18 (pp-detect4): ROPLAY_BALL_HONEST_COV=1 -- each frame weighed by its full 3x3 covariance (whitened residuals:
# stereo depth noise lies along the camera ray, ~10-30x the noise across it at 2-4 m), not by one isotropic
# sqrt(trace / 3). Off by default.


# a model-error floor (m) added to each frame's covariance when weighing it in full (the physics, blur and exposure
# offsets the camera noise does not describe). 12-18 sweep on the training runs (0, 0.5, 1, 2, 4 cm): none beat the
# isotropic weighting on the contact rows; 0 kept
MODEL_SIGMA_M = 0.0


# 12-22 (pp-predict): ROPLAY_BALL_SEGMENT=1 -- the fit's window starts at the ball's launch. The EKF's reversal check
# (x velocity changing sign) misses a serve: the toss is vertical, so the toss's falling frames and the served ball land
# in one window, and the spin fit bends the flight to explain both (real replays: absurd spin, the path bouncing twice
# or checking back, no paddle-plane crossing on 69 of 199 predictions made before the robot-side bounce). With it on,
# a fit whose residual ACROSS the camera ray (the stereo's precise directions: ~1.5 px, < 1 cm at 4 m; along the ray the
# depth noise is 0.2-0.8 m) exceeds SEG_M on any frame is redone from later starts; the earliest start that explains
# its frames within SEG_M is kept, and the frames before it are dropped for good. Off by default.
SEG_M = 0.05  # m: the largest across-ray residual a window may keep
SEG_STARTS = 4  # later starts tried per frame (each a cold fit)
SEG_NOISE_SCALE = 3.5  # the tracker's covariance (0.42 px of disparity) -> the measured ~1.5 px (ekf.REVERSE_K)
SEG_SIGMAS = 4.0  # a frame with no ray (an isotropic covariance: the twin's eye) may keep this many of its sigmas
# ROPLAY_BALL_SEGMENT keys: "1" the launch cut alone; "1,reverse" (or "reverse") also the noise-aware reversal (the EKF's
# two-frame reversal must beat SEG_NOISE_SCALE x the tracker's depth sigma; ekf.REVERSE_K). The twin (rally_eval, cap 2.0,
# 8 seeds x 12) lost returns with "reverse": an opponent's hit reverses a far ball mostly ALONG the camera ray, so the
# noise-aware test then waits for the 1 m jump rule (docs/research/pp_1222_pp-predict.md).


def segment_keys() -> set:
    import os

    v = os.environ.get("ROPLAY_BALL_SEGMENT", "")
    if v in ("", "0", "false"):
        return set()
    keys = {k.strip() for k in v.split(",") if k.strip()}
    return keys | {"1"} if "reverse" in keys else keys


def segment_on() -> bool:
    return "1" in segment_keys()


def ray_of(C: np.ndarray) -> np.ndarray:
    """The camera ray's direction for a stereo sighting: its covariance's largest axis (the tracker's depth sigma)."""
    w, v = np.linalg.eigh(0.5 * (C + C.T))
    return v[:, -1] if w[-1] > 2.0 * max(w[-2], 1e-12) else np.zeros(3)


def across_ray(d: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """|residual| with its component along each frame's ray taken out. d, rays (n, 3)."""
    return np.linalg.norm(d - np.sum(d * rays, axis=1, keepdims=True) * rays, axis=1)


def honest_cov_on() -> bool:
    import os

    return os.environ.get("ROPLAY_BALL_HONEST_COV", "") not in ("", "0", "false")


def _whiten(C: np.ndarray) -> np.ndarray:
    """W with W C W^T = I (W = L^-1, C = L L^T): residual r -> W r. C (..., 3, 3)."""
    C = np.asarray(C, float)
    C = 0.5 * (C + np.swapaxes(C, -1, -2)) + 1e-10 * np.eye(3)
    return np.linalg.inv(np.linalg.cholesky(C))


def _wres(w: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Weighted residuals: w (n,) per-frame 1/sigma or (n, 3, 3) whitening matrices; d (..., n, 3)."""
    if w.ndim == 1:
        return d * w[:, None]
    return np.einsum("nij,...nj->...ni", w, d)


@dataclass
class Fit:
    t0: float
    p0: np.ndarray
    v0: np.ndarray
    spin: np.ndarray  # rad/s, table frame
    rms: float  # residual RMS, m
    n: int


def _spin_basis(v: np.ndarray) -> np.ndarray:
    """(2, 3): topspin axis for a ball flying along v (z x v_h / |v_h|, = bp.topspin_axis written out:
    the same arithmetic without np.cross's overhead), and z (sidespin)."""
    vx, vy = float(v[0]), float(v[1])
    n = max(np.sqrt(vx * vx + vy * vy + 0.0), 1e-9)
    hx, hy = vx / n, vy / n
    return np.array([[0.0 - hy, hx, 0.0], [0.0, 0.0, 1.0]])


# --- spin priors -------------------------------------------------------------------------------
# DeepMind's amateur hits (CC-BY 4.0, roplay.rally.shot_data; 12k hits toward the robot): topspin
# grows with speed, top = -78 + 17.6 |v_h| rad/s (residual sigma 32; overall 37 +- 38), sidespin 0 +- 26.
# Least squares over data/pingpong/rallies.json (docs/research/ping_pong_overnight_1205/stage2_predictor.md).
DM_TOP = (-78.2, 17.6)  # intercept rad/s, slope rad/s per m/s of horizontal speed
DM_SIGMA = (40.0, 30.0)  # (top, side) rad/s: the residual spread plus a margin
DM_WIDE = (60.0, 60.0)  # "dm_wide": the same centre, room for a harder-spinning player than DeepMind's
RAMP_T = (0.15, 0.35)  # s of track: the prior is at its early width until the first, its full width from the second
RAMP_EARLY = 0.5  # early width as a share of the full width


def prior_for(kind: str, ts: np.ndarray, zs: np.ndarray, spin_sigma: float, spin_mean: Optional[np.ndarray]):
    """(mean (2,), sigma) of the spin prior for a track (times ts, positions zs). kind:
    "flat": spin_mean (or zero), spin_sigma -- the original behaviour;
    "ramp": as flat, but narrower early in the track (RAMP_EARLY x until RAMP_T[0] s, full by RAMP_T[1]);
    "dm": centred on DeepMind's amateur spin at the track's horizontal speed (DM_TOP / DM_SIGMA);
    "dm_ramp": dm, widened to `spin_sigma` as the track grows (the data is a prior, not a rule)."""
    mean = np.zeros(2) if spin_mean is None else np.asarray(spin_mean, float)
    if kind == "flat":
        return mean, spin_sigma
    T = float(ts[-1] - ts[0])
    ramp = float(np.clip((T - RAMP_T[0]) / (RAMP_T[1] - RAMP_T[0]), 0.0, 1.0))
    if kind == "ramp":
        return mean, spin_sigma * (RAMP_EARLY + (1 - RAMP_EARLY) * ramp)
    if kind in ("dm", "dm_ramp", "dm_wide") or kind.startswith("lin:"):
        k = min(len(ts), 6)  # horizontal speed from the first frames (a line: drag is small over 0.2 s)
        A = np.column_stack([np.ones(k), ts[:k] - ts[0]])
        vh = np.linalg.lstsq(A, zs[:k, :2], rcond=None)[0][1] if k >= 2 else np.zeros(2)
        sp = float(np.hypot(*vh))
        if kind.startswith("lin:"):  # 12-22 (pp-predict): "lin:a,b,s_top,s_side", fitted to the robot's own flights
            a, b, st, ss = (float(v) for v in kind[4:].split(","))  # (roplay.rally.flight_prior.RealPrior)
            return np.array([np.clip(a + b * sp, -60.0, 120.0), 0.0]), np.array([st, ss])
        m = np.array([np.clip(DM_TOP[0] + DM_TOP[1] * sp, -60.0, 120.0), 0.0])
        s = np.array(DM_SIGMA if kind != "dm_wide" else DM_WIDE, float)
        if kind == "dm_ramp":
            s = s + (np.maximum(s, spin_sigma) - s) * ramp
        return m, s
    raise ValueError(f"unknown spin prior {kind!r}")


def fit_track(ts: np.ndarray, zs: np.ndarray, sig: np.ndarray, prm: bp.BallParams, spin_sigma: float = SPIN_SIGMA,
              iters: int = 6, x0: Optional[np.ndarray] = None, staged: bool = True,
              spin_mean: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """Levenberg-Marquardt fit of x = [p0 (3), v0 (3), s_top, s_side] at ts[0] to positions zs (n, 3) with
    per-frame sigma sig (n,) -- or (n, 3, 3) covariances (ROPLAY_BALL_HONEST_COV). Returns (x, rms in m). The bounce
    makes the cost kinked in the bounce time,
    so a cold start fits the first frames, then more (staged), each from the last answer. spin_mean:
    the prior's centre (s_top, s_side) rad/s -- zero unless the game says what's coming (an attack).
    spin_sigma: the prior's width, one number or (top, side)."""
    mean = np.zeros(2) if spin_mean is None else np.asarray(spin_mean, float)
    ts = np.asarray(ts, float) - float(ts[0])
    zs = np.asarray(zs, float)
    sig = np.asarray(sig, float)
    if np.ndim(spin_sigma):
        spin_sigma = np.asarray(spin_sigma, float).reshape(2)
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
    w = 1.0 / sig if sig.ndim == 1 else _whiten(sig)
    eps = np.array([1e-4] * 3 + [1e-3] * 3 + [1.0, 1.0])

    def cost_of(P0, xx):
        return float(np.sum(_wres(w, P0 - zs) ** 2) + np.sum(((xx[6:8] - mean) / spin_sigma) ** 2))

    lam = 1e-3
    for _ in range(iters):
        X = np.repeat(x[None], 9, 0)
        X[1:] += np.diag(eps)
        P = _positions(X, ts, prm)  # (9, n, 3)
        cost = cost_of(P[0], x)
        r = np.concatenate([_wres(w, P[0] - zs).ravel(), (x[6:8] - mean) / spin_sigma])
        J = np.vstack([_wres(w, P[1:] - P[0]).reshape(8, -1).T / eps,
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
                 spin_mean: Optional[Tuple[float, float]] = None, prior: str = "flat",
                 warm_iters: int = WARM_ITERS, aniso: Optional[bool] = None, segment: Optional[bool] = None,
                 reverse_noise: Optional[bool] = None):
        """aniso: weigh each frame by its full covariance (None: ROPLAY_BALL_HONEST_COV). spin_mean: the spin
        prior's centre (topspin, sidespin) rad/s; None = zero (no game knowledge).
        prior: how the prior moves with the track (`prior_for`: "flat" = fixed, the original; "ramp",
        "dm", "dm_ramp"). warm_iters: LM iterations per new frame from the last fit."""
        super().__init__()
        self.prm = prm or bp.BallParams()
        self.spin_sigma = spin_sigma
        self.spin_mean = None if spin_mean is None else np.asarray(spin_mean, float)
        self.prior, self.warm_iters = prior, warm_iters
        self.aniso = honest_cov_on() if aniso is None else bool(aniso)
        self.segment = segment_on() if segment is None else bool(segment)
        rv = "reverse" in segment_keys() if reverse_noise is None else bool(reverse_noise)
        self.noise_scale = SEG_NOISE_SCALE if rv else None  # ekf.REVERSE_K: reversals beat the depth noise
        self.rays: List[np.ndarray] = []
        self.seg_cuts = getattr(self, "seg_cuts", 0)
        self.obs: List[Tuple[float, np.ndarray, float]] = []
        self._fit: Optional[Fit] = None
        self._fit_n = -1

    def reset(self) -> None:
        prm, ss, sm, pr, wi, an = self.prm, self.spin_sigma, self.spin_mean, self.prior, self.warm_iters, self.aniso
        sg, rv = self.segment, self.noise_scale is not None
        super().reset()
        self.__init__(prm, ss, sm, pr, wi, an, sg, rv)

    def update(self, obs) -> None:
        n_before = self.n_updates
        live_before = self.live
        super().update(obs)
        if not live_before or self.n_updates <= 1 or self.n_updates < n_before:  # new track / reversal / reset
            self.obs, self.rays = [], []
            self._fit, self._fit_n = None, -1
        if self.t is not None and abs(self.t - obs.stamp_s) < 1e-9:
            C = np.asarray(obs.cov_m2, float)
            self.obs.append((float(obs.stamp_s), np.asarray(obs.pos_table_m, float),
                             C + MODEL_SIGMA_M ** 2 * np.eye(3) if self.aniso else float(np.sqrt(np.trace(C) / 3))))
            self.obs = self.obs[-MAX_OBS:]
            if self.segment:
                self.rays = (self.rays + [ray_of(C)])[-MAX_OBS:]

    @property
    def fit(self) -> Optional[Fit]:
        if len(self.obs) < MIN_OBS:
            return None
        key = (len(self.obs), self.obs[-1][0])  # the count alone stops changing once the window is full
        if self._fit_n != key:
            ts = np.array([o[0] for o in self.obs])
            zs = np.array([o[1] for o in self.obs])
            sg = np.array([o[2] for o in self.obs])
            x0 = None
            if self._fit is not None:  # warm start from the last fit, moved to the new first frame
                p, v, _, _ = self._fly(self._fit, ts[0])
                x0 = np.concatenate([p, v, self._fit_s])
            mean, sigma = prior_for(self.prior, ts, zs, self.spin_sigma, self.spin_mean)
            x, rms = fit_track(ts, zs, sg, self.prm, sigma, x0=x0, iters=6 if x0 is None else self.warm_iters,
                               spin_mean=mean)
            if self.segment and len(self.rays) == len(ts):
                cut = self._segment(ts, zs, sg, x)
                if cut is not None:
                    s0, x, rms = cut
                    self.obs, self.rays = self.obs[s0:], self.rays[s0:]
                    self.seg_cuts += 1
                    ts = ts[s0:]
                    key = (len(self.obs), self.obs[-1][0])
            spin = x[6:8] @ _spin_basis(x[3:6])
            self._fit, self._fit_s, self._fit_n = Fit(float(ts[0]), x[:3], x[3:6], spin, rms, len(ts)), x[6:8], key
        return self._fit

    def _segment(self, ts, zs, sg, x):
        """(start, x, rms) of a later window start that explains its frames across the ray within SEG_M, when the
        whole window does not (ROPLAY_BALL_SEGMENT); None to keep the window."""
        rays = np.array(self.rays)
        # per-frame allowance: SEG_M across a known ray; else (no ray) SEG_SIGMAS of the frame's own sigma, at least SEG_M
        thr = np.where(np.abs(rays).sum(1) > 0, SEG_M, np.maximum(SEG_M, SEG_SIGMAS * (sg if sg.ndim == 1 else 0.0)))
        t0 = float(ts[0])
        e_all = (across_ray(_positions(x[None], ts - t0, self.prm)[0] - zs, rays) / thr).max()
        if e_all <= 1.0:
            return None
        n = len(ts)
        starts = sorted({int(s) for s in np.linspace(1, n - MIN_OBS, SEG_STARTS).round()} - {0})
        best = None
        for s0 in starts:
            if n - s0 < MIN_OBS:
                continue
            mean, sigma = prior_for(self.prior, ts[s0:], zs[s0:], self.spin_sigma, self.spin_mean)
            xs, rms = fit_track(ts[s0:], zs[s0:], sg[s0:], self.prm, sigma, spin_mean=mean)
            e = (across_ray(_positions(xs[None], ts[s0:] - ts[s0], self.prm)[0] - zs[s0:], rays[s0:]) / thr[s0:]).max()
            if best is None or e < best[3]:
                best = (s0, xs, rms, e)
            if e <= 1.0:
                break
        return None if best is None or best[3] > 0.5 * e_all else best[:3]

    # --- run 7 (12-08): how sure the prediction is ----------------------------------------------------
    SPREAD_SAMPLES = 24

    def _samples(self):
        """(K, 8) parameter samples [p0, v0, s_top, s_side] at the fit's t0 from the fit's Gauss-Newton covariance
        (frame sigmas + the spin prior), inflated by the reduced chi^2 when the residuals are larger than the frame
        sigmas say (model error). Deterministic (fixed seed). None before the fit."""
        f = self.fit
        if f is None:
            return None
        if getattr(self, "_samp_key", None) == self._fit_n:
            return self._samp
        ts = np.array([o[0] for o in self.obs]) - f.t0
        zs = np.array([o[1] for o in self.obs])
        sg = np.array([o[2] for o in self.obs])
        x = np.concatenate([f.p0, f.v0, self._fit_s])
        _, sigma = prior_for(self.prior, ts + f.t0, zs, self.spin_sigma, self.spin_mean)
        sigma = np.broadcast_to(np.asarray(sigma, float), (2,))
        eps = np.array([1e-4] * 3 + [1e-3] * 3 + [1.0, 1.0])
        X = np.repeat(x[None], 9, 0)
        X[1:] += np.diag(eps)
        P = _positions(X, ts, self.prm)
        w = 1.0 / sg if sg.ndim == 1 else _whiten(sg)
        J = np.vstack([_wres(w, P[1:] - P[0]).reshape(8, -1).T / eps,
                       np.hstack([np.zeros((2, 6)), np.diag(1.0 / sigma)])])
        H = J.T @ J
        dof = max(1, 3 * len(ts) - 8)
        chi2 = float(np.sum(_wres(w, P[0] - zs) ** 2)) / dof
        try:
            C = np.linalg.inv(H + 1e-9 * np.eye(8)) * max(1.0, chi2)
            L = np.linalg.cholesky(0.5 * (C + C.T) + 1e-12 * np.eye(8))
        except np.linalg.LinAlgError:
            return None
        rng = np.random.default_rng(20261208)
        self._samp = x[None] + (L @ rng.standard_normal((8, self.SPREAD_SAMPLES))).T
        self._samp_key = self._fit_n
        return self._samp

    def spread_at(self, times) -> Optional[np.ndarray]:
        """(len(times), 3, 3): the predicted ball position's covariance at absolute times (sorted, >= the fit's t0),
        from the fit's parameter spread flown through the predictor's physics (bounce included). None before the fit."""
        S = self._samples()
        if S is None:
            return None
        f = self.fit
        t = np.asarray(times, float) - f.t0
        W = np.array([s[6:8] @ _spin_basis(s[3:6]) for s in S])
        Pk = bp.fly_batch(S[:, :3], S[:, 3:6], W, np.maximum(t, 0.0), self.prm, dt=0.002)  # (K, m, 3)
        d = Pk - Pk.mean(0, keepdims=True)
        return np.einsum("kmi,kmj->mij", d, d) / max(1, len(S) - 1)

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
