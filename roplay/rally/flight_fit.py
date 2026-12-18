"""The ball's depth from its flight (12-18, pp-detect3): a short fixed-lag fit of one ballistic flight to the raw
pixels of both head cameras, so gravity -- not only the 6 cm baseline -- sets how far away the ball is.

Why (docs/research/pp_detect_truth.md, pp-detect3): the head stereo's per-frame depth is biased by range on the 12-16
recordings, and a ball's own flight shows it without any truth label: the live tracker's raw 3D sightings, fitted per
flight with a free constant acceleration, fall at 11.6 m/s^2 at 0.6-1.5 m and 7.4 m/s^2 beyond 3.5 m (median over 64
flights; a ball falls at ~9.8). The live pixels themselves agree with SAM's ball centres to < 0.5 px of disparity: it is
the pixels -> metres step (lens model / mounts) that is off, by up to ~5-9 px of disparity at the ends of the range.
The image-plane drop of a ball under gravity is f g t^2 / (2 z): with ~1 px image noise, 10 frames (0.33 s, a 0.5 m
drop) pin z to a few per cent at any range, where disparity noise alone gives ~+-0.5 m at 3.5 m.

FlightFit.update(stamp, uvl, uvr, ...) per sighting: the sightings of the current flight (since the track started, a
gap, or a jump the flight can't explain -- a hit) fitted as one flight: gravity + quadratic drag (roplay.rally.ballistics,
the planner's own model) + the table bounce (KZ, KXY), state (p, v) at the window's start, Gauss-Newton on the pixel
residuals of both views (Huber), the right view's horizontal residual (the disparity) weighed less than the image
position. Out: the fitted ball at this sighting and its covariance -- what the planner's BallEKF then takes in place
of the raw triangulation. Fewer than MIN_FRAMES sightings: None (the raw fix goes out).

StereoTracker(detect2={"flight_fit": True}) / ROPLAY_BALL_DETECT2="1,flight_fit" (opt-in). numba when there (the
tracker's colour kernels need it already); a NumPy reference otherwise.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from roplay.rally.ballistics import BALL_R, DRAG_K, G, KXY, KZ, TABLE_X, TABLE_Y
from roplay.rally.ekf import BallEKF

MIN_FRAMES = 4  # sightings before the fit replaces the raw fix (fewer: gravity says little about depth)
MAX_FRAMES = 24  # the window (0.8 s at 30 Hz): older sightings drop out
SIG_PX = 1.0  # px: the image position (left u, v; right v)
SIG_DISP_PX = 2.0  # px: the right view's u (the disparity): its bias is the problem (module doc)
HUBER_PX = 2.0  # px (in sigma units x SIG): beyond this a residual counts linearly
GATE_PX = 25.0  # px: the newest sighting this far off the flight fitted to the rest is a new flight (a hit, a bounce
# off something, another ball): the window restarts from it
RMS_MAX_PX = 3.0  # px: a window fitted worse than this is not one flight (FlightFit.update splits it)
STEP_S = 0.002
ITERS_COLD, ITERS_WARM = 8, 3
COV_INFLATE = 4.0  # the fit's position covariance x this, floor COV_FLOOR_M (the planner's filter takes each output as
# an independent fix; consecutive outputs share most of their window)
COV_FLOOR_M = 0.01


def _proj_np(P, Tinv, K, D):
    """Table points (n, 3) -> pixels (n, 2) through per-point camera poses Tinv (n, 4, 4) and the 8-term lens."""
    pc = np.einsum("nij,nj->ni", Tinv[:, :3, :3], P) + Tinv[:, :3, 3]
    z = np.maximum(pc[:, 2], 1e-3)
    x, y = pc[:, 0] / z, pc[:, 1] / z
    k1, k2, p1, p2, k3, k4, k5, k6 = D
    r2 = x * x + y * y
    rad = (1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3) / (1 + k4 * r2 + k5 * r2 * r2 + k6 * r2 ** 3)
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([K[0] * xd + K[2], K[1] * yd + K[3]], 1)


_JIT = None


def _jit():
    """The fit's inner loops compiled (numba), or False."""
    global _JIT
    if _JIT is None:
        try:
            import os

            if os.environ.get("ROPLAY_NO_JIT"):
                raise ImportError
            from numba import njit

            _JIT = njit(cache=True, nogil=True)(_sim_core)
        except Exception:  # noqa: BLE001 -- no numba: NumPy
            _JIT = False
    return _JIT


def _sim_core(x, ts, drag_k, g, kz, kxy, tx, ty, r, step):
    """Positions at times ts (>= 0, any order) of a ball at state x = (p, v) at t = 0: gravity + quadratic drag, the
    table bounce (semi-implicit Euler at `step`, as roplay.rally.ballistics.step). Plain loops: numba compiles it."""
    n = ts.shape[0]
    order = np.argsort(ts)
    out = np.empty((n, 3))
    p0, p1, p2 = x[0], x[1], x[2]
    v0, v1, v2 = x[3], x[4], x[5]
    t = 0.0
    for jj in range(n):
        j = order[jj]
        while t + step <= ts[j]:
            sp = math.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
            v0 = v0 - step * drag_k * sp * v0
            v1 = v1 - step * drag_k * sp * v1
            v2 = v2 - step * (drag_k * sp * v2 + g)
            p0 += step * v0
            p1 += step * v1
            p2 += step * v2
            if p2 < r and v2 < 0 and abs(p0) <= tx and abs(p1) <= ty:
                p2 = r
                v0 *= kxy
                v1 *= kxy
                v2 = -v2 * kz
            t += step
        dt = ts[j] - t
        out[j, 0] = p0 + dt * v0
        out[j, 1] = p1 + dt * v1
        out[j, 2] = p2 + dt * v2
    return out


def simulate(x: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """The ball at times ts (s after the state's time, >= 0) from x = (p, v): the planner's flight model."""
    f = _jit() or _sim_core
    return f(np.asarray(x, float), np.asarray(ts, float), DRAG_K, G, KZ, KXY, TABLE_X, TABLE_Y, BALL_R, STEP_S)


class FlightFit:
    """One ballistic flight fitted to the sightings' pixels (module doc). update() per sighting."""

    def __init__(self, rig, sig_px: float = SIG_PX, sig_disp_px: float = SIG_DISP_PX, min_frames: int = MIN_FRAMES,
                 max_frames: int = MAX_FRAMES, gate_px: float = GATE_PX, rms_max: float = None,
                 cov_inflate: float = COV_INFLATE, cov_floor_m: float = COV_FLOOR_M):
        self.rms_max = RMS_MAX_PX if rms_max is None else float(rms_max)
        self.cov_inflate, self.cov_floor = float(cov_inflate), float(cov_floor_m)
        self.rig = rig
        self.K = [np.array([c.fx, c.fy, c.cx, c.cy]) for c in (rig.left, rig.right)]
        self.D = [np.asarray(c.dist, float)[:8] if len(c.dist) >= 8 else np.pad(np.asarray(c.dist, float), (0, 8 - len(c.dist)))
                  for c in (rig.left, rig.right)]
        self.w = np.array([1 / sig_px, 1 / sig_px, 1 / sig_disp_px, 1 / sig_px])
        self.min_frames, self.max_frames, self.gate = min_frames, max_frames, gate_px
        self.win: List[tuple] = []  # (stamp, uL, vL, uR, vR, Tinv_left, Tinv_right, p_raw_table, sync_s)
        self.x: Optional[np.ndarray] = None  # the last fit: state at win[0]'s stamp
        self.rms = None
        self.fits = self.restarts = 0

    def reset(self) -> None:
        self.win, self.x = [], None

    # --- the fit -----------------------------------------------------------------------------
    def _arrays(self, win):
        t0 = min(min(w[0], w[0] + w[8]) for w in win)
        tl = np.array([w[0] - t0 for w in win])
        tr = np.array([w[0] + w[8] - t0 for w in win])
        ts = np.concatenate([tl, tr])
        Ti = np.concatenate([np.stack([w[5] for w in win]), np.stack([w[6] for w in win])])
        obs = np.array([[w[1], w[2], w[3], w[4]] for w in win])
        return t0, ts, Ti, obs

    def _resid(self, x, ts, Ti, obs):
        n = len(obs)
        P = simulate(x, ts)
        ul = _proj_np(P[:n], Ti[:n], self.K[0], self.D[0])
        ur = _proj_np(P[n:], Ti[n:], self.K[1], self.D[1])
        e = np.concatenate([ul - obs[:, :2], ur - obs[:, 2:]], 1) * self.w  # (n, 4) in sigma units
        return e

    def _solve(self, x, ts, Ti, obs, iters):
        lam = 1e-3
        eps = np.array([1e-4] * 3 + [1e-3] * 3)
        for _ in range(iters):
            e = self._resid(x, ts, Ti, obs).ravel()
            a = np.abs(e)
            wh = np.where(a <= HUBER_PX, 1.0, HUBER_PX / np.maximum(a, 1e-9))  # Huber (IRLS)
            J = np.empty((len(e), 6))
            for k in range(6):
                dx = np.zeros(6)
                dx[k] = eps[k]
                J[:, k] = (self._resid(x + dx, ts, Ti, obs).ravel() - e) / eps[k]
            JW = J * wh[:, None]
            H = JW.T @ J
            gvec = JW.T @ e
            try:
                step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), gvec)
            except np.linalg.LinAlgError:
                break
            x = x + step
            if np.abs(step[:3]).max() < 1e-4 and np.abs(step[3:]).max() < 1e-3:
                break
        e = self._resid(x, ts, Ti, obs)
        a = np.abs(e.ravel())
        wh = np.where(a <= HUBER_PX, 1.0, HUBER_PX / np.maximum(a, 1e-9))
        J = np.empty((e.size, 6))
        for k in range(6):
            dx = np.zeros(6)
            dx[k] = eps[k]
            J[:, k] = (self._resid(x + dx, ts, Ti, obs).ravel() - e.ravel()) / eps[k]
        H = (J * wh[:, None]).T @ J
        return x, H, e

    def _init(self, win, t0):
        """A first state from the raw fixes: least-squares p + v t - g t^2/2 (no drag)."""
        t = np.array([w[0] - t0 for w in win])
        P = np.stack([w[7] for w in win])
        A = np.stack([np.ones_like(t), t], 1)
        Pg = P + 0.5 * np.outer(t * t, [0.0, 0.0, G])
        c, *_ = np.linalg.lstsq(A, Pg, rcond=None)
        return np.concatenate([c[0], c[1]])

    def update(self, stamp: float, uvl, uvr, T_cam_table: np.ndarray, p_raw: np.ndarray, reset: bool,
               sync_s: float = 0.0) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """One sighting: left / right pixels (full res; the right as found -- its exposure is sync_s after the left's),
        the left camera's pose in the table frame, the raw triangulated fix (table), reset: a new track. -> (position,
        velocity, covariance) in the table frame at `stamp`, or None (too few sightings: use the raw fix)."""
        if reset or (self.win and not 0.0 < stamp - self.win[-1][0] <= 0.12):
            self.reset()
        Tl = np.linalg.inv(np.asarray(T_cam_table, float))
        Tr = np.linalg.inv(np.asarray(T_cam_table, float) @ self.rig.T_lr)
        self.win.append((float(stamp), float(uvl[0]), float(uvl[1]), float(uvr[0]), float(uvr[1]), Tl, Tr,
                         np.asarray(p_raw, float), float(sync_s)))
        prev_t0 = None
        if len(self.win) > self.max_frames:
            prev_t0 = min(self.win[0][0], self.win[0][0] + self.win[0][8])
            self.win = self.win[-self.max_frames:]
        if len(self.win) < self.min_frames:
            self.x = None
            return None
        t0, ts, Ti, obs = self._arrays(self.win)
        if self.x is not None and self._x_t0 is not None:
            # warm: the last fit carried to this window's start (or kept, same start)
            x0 = self.x if abs(self._x_t0 - t0) < 1e-9 else np.concatenate(_carry(self.x, t0 - self._x_t0))
            iters = ITERS_WARM
        else:
            x0, iters = self._init(self.win, t0), ITERS_COLD
        # the newest sighting against the flight fitted to the rest (warm start only: a hit / another ball)
        if self.x is not None:
            e_new = self._resid(x0, ts, Ti, obs)[-1] / self.w
            if float(np.hypot(e_new[0], e_new[1])) > self.gate:
                self.restarts += 1
                self.win = self.win[-1:]
                self.x = None
                return None
        x, H, e = self._solve(x0, ts, Ti, obs, iters)
        self.fits += 1
        self.rms = float(np.sqrt(np.mean(np.minimum(np.abs(e / self.w), 50.0) ** 2)))
        while self.rms > self.rms_max:
            # not one flight (an event inside the window the gate missed: a hit, a bounce off the paddle / a hand):
            # the older half dropped, refitted cold; too few left -> the raw fix, a new window
            self.restarts += 1
            keep = len(self.win) // 2
            if keep < self.min_frames:
                self.win = self.win[-max(1, keep):]
                self.x = None
                return None
            self.win = self.win[-keep:]
            t0, ts, Ti, obs = self._arrays(self.win)
            x, H, e = self._solve(self._init(self.win, t0), ts, Ti, obs, ITERS_COLD)
            self.rms = float(np.sqrt(np.mean(np.minimum(np.abs(e / self.w), 50.0) ** 2)))
        self.x, self._x_t0 = x, t0
        t_now = stamp - t0
        p, v = _carry(x, t_now)
        try:
            Ci = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        # the state's covariance carried to now through the flight model's Jacobian, inflated, the position floored
        Jc = np.empty((6, 6))
        for k in range(6):
            dx = np.zeros(6)
            dx[k] = 1e-4 if k < 3 else 1e-3
            pk, vk = _carry(x + dx, t_now)
            Jc[:, k] = (np.concatenate([pk, vk]) - np.concatenate([p, v])) / dx[k]
        C6 = Jc @ Ci @ Jc.T * self.cov_inflate
        C6[:3, :3] += np.eye(3) * self.cov_floor ** 2
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(C6)):
            return None
        self.last_cov6 = C6
        return p, v, C6[:3, :3]

    _x_t0: Optional[float] = None
    last_cov6: Optional[np.ndarray] = None


class FlightFitPoints(FlightFit):
    """FlightFit on triangulated fixes and their covariances instead of pixels (the planner's side: BallObservations
    carry no pixels). Each fix's residual is whitened by its covariance, so with an honest stereo covariance (depth
    sigma z^2 / (f B) x the disparity noise along the ray, z / f x the image noise across it: StereoTracker's opt-in
    obs_cov) it is the pixel fit to first order. Residuals, gate and rms in sigma units."""

    def __init__(self, min_frames: int = MIN_FRAMES, max_frames: int = MAX_FRAMES, gate_sigma: float = 8.0,
                 rms_max: float = RMS_MAX_PX, cov_inflate: float = COV_INFLATE, cov_floor_m: float = COV_FLOOR_M):
        self.rms_max, self.cov_inflate, self.cov_floor = float(rms_max), float(cov_inflate), float(cov_floor_m)
        self.w = np.ones(3)
        self.min_frames, self.max_frames, self.gate = min_frames, max_frames, gate_sigma
        self.win, self.x, self.rms = [], None, None
        self.fits = self.restarts = 0

    def _arrays(self, win):
        t0 = win[0][0]
        return t0, np.array([w[0] - t0 for w in win]), np.stack([w[2] for w in win]), np.stack([w[1] for w in win])

    def _resid(self, x, ts, Wh, obs):
        P = simulate(x, ts)
        return np.einsum("nij,nj->ni", Wh, P - obs)  # (n, 3) in sigma units

    def _init(self, win, t0):
        t = np.array([w[0] - t0 for w in win])
        P = np.stack([w[1] for w in win])
        A = np.stack([np.ones_like(t), t], 1)
        c, *_ = np.linalg.lstsq(A, P + 0.5 * np.outer(t * t, [0.0, 0.0, G]), rcond=None)
        return np.concatenate([c[0], c[1]])

    def update_point(self, stamp: float, p: np.ndarray, C: np.ndarray, reset: bool):
        """One fix (table frame) and its covariance -> (position, velocity, 3x3 covariance) at stamp, or None."""
        if reset or (self.win and not 0.0 < stamp - self.win[-1][0] <= 0.12):
            self.reset()
        try:
            Wh = np.linalg.inv(np.linalg.cholesky(np.asarray(C, float)))  # whitening: Wh C Wh^T = I
        except np.linalg.LinAlgError:
            Wh = np.eye(3) / max(float(np.sqrt(np.trace(C) / 3)), 1e-3)
        self.win.append((float(stamp), np.asarray(p, float), Wh))
        return self._fit_window(stamp)

    def _fit_window(self, stamp):
        if len(self.win) > self.max_frames:
            self.win = self.win[-self.max_frames:]
        if len(self.win) < self.min_frames:
            self.x = None
            return None
        t0, ts, Ti, obs = self._arrays(self.win)
        if self.x is not None and self._x_t0 is not None:
            x0 = self.x if abs(self._x_t0 - t0) < 1e-9 else np.concatenate(_carry(self.x, t0 - self._x_t0))
            iters = ITERS_WARM
            e_new = self._resid(x0, ts, Ti, obs)[-1]
            if float(np.linalg.norm(e_new)) > self.gate:
                self.restarts += 1
                self.win, self.x = self.win[-1:], None
                return None
        else:
            x0, iters = self._init(self.win, t0), ITERS_COLD
        x, H, e = self._solve(x0, ts, Ti, obs, iters)
        self.fits += 1
        self.rms = float(np.sqrt(np.mean(np.minimum(np.abs(e), 50.0) ** 2)))
        while self.rms > self.rms_max:
            self.restarts += 1
            keep = len(self.win) // 2
            if keep < self.min_frames:
                self.win, self.x = self.win[-max(1, keep):], None
                return None
            self.win = self.win[-keep:]
            t0, ts, Ti, obs = self._arrays(self.win)
            x, H, e = self._solve(self._init(self.win, t0), ts, Ti, obs, ITERS_COLD)
            self.rms = float(np.sqrt(np.mean(np.minimum(np.abs(e), 50.0) ** 2)))
        self.x, self._x_t0 = x, t0
        return self._out(x, H, stamp - t0)

    def _out(self, x, H, t_now):
        p, v = _carry(x, t_now)
        try:
            Ci = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        Jc = np.empty((6, 6))
        for k in range(6):
            dx = np.zeros(6)
            dx[k] = 1e-4 if k < 3 else 1e-3
            pk, vk = _carry(x + dx, t_now)
            Jc[:, k] = (np.concatenate([pk, vk]) - np.concatenate([p, v])) / dx[k]
        C6 = Jc @ Ci @ Jc.T * self.cov_inflate
        C6[:3, :3] += np.eye(3) * self.cov_floor ** 2
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(C6)):
            return None
        self.last_cov6 = C6
        return p, v, C6[:3, :3]


class FlightEKF(BallEKF):
    """The planner's ball predictor (rally_play.make_predictor, rally.predictor = "flight"; BallEKF's interface): each
    sighting goes into a FlightFitPoints (the flight since the last split, fitted on the fixes whitened by their
    covariances) and, once it has a fit, the filter's state is set to it -- the old state carried to that stamp first,
    so the predicted table bounces are counted as BallEKF counts them; until then (and after a split) a BallEKF update.
    (A fit's state already holds every sighting of its window: folding it into BallEKF as one more independent fix
    double-counts them -- scorecard 12-18: worse than the raw fixes.)"""

    def __init__(self, **fit_kw):
        super().__init__()
        self._fit_kw = fit_kw
        self.ff = FlightFitPoints(**fit_kw)

    def reset(self) -> None:
        kw = self._fit_kw
        super().reset()  # (BallEKF.reset re-runs __init__)
        self._fit_kw, self.ff = kw, FlightFitPoints(**kw)

    def update(self, obs) -> None:
        new = self.x is None or not 0.0 < obs.stamp_s - self.t <= 0.12
        out = self.ff.update_point(float(obs.stamp_s), np.asarray(obs.pos_table_m, float),
                                   np.asarray(obs.cov_m2, float), reset=new)
        if out is None:
            return BallEKF.update(self, obs)
        p, v, C6 = out[0], out[1], self.ff.last_cov6
        if self.x is not None and self.t <= obs.stamp_s <= self.t + 0.12:
            self._propagate(obs.stamp_s)  # (the predicted bounces counted)
            self.n_updates += 1
        else:
            self.bounces, self.last_bounce_x = 0, None
            self.n_updates = len(self.ff.win)
        self.x = np.concatenate([np.asarray(p, float), np.asarray(v, float)])
        self.P = np.asarray(C6, float).copy()
        self.t = float(obs.stamp_s)
        self.hist = (self.hist + [(np.asarray(p, float).copy(), obs.stamp_s)])[-6:]


def _carry(x: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """The state x carried dt s forward (dt >= 0) through the flight model: (p, v)."""
    if dt <= 0:
        return x[:3].copy(), x[3:].copy()
    ts = np.array([dt, dt + 1e-3])
    P = simulate(x, ts)
    return P[0], (P[1] - P[0]) / 1e-3
