"""6-state ball EKF in the table frame: [x, y, z, vx, vy, vz], gravity + quadratic drag + table
bounce (roplay.rally.ballistics). Each observation carries its capture stamp; the filter propagates
to that stamp, so a late frame (30 Hz JPEG + decode) lands where it belongs.

    ekf = BallEKF()
    ekf.update(obs)              # BallObservation
    ekf.state_at(t)              # propagated copy (no update)
    ekf.path(t_end)              # predicted (times, positions, velocities, bounce indices)
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from roplay.rally import ballistics as bl
from roplay.rally.schemas import BallObservation

ACC_SIGMA = 2.0  # m/s^2 process noise (drag / spin model error)
INIT_V_SIGMA = 4.0  # m/s: unknown velocity at the first fix
DT = 0.002
JUMP_M = 1.0  # an observation this far from the prediction starts a new track (a new ball)
REVERSE_MS = 1.0  # m/s: a reversal this fast between two frames means someone hit the ball
REVERSE_BASE_S = 0.03  # s: ... two frames at least this far apart (one frame at 30 Hz)


def _f(x: np.ndarray, dt: float) -> Tuple[np.ndarray, bool]:
    p, v, b = bl.step(x[:3], x[3:], dt)
    return np.concatenate([p, v]), b


def _jac(x: np.ndarray, dt: float) -> np.ndarray:
    """Numerical Jacobian of one step (a bounce flips vz: the step's own Jacobian carries it)."""
    F = np.eye(6)
    f0, _ = _f(x, dt)
    for i in range(6):
        e = np.zeros(6)
        e[i] = 1e-5
        F[:, i] = (_f(x + e, dt)[0] - f0) / 1e-5
    return F


class BallEKF:
    def __init__(self):
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.t: Optional[float] = None
        self.n_updates = 0
        self.bounces = 0  # predicted table bounces since the first fix
        self.last_bounce_x: Optional[float] = None
        self.hist: list = []  # recent (position, stamp) frames, for the reversal check

    @property
    def live(self) -> bool:
        return self.x is not None

    def reset(self) -> None:
        self.__init__()

    def _propagate(self, t: float) -> None:
        while self.t < t - 1e-9:
            dt = min(DT, t - self.t)
            F = _jac(self.x, dt)
            self.x, b = _f(self.x, dt)
            if b:
                self.bounces += 1
                self.last_bounce_x = float(self.x[0])
            Q = np.zeros((6, 6))
            q = (ACC_SIGMA * dt) ** 2
            Q[3:, 3:] = np.eye(3) * q
            Q[:3, :3] = np.eye(3) * q * dt * dt
            self.P = F @ self.P @ F.T + Q
            self.t += dt

    def update(self, obs: BallObservation) -> None:
        z = np.asarray(obs.pos_table_m, float)
        R = np.asarray(obs.cov_m2, float)
        if self.x is None:
            self.x = np.concatenate([z, np.zeros(3)])
            self.P = np.diag([*np.diag(R), INIT_V_SIGMA**2, INIT_V_SIGMA**2, INIT_V_SIGMA**2])
            self.t = obs.stamp_s
            self.n_updates = 1
            return
        if obs.stamp_s < self.t:  # out of order: older than the state; drop it
            return
        self._propagate(obs.stamp_s)
        # the frame to measure a reversal against: the newest one at least REVERSE_BASE_S old (frame to
        # frame at a fast camera, noise alone reads as metres per second)
        hist = [h for h in self.hist if obs.stamp_s - h[1] <= 0.15]
        last = next((h for h in reversed(hist) if obs.stamp_s - h[1] >= REVERSE_BASE_S), None)
        self.hist = hist + [(z.copy(), obs.stamp_s)]
        if np.linalg.norm(z - self.x[:3]) > JUMP_M:  # nowhere near the track: a new ball
            self.reset()
            self.update(obs)
            return
        # someone hit it (a paddle reversed it): two frames moving the other way at speed restart the
        # track from those frames -- the filter alone would take several frames to turn around
        if last is not None and 0 < obs.stamp_s - last[1] <= 0.15:
            v_raw = (z - last[0]) / (obs.stamp_s - last[1])
            if self.x[3] * v_raw[0] < 0 and abs(v_raw[0]) > REVERSE_MS and abs(self.x[3]) > REVERSE_MS:
                dt = obs.stamp_s - last[1]
                self.x = np.concatenate([z, v_raw])
                self.P = np.diag([*np.diag(R), *(2 * np.diag(R) / dt**2 + 0.5**2)])
                self.t = obs.stamp_s
                self.bounces, self.last_bounce_x = 0, None
                self.hist = [(z.copy(), obs.stamp_s)]
                self.n_updates = 1  # two noisy frames: a plan waits for more (the count gates planning)
                self.reversals = getattr(self, "reversals", 0) + 1
                return
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
        self.n_updates += 1

    def state_at(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """(position, velocity) propagated to t (t >= the filter time); the filter isn't changed."""
        x = self.x.copy()
        tt = self.t
        while tt < t - 1e-9:
            dt = min(DT, t - tt)
            x, _ = _f(x, dt)
            tt += dt
        return x[:3], x[3:]

    def pos_sigma(self) -> float:
        return float(np.sqrt(np.trace(self.P[:3, :3]) / 3))

    def vel_sigma(self) -> float:
        return float(np.sqrt(np.trace(self.P[3:, 3:]) / 3))

    def path(self, horizon: float):
        return bl.fly(self.x[:3], self.x[3:], horizon)
