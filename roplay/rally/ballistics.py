"""Ball flight model shared by the EKF, the twin's human and the speed sweep: gravity, quadratic
drag, and a table bounce (Kz, Kxy). Table frame (roplay.rally.geometry)."""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

G = 9.81
BALL_R, BALL_M = 0.020, 0.0027
TABLE_X, TABLE_Y = 1.37, 0.7625
NET_H = 0.1525
DRAG_K = 0.5 * 1.225 * 0.47 * math.pi * BALL_R**2 / BALL_M  # a_drag = -DRAG_K |v| v
# Table bounce: vertical / horizontal speed kept. Fitted to the twin's table contact over whole flights
# (2026-12-02: 4 mm off 150 ms after the bounce; the old 0.876 / 0.80 was 6.4 cm off). A 30 cm drop
# still bounces ~24 cm (ITTF 22-26). The robot's own table: measured on Robot day (item 1).
KZ, KXY = 0.90, 0.94


def accel(v: np.ndarray) -> np.ndarray:
    return np.array([0.0, 0.0, -G]) - DRAG_K * np.linalg.norm(v) * v


def over_table(p) -> bool:
    return abs(p[0]) <= TABLE_X and abs(p[1]) <= TABLE_Y


def step(p: np.ndarray, v: np.ndarray, dt: float, kz: float = KZ, kxy: float = KXY) -> Tuple[np.ndarray, np.ndarray, bool]:
    """One step (semi-implicit Euler); returns (p, v, bounced)."""
    v = v + accel(v) * dt
    p = p + v * dt
    if p[2] < BALL_R and v[2] < 0 and over_table(p):
        p = np.array([p[0], p[1], BALL_R])
        v = np.array([v[0] * kxy, v[1] * kxy, -v[2] * kz])
        return p, v, True
    return p, v, False


def fly(p, v, t_end: float, dt: float = 0.002, kz: float = KZ, kxy: float = KXY,
        max_bounces: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Integrate from (p, v) for up to t_end s: times, positions, velocities, bounce indices.
    Stops below the table top - 0.3 m or after `max_bounces` bounces."""
    p, v = np.array(p, float), np.array(v, float)
    ts, ps, vs, bounces = [0.0], [p.copy()], [v.copy()], []
    t = 0.0
    while t < t_end:
        p, v, b = step(p, v, dt, kz, kxy)
        t += dt
        ts.append(t)
        ps.append(p.copy())
        vs.append(v.copy())
        if b:
            bounces.append(len(ts) - 1)
            if len(bounces) >= max_bounces:
                break
        if p[2] < -0.3:
            break
    return np.array(ts), np.array(ps), np.array(vs), bounces
