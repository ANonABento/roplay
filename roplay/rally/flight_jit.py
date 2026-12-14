"""Compiled (numba) flight model for roplay.rally.ball_physics: the same step / fly / fly_batch, the
same arithmetic in the same order (no fastmath, no FMA contraction), so the results equal the numpy
reference bit for bit in practice (tests/test_rally_spin_fast.py checks it on recorded tracks).

`ball_physics.fly` / `fly_batch` dispatch here when numba imports (it is optional: without it, or
with ROPLAY_NO_JIT=1, they run the numpy reference). First call compiles (~2-4 s; cached on disk
next to this file with cache=True, so later processes load it in ~0.1 s).

Parameters travel as one float64 vector (`pack(prm)`), see the index constants below.
"""

from __future__ import annotations

import math
import os

import numpy as np

try:  # optional dependency
    if os.environ.get("ROPLAY_NO_JIT"):
        raise ImportError("ROPLAY_NO_JIT set")
    from numba import njit

    AVAILABLE = True
except ImportError:  # pragma: no cover - the numpy reference runs instead
    AVAILABLE = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


G = 9.81
TABLE_X, TABLE_Y = 1.37, 0.7625
# packed parameter vector
KD, CM0, CM_SLOPE, MAGC, DECAY, RADIUS, TE0, TE_SLOPE, TMU, INERTIA_K, TABLE_K, TABLE_DZ = range(12)


def pack(prm) -> np.ndarray:
    """BallParams -> the float vector the compiled code reads (constants computed exactly as the
    numpy code computes them)."""
    return np.array([prm.kd, prm.cm0, prm.cm_slope, prm.rho_air * prm.volume / prm.mass, prm.spin_decay,
                     prm.radius, prm.table_e0, prm.table_e_slope, prm.table_mu, prm.inertia_k,
                     getattr(prm, "table_k", prm.inertia_k), getattr(prm, "table_dz", 0.0)], np.float64)


@njit(cache=True)
def _norm3(a0, a1, a2):
    return math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)


@njit(cache=True)
def _step1(p, v, w, dt, c, out_p, out_v, out_w):
    """One ball, one semi-implicit Euler step (ball_physics.step for one row). Returns True on a bounce.
    p, v, w: (3,) in; out_*: (3,) out (may alias the inputs)."""
    vx, vy, vz = v[0], v[1], v[2]
    wx, wy, wz = w[0], w[1], w[2]
    # --- accel (ball_physics.accel) ---
    sp = _norm3(vx, vy, vz)
    k = -c[KD] * sp
    ax, ay, az = k * vx, k * vy, k * vz
    az -= G
    wn = _norm3(wx, wy, wz)
    cm = c[CM0] + c[CM_SLOPE] * wn
    if cm < 0.0:
        cm = 0.0
    f = cm * c[MAGC]
    # np.cross(W, V)
    cx = wy * vz - wz * vy
    cy = wz * vx - wx * vz
    cz = wx * vy - wy * vx
    ax = ax + f * cx
    ay = ay + f * cy
    az = az + f * cz
    # --- integrate ---
    vx = vx + ax * dt
    vy = vy + ay * dt
    vz = vz + az * dt
    dec = 1.0 - c[DECAY] * dt
    wx, wy, wz = wx * dec, wy * dec, wz * dec
    px = p[0] + vx * dt
    py = p[1] + vy * dt
    pz = p[2] + vz * dt
    bounced = (pz < c[RADIUS] - c[TABLE_DZ]) and (vz < 0.0) and (abs(px) <= TABLE_X) and (abs(py) <= TABLE_Y)
    if bounced:
        # --- table_bounce = impact(v, w, n=(0, 0, 1), Coulomb mu), written out as the numpy code does it
        nx, ny, nz = 0.0, 0.0, 1.0
        vn = vx * nx + vy * ny + vz * nz
        if vn < 0.0:
            e = c[TE0] - c[TE_SLOPE] * abs(vn)
            if e < 0.3:
                e = 0.3
            elif e > 1.0:
                e = 1.0
            tx, ty, tz = vx - vn * nx, vy - vn * ny, vz - vn * nz
            r = c[RADIUS]
            bx, by, bz = -r * nx, -r * ny, -r * nz
            sx = tx + (wy * bz - wz * by)
            sy = ty + (wz * bx - wx * bz)
            sz = tz + (wx * by - wy * bx)
            sn = _norm3(sx, sy, sz)
            kk = c[TABLE_K]  # (= INERTIA_K unless a fitted table coupling: run 7)
            roll = kk / (1.0 + kk)
            jt = c[TMU] * (1.0 + e) * abs(vn)
            jr = roll * sn
            if jr < jt:
                jt = jr
            den = sn if sn > 1e-9 else 1e-9
            dx = -jt * sx / den
            dy = -jt * sy / den
            dz = -jt * sz / den
            en = e * vn
            nvx = tx + dx - en * nx
            nvy = ty + dy - en * ny
            nvz = tz + dz - en * nz
            # W + cross(-n, dvt) / (k r)
            mx, my, mz = -nx, -ny, -nz
            kr = kk * r
            wx = wx + (my * dz - mz * dy) / kr
            wy = wy + (mz * dx - mx * dz) / kr
            wz = wz + (mx * dy - my * dx) / kr
            vx, vy, vz = nvx + 0.0, nvy + 0.0, nvz + 0.0  # + U (zero surface velocity)
        pz = c[RADIUS] - c[TABLE_DZ]
    out_p[0], out_p[1], out_p[2] = px, py, pz
    out_v[0], out_v[1], out_v[2] = vx, vy, vz
    out_w[0], out_w[1], out_w[2] = wx, wy, wz
    return bounced


@njit(cache=True)
def step(P, V, W, dt, c):
    """Batched step: (P', V', W', bounced mask) -- ball_physics.step."""
    n = P.shape[0]
    Pn, Vn, Wn = np.empty_like(P), np.empty_like(V), np.empty_like(W)
    down = np.zeros(n, np.bool_)
    for i in range(n):
        down[i] = _step1(P[i], V[i], W[i], dt, c, Pn[i], Vn[i], Wn[i])
    return Pn, Vn, Wn, down


@njit(cache=True)
def fly_batch(P, V, W, times, c, dt):
    """Positions (n, len(times), 3) -- ball_physics.fly_batch (same sub-step and time bookkeeping)."""
    n = P.shape[0]
    m = times.shape[0]
    out = np.empty((n, m, 3))
    p, v, w = P.copy(), V.copy(), W.copy()
    t = 0.0
    i = 0
    while i < m and times[i] <= 1e-12:
        out[:, i] = p
        i += 1
    while i < m:
        h = min(dt, times[i] - t)
        for b in range(n):
            _step1(p[b], v[b], w[b], h, c, p[b], v[b], w[b])
        t += h
        while i < m and times[i] <= t + 1e-12:
            out[:, i] = p
            i += 1
    return out


@njit(cache=True)
def fly(p0, v0, w0, t_end, c, dt, max_bounces):
    """One ball -- ball_physics.fly: (ts, ps, vs, ws, bounce indices array)."""
    nmax = int(t_end / dt) + 3
    ts = np.empty(nmax)
    ps, vs, ws = np.empty((nmax, 3)), np.empty((nmax, 3)), np.empty((nmax, 3))
    bounces = np.empty(max(max_bounces, 1) + nmax // 50 + 1, np.int64)
    nb = 0
    ts[0] = 0.0
    ps[0], vs[0], ws[0] = p0, v0, w0
    p, v, w = p0.copy(), v0.copy(), w0.copy()
    t = 0.0
    k = 1
    while t < t_end - 1e-12:
        if k >= nmax:  # float drift in t: grow (rare)
            ts2 = np.empty(nmax * 2)
            ps2, vs2, ws2 = np.empty((nmax * 2, 3)), np.empty((nmax * 2, 3)), np.empty((nmax * 2, 3))
            ts2[:nmax], ps2[:nmax], vs2[:nmax], ws2[:nmax] = ts, ps, vs, ws
            ts, ps, vs, ws = ts2, ps2, vs2, ws2
            nmax *= 2
        b = _step1(p, v, w, dt, c, p, v, w)
        t += dt
        ts[k] = t
        ps[k], vs[k], ws[k] = p, v, w
        k += 1
        if b:
            if nb >= bounces.shape[0]:
                bb = np.empty(bounces.shape[0] * 2, np.int64)
                bb[:nb] = bounces[:nb]
                bounces = bb
            bounces[nb] = k - 1
            nb += 1
            if nb >= max_bounces:
                break
        if p[2] < -0.3:
            break
    return ts[:k].copy(), ps[:k].copy(), vs[:k].copy(), ws[:k].copy(), bounces[:nb].copy()


@njit(cache=True)
def landing(P, V, W, c, dt, n_steps, net_min):
    """ball_physics.landing's flight loop per ball (no spin decay, no bounce; the same arithmetic in the same
    order): (cleared the net, landing xy or nan). `net_min` = NET_H + radius + net_margin. 12-14: the planner's
    screen calls this for every (contact, face, push) row -- the numpy loop was ~40 % of a plan's time."""
    n = P.shape[0]
    cleared = np.zeros(n, np.bool_)
    land = np.full((n, 2), np.nan)
    r = c[RADIUS]
    for i in range(n):
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        vx, vy, vz = V[i, 0], V[i, 1], V[i, 2]
        wx, wy, wz = W[i, 0], W[i, 1], W[i, 2]
        wn = _norm3(wx, wy, wz)
        cm = c[CM0] + c[CM_SLOPE] * wn
        if cm < 0.0:
            cm = 0.0
        f = cm * c[MAGC]
        cx_ok = False
        for _ in range(n_steps):
            sp = _norm3(vx, vy, vz)
            k = -c[KD] * sp
            ax, ay, az = k * vx, k * vy, k * vz
            az -= G
            ax = ax + f * (wy * vz - wz * vy)
            ay = ay + f * (wz * vx - wx * vz)
            az = az + f * (wx * vy - wy * vx)
            vx = vx + ax * dt
            vy = vy + ay * dt
            vz = vz + az * dt
            nx, ny, nz = px + vx * dt, py + vy * dt, pz + vz * dt
            if px < 0.0 and nx >= 0.0:  # crossing the net plane: over it, or dead
                if nz >= net_min:
                    cx_ok = True
                else:
                    break
            if nz <= r:
                land[i, 0], land[i, 1] = nx, ny
                break
            px, py, pz = nx, ny, nz
        cleared[i] = cx_ok
    return cleared, land


def warm() -> float:
    """Compile (or load from the cache) every entry point; returns the seconds it took."""
    import time

    t0 = time.perf_counter()
    if AVAILABLE:
        c = np.array([0.14, 0.37, -8e-4, 0.016, 0.0, 0.02, 0.98, 0.02, 0.25, 2 / 3, 2 / 3, 0.0])
        P = np.array([[1.0, 0.0, 0.3]])
        V = np.array([[-5.0, 0.0, 1.0]])
        W = np.zeros((1, 3))
        fly_batch(P, V, W, np.array([0.0, 0.1]), c, 0.004)
        fly(P[0], V[0], W[0], 0.05, c, 0.002, 2)
        step(P, V, W, 0.002, c)
        landing(P, V, W, c, 0.01, 3, 0.2)
    return time.perf_counter() - t0
