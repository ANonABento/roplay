"""LowCapStroke._build's moving-arm search, vectorised (12-22, pp-learnplan2): the same answer bit for bit.

A re-plan starts from a moving arm (q0, v0, a0 at t_go): `_build` looks for the quintic to rest at the backswing pose
x_pre whose length Tc (0.06, 0.08, ... up to T - Tr) is nearest `want` and stays inside the limits (peak velocity and
acceleration over 40 samples). Before, one Quintic, one quintic_coef and one peaks() per Tc (~20 a call, ~0.5-1 ms):
the slow tail of the fast plan path's pre-check (docs/research/pp_1222_pp-learnplan.md). Here every Tc at once.

Bit-identical by construction (tests/test_rally_lowcap_rest.py pins it against the loop): every number is computed
by the same IEEE operations in the same order as the loop's -- the powers of each Tc as numpy float64 scalars (as
quintic_coef did with the np.arange element), the rest elementwise with broadcasting (no reductions but max, which is
exact), the duration as (t_go + Tc) - t_go (what Quintic.peaks reads), linspace with an array end (the same
arithmetic per column), and the first Tc with the smallest |Tc - want| (np.argmin's first index, the loop's strict <).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

PEAK_SAMPLES = 40  # Quintic.peaks' default k


def coef_many(x0, v0, a0, x1, Ts: np.ndarray) -> np.ndarray:
    """quintic_coef(x0, v0, a0, x1, 0, 0, T) for every T in Ts: (6, K, n). The powers per T as the scalar code does."""
    K = len(Ts)
    T = Ts.reshape(K, 1)
    T2 = np.array([t * t for t in Ts]).reshape(K, 1)
    T3 = np.array([t ** 3 for t in Ts]).reshape(K, 1)
    T4 = np.array([t ** 4 for t in Ts]).reshape(K, 1)
    T5 = np.array([t ** 5 for t in Ts]).reshape(K, 1)
    zero = np.zeros_like(x1)
    c0, c1, c2 = x0, v0, a0 / 2.0
    h = x1 - x0 - v0 * T - a0 * T2 / 2
    dv = zero - v0 - a0 * T
    da = zero - a0
    c3 = (10 * h - 4 * dv * T + da * T2 / 2) / T3
    c4 = (-15 * h + 7 * dv * T - da * T2) / T4
    c5 = (6 * h - 3 * dv * T + da * T2 / 2) / T5
    shape = (K, len(x1))
    return np.stack([np.broadcast_to(c0, shape), np.broadcast_to(c1, shape), np.broadcast_to(c2, shape), c3, c4, c5])


def peaks_many(C: np.ndarray, D: np.ndarray, k: int = PEAK_SAMPLES) -> Tuple[np.ndarray, np.ndarray]:
    """Quintic.peaks for each of K quintics (C (6, K, n), durations D (K,)): (max |v|, max |a|) per quintic."""
    s = np.linspace(0.0, D, k)[:, :, None]  # (k, K, 1): column j is np.linspace(0.0, D[j], k)
    v = C[1] + s * (2 * C[2] + s * (3 * C[3] + s * (4 * C[4] + 5 * s * C[5])))
    a = 2 * C[2] + s * (6 * C[3] + s * (12 * C[4] + 20 * s * C[5]))
    return np.abs(v).max(axis=(0, 2)), np.abs(a).max(axis=(0, 2))


def rest_quintic(t_go: float, names: List[str], q0, v0, a0, x_pre, T: float, Tr: float, want: float, lim,
                 quintic_cls) -> Tuple[Optional[float], Optional[object]]:
    """(T1, the Quintic) of _build's moving-arm search, or (None, None): the quintic from (q0, v0, a0) at t_go to rest
    at x_pre, Tc on the grid np.arange(0.06, T - Tr + 1e-9, 0.02), within lim, Tc nearest `want` (first on ties)."""
    Ts = np.arange(0.06, T - Tr + 1e-9, 0.02)
    if not len(Ts):
        return None, None
    C = coef_many(q0, v0, a0, x_pre, Ts)
    D = np.array([(t_go + t) - t_go for t in Ts])
    pv, pa = peaks_many(C, D)
    ok = (pv <= lim.vel * 1.001) & (pa <= lim.acc)
    if not ok.any():
        return None, None
    gap = np.array([abs(t - want) for t in Ts])
    k = int(np.flatnonzero(ok)[np.argmin(gap[ok])])
    Tc = Ts[k]
    return float(Tc), quintic_cls(t_go, t_go + Tc, names, np.ascontiguousarray(C[:, k, :]))


def quintic_coef_cols(x0, v0, a0, x1, v1, a1, Ts) -> np.ndarray:
    """(6, n): column j = quintic_coef(x0[j], v0[j], a0[j], x1[j], v1[j], a1[j], Ts[j]) (the run-5 chain's per-joint
    quintics, each its own length), the same numbers: the powers of each Python-float T as the scalar code takes them,
    the rest elementwise."""
    Ts = [float(t) for t in Ts]
    T = np.array(Ts)
    T2 = np.array([t * t for t in Ts])
    T3 = np.array([t ** 3 for t in Ts])
    T4 = np.array([t ** 4 for t in Ts])
    T5 = np.array([t ** 5 for t in Ts])
    c0, c1, c2 = x0, v0, a0 / 2.0
    h = x1 - x0 - v0 * T - a0 * T2 / 2
    dv = v1 - v0 - a0 * T
    da = a1 - a0
    c3 = (10 * h - 4 * dv * T + da * T2 / 2) / T3
    c4 = (-15 * h + 7 * dv * T - da * T2) / T4
    c5 = (6 * h - 3 * dv * T + da * T2 / 2) / T5
    return np.stack([np.asarray(c, float) for c in (c0, c1, c2, c3, c4, c5)])


def staggered_peaks(C: np.ndarray, starts: np.ndarray, ends: np.ndarray, k: int = 60):
    """Staggered.peaks for every joint at once (linspace with an array end: the same samples per column), the same
    (max |v|, max |a|)."""
    s = np.linspace(0.0, ends - starts, k)  # (k, n)
    v = C[1] + s * (2 * C[2] + s * (3 * C[3] + s * (4 * C[4] + 5 * s * C[5])))
    a = 2 * C[2] + s * (6 * C[3] + s * (12 * C[4] + 20 * s * C[5]))
    return max(0.0, float(np.abs(v).max())), max(0.0, float(np.abs(a).max()))
