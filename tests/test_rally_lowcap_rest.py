"""12-22 (pp-learnplan2): LowCapStroke._build's moving-arm search, vectorised (roplay.rally.lowcap_rest), gives the
loop's answer bit for bit: the same Tc (or none) and the same quintic coefficients, on a large random set of arm
states, targets, times and limits (incl. cases at the limits' edge and with no Tc that fits)."""

from __future__ import annotations

import numpy as np

from roplay.rally.lowcap import Quintic, quintic_coef
from roplay.rally.lowcap_rest import rest_quintic
from roplay.rally.swing import Limits


def _loop(t_go, names, q0, v0, a0, x_pre, T, Tr, want, lim):
    """The search as it stood in LowCapStroke._build before 12-22 (the reference)."""
    zero = np.zeros_like(x_pre)
    best = None
    for Tc in np.arange(0.06, T - Tr + 1e-9, 0.02):
        Q = Quintic(t_go, t_go + Tc, names, quintic_coef(q0, v0, a0, x_pre, zero, zero, Tc))
        pv, pa = Q.peaks()
        if pv <= lim.vel * 1.001 and pa <= lim.acc and (best is None or abs(Tc - want) < abs(best[0] - want)):
            best = (float(Tc), Q)
    return (None, None) if best is None else best


def _case(rng):
    n = 7
    names = [f"j{i}" for i in range(n)]
    t_go = float(rng.uniform(0.0, 3000.0))
    q0 = rng.uniform(-2, 2, n)
    v0 = rng.normal(0, rng.choice([0.05, 0.5, 2.0]), n)
    a0 = rng.normal(0, rng.choice([0.5, 5.0, 30.0]), n)
    x_pre = q0 + rng.normal(0, rng.choice([0.02, 0.2, 0.8]), n)
    T = float(rng.uniform(0.05, 0.9))
    Tr = float(rng.uniform(0.08, 0.3))
    want = T - Tr - 0.12
    lim = Limits(float(rng.choice([0.3, 1.5, 2.0, 3.0])), float(rng.choice([5.0, 22.0, 30.0, 66.0])), 500.0)
    return t_go, names, q0, v0, a0, x_pre, T, Tr, want, lim


def test_rest_quintic_bit_identical_random():
    rng = np.random.default_rng(1222)
    found = none = 0
    for _ in range(4000):
        c = _case(rng)
        T1a, Qa = _loop(*c)
        T1b, Qb = rest_quintic(*c, Quintic)
        assert (T1a is None) == (T1b is None)
        if T1a is None:
            none += 1
            continue
        found += 1
        assert T1a == T1b
        assert Qa.t0 == Qb.t0 and Qa.t1 == Qb.t1
        assert np.array_equal(Qa.C, Qb.C)
        assert Qa.peaks() == Qb.peaks()
        for s in np.linspace(Qa.t0 - 0.01, Qa.t1 + 0.01, 7):
            assert Qa.at(float(s)) == Qb.at(float(s))
    assert found > 500 and none > 500  # both outcomes well covered


def test_rest_quintic_edge_of_limits():
    """Limits set to a candidate's own peaks (and a hair under): the same accept / refuse as the loop."""
    rng = np.random.default_rng(7)
    for _ in range(300):
        t_go, names, q0, v0, a0, x_pre, T, Tr, want, _ = _case(rng)
        T = max(T, Tr + 0.2)
        Tc = float(np.arange(0.06, T - Tr + 1e-9, 0.02)[-1])
        Q = Quintic(t_go, t_go + Tc, names, quintic_coef(q0, v0, a0, x_pre, np.zeros(7), np.zeros(7), Tc))
        pv, pa = Q.peaks()
        for lim in (Limits(pv / 1.001, pa, 500.0), Limits(pv, pa * (1 - 1e-15), 500.0), Limits(pv / 1.001 * (1 - 1e-12), pa, 500.0)):
            a = _loop(t_go, names, q0, v0, a0, x_pre, T, Tr, want, lim)
            b = rest_quintic(t_go, names, q0, v0, a0, x_pre, T, Tr, want, lim, Quintic)
            assert a[0] == b[0]
            if a[0] is not None:
                assert np.array_equal(a[1].C, b[1].C)


def _stag_peaks_loop(C, starts, ends, k=60):
    """Staggered.peaks as it stood before 12-22 (the reference)."""
    pv, pa = 0.0, 0.0
    for j in range(C.shape[1]):
        s = np.linspace(0.0, float(ends[j] - starts[j]), k)
        v = C[1, j] + s * (2 * C[2, j] + s * (3 * C[3, j] + s * (4 * C[4, j] + 5 * s * C[5, j])))
        a = 2 * C[2, j] + s * (6 * C[3, j] + s * (12 * C[4, j] + 20 * s * C[5, j]))
        pv, pa = max(pv, float(np.abs(v).max())), max(pa, float(np.abs(a).max()))
    return pv, pa


def test_chain_quintics_and_peaks_bit_identical():
    """_build's run-5 chain pieces: the per-joint quintic coefficients (ramp and follow-through forms) and
    Staggered.peaks, against the per-joint loops they replace."""
    from roplay.rally.lowcap import CHAIN_FOLLOW, CHAIN_LEAD, Staggered
    from roplay.rally.lowcap_rest import quintic_coef_cols, staggered_peaks

    rng = np.random.default_rng(5)
    n = 7
    for _ in range(2000):
        x_pre, x1, dq = rng.uniform(-2, 2, n), rng.uniform(-2, 2, n), rng.normal(0, rng.choice([0.3, 2.0]), n)
        Tr = float(rng.uniform(0.08, 0.4))
        dur = Tr + np.array(CHAIN_LEAD)
        ref = np.stack([quintic_coef(np.array([x_pre[j]]), np.zeros(1), np.zeros(1), np.array([x1[j]]),
                                     np.array([dq[j]]), np.zeros(1), float(dur[j]))[:, 0] for j in range(n)], 1)
        z = np.zeros(n)
        C = quintic_coef_cols(x_pre, z, z, x1, dq, z, dur)
        assert np.array_equal(ref, C)
        Ts = float(rng.uniform(0.1, 0.4))
        dur2 = Ts + np.array(CHAIN_FOLLOW)
        ref2 = np.stack([quintic_coef(np.array([x1[j]]), np.array([dq[j]]), np.zeros(1),
                                      np.array([x1[j] + dq[j] * dur2[j] / 2]), np.zeros(1), np.zeros(1), float(dur2[j]))[:, 0]
                         for j in range(n)], 1)
        assert np.array_equal(ref2, quintic_coef_cols(x1, dq, z, x1 + dq * dur2 / 2, z, z, dur2))
        t1 = float(rng.uniform(0, 3000))
        starts, ends = t1 - dur, np.full(n, t1)
        assert _stag_peaks_loop(C, starts, ends) == staggered_peaks(C, starts, ends)
        S = Staggered(t1 - float(dur.max()), t1, [f"j{i}" for i in range(n)], x_pre.copy(), starts, ends, C)
        assert S.peaks() == _stag_peaks_loop(C, starts, ends)
