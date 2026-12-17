"""pp7 (12-16): the planner's vectorized screen gives the per-row reference's answer, bit for bit.

- SwingLibrary.lookup_many == lookup per point (found / not found, every pose value);
- LowCapStroke._screen_fast (+ _best) == _screen / _evaluate (ROPLAY_PLAN_FAST=0's path): the same choices in the
  same order, every field equal (scores, pushes, landings, poses);
- _exact through _best == through _evaluate; PaddleKin.jacobian_pos == jacobian()'s Jp.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile


@pytest.fixture(scope="module")
def kit():
    from roplay.rally import ball_physics as bp
    from roplay.rally.config import load_rally
    from roplay.rally.geometry import TableFrame
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.swing_lib import STEP, SwingLibrary, face

    cfg = load_rally()
    kin = PaddleKin(load_profile("agibot_g2_omnipicker"), cfg)
    table = TableFrame(np.eye(3), np.array([-2.0, 0.3, -0.7]))
    names = list(kin.joints)
    rng = np.random.default_rng(3)
    q0 = np.array([float(np.mean(kin.profile.safe_range(j))) for j in names])
    p0 = table.to_table(kin.fk(dict(zip(names, q0)))[0])
    normals = np.array([face(p, y) for p in (-0.3, 0.0, 0.3) for y in (-0.4, 0.0, 0.4)])
    shape = (6, 5, 5)
    Q = q0 + 0.15 * rng.standard_normal((len(normals),) + shape + (len(names),))
    ok = rng.random((len(normals),) + shape) > 0.1
    origin = p0 - STEP * np.array(shape) / 2
    lib = SwingLibrary(origin, shape, normals, names, Q, ok)
    lib.loose = ok.copy()
    rally = SimpleNamespace(kin=kin, table=table, swing_lib=lib, names=names, cfg=cfg, ball_prm=bp.BallParams())
    lc = LowCapStroke(rally)
    lc.jacobian = "analytic"
    return lc, rng


def _cands(lc, rng, n=14):
    from roplay.rally.swing_lib import STEP

    lib = lc.rally.swing_lib
    centre = lib.origin + 0.5 * np.array(lib.shape) * STEP
    out = []
    for i in range(n):
        p = centre + rng.uniform(-0.12, 0.12, 3)
        v = np.array([rng.uniform(-6, -2), rng.uniform(-1, 1), rng.uniform(-1.5, 1.5)])
        w = rng.uniform(-150, 150, 3)
        out.append((1.0 + 0.016 * i, p, v, w))
    return out


def _same(a, b) -> bool:
    keys = ("t_c", "face", "score", "ci", "off")
    if any(getattr(a, k) != getattr(b, k) for k in keys):
        return False
    if a.q_hit != b.q_hit:
        return False
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in ("p_ball", "v_ball", "w_ball", "dq", "u", "land"))


def test_lookup_many_equals_lookup(kit):
    lc, rng = kit
    lib = lc.rally.swing_lib
    from roplay.rally.swing_lib import STEP

    P = lib.origin + rng.uniform(-STEP, STEP * (np.array(lib.shape) + 1), (400, 3))
    F = rng.integers(0, len(lib.normals), 400)
    Q, found = lib.lookup_many(P, F)
    hits = 0
    for i in range(400):
        q = lib.lookup(P[i], lib.normals[F[i]])
        assert (q is not None) == bool(found[i])
        if q is not None:
            hits += 1
            assert list(q.values()) == Q[i].tolist()
    assert 30 < hits < 400


def test_jacobian_pos_equals_jacobian(kit):
    lc, rng = kit
    kin, names = lc.rally.kin, lc.rally.names
    for _ in range(50):
        q = {j: float(rng.uniform(*kin.profile.safe_range(j))) for j in names}
        assert np.array_equal(kin.jacobian_pos(q), kin.jacobian(q)[2])


@pytest.mark.parametrize("seed", range(6))
def test_fast_screen_equals_reference(kit, seed):
    lc, _ = kit
    rng = np.random.default_rng(100 + seed)
    cands = _cands(lc, rng)
    vmax = 1.5 * lc.plan_use
    lc.fast_screen = False
    lc._J.clear()
    ref = lc._screen(cands, range(len(cands)), vmax)
    lc.fast_screen = True
    lc._J.clear()
    new = lc._screen(cands, range(len(cands)), vmax)
    assert len(ref) == len(new)
    assert all(_same(a, b) for a, b in zip(ref, new))
    if seed == 0:
        assert len(ref) > 3  # (the synthetic setup lands some returns)
    # one process's share (the planner pool's processes screen round-robin shares)
    lc.fast_screen = False
    ref = lc._screen(cands, range(1, len(cands), 3), vmax)
    lc.fast_screen = True
    new = lc._screen(cands, range(1, len(cands), 3), vmax)
    assert len(ref) == len(new) and all(_same(a, b) for a, b in zip(ref, new))


def test_fast_screen_equals_reference_with_options(kit):
    lc, _ = kit
    rng = np.random.default_rng(7)
    cands = _cands(lc, rng)
    lc.push_ref, lc.apex_weight, lc.directions = 1.0, 0.4, ("normal",)
    try:
        lc.fast_screen = False
        ref = lc._screen(cands, range(len(cands)), 2.0)
        lc.fast_screen = True
        new = lc._screen(cands, range(len(cands)), 2.0)
        assert len(ref) == len(new) and all(_same(a, b) for a, b in zip(ref, new))
    finally:
        lc.push_ref, lc.apex_weight, lc.directions = None, 0.0, ("vertex", "normal")
        lc.fast_screen = True


def test_fast_exact_equals_reference(kit):
    from roplay.rally.swing import Limits

    lc, _ = kit
    rng = np.random.default_rng(11)
    cands = _cands(lc, rng)
    lim = Limits(vel=1.5, acc=22.0, jerk=600.0)
    opts = lc._screen(cands, range(len(cands)), lim.vel * lc.plan_use)
    posture = dict(zip(lc.rally.names, lc.rally.swing_lib.Q[0, 0, 0, 0].tolist()))
    n = 0
    for ch in opts[:4]:
        lc.fast_screen = False
        a = lc._exact(ch, cands, lim, posture)
        lc.fast_screen = True
        b = lc._exact(ch, cands, lim, posture)
        assert (a is None) == (b is None)
        if a is not None:
            n += 1
            assert _same(a, b)
    lc.fast_screen = True
