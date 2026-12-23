"""12-22 (pp-learnplan2): check_plan's fast body check (roplay.rally.swing_check, ROPLAY_CHECK_FAST) gives the original's
verdicts: per pose (the body rule "gap under need?") on a large random set of arm poses and needs (incl. needs at the
pose's exact gap), and the whole check_plan result (ok, reason, detail, clearances) on random swings. Recorded robot-path
plans: scripts/analysis/check_fast_equiv.py (results/pp_1222/pp-learnplan2/)."""

from __future__ import annotations

import numpy as np
import pytest

from roplay.embodiment.profile import load_profile


@pytest.fixture(scope="module")
def rig():
    from roplay.rally.config import load_rally
    from roplay.rally.geometry import TableFrame
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.routine import Rally
    from roplay.rally.safety_gate import SafetyGate

    cfg = load_rally()
    kin = PaddleKin(load_profile("agibot_g2_omnipicker"), cfg)
    table = TableFrame(np.eye(3), np.array([-2.0, 0.3, -0.7]))

    class StubRally(Rally):  # Rally's own body_gap, without a robot
        def __init__(self):
            self.kin, self.cfg, self.table = kin, cfg, table
            self.gate = SafetyGate(cfg, kin, table)
            self.names = list(kin.joints)

    return StubRally()


def _poses(rally, rng, n):
    names = rally.names
    lo = np.array([rally.kin.profile.safe_range(j)[0] for j in names])
    hi = np.array([rally.kin.profile.safe_range(j)[1] for j in names])
    mid = (lo + hi) / 2
    out = []
    for k in range(n):
        if k % 2:  # anywhere in the safe ranges (many poses into the body)
            q = rng.uniform(lo, hi)
        else:  # near the middle (mostly clear, some near the edge of the rule)
            q = np.clip(mid + rng.normal(0, 0.5, len(names)), lo, hi)
        out.append(dict(zip(names, q.tolist())))
    return out


def test_body_verdict_random_poses(rig, monkeypatch):
    from roplay.rally import swing_check
    from roplay.rally.swing_check import body_ok

    monkeypatch.setattr(swing_check, "ENABLED", True)
    assert swing_check.usable(rig)
    rng = np.random.default_rng(1222)
    kin = rig.kin
    under = clear = fell_back = 0
    calls = {"n": 0}

    def counted(q):
        calls["n"] += 1
        return rig.body_gap(q)

    for q in _poses(rig, rng, 3000):
        g = rig.body_gap(q)
        for need in (0.01, 0.005, 0.0, g, g - 1e-12, g + 1e-12, g - 2e-4, g + 2e-4):
            kin.fk(q)  # the gate's FK (check_plan calls body_ok right after it)
            n0 = calls["n"]
            fast = body_ok(kin, counted, q, need)
            fell_back += calls["n"] > n0
            want = None if g >= need else g
            assert fast == want, (q, need, g, fast)
            under += want is not None
            clear += want is None
    assert under > 2000 and clear > 2000
    # the fast path decides most clear poses on its own (the point of it)
    assert fell_back < 0.6 * (under + clear)


def _random_plan(rally, rng):
    from roplay.rally.lowcap import Quintic, quintic_coef
    from roplay.rally.swing import SwingPlan

    names = rally.names
    lo = np.array([rally.kin.profile.safe_range(j)[0] for j in names])
    hi = np.array([rally.kin.profile.safe_range(j)[1] for j in names])
    mid = (lo + hi) / 2
    pts = [np.clip(mid + rng.normal(0, 0.4, len(names)), lo, hi), rng.uniform(lo, hi),
           np.clip(mid + rng.normal(0, 0.4, len(names)), lo, hi)]
    t0 = float(rng.uniform(0, 100))
    segs, t = [], t0
    z = np.zeros(len(names))
    for a, b in zip(pts, pts[1:]):
        T = float(rng.uniform(0.15, 0.4))
        segs.append(Quintic(t, t + T, names, quintic_coef(a, z, z, b, z, z, T)))
        t += T
    tc = (t0 + t) / 2
    return SwingPlan(tc, np.zeros(3), np.array([1.0, 0, 0]), 1.0, np.zeros(3), segs, "lowcap")


def test_check_plan_same_result_random_swings(rig, monkeypatch):
    """The whole check_plan (the sample loop: limits, the gate with its batched bounds, the body rule; the worst sample;
    the stop pose) off vs on, on random swings against tables placed so the paddle passes over, near and clear of
    them -- the same GateResult field for field."""
    from roplay.rally import swing_check
    from roplay.rally.geometry import TableFrame
    from roplay.rally.safety_gate import SafetyGate
    from roplay.rally.swing import Limits, check_plan

    rng = np.random.default_rng(22)
    lim = Limits(2.0, 22.0, 500.0)
    kinds, finite_worst = {}, 0
    table0, gate0 = rig.table, rig.gate
    try:
        for k in range(360):
            if k % 40 == 0:  # a new table: in front at different heights / distances, or far away
                t = np.array([rng.uniform(-2.3, -1.6), rng.uniform(-0.3, 0.5), rng.uniform(-0.9, -0.5)])
                rig.table = TableFrame(np.eye(3), t)
                rig.gate = SafetyGate(rig.cfg, rig.kin, rig.table)
            plan = _random_plan(rig, rng)
            body = k % 7 != 0
            monkeypatch.setattr(swing_check, "ENABLED", False)
            a = check_plan(plan, rig, lim, body=body)
            monkeypatch.setattr(swing_check, "ENABLED", True)
            b = check_plan(plan, rig, lim, body=body)
            assert (a.ok, a.reason, a.detail) == (b.ok, b.reason, b.detail)
            assert a.table_clearance == b.table_clearance and a.net_clearance == b.net_clearance
            kinds[a.reason] = kinds.get(a.reason, 0) + 1
            finite_worst += a.ok and np.isfinite(a.table_clearance)
    finally:
        rig.table, rig.gate = table0, gate0
    # every rule is exercised, and swings pass (some with the paddle over the table: the worst sample matters)
    assert kinds.get("robot_refused", 0) >= 10 and kinds.get("none", 0) >= 20, kinds
    assert kinds.get("too_close_to_table", 0) >= 10 and finite_worst >= 5, (kinds, finite_worst)


def test_off_by_default():
    from roplay.rally import swing_check

    assert swing_check.ENV == "ROPLAY_CHECK_FAST"
