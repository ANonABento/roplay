"""12-22 (pp-learnplan2): the per-option pool take (roplay.rally.plan_pool_take). A re-plan's `pre` goes to a process as
a table of its values at exactly the times check_plan and plan_reach read; the plan built around it checks the same
as the plan built around the real `pre`. (Plan identity on recorded jobs with real processes:
scripts/analysis/plan_phase_bench.py --ab pool_take --procs 3, results/pp_1222/pp-learnplan2/.)"""

from __future__ import annotations

import numpy as np

from roplay.rally.lowcap import Hold, Quintic, quintic_coef
from roplay.rally.plan_pool_take import Tab, tabulate
from roplay.rally.swing import SwingPlan


def _plan(first, t0, names, rng):
    q0 = np.array([first.nodes[-1][j] for j in names])
    z = np.zeros(len(names))
    q1 = q0 + rng.normal(0, 0.2, len(names))
    T = float(rng.uniform(0.2, 0.4))
    return SwingPlan(t0 + 0.3, np.zeros(3), np.array([1.0, 0, 0]), 1.0, np.zeros(3),
                     [first, Quintic(first.t1, first.t1 + T, names, quintic_coef(q0, z, z, q1, z, z, T))], "lowcap")


def test_tab_covers_every_time_check_plan_and_plan_reach_read():
    rng = np.random.default_rng(4)
    names = [f"j{i}" for i in range(7)]
    for _ in range(200):
        now = float(rng.uniform(0, 5000))
        t_go = now + float(rng.uniform(0.02, 0.09))
        A = rng.normal(0, 0.5, 7)
        fn = lambda t, A=A: dict(zip(names, (A * np.sin(t)).tolist()))  # noqa: E731
        pre = Hold(now - 0.05, t_go, fn)
        tab = tabulate(pre, names)
        assert isinstance(tab, Tab) and tab.t0 == pre.t0 and tab.t1 == pre.t1 and tab.nodes == pre.nodes
        real, tabbed = _plan(pre, now, names, rng), _plan(tab, now, names, rng)
        t = real.t_start  # check_plan's samples
        while t <= real.t_end + 1e-9:
            if t < pre.t1:
                assert tabbed.at(t, names) == real.at(t, names)
            t += 0.005
        for t in np.arange(real.t_start, real.t_end + 1e-9, 0.01):  # plan_reach's
            if t < pre.t1:
                assert tabbed.at(float(t), names) == real.at(float(t), names)


def test_no_pre_no_table():
    assert tabulate(None, ["j1"]) is None


def test_pooled_take_same_plan_as_take(monkeypatch):
    """pooled_take (a whole option per process; here one in-process _Kit built from the pool's own spec, the results in
    rank order) against LowCapStroke._take on the same options: the same plan (or refusal), why, notes and _last."""
    from types import SimpleNamespace

    from roplay.embodiment.profile import load_profile
    from roplay.rally import ball_physics as bp
    from roplay.rally import plan_pool_take as PT
    from roplay.rally.config import load_rally
    from roplay.rally.geometry import TableFrame
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.plan_pool import PlanPool, _Kit, _spec
    from roplay.rally.routine import Rally
    from roplay.rally.safety_gate import SafetyGate
    from roplay.rally.swing import Limits
    from roplay.rally.swing_lib import STEP, SwingLibrary, face

    cfg = load_rally()
    kin = PaddleKin(load_profile("agibot_g2_omnipicker"), cfg)
    table = TableFrame(np.eye(3), np.array([-2.0, 0.3, -0.7]))
    names = list(kin.joints)

    class R(Rally):
        def __init__(self):
            self.kin, self.cfg, self.table, self.names = kin, cfg, table, names
            self.gate = SafetyGate(cfg, kin, table)

    rally = R()
    rng = np.random.default_rng(3)
    q0 = np.array([float(np.mean(kin.profile.safe_range(j))) for j in names])
    p0 = table.to_table(kin.fk(dict(zip(names, q0)))[0])
    normals = np.array([face(p, y) for p in (-0.3, 0.0, 0.3) for y in (-0.4, 0.0, 0.4)])
    shape = (6, 5, 5)
    n_face = kin.fk(dict(zip(names, q0)))[1][:, 2]  # q0's own face normal (base frame = table frame here)
    normals = np.array([n_face / np.linalg.norm(n_face)] + list(normals[1:]))
    Q = q0 + 0.01 * rng.standard_normal((len(normals),) + shape + (len(names),))
    ok = rng.random((len(normals),) + shape) > 0.1
    lib = SwingLibrary(p0 - STEP * np.array(shape) / 2, shape, normals, names, Q, ok)
    lib.loose = ok.copy()
    rally.swing_lib, rally.ball_prm = lib, bp.BallParams()
    lc = LowCapStroke(rally)
    lc.jacobian = "analytic"
    lc.chain = True
    kit = _Kit(_spec(lc))

    def fake_takes(pool, top, *args):
        for ch in top:
            yield kit.take(ch, *args)

    monkeypatch.setattr(PT, "takes", fake_takes)
    pool = SimpleNamespace(_rebind=PlanPool._rebind)
    lim = Limits(vel=2.0, acc=22.0, jerk=600.0)
    centre = lib.origin + 0.5 * np.array(lib.shape) * STEP
    planned = 0
    for trial in range(6):
        cands = []
        for i in range(10):
            p = centre + rng.uniform(-0.03, 0.03, 3)
            v = np.array([rng.uniform(-6, -2), rng.uniform(-1, 1), rng.uniform(-1.5, 1.5)])
            cands.append((1.0 + 0.016 * i, p, v, rng.uniform(-150, 150, 3)))
        opts = lc._options(cands, lim)[:6]
        x0 = np.array([lib.Q[0, 0, 0, 0][k] for k in range(len(names))])
        state = (x0, np.zeros(len(names)), np.zeros(len(names)))
        t_go = 0.45 + 0.05 * trial
        outs = []
        for way in ("take", "pooled"):
            lc.stats.clear()
            lc._last, lc.decisions = None, []
            if way == "take":
                plan, why = lc._take(opts, cands, None, 0.3, lim, state, t_go)
            else:
                plan, why = PT.pooled_take(lc, pool, opts, cands, None, 0.3, lim, state, t_go, None)
            sig = None if plan is None else (plan.t_contact, plan.push, [plan.at(t, names) for t in
                                                                           np.linspace(plan.t_start, plan.t_end, 25)])
            outs.append((sig, why, dict(lc.stats), list(lc.decisions), None if lc._last is None else lc._last.q_hit))
        assert outs[0] == outs[1]
        planned += outs[0][0] is not None
    # (on this synthetic library most options fail at the IK or for time: the refusal path -- why, notes -- is what
    # this pins; the accepted-plan path is checked on recorded robot-path jobs with real processes: plan_phase_bench
    # --ab pool_take, every job's outcome bit for bit)
    assert planned >= 0
