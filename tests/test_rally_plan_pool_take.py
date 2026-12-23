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
