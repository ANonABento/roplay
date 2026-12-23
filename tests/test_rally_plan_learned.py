"""12-22 (pp-learnplan): the fast plan path (roplay.rally.lowcap_fast) and its pose net (roplay.rally.plan_pose).

- off by default (no env: nothing installed; LowCapStroke._plan unchanged without lc.fast);
- FastPath: a pre-check that skips the IK of options whose stroke can't fit even under loosened limits; the rest, in
  the planner's order, through the planner's own _take (IK, stroke, check_plan) until one passes;
- the pose net: save / load round trip, forward pass against a reference, training reduces the error.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roplay.rally import lowcap_fast as LF


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(LF.ENV, raising=False)
    assert not LF.enabled()
    monkeypatch.setenv(LF.ENV, "0")
    assert not LF.enabled()
    monkeypatch.setenv(LF.ENV, "1")
    assert LF.enabled()


# --- FastPath on a stand-in planner ------------------------------------------------------------------------------------
class _LC:
    """The parts of LowCapStroke FastPath calls: options ranked, a stroke that fits when the option's 'need' (its
    acceleration need) is under the limits' acc, _take taking the first option whose 'exact_ok'."""

    def __init__(self, opts, chain=False):
        self.opts, self.chain = opts, chain
        self.shape, self.unc_weight, self.defer_sigma, self.off_centre, self.replan_near, self.defer_frames = \
            None, 0.0, None, 0.0, 0.0, None
        self.max_exact = 12
        self.notes, self.taken, self.full_calls, self.fast = [], [], 0, None
        self.rally = SimpleNamespace(names=["j1"])

    def _note(self, w):
        self.notes.append(w)

    def _candidates(self, ekf, now, lead, bounced):
        return ([(0.5, None, None, None)], "") if self.opts is not None else (None, "no candidate")

    def _options(self, cands, lim):
        return list(self.opts)

    def _build(self, ch, t_go, state, lim, pre=None, shaped=False, chain=False):
        return ("plan", ch.name) if ch.need <= lim.acc else None, "run-up: not enough time at this cap"

    def _take(self, top, cands, ekf, now, lim, state, t_go, pre=None):
        self.taken += [c.name for c in top]
        ok = [c for c in top if c.exact_ok]
        return (("plan", ok[0].name), "") if ok else (None, "gate")

    def _plan(self, *args):  # the planner in full (FastPath.full)
        self.full_calls += 1
        return ("plan", "full"), ""


def _opt(name, need, exact_ok=True):
    return SimpleNamespace(name=name, need=need, exact_ok=exact_ok)


def _lim(acc=10.0):
    from roplay.rally.swing import Limits

    return Limits(2.0, acc, 600.0)


ARGS = (None, 0.0, None, 0.1, False, (np.zeros(1), np.zeros(1), np.zeros(1)), 0.1, None)  # ekf, now, lim (replaced), lead, bounced, state, t_go, pre


def _plan(fp, lc, lim):
    a = list(ARGS)
    a[2] = lim
    return fp.plan(lc, *a)


def test_prefilter_skips_only_what_cannot_fit():
    lc = _LC([_opt("a", 30.0), _opt("b", 12.0, exact_ok=False), _opt("c", 5.0), _opt("d", 1.0)])
    fp = LF.FastPath(pre_vel=1.1, pre_acc=1.3)
    plan, why = _plan(fp, lc, _lim(10.0))
    # a needs 30 > 13: no IK spent; b (12 <= 13) gets the exact check and fails it; c passes; d never asked
    assert lc.taken == ["b", "c"] and plan == ("plan", "c")
    assert fp.stats["pruned"] == 1 and fp.stats["exact solves"] == 2 and lc.full_calls == 0


def test_nothing_fits_is_the_planners_refusal():
    lc = _LC([_opt("a", 30.0), _opt("b", 20.0)])
    fp = LF.FastPath(pre_vel=1.1, pre_acc=1.3)
    plan, why = _plan(fp, lc, _lim(10.0))
    assert plan is None and "run-up" in why and lc.taken == [] and lc.full_calls == 0
    assert "fast: no option fits in time (pre-check)" in lc.notes


def test_only_the_planners_top_options():
    lc = _LC([_opt(str(i), 1.0, exact_ok=False) for i in range(20)])
    fp = LF.FastPath()
    _plan(fp, lc, _lim())
    assert lc.taken == [str(i) for i in range(12)]


def test_options_not_covered_run_the_planner():
    lc = _LC([_opt("a", 1.0)])
    lc.unc_weight = 1.0
    fp = LF.FastPath()
    assert _plan(fp, lc, _lim()) == (("plan", "full"), "") and lc.full_calls == 1


def test_no_pose_net_uses_the_wide_library_margins():
    fp = LF.FastPath()
    assert (fp.pre_vel, fp.pre_acc) == (LF.LIB_PRE_VEL, LF.LIB_PRE_ACC)
    fp = LF.FastPath(pose=object())
    assert (fp.pre_vel, fp.pre_acc) == (LF.PRE_VEL, LF.PRE_ACC)


def test_with_the_pool_the_same_plan_and_one_take():
    """12-22 (pp-learnplan2): with a usable planner pool, every option is pre-checked first, then the survivors go to
    the planner's _take in one call (their exact solves on the pool) -- the plan the one-at-a-time loop takes."""
    opts = [_opt("a", 30.0), _opt("b", 12.0, exact_ok=False), _opt("c", 5.0), _opt("d", 1.0), _opt("e", 40.0)]
    lc = _LC(list(opts))
    base = _plan(LF.FastPath(pre_vel=1.1, pre_acc=1.3), lc, _lim(10.0))
    lc2 = _LC(list(opts))
    lc2.pool = SimpleNamespace(usable=lambda lc: True)
    takes = []
    take0 = lc2._take
    lc2._take = lambda top, *a, **k: (takes.append([c.name for c in top]), take0(top, *a, **k))[1]
    fp = LF.FastPath(pre_vel=1.1, pre_acc=1.3)
    assert _plan(fp, lc2, _lim(10.0)) == base == (("plan", "c"), "")
    assert takes == [["b", "c", "d"]] and fp.stats["pruned"] == 2
    lc3 = _LC([_opt("a", 30.0)])
    lc3.pool = SimpleNamespace(usable=lambda lc: True)
    plan, why = _plan(LF.FastPath(pre_vel=1.1, pre_acc=1.3), lc3, _lim(10.0))
    assert plan is None and "run-up" in why and lc3.taken == [] and "fast: no option fits in time (pre-check)" in lc3.notes


# --- the pose net ------------------------------------------------------------------------------------------------------
def test_pose_net_round_trip_and_forward(tmp_path):
    from roplay.rally.plan_pose import PoseNet, train

    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 20))
    Y = X[:, 6:13] + 0.1 * np.tanh(X[:, 13:20] - X[:, 6:13]) + 0.05 * X[:, :1]
    msgs = []
    net = train(X, Y, [f"j{i}" for i in range(7)], hidden=(32, 32), epochs=20, log=msgs.append)
    err = np.abs(net.predict(X) - Y).max(1)
    base = np.abs(X[:, 6:13] - Y).max(1)
    assert np.median(err) < 0.5 * np.median(base)
    net.save(tmp_path / "p.npz")
    net2 = PoseNet.load(tmp_path / "p.npz")
    assert np.array_equal(net2.predict(X[:5]), net.predict(X[:5])) and net2.names == net.names
    h = (X[:2] - net.x_mu) / net.x_sd  # reference forward pass
    for i, (W, b) in enumerate(zip(net.W, net.b)):
        h = h @ W + b
        h = np.tanh(h) if i < len(net.W) - 1 else h
    assert np.allclose(net.predict(X[:2]), X[:2, 6:13] + h * net.y_sd)
