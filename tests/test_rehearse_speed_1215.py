"""Rehearsal speed 12-15 (docs/research/rehearse_speed_1215.md): the arm IK's solve memo gives the very answer a fresh
solve gives, leaves the solver's state as a fresh solve does, and never answers for another state, arm or holding."""

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion import ArmIK  # noqa: E402

P = load_profile("agibot_g2_omnipicker")


@pytest.fixture(scope="module")
def twin():
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import ready_ctrl

    m = load_model().compile()
    d = mujoco.MjData(m)
    ctrl = ready_ctrl(m, P)
    for i in range(m.nu):
        d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = ctrl[i]
    return m, d


def _same(a, b):
    assert a.q == b.q and a.ok == b.ok and a.pos_err == b.pos_err and a.rot_err == b.rot_err
    assert a.iters == b.iters and a.problems == b.problems and a.natural == b.natural


def _targets(ik):
    p, quat = ik.fk(frame="base")
    # reachable, a few cm off, and out of reach (the restarts run)
    return [(p + np.array([-0.05, 0.0, 0.05]), quat), (p + np.array([0.02, -0.03, 0.0]), quat),
            (p + np.array([0.6, 0.0, 0.0]), quat)]


def test_a_memo_hit_is_the_very_solve(twin, monkeypatch):
    m, d = twin
    monkeypatch.setenv("ROPLAY_IK_MEMO", "0")
    fresh = ArmIK(P, m, "right")
    fresh.sync(d.qpos)
    want = [fresh.solve(p, q, frame="base") for p, q in _targets(fresh)]
    monkeypatch.setenv("ROPLAY_IK_MEMO", "1")
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    for k in range(2):  # the first pass solves, the second is answered from the memo
        for (p, q), w in zip(_targets(ik), want, strict=True):
            before = ik.cfg.q.copy()
            got = ik.solve(p, q, frame="base")
            _same(got, w)
            assert np.array_equal(ik.cfg.q, before)  # (the state as a fresh solve leaves it: untouched)
            got.q["idx61_arm_r_joint1"] = 99.0  # a caller editing its answer doesn't edit the memo
            got.problems.append("x")
    assert len(ik._solve_memo) == 3


def test_the_memo_never_answers_for_another_state_arm_or_holding(twin):
    m, d = twin
    shared: dict = {}
    r, l_ = ArmIK(P, m, "right"), ArmIK(P, m, "left")
    for ik in (r, l_):
        ik._solve_memo = shared
        ik.sync(d.qpos)
    p, quat = r.fk(frame="base")
    k0 = r._solve_key(p, quat, "base", None, (), 300, None, True)
    assert l_._solve_key(p, quat, "base", None, (), 300, None, True) != k0  # another arm
    r.held = ("obj_1",)
    assert r._solve_key(p, quat, "base", None, (), 300, None, True) != k0  # holding something
    r.held = ()
    assert r._solve_key(p, quat, "base", None, ("obj_1",), 300, None, True) != k0  # may touch the item
    assert r._solve_key(p, quat, "base", {"idx61_arm_r_joint1": 0.1}, (), 300, None, True) != k0  # a seed
    q2 = d.qpos.copy()
    q2[0] += 1e-12  # the scene moved by a round-off
    r.sync(q2)
    assert r._solve_key(p, quat, "base", None, (), 300, None, True) != k0
    r.sync(d.qpos)
    assert r._solve_key(p, quat, "base", None, (), 300, None, True) == k0
    r.m.geom_size[0, 0] += 1e-6  # the model's geometry changed
    try:
        assert r._solve_key(p, quat, "base", None, (), 300, None, True) != k0
    finally:
        r.m.geom_size[0, 0] -= 1e-6


def test_the_batched_ik_row_memo_gives_each_row_its_very_answer(twin, monkeypatch):
    """ArmChain.ik with a row memo: rows seen before (in another batch, in another order) and new rows solved in a
    smaller batch give the very numbers the whole batch solved without a memo gives."""
    from roplay.motion.grasp_search import ArmChain

    m, d = twin
    ch = ArmChain(m, P, "right", d.qpos)
    rng = np.random.default_rng(3)
    n = 40
    Q0 = ch.project(np.tile(ch.q_now[ch.nt:], (n, 1)) + rng.uniform(-0.4, 0.4, (n, 7)))
    T = ch.q_now[:ch.nt]
    Qt = ch.project(Q0 + rng.uniform(-0.3, 0.3, (n, 7)))
    P_, R_, _ = ch.fk(ch.full(Qt, T))
    P_ = P_ + rng.uniform(-0.05, 0.05, P_.shape)  # some out of reach
    monkeypatch.setenv("ROPLAY_IK_MEMO", "0")
    want = ch.ik(P_, R_, Q0, T, q_pref=ch.q_now[ch.nt:])
    monkeypatch.setenv("ROPLAY_IK_MEMO", "1")
    ch.row_memo = {}
    first = np.arange(0, n, 3)  # a third seen first, in its own batch
    got1 = ch.ik(P_[first], R_[first], Q0[first], T, q_pref=ch.q_now[ch.nt:])
    for a, b in zip(got1, want, strict=True):
        assert np.array_equal(a, b[first])
    perm = rng.permutation(n)  # then all of them, shuffled: the seen ones from the memo, the rest solved
    got = ch.ik(P_[perm], R_[perm], Q0[perm], np.tile(T, (n, 1)), q_pref=ch.q_now[ch.nt:])
    for a, b in zip(got, want, strict=True):
        assert np.array_equal(a, b[perm])
    assert len(ch.row_memo) == n
    # a batch over several torso poses is solved whole (no memo rows used or kept)
    T2 = np.tile(T, (n, 1))
    T2[::2] += 0.01
    before = dict(ch.row_memo)
    ch.ik(P_, R_, Q0, T2, q_pref=ch.q_now[ch.nt:])
    assert ch.row_memo == before
