"""Drop planning's reach prune (12-15; the drop search was the rehearsal's biggest piece, rehearse_speed_1215.md):
ArmIK.out_of_reach only ever says "out of reach" for a TCP pose no arm pose reaches (checked against forward
kinematics over random arm and torso poses), a check it prunes fails as the IK's own check fails, and a check it
doesn't prune is the very same check."""

import math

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


@pytest.mark.parametrize("arm", ["right", "left"])
def test_the_bound_never_prunes_a_pose_the_arm_reaches(twin, arm):
    """Every TCP pose forward kinematics gives (arm joints anywhere in their full ranges, the torso anywhere in its
    safe ranges) is within the bound: never pruned, with its orientation or without."""
    m, d = twin
    ik = ArmIK(P, m, arm, collisions=False)
    rb = ik.reach_bound()
    assert rb is not None and 0.4 < rb["L"] < 0.8
    rng = np.random.default_rng(1215)
    torso = list(P.groups.get("body", []))
    worst = -np.inf
    for _ in range(400):
        q = d.qpos.copy()
        for j in torso:
            lo, hi = P.safe_range(j)
            q[m.jnt_qposadr[m.joint(j).id]] = rng.uniform(lo, hi)
        ik.sync(q)
        arm_q = {}
        for j in ik.joints:
            lo, hi = m.jnt_range[m.joint(j).id] if m.jnt_limited[m.joint(j).id] else (-math.pi, math.pi)
            arm_q[j] = rng.uniform(lo, hi)
        p, quat = ik.fk(arm_q)
        assert ik.out_of_reach(p, quat) is None
        assert ik.out_of_reach(p, None) is None
        dd = ik.cfg.data
        a1 = dd.xpos[rb["par"]] + dd.xmat[rb["par"]].reshape(3, 3) @ rb["a1"]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(quat, float))
        worst = max(worst, float(np.linalg.norm(p + R.reshape(3, 3) @ rb["c_tcp"] - a1)) - rb["L"])
    assert worst <= 1e-9  # (the wrist point never further than L: the bound itself, not just with its margins)


def test_a_pruned_target_is_one_the_ik_misses_too(twin):
    m, d = twin
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    p, quat = ik.fk()
    for far in (np.array([0.45, 0.0, 0.0]), np.array([0.0, -0.4, -0.3])):
        why = ik.out_of_reach(p + far, quat)
        assert why is not None and "out of the arm's reach" in why
        assert not ik.solve(p + far, quat).ok
    assert ik.out_of_reach(p, quat) is None  # (where the hand is now: of course not)


def test_no_bound_for_a_solver_that_moves_the_torso(twin):
    m, d = twin
    ik = ArmIK(P, m, "right", torso=list(P.groups.get("body", [])))
    ik.sync(d.qpos)
    assert ik.reach_bound() is None
    p, quat = ik.fk()
    assert ik.out_of_reach(p + np.array([2.0, 0.0, 0.0]), quat) is None  # (says nothing: no prune)


def _check(twin, offset, prune):
    from roplay.motion.stance import GripOption, Stance, Waypoint, verify_in_scene

    m, d = twin
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    p, quat = ik.fk(frame="base")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(quat, float))
    R = R.reshape(3, 3)
    opt = GripOption(waypoints=[Waypoint(p + np.asarray(offset, float), R[:, 2], 15.0),
                                Waypoint(p + np.asarray(offset, float) + np.array([0.0, 0.0, -0.03]), R[:, 2], 15.0)],
                     name="r:t", arm="right", finger=R[:, 1])
    st = Stance(arm="right", torso={}, shift=(0.0, 0.0, 0.0), option=0, score=1.0, com_margin=0.1, cost=0.0)
    return verify_in_scene({"right": ik}, d.qpos.copy(), st, opt, (0.0, 0.0, 0.0), grip_width=None, prune_reach=prune)


def test_verify_in_scene_prunes_only_what_fails_anyway(twin):
    near = [-0.03, 0.0, 0.03]
    a, b = _check(twin, near, False), _check(twin, near, True)  # in reach: the very same check
    assert a.ok == b.ok and a.q == b.q and a.problems == b.problems
    assert np.array_equal(a.quat, b.quat)
    far = [0.5, 0.0, 0.0]
    a, b = _check(twin, far, False), _check(twin, far, True)
    assert not a.ok and not b.ok  # out of reach: failed both ways
    assert a.problems[0].startswith("waypoint 0: ") and b.problems[0].startswith("waypoint 0: out of the arm's reach")
    assert b.miss is None and a.miss is not None  # (no miss: _verify_one prunes only when nothing reads it)


def test_plan_with_prunes_only_where_no_step_or_lean_reads_the_miss(twin, monkeypatch):
    """_verify_one asks verify_in_scene to prune only when neither the base step nor the lean follows a failed check."""
    from roplay.motion import stance as st_mod

    seen = []

    def fake_verify(iks, qpos, cand, opt, base_pose, touch=(), grip_width="max", prune_reach=False):
        seen.append(prune_reach)
        return st_mod.Check(ok=True, q=[], problems=[], body_gap=1.0)

    monkeypatch.setattr(st_mod, "verify_in_scene", fake_verify)

    class G:  # (just what _verify_one reads)
        _verify_one = st_mod.GrabPlanner._verify_one
        _reach_miss = staticmethod(lambda *a: None)
        _lines = staticmethod(lambda *a: None)

        def __init__(self, base, torso):
            self.allow_base, self.allow_torso, self._prune_reach, self.iks = base, torso, True, {}
            self.chooser = type("C", (), {"torso_joints": ["j"]})()

    cand = st_mod.Stance(arm="right", torso={}, shift=(0.0, 0.0, 0.0), option=0, score=1.0, com_margin=0.1, cost=0.0)
    opt = st_mod.GripOption(waypoints=[], name="r:x", arm="right")
    for base, torso, want in ((False, False, True), (True, False, not st_mod.REFINE_STEPS),
                              (False, True, not st_mod.TORSO_REFITS)):
        seen.clear()
        G(base, torso)._verify_one(cand, [cand], [opt], None, (), 0.05, (0.0, 0.0, 0.0), None, None, None,
                                    lambda i: None)
        assert seen == [want]
