"""Arm IK: reaches, keeps elbows natural, never breaks a safety rule, keeps clear of things."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("mink")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile  # noqa: E402
from roplay.motion import ArmIK  # noqa: E402
from roplay.motion.ik import COLLISION_GAP  # noqa: E402
from roplay.robot.safety import position_violations  # noqa: E402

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


def _random_reachable(ik, d, rng):
    """A TCP pose we know is reachable: FK of a random safe, collision-free arm pose."""
    from roplay.sim.view import READY

    while True:
        q = {n: READY[n] + rng.uniform(-0.5, 0.5) for n in ik.joints}
        if position_violations(P, q):
            continue
        ik.sync(d.qpos)
        ik.set_joints(q)
        if ik.min_gap() < 0.02:
            continue
        p, quat = ik.fk(frame="base")
        ik.sync(d.qpos)
        return p, quat


@pytest.mark.parametrize("arm", ["right", "left"])
def test_reaches_known_reachable_poses_within_3mm_2deg_and_stays_safe(twin, arm):
    m, d = twin
    ik = ArmIK(P, m, arm)
    rng = np.random.default_rng(1 if arm == "right" else 2)
    ok = 0
    n = 25
    for _ in range(n):
        p, quat = _random_reachable(ik, d, rng)
        r = ik.solve(p, quat, frame="base")
        assert not position_violations(P, r.q), r.q  # never, even when it misses
        if r.ok:
            assert r.pos_err < 0.003 and r.rot_err < math.radians(2)
            ok += 1
    assert ok >= n - 1, f"{ok}/{n}"


def test_solve_leaves_the_current_state_alone(twin):
    m, d = twin
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    before = ik.arm_q()
    p, quat = ik.fk(frame="base")
    ik.solve(p + np.array([-0.05, 0.0, 0.05]), quat, frame="base")
    assert ik.arm_q() == before


def test_elbows_hang_lower_than_plain_ik(twin):
    m, d = twin
    nat, bare = ArmIK(P, m, "right"), ArmIK(P, m, "right", elbow=False)
    nat.sync(d.qpos)
    _, quat = nat.fk(frame="base")
    rng = np.random.default_rng(0)
    drops = []
    for _ in range(15):
        p = np.array([rng.uniform(0.50, 0.70), rng.uniform(-0.35, -0.05), rng.uniform(0.80, 0.95)])
        z = []
        for ik in (nat, bare):
            ik.sync(d.qpos)
            r = ik.solve(p, quat, frame="base")
            assert r.ok, r.problems
            ik.set_joints(r.q)
            z.append(ik.cfg.get_transform_frame_to_world(ik.elbow_body, "body").translation()[2])
        drops.append(z[1] - z[0])
    assert np.mean(drops) > 0.05 and min(drops) > -0.01


def test_streaming_respects_the_joint_speed_cap_and_arrives(twin):
    m, d = twin
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    p0, quat = ik.fk(frame="base")
    target = p0 + np.array([-0.08, 0.05, 0.10])
    cap = P.control.max_joint_vel_rad_s * 0.01 + 1e-9
    prev = ik.arm_q()
    for _ in range(800):
        q = ik.step(target, quat, frame="base", dt=0.01)
        assert max(abs(q[j] - prev[j]) for j in q) <= cap
        assert not position_violations(P, q)
        prev = q
    assert np.linalg.norm(ik.fk(frame="base")[0] - target) < 0.003


def test_keeps_clear_of_the_table_and_reports_it():
    from roplay.sim.scene import build

    scene, m, d = build(0, "demo_booth", start="fries")
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    top = ik.cfg.data.site("table_fries_top").xpos
    _, quat = ik.fk(frame="base")
    below = ik._base().inverse().apply(top) + np.array([0.0, -0.25, -0.05])  # 5 cm into the table
    below[0] = 0.62
    r = ik.solve(below, quat, frame="base")
    assert not r.ok and any("misses" in p for p in r.problems)
    ik.set_joints(r.q)
    assert ik.min_gap() > COLLISION_GAP * 0.5  # the IK's own "too close" line


def test_move_tcp_streams_a_straight_line_through_the_robot_safety_checks():
    from roplay.motion.cartesian import move_tcp
    from roplay.sim.robot import SimRobot

    r = SimRobot(0, "demo_booth", start="fries")
    ik = ArmIK(r.profile, r.m, "right")
    ik.sync(r.d.qpos)
    p0, quat = ik.fk(frame="base")
    target = p0 + np.array([-0.06, 0.04, 0.08])
    err = move_tcp(r, ik, target, quat, sync_qpos=r.d.qpos)
    assert err < 0.002
    r.advance(0.5)
    ik.sync(r.d.qpos)
    assert np.linalg.norm(ik.fk(frame="base")[0] - target) < 0.006  # the physical arm, after settling
    assert not r.health() and not r.bumps()


def test_shape_change_weights_the_shoulder_swing():
    from roplay.motion.ik import SHOULDER_WEIGHT, shape_change

    js = ["j1", "j2", "j3"]
    a = {"j1": 0.0, "j2": 0.0, "j3": 0.0}
    assert shape_change(js, a, {"j1": 1.0, "j2": 0.0, "j3": 0.0}) == pytest.approx(SHOULDER_WEIGHT)
    assert shape_change(js, a, {"j1": 0.0, "j2": 1.0, "j3": -1.0}) == pytest.approx(2.0)


def test_of_the_restarts_that_reach_the_nearest_arm_shape_wins(twin, monkeypatch):
    """A solve that only misses from its own starts restarts from random ones; of those that reach, the one
    nearest the start (ik.shape_change) is kept, not the first (a flipped shoulder swung joint 1 by 2-3 rad)."""
    from roplay.motion import ik as IK

    m, d = twin
    ik = ArmIK(P, m, "right")
    ik.sync(d.qpos)
    start = ik.arm_q()
    starts = []

    def fake(pos, quat, ignore, max_iters, pref, shaped=True):
        q0 = dict(ik.arm_q())  # where this try starts
        starts.append(q0)
        if len(starts) <= 5:  # the solve's own five starts: a miss
            return IK.IKResult(q=q0, ok=False, pos_err=0.05, rot_err=0.0, iters=1, problems=["misses by 50.0 mm"])
        return IK.IKResult(q=q0, ok=True, pos_err=0.0, rot_err=0.0, iters=1, problems=[])  # a restart: "reaches"

    monkeypatch.setattr(ik, "_solve_once", fake)
    p, quat = ik.fk(frame="world")
    res = ik.solve(p, quat, frame="world", seed=start)
    assert res.ok and len(starts) == 5 + ik.restarts
    near = min(IK.shape_change(ik.joints, start, q) for q in starts[5:])
    assert IK.shape_change(ik.joints, start, res.q) == pytest.approx(near)
    assert near < IK.shape_change(ik.joints, start, starts[5])  # (not simply the first restart)
