"""SimRobot: the Robot interface on the twin. Same safety behaviour as FakeRobot, plus physics."""

import math

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
from roplay.sim.g2_model import G2_SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not G2_SRC.exists(), reason="third_party/genie_sim_robot_model not cloned")

from roplay.embodiment import load_profile, make_end_effector  # noqa: E402
from roplay.robot import Robot, SafetyViolation  # noqa: E402

P = load_profile("agibot_g2_omnipicker")
ARM = P.arms["right"].joints


def robot(seed=0, start="counter"):
    from roplay.sim.robot import SimRobot

    return SimRobot(seed, "demo_booth", start=start)


def test_sim_implements_interface():
    assert isinstance(robot(), Robot)


def test_servo_ticks_advance_time_and_the_arm_follows():
    r = robot()
    t0 = r.now()
    q = r.joint_positions(ARM)
    for _ in range(50):
        q[0] += 0.002  # 0.2 rad/s at 100 Hz
        r.servo(ARM, q)
    assert r.now() - t0 == pytest.approx(0.5, abs=1e-6)
    r.end_servo()
    r.advance(0.5)
    assert r.joint_positions(ARM)[0] == pytest.approx(q[0], abs=0.01)  # impedance lag, then settles
    assert not r.health()


def test_servo_rejects_big_step_and_stays_faulted():
    r = robot()
    q = r.joint_positions(ARM)
    q[0] += 0.01  # 1 rad/s
    with pytest.raises(SafetyViolation):
        r.servo(ARM, q)
    assert r.health()
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[0]], [0.0], vel=0.1)


def test_elbow_and_wrist_rules():
    r = robot()
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[3]], [-0.05], vel=0.1)
    r = robot()
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[5], ARM[6]], [0.97, 0.97], vel=0.2)


def test_watchdog_gap_faults_and_freezes_the_arm():
    r = robot()
    q = r.joint_positions(ARM)
    r.servo(ARM, q)
    with pytest.raises(SafetyViolation):
        r.advance(0.020)  # 20 ms gap > 15 ms
    held = r.joint_positions(ARM)
    with pytest.raises(SafetyViolation):
        r.servo(ARM, q)
    r.advance(0.3)
    assert np.allclose(r.joint_positions(ARM), held, atol=0.01)


def test_end_servo_then_pause_is_fine():
    r = robot()
    q = r.joint_positions(ARM)
    r.servo(ARM, q)
    r.end_servo()
    r.advance(1.0)
    r.servo(ARM, q)
    assert not r.health()


def test_move_joints_takes_time_reaches_target_and_caps_velocity():
    r = robot()
    t0, start = r.now(), r.joint_positions([ARM[0]])[0]
    r.move_joints([ARM[0]], [start + 0.1], vel=0.1)
    assert r.now() - t0 == pytest.approx(1.0, abs=0.02)
    r.advance(0.3)
    assert r.joint_positions([ARM[0]])[0] == pytest.approx(start + 0.1, abs=0.01)
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[0]], [start], vel=1.0)


def test_gripper_moves_like_the_ruler_and_rejects_bad_commands():
    r = robot()
    spec = P.end_effectors["right_tool"]
    g = make_end_effector(r, "right_tool")
    g.open_to(0.06)
    r.advance(1.0)
    assert g.width() == pytest.approx(0.06, abs=0.004)
    from roplay.sim.g2_model import fingertip_gap

    assert fingertip_gap(r.m, r.d, "r") == pytest.approx(0.06, abs=0.009)
    for bad in ([0.3], [spec.open_command - 0.1], [float("nan")], [0.0, 0.0]):
        with pytest.raises(SafetyViolation):
            robot().command_end_effector("right_tool", bad)


def test_closing_on_nothing_pushes_less_than_squeezing():
    r = robot()
    r.command_end_effector("right_tool", [P.end_effectors["right_tool"].closed_command])
    r.advance(1.0)
    st = r.end_effector_state("right_tool")
    assert st.position[0] == pytest.approx(0.0, abs=0.01)
    assert st.effort[0] < P.end_effectors["right_tool"].squeeze_effort


def test_no_base_moves_while_streaming_and_led_checked():
    r = robot()
    r.servo(ARM, r.joint_positions(ARM))
    with pytest.raises(SafetyViolation):
        r.move_base_to(0, 0, 0)
    r = robot()
    r.say("hi")
    r.set_led((0, 255, 0))
    assert [e.data["text"] for e in r.entries("say")] == ["hi"]
    with pytest.raises(SafetyViolation):
        r.set_led((0, 300, 0))


def test_paths_go_around_the_furniture():
    from roplay.sim.robot import plan_path
    from roplay.sim.venue import ROBOT_RADIUS, load_venue

    v = load_venue("demo_booth")
    a, b = v.stations["drinks"].stand, v.stations["fries"].stand
    path = plan_path(v, (a.x, a.y), (b.x, b.y))
    assert path[0] == (a.x, a.y) and path[-1] == (b.x, b.y)
    for p, q in zip(path, path[1:]):
        t = np.linspace(0, 1, 50)
        assert np.all(v.clearance(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])) > ROBOT_RADIUS - 2e-3)


def test_navigation_stops_a_little_off_like_the_scene_says():
    r = robot()
    want = r.venue.home
    from roplay.sim.view import TRAVEL

    r.move_joints(list(TRAVEL), list(TRAVEL.values()), vel=0.3)
    r.move_base_to(want.x, want.y, want.yaw)
    x, y, yaw = r.base_pose()
    err = r.scene.robot_errors
    assert 0 < math.dist((x, y), (want.x, want.y)) < 5 * math.sqrt(2) * err.base_stop_sigma
    assert abs(yaw - want.yaw) < 5 * err.base_yaw_sigma


@pytest.mark.parametrize("seed", [0, 3])
def test_going_between_stations_touches_nothing(seed):
    from roplay.sim.venue import stand_in_front

    r = robot(seed)
    start = {it.name: r.d.body(it.name).xpos.copy() for it in r.scene.items}
    for st in ("drinks", "trash", "counter"):
        r.go_to_station(st)
        x, y, _ = r.base_pose()
        if st == "trash":  # no table to dock on: the venue file's spot, navigation error
            w = r.venue.stations[st].stand
            tol = 4 * math.sqrt(2) * r.scene.robot_errors.base_stop_sigma
        else:  # LiDAR dock: lined up on where the table really is (nudged from the file)
            w = stand_in_front(r.venue.tables[r.venue.stations[st].table], r.venue.standoff)
            tol = 0.04
        assert math.dist((x, y), (w.x, w.y)) < tol, st
    assert not r.entries("bump")
    moved = [n for n, p in start.items() if np.linalg.norm(r.d.body(n).xpos - p) > 0.01]
    assert not moved
    assert not r.health()


def test_a_hold_never_targets_a_joint_past_its_safe_range():
    """K15 (twin demo-2 seed 23): a joint read 12 mrad past its margin at a hold used to keep that as
    its hold target, and every later command (any joint) was refused. Now, as the real Servo does, the
    hold target is clamped onto the margin (and a reading that far past is logged as a violation), and
    the commands are checked on the joints they move."""
    import mujoco

    r = robot()
    left = P.arms["left"].joints
    j = left[5]
    lo, hi = P.safe_range(j)
    r.d.qpos[r.m.jnt_qposadr[r.m.joint(j).id]] = lo - 0.012  # read 12 mrad past the low margin
    mujoco.mj_forward(r.m, r.d)
    r._freeze_arms()
    assert r.commanded_positions([j])[0] == pytest.approx(lo)
    assert r.violations and j in r.violations[0] and r.entries("hold_past_margin")
    q = r.joint_positions(ARM)  # another arm streams as usual
    for _ in range(5):
        q[0] += 0.002
        r.servo(ARM, q)
    ql = r.commanded_positions(left)  # and the held arm too, from the margin inward
    for _ in range(5):
        ql[5] += 0.002
        r.servo(left, ql)
    assert not r.health()
