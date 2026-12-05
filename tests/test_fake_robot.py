import pytest

from roplay.embodiment import load_profile, make_end_effector
from roplay.robot import FakeRobot, Robot, SafetyViolation

P = load_profile("agibot_g2_omnipicker")
ARM = P.arms["right"].joints


def robot():
    return FakeRobot(P, start={ARM[3]: -0.5})


def test_fake_implements_interface():
    assert isinstance(robot(), Robot)


def test_servo_within_limits_and_step_cap():
    r = robot()
    q = r.joint_positions(ARM)
    for _ in range(10):
        q[0] += 0.002  # 0.2 rad/s at 100 Hz, under the 0.3 rad/s cap
        r.servo(ARM, q)
    assert r.joint_positions(ARM)[0] == pytest.approx(0.02)
    assert r.now() == pytest.approx(0.09)
    assert not r.health()


def test_servo_rejects_big_step():
    r = robot()
    q = r.joint_positions(ARM)
    q[0] += 0.01  # 1 rad/s
    with pytest.raises(SafetyViolation):
        r.servo(ARM, q)
    assert r.health()


def test_elbow_must_not_straighten():
    r = robot()
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[3]], [-0.05], vel=0.1)


def test_wrist_diamond():
    r = robot()
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[5], ARM[6]], [0.97, 0.97], vel=0.2)  # 1.94 > 1.92


def test_watchdog_gap_faults_and_stays_faulted():
    r = robot()
    q = r.joint_positions(ARM)
    r.servo(ARM, q)
    with pytest.raises(SafetyViolation):
        r.advance(0.020)  # 20 ms gap > 15 ms
    with pytest.raises(SafetyViolation):
        r.servo(ARM, q)


def test_end_servo_then_pause_is_fine():
    r = robot()
    q = r.joint_positions(ARM)
    r.servo(ARM, q)
    r.end_servo()
    r.advance(1.0)
    r.servo(ARM, q)
    assert not r.health()


def test_move_joints_takes_time_and_caps_velocity():
    r = robot()
    r.move_joints([ARM[0]], [0.1], vel=0.1)
    assert r.now() == pytest.approx(1.0)
    with pytest.raises(SafetyViolation):
        r.move_joints([ARM[0]], [0.2], vel=1.0)


def test_gripper_grasp_and_holding():
    r = robot()
    g = make_end_effector(r, "right_tool")
    g.open_to(0.108)
    assert r.entries("end_effector")[-1].data["command"] == [pytest.approx(-0.72)]
    r.place_object_between_fingers("right_tool", 0.088)
    g.grasp(0.088)
    assert g.is_holding()
    r.place_object_between_fingers("right_tool", None)  # slipped out
    assert not g.is_holding()
    with pytest.raises(ValueError):
        g.open_to(0.15)  # wider than the OmniPicker opens


def test_gripper_command_out_of_range_rejected():
    r = robot()
    with pytest.raises(SafetyViolation):
        r.command_end_effector("right_tool", [-1.0])


def test_character_and_base_are_logged():
    r = robot()
    r.say("Seriously? Fine.")
    r.set_led((255, 40, 0))
    r.move_base_to(1.0, 0.5, 0.0)
    assert [e.kind for e in r.log] == ["say", "led", "move_base_to"]
    assert r.base_pose() == (1.0, 0.5, 0.0)
