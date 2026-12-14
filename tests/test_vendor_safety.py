"""Operator-mode gestures under the vendor's own limits AND its own safety layer (user 12-12, "match the vendor").

The interlock (gesture_player.vendor_use / use_for_play): the vendor's per-joint limits only when the session is
operator mode AND the vendor's contact detection reads back ON at MEDIUM or more -- else the session's caps, with why.
A contact trip mid-play latches the gate to STOP and the record says "contact". NEAR is unchanged. Against the stubbed
vendor GDK of tests/test_real_g2.py (plus the vendor's collision-detection getter and motion-control status): nothing
reaches a robot."""

import types

import numpy as np
import pytest

from tests.test_gesture_player import HeadArm, R_ARM, _cfg, _swing
from tests.test_real_g2 import _joints, g2  # noqa: F401  (the stubbed GDK and its fixture)

from roplay.embodiment.profile import HARD_CEILING_RAD_S, load_profile, vendor_joint_limits
from roplay.runtime.g2 import g2math
from roplay.runtime.g2 import gesture_player as GP
from roplay.runtime.g2 import vendor_safety as VS


@pytest.fixture(autouse=True)
def _clear_step_on(monkeypatch):
    """These tests pin the clear step on (robot_play.yaml require_clearance: off on the robot since 12-12)."""
    from roplay.runtime.g2 import gesture_player as _GP

    real = _GP.load_config
    monkeypatch.setattr(_GP, "load_config", lambda *a, **k: {**real(*a, **k), "require_clearance": True})


COLLISION = 0x0103040000000002  # MC_SAFETY_COMMON_EXTERNAL_COLLISION


class VendorArm(HeadArm):
    """The stub plus the vendor's contact detection config and its motion-control status (mode 1 servo, control
    mode 3 joint impedance: what the robot read 12-12). `trip_at`: after that many servo commands the vendor trips
    (error set, the arm switched to position control) and holds the arm (commands ignored)."""

    def __init__(self, joints, enabled=False, sensitivity=3, **kw):
        super().__init__(joints, **kw)
        self.cd = types.SimpleNamespace(is_enabled=enabled, sensitivity=sensitivity, checkout_timeout_ms=5)
        self.status = dict(mode=1, control_mode=3, error_code=0, error_msg="", arm_disturbance_force=[0.0] * 14)
        self.trip_at = None
        self.cd_reads = 0

    def get_collision_detection_config(self):
        self.cd_reads += 1
        return types.SimpleNamespace(**vars(self.cd))

    def get_motion_control_status(self):
        return types.SimpleNamespace(**self.status, frame_names=[], collision_pairs_1=[], collision_pairs_2=[])

    def joint_servo_control(self, req):
        if self.status["error_code"]:  # (the vendor holds the arm in STOP: a command does nothing)
            return 0
        rc = super().joint_servo_control(req)
        if self.trip_at is not None and len(self.sent) >= self.trip_at:
            self.status.update(mode=0, control_mode=1, error_code=COLLISION,
                               error_msg="MC_SAFETY_COMMON_EXTERNAL_COLLISION", arm_disturbance_force=[5.0] * 14)
        return rc


@pytest.fixture
def vrig(g2, monkeypatch):  # noqa: F811
    """(arm, gate, make): make(operator=True, enabled=..., sensitivity=...) -> a RealG2 on a VendorArm."""
    _, real_g2, gate = g2
    from roplay.sim.tabletop import load, to_scene
    from tests.test_real_g2 import SCENE

    import sys

    made = []
    monkeypatch.setenv("ROPLAY_LOOKAHEAD", "0")

    def make(operator=True, enabled=True, sensitivity=2):
        if operator:
            monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")
        else:
            monkeypatch.delenv("ROPLAY_OPERATOR_ONLY", raising=False)
        arm = VendorArm(_joints(), enabled=enabled, sensitivity=sensitivity)
        sys.modules["agibot_gdk"].Robot = lambda: arm
        robot = real_g2.RealG2(arm, to_scene(load(str(SCENE))), log=lambda *a: None)
        made.append(robot)
        gate.rearm()
        return arm, robot

    yield gate, make
    for r in made:
        r.release()


def _vplan(robot, rows, klass="vendor_limits"):
    """A plan rehearsed at `klass` (vendor_limits: the vendor's limits, no link limit) from the robot's joints now."""
    P = robot.profile
    every = list(P.joints)
    s = dict(zip(every, robot.joint_positions(every)))
    return GP.Plan(list(R_ARM), 1.0 / P.control.joint_servo_rate_hz, np.asarray(rows, float), [[0, "play"]], s,
                   gesture="vtest", rehearsed=GP.rehearsed_speed(P, klass, None))


def _fast(robot):
    """The right wrist (joint 7, vendor 4.7 rad/s) out 0.2 rad and back in 0.25 s: a 2.5 rad/s peak -- over the 2.0
    HARD_CEILING and the 1.5 operator cap, under the vendor's limit."""
    rows = _swing(robot, R_ARM, 0.2, 25)
    top = float(np.abs(np.diff(rows[:, -1])).max()) * 100.0
    assert HARD_CEILING_RAD_S < top < 4.7
    return rows, top


# --- the numbers -------------------------------------------------------------------------------------------------------
def test_the_thor_numbers_match_the_profiles_vendor_limits():
    P = load_profile("agibot_g2_omnipicker")
    lim = vendor_joint_limits(P)
    assert lim and set(lim) == set(P.gesture_envelope.joints)
    for j, x in lim.items():
        assert g2math.vendor_joint_vel(j) == pytest.approx(x.vel_rad_s), j
        assert x.vel_rad_s <= g2math.ARM_FIRMWARE_VEL
    assert g2math.vendor_joint_vel("idx31_gripper_l_inner_joint1") is None
    assert g2math.CONTACT_SENSITIVITY == {"low": 1, "medium": 2, "high": 3}
    assert g2math.VENDOR_CONTACT_SENSITIVITY_MIN == 2 and g2math.VENDOR_CONTACT_CHECKOUT_MS == 10
    assert g2math.contact_detection_ok(False, 2) and "OFF" in g2math.contact_detection_ok(False, 2)
    assert "less sensitive" in g2math.contact_detection_ok(True, 1)
    assert g2math.contact_detection_ok(True, 2) is None and g2math.contact_detection_ok(True, 3) is None


def test_the_vendor_limits_class_is_the_vendors_numbers_and_nothing_else():
    from roplay.factory.gesture import speeds
    from roplay.motion.ik import _vel_margin

    P = load_profile("agibot_g2_omnipicker")
    J = ["idx61_arm_r_joint1", "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx11_head_joint1", "idx02_body_joint2"]
    c, where = speeds.caps(P, speeds.VENDOR_LIMITS, J)
    assert speeds.VENDOR_LIMITS in speeds.names(P) and where["class"] == speeds.VENDOR_LIMITS
    assert np.allclose(c.vel, np.array([3.9, 3.6, 4.7, 2.5, 1.21]) * _vel_margin())
    assert np.allclose(c.acc, [17.44, 20.0, 17.44, 40.0, 2.0])
    assert c.link is None and c.cap == pytest.approx(4.7) and c.cap > HARD_CEILING_RAD_S
    twin = speeds.twin_profile(P, c, speeds.VENDOR_LIMITS)
    assert twin.speed_caps.near_link_speed_m_s is None  # (the twin rehearses with the link-point limit off)
    assert GP.rehearsed_speed(P, speeds.VENDOR_LIMITS, None) == (pytest.approx(4.7), None)


# --- the interlock -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("operator,enabled,sens,why", [
    (False, True, 2, "not operator"),
    (True, False, 2, "contact detection is OFF"),
    (True, True, 1, "less sensitive"),
])
def test_without_contact_detection_or_operator_mode_it_falls_back_and_says_why(vrig, operator, enabled, sens, why):
    gate, make = vrig
    arm, robot = make(operator=operator, enabled=enabled, sensitivity=sens)
    use, reason, _ = GP.vendor_use(robot, _cfg())
    assert use is None and why in reason
    use = GP.use_for_play(robot, _cfg())
    assert use.get("limits") is None and use["cap_rad_s"] <= HARD_CEILING_RAD_S
    assert GP.class_for_use(use) == ("envelope" if operator else "near")
    if operator:
        assert use["vendor"]["on"] is False and why in use["vendor"]["why"]
    rows, _ = _fast(robot)
    rec = GP.play(robot, _vplan(robot, rows), _cfg(), use=use)
    assert not rec["ok"] and not rec["moved"] and rec["abort"]["kind"] == "refused" and not arm.sent
    if operator:  # (the record says why the vendor's limits were not used)
        assert "the vendor's limits are not in use" in rec["why"] and why in rec["why"]
        assert rec["speed"]["in_use"]["vendor"]["why"]


def test_switched_off_in_the_config_it_falls_back(vrig):
    _, make = vrig
    _, robot = make()
    use, reason, _ = GP.vendor_use(robot, _cfg(vendor_limits=False))
    assert use is None and "switched off" in reason


def test_contact_detection_on_in_operator_mode_plays_under_the_vendors_limits(vrig):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    use = GP.use_for_play(robot, _cfg())
    assert use["limits"] == "vendor" and use["link_m_s"] is None and GP.class_for_use(use) == "vendor_limits"
    assert use["joint_caps"]["idx67_arm_r_joint7"] == pytest.approx(4.7) and use["contact_detection"]["enabled"]
    assert arm.cd_reads == 1  # (one getter at the start of the play)
    rows, top = _fast(robot)
    rec = GP.play(robot, _vplan(robot, rows), _cfg(), use=use)
    assert rec["ok"], rec["why"]
    sent = np.array([q for n, q in arm.sent if n == R_ARM])
    step = float(np.abs(np.diff(sent[:, -1])).max()) * 100.0
    assert step > HARD_CEILING_RAD_S and step == pytest.approx(top, rel=0.02)  # streamed at its pace, not clipped
    assert rec["vendor_safety"]["trip"] is None and rec["vendor_safety"]["checks"] >= len(rows)
    assert robot.vendor_caps is None and arm.cd_reads >= 2  # (off again; the Servo read the detection itself too)
    # a joint over its own vendor limit is still refused before moving
    slow = _vplan(robot, _swing(robot, R_ARM, 0.2, 25, col=1))  # joint 2 (3.9) at ~2.5: fine
    assert GP.check_plan(slow, robot, _cfg(), use) == []
    over = _vplan(robot, _swing(robot, R_ARM, 0.3, 15, col=1))  # joint 2 at ~6.3 rad/s
    assert any("vendor limit" in p for p in GP.check_plan(over, robot, _cfg(), use))


def test_a_contact_trip_mid_play_latches_stop_and_is_recorded(vrig):
    gate, make = vrig
    arm, robot = make()
    rows = _swing(robot, R_ARM, 0.2, 200)
    arm.trip_at = 60
    rec = GP.play(robot, _vplan(robot, rows), _cfg(), use=GP.use_for_play(robot, _cfg()))
    assert not rec["ok"] and rec["moved"] and rec["fatal"] and rec["abort"]["kind"] == "contact"
    assert "contact" in rec["why"] and rec["contact"]["kind"] == "contact"
    assert rec["contact"]["now"]["error_code"] == COLLISION and rec["contact"]["now"]["control_mode"] == 1
    assert len(arm.sent) <= 62  # the stream ended at the trip
    assert gate.state()[0] == "stop" and "contact" in gate.state()[1]  # latched: nothing restarts by itself
    assert robot.vendor_caps is None and not gate.owns_motion()
    again = GP.play(robot, _vplan(robot, _swing(robot, R_ARM, 0.02, 50)), _cfg(), use=GP.use_for_play(robot, _cfg()))
    assert not again["ok"] and not again["moved"]  # (the vendor's error set and our gate at STOP)


def test_a_vendor_error_already_set_refuses_before_moving(vrig):
    _, make = vrig
    arm, robot = make()
    arm.status.update(error_code=COLLISION, error_msg="x")
    rec = GP.play(robot, _vplan(robot, _swing(robot, R_ARM, 0.02, 50)), _cfg(), use=GP.use_for_play(robot, _cfg()))
    assert not rec["ok"] and not rec["moved"] and rec["abort"]["kind"] == "vendor" and not arm.sent


# --- NEAR and the robot's own checks -------------------------------------------------------------------------------------
def test_near_is_unchanged(vrig):
    gate, make = vrig
    arm, robot = make(operator=False, enabled=True, sensitivity=3)  # (contact detection on changes nothing at NEAR)
    use = GP.use_for_play(robot, _cfg())
    assert use == GP.speed_in_use(robot) and use["mode"] == "near" and "vendor" not in use
    assert GP.class_for_use(use) == "near"
    with pytest.raises(ValueError, match="operator"):
        robot.use_vendor_limits({"idx67_arm_r_joint7": 4.7})
    near = GP.Plan(list(R_ARM), 0.01, _swing(robot, R_ARM, 0.02, 200), [[0, "play"]],
                   dict(zip(robot.profile.joints, robot.joint_positions(list(robot.profile.joints)))),
                   gesture="n", rehearsed=GP.rehearsed_speed(robot.profile, "near", None))
    assert GP.play(robot, near, _cfg(), use=use)["ok"]
    from roplay.robot.speed_cap import current_link_limit

    assert current_link_limit(robot) == robot.profile.speed_caps.near_link_speed_m_s


def test_realg2_and_the_servo_enforce_the_vendor_limits_per_joint(vrig):
    gate, make = vrig
    arm, robot = make()
    from roplay.robot.safety import SafetyViolation
    from roplay.robot.speed_cap import current_link_limit

    with pytest.raises(ValueError, match="vendor limits"):
        robot.use_vendor_limits({"idx67_arm_r_joint7": 9.0})  # over its rating
    robot.use_vendor_limits({j: x.vel_rad_s for j, x in vendor_joint_limits(robot.profile).items()})
    assert current_link_limit(robot) is None  # (the operator link-point limit is off meanwhile)
    q0 = robot.joint_positions(R_ARM)
    robot.servo(R_ARM, [*q0[:6], q0[6] + 0.03])  # 3.0 rad/s on joint 7 (4.7): allowed
    with pytest.raises(SafetyViolation, match="vendor's per-joint limits"):
        robot.servo(R_ARM, [q0[0] + 0.05, *q0[1:6], q0[6] + 0.03])  # 5.0 rad/s on joint 1 (3.9): refused
    sv = arm  # (the Servo read the contact detection when it took the vendor ceiling)
    assert sv.cd_reads >= 1
    robot.use_vendor_limits(None)
    assert robot.vendor_caps is None and current_link_limit(robot) == robot.profile.speed_caps.operator_link_speed_m_s


def test_the_servo_refuses_the_vendor_ceiling_without_contact_detection(vrig):
    import g2common

    gate, make = vrig
    arm, robot = make(enabled=False)
    sv = g2common.Servo(arm, R_ARM)
    with pytest.raises(ValueError, match="contact detection"):
        sv.allow_vendor_caps([3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 4.7])
    arm.cd.is_enabled = True
    with pytest.raises(ValueError, match="rating"):
        sv.allow_vendor_caps([3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 5.0])
    sv.allow_vendor_caps([3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 4.7])
    assert sv.ceiling() == pytest.approx(4.7)
    sv.max_step = sv.ceiling() / sv.rate
    c0 = list(sv.cmd)
    sv.send([c0[0] + 0.1, *c0[1:]])  # joint 1 asks 10 rad/s: held to its 3.9 by the per-joint clamp
    assert sv.cmd[0] - c0[0] == pytest.approx(0.039, abs=1e-6)
    sv.allow_vendor_caps(None)
    assert sv.ceiling() <= g2math.HARD_CEILING


def test_the_trip_watch_reads_the_vendors_reactions():
    st = dict(mode=1, control_mode=3, error_code=0, error_msg="", arm_disturbance_force=[0.0] * 14)
    r = types.SimpleNamespace(get_motion_control_status=lambda: types.SimpleNamespace(**st))
    w = VS.TripWatch(r)
    assert w.refused() is None and w.check() is None
    st["control_mode"] = 1  # the vendor's documented reaction: position control
    t = w.check()
    assert t["kind"] == "contact" and "contact" in t["why"]
    st.update(control_mode=3)
    w = VS.TripWatch(r)
    st["mode"] = 0
    assert w.check()["kind"] == "mc_error"
    st.update(mode=1, error_code=7, error_msg="something else")
    assert VS.TripWatch(r).refused()


# --- the robot-day commands (stubbed GDK) -------------------------------------------------------------------------------
class ConfigArm(VendorArm):
    def set_collision_detection_config(self, c):
        self.cd = types.SimpleNamespace(is_enabled=c.is_enabled, sensitivity=c.sensitivity,
                                        checkout_timeout_ms=c.checkout_timeout_ms)
        return 0

    def clear_motion_control_error(self):
        self.status.update(mode=1, control_mode=3, error_code=0, error_msg="")
        return 0


def _config_arm(enabled, sensitivity):
    import sys

    arm = ConfigArm(_joints(), enabled=enabled, sensitivity=sensitivity)
    gdk = sys.modules["agibot_gdk"]
    gdk.Robot = lambda: arm
    gdk.CollisionDetectionConfig = lambda: types.SimpleNamespace()
    return arm


def test_on_watch_clear_and_off(g2, monkeypatch, capsys):  # noqa: F811
    _, _, gate = g2
    arm = _config_arm(False, 3)
    assert VS.main(["show"]) == 0 and "NOT allowed" in capsys.readouterr().out
    assert VS.main(["on"]) == 0
    assert arm.cd.is_enabled and arm.cd.sensitivity == 2 and arm.cd.checkout_timeout_ms == 10
    assert "ON and read back" in capsys.readouterr().out
    gate.rearm()
    reads = {"n": 0}
    real = arm.get_motion_control_status

    def status():  # (the push lands after the watch has read its start)
        reads["n"] += 1
        if reads["n"] == 3:
            arm.status.update(control_mode=1, error_code=COLLISION, mode=0)
        return real()

    monkeypatch.setattr(arm, "get_motion_control_status", status)
    assert VS.main(["watch", "1"]) == 0
    assert "TRIP (contact)" in capsys.readouterr().out and gate.state()[0] == "stop"
    assert VS.main(["clear"]) == 0 and arm.status["error_code"] == 0 and "cleared" in capsys.readouterr().out
    assert VS.main(["off"]) == 0 and not arm.cd.is_enabled and arm.cd.sensitivity == 3 and arm.cd.checkout_timeout_ms == 5
    assert "OFF and read back" in capsys.readouterr().out


def test_clear_refuses_unless_the_gate_is_stopped_and_nobody_holds_the_arm(g2, capsys):  # noqa: F811
    _, _, gate = g2
    arm = _config_arm(True, 2)
    arm.status.update(error_code=COLLISION)
    gate.rearm()
    assert VS.main(["clear"]) == 1 and "not at STOP" in capsys.readouterr().out and arm.status["error_code"]
    gate.stop("x")
    gate.own_motion("someone")
    try:
        assert VS.main(["clear"]) == 1 and "holds the motion lock" in capsys.readouterr().out
        assert arm.status["error_code"] == COLLISION
    finally:
        gate.release_motion()


def test_the_one_gesture_command_plays_a_cleared_gesture_under_the_vendors_limits(vrig, tmp_path, capsys):
    """Robot-day step 3's command: refused without --open, refused for an uncleared gesture, and a cleared one
    rehearsed at vendor_limits (operator mode, contact detection on) and played."""
    import json

    from tests.test_factory_bench import _twin_or_skip
    from tests.test_gesture_player import _registry

    _twin_or_skip()
    from roplay.runtime.g2 import real_gestures as RG

    gate, make = vrig
    arm, robot = make()
    reg = _registry(tmp_path, robot)  # nod (cleared), wave (not cleared)
    robot.release()
    assert RG.main([str(reg), "nod"]) == 2 and "--open" in capsys.readouterr().out
    assert RG.main([str(reg), "wave", "--open"]) == 1 and "not cleared" in capsys.readouterr().out
    gate.rearm()
    assert RG.main([str(reg), "nod", "--open"]) == 0
    res = json.loads(capsys.readouterr().out.strip().splitlines()[-1][len("RESULT "):])
    assert res["status"] == "done" and res["speed"]["in_use"]["limits"] == "vendor"
