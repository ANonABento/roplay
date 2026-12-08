"""The real G2's base under our code: g2base.Base (the drive loop drive.py and RealG2 share) on a
kinematic fake Pnc/TF, and RealG2 driving the twin between stations through the same trip as
the twin itself (fake GDK answered by a SimRobot, odometry with its own origin)."""

import math
import os
import sys
import types

import pytest

from roplay.robot.interface import PathBlocked

G2 = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2")
MODS = ("g2common", "motion_gate", "g2math", "g2base", "real_g2")


from roplay.runtime.navigation.twin_hw import Pnc as _Pnc  # noqa: E402
from roplay.runtime.navigation.twin_hw import TF as _TF  # noqa: E402
from roplay.runtime.navigation.twin_hw import compose as _compose  # noqa: E402
from roplay.runtime.navigation.twin_hw import gdk_module as _g  # noqa: E402
from roplay.runtime.navigation.twin_hw import healthy_power as _healthy_power  # noqa: E402

from tests._sim_clock import patch_sleep


@pytest.fixture
def g2mods(tmp_path, monkeypatch):
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in MODS:
        sys.modules.pop(m, None)
    import g2base
    import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test on a fake GDK: no console heartbeat
    yield g2base, motion_gate
    for m in MODS:
        sys.modules.pop(m, None)


# --- the drive loop on a kinematic base ------------------------------------------------------
class _Kin:
    def __init__(self, pose=(0.0, 0.0, 0.0), overshoot=0.0):
        self.pose, self.overshoot = pose, overshoot

    def move(self, dx, dy, dyaw):
        n = math.hypot(dx, dy)
        f = (n + self.overshoot) / n if n > 0 else 0.0
        self.pose = _compose(self.pose, (dx * f, dy * f, dyaw))


def _base(g2base, gate, kin, during=None):
    pnc = _Pnc(kin.move, during)
    robot = types.SimpleNamespace(get_chassis_power_state=_healthy_power, get_whole_body_status=lambda: {"chassis_error": 0})
    b = g2base.Base(_g(), robot, _TF(lambda: kin.pose), pnc, gate, health=lambda r: [], log=lambda s: None,
                    sleep=lambda dt: None)
    return b, pnc


def test_drive_goes_translation_then_turn_and_reports_what_moved(g2mods):
    g2base, gate = g2mods
    kin = _Kin((1.0, 2.0, 0.5))
    b, pnc = _base(g2base, gate, kin)
    assert b.not_ready() is None
    goal = _compose(kin.pose, (0.4, 0.0, 0.3))
    r = b.drive_to(goal)
    assert r.ok, r.why
    assert pnc.sent == [pytest.approx((0.4, 0.0, 0.0)), pytest.approx((0.0, 0.0, 0.3))]
    assert r.moved == pytest.approx([0.4, 0.0, math.degrees(0.3)], abs=0.01)


def test_drive_refuses_past_the_trip_cap_and_a_blocked_base_is_not_retried(g2mods):
    g2base, gate = g2mods
    kin = _Kin()
    b, pnc = _base(g2base, gate, kin)
    r = b.drive_to((2.5, 0.0, 0.0))
    assert not r.ok and "limit" in r.why and not pnc.sent

    def blocked(*leg):
        raise PathBlocked("box")
    b.pnc.move = blocked
    r = b.drive_to((0.3, 0.0, 0.0))
    assert not r.ok and r.blocked and len(pnc.sent) == 1


def test_pause_cancels_and_resume_drives_only_what_is_left(g2mods):
    g2base, gate = g2mods
    kin = _Kin()

    def during(pnc, leg):  # first leg: the base gets 0.1 m along, then the operator pauses
        if len(pnc.sent) == 1:
            kin.move(0.1, 0.0, 0.0)
            gate.pause("operator")
            b.sleep = lambda dt: gate.rearm()  # the operator resumes (RESUME opens the gate) while it waits
            return True
        return False
    b, pnc = _base(g2base, gate, kin, during)
    r = b.drive_to((0.4, 0.0, 0.0))
    assert r.ok, r.why
    assert pnc.cancelled == [1]
    assert pnc.sent[1] == pytest.approx((0.3, 0.0, 0.0))  # the rest, not the whole move again
    assert kin.pose[0] == pytest.approx(0.4)


def test_stop_ends_the_drive(g2mods):
    g2base, gate = g2mods
    kin = _Kin()

    def during(pnc, leg):
        gate.stop("e-stop")
        return True
    b, pnc = _base(g2base, gate, kin, during)
    r = b.drive_to((0.3, 0.0, 0.0))
    assert not r.ok and r.stopped and pnc.cancelled


# --- RealG2 driving the twin -------------------------------------------------------------------
twin = pytest.mark.skipif(os.environ.get("ROPLAY_SKIP_TWIN") == "1", reason="twin tests off")


def _real_on_twin(g2mods, monkeypatch, start="counter", overshoot=0.0, seed=0):
    g2base, gate = g2mods
    sys.path.insert(0, G2)
    import g2common
    import real_g2

    from roplay.runtime.navigation.twin_hw import twin_base
    from roplay.sim.robot import SimRobot

    hw = SimRobot(seed, "demo_booth", start=start, sensor_noise=False)
    gdk, base = twin_base(hw, g2base, gate, g2common.health, overshoot=overshoot)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    robot = real_g2.RealG2(gdk, hw.scene, base=base, log=lambda s: None)
    return hw, robot


@twin
def test_realg2_without_a_base_still_refuses_to_drive(g2mods, monkeypatch, tmp_path):
    g2base, gate = g2mods
    sys.path.insert(0, G2)
    import g2common
    import real_g2

    from roplay.robot.safety import SafetyViolation
    from roplay.runtime.navigation.twin_hw import SimGDK as _SimGDK
    from roplay.sim.robot import SimRobot

    hw = SimRobot(0, "demo_booth", start="counter", sensor_noise=False)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    robot = real_g2.RealG2(_SimGDK(hw), hw.scene, log=lambda s: None)
    with pytest.raises(SafetyViolation, match="doesn't drive"):
        robot.go_to_station("drinks")
    assert robot.base_pose() == (0.0, 0.0, 0.0)


@twin
def test_realg2_drives_the_twin_between_stations_like_the_twin(g2mods, monkeypatch):
    """counter -> drinks -> fries -> trash: the same trip code as the twin, on odometry with its own
    origin, arms and wheels taking turns. Arrives short of each stand spot by DOCK_SHORT (+ a few
    cm), touches nothing on the way, and the mirror's base sits where the twin's really is."""
    from roplay.runtime.navigation.real_base import DOCK_SHORT
    from roplay.sim.view import READY

    hw, robot = _real_on_twin(g2mods, monkeypatch)
    assert robot.base_pose() == pytest.approx(tuple(hw.base_pose()), abs=1e-6)
    touched = set()
    for name in ("drinks", "fries", "trash"):
        rep = robot.go_to_station(name)
        st = hw.venue.stations[name]
        x, y, yaw = hw.base_pose()
        want = DOCK_SHORT if st.table else 0.0
        assert math.hypot(x - (st.stand.x - want * math.cos(st.stand.yaw)),
                          y - (st.stand.y - want * math.sin(st.stand.yaw))) < 0.05, (name, rep)
        assert abs(math.atan2(math.sin(yaw - st.stand.yaw), math.cos(yaw - st.stand.yaw))) < 0.05
        assert robot.base_pose() == pytest.approx(tuple(hw.base_pose()), abs=1e-6)
        mirror = [float(robot.d.qpos[robot.m.jnt_qposadr[robot.m.joint(j).id]]) for j in ("base_x", "base_y")]
        assert mirror == pytest.approx([x, y], abs=1e-6)
        touched |= set(hw.bumps())
        if st.table:  # at a table: the arms are back out at the ready pose to work
            q = robot.joint_positions(list(READY))
            assert max(abs(a - b) for a, b in zip(q, READY.values())) < 0.05
        assert not rep.fold_while_moving and not rep.unfold_while_moving
    assert not touched, touched
    assert not hw.faults and not robot.violations
    kinds = [e.kind for e in robot.log]
    assert "drive" in kinds and "dock" in kinds


@twin
def test_realg2_overshooting_drive_still_touches_nothing(g2mods, monkeypatch):
    """The real drive overshoots 4-6 cm (11-30): every translation here goes 5 cm too far."""
    hw, robot = _real_on_twin(g2mods, monkeypatch, overshoot=0.05)
    for name in ("drinks", "counter"):
        robot.go_to_station(name)
        assert not hw.bumps(), (name, hw.bumps())
    assert not hw.faults


def test_drive_cli_moves_and_prints_its_result_line(g2mods, monkeypatch, capsys):
    """drive.py (the console's drive buttons) on the shared loop: `move` and `check` end with the
    same RESULT line as before."""
    import contextlib
    import json

    g2base, gate = g2mods
    import drive
    import g2common

    kin = _Kin((0.3, -0.2, 1.0))
    pnc = _Pnc(kin.move)
    robot = types.SimpleNamespace(
        get_chassis_power_state=_healthy_power,
        get_motion_control_status=lambda: types.SimpleNamespace(error_code=0, error_msg=""),
        get_whole_body_status=lambda: {"chassis_error": 0},
        get_joint_states=lambda: {"states": [{"name": "idx61_arm_r_joint1", "position": 0.0, "error_code": 0}]})
    g = types.SimpleNamespace(NaviReq=_g().NaviReq, Robot=lambda: robot, TF=lambda: _TF(lambda: kin.pose),
                              Pnc=lambda: pnc)
    monkeypatch.setattr(g2common, "gdk", lambda: contextlib.nullcontext(g))
    patch_sleep(monkeypatch, g2base, lambda s: None)
    monkeypatch.setattr(g2base, "SETTLE_S", 0.0)

    def result():
        line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("RESULT ")][-1]
        return json.loads(line[len("RESULT "):])

    assert drive.main(["drive.py", "check"]) == 0
    r = result()
    assert r["ok"] and r["pose"] == pytest.approx([0.3, -0.2, math.degrees(1.0)], abs=0.01)
    assert drive.main(["drive.py", "move", "0.2", "0", "30"]) == 0
    r = result()
    assert r["ok"] and r["moved"] == pytest.approx([0.2, 0.0, 30.0], abs=0.01) and not r["blocked"]
    assert pnc.sent == [pytest.approx((0.2, 0.0, 0.0)), pytest.approx((0.0, 0.0, math.radians(30)))]
