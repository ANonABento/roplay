"""nav4 follow-me polish: the head keeps the person in view (ROPLAY_FOLLOW_HEAD=1, head yaw only, the maker's head speed
under the joint cap), the track re-finds a person who turned while hidden, LOST is said, the stop / go gaps hold."""

from __future__ import annotations

import math
import types

import pytest

from roplay.runtime.navigation import follow_head as fh
from roplay.runtime.navigation.base_limits import PED_RESUME, PED_STOP
from roplay.runtime.navigation.follow import COAST_S, LOST_LINE, PersonTrack


def test_slew_holds_the_speed_and_acceleration_and_never_overshoots():
    s = fh.HeadSlew(vel=0.3, acc=3.4)
    prev, v_prev, dt = 0.0, 0.0, 0.05
    for _ in range(200):
        y = s.step(1.0, dt)
        v = (y - prev) / dt
        landing = y == 1.0 and prev != 1.0  # (the tick it lands: the last speed step may be up to 2 x acc x dt)
        assert abs(v) <= 0.3 + 1e-9 and abs(v - v_prev) <= (2 if landing else 1) * 3.4 * dt + 1e-9 and y <= 1.0
        prev, v_prev = y, v
    assert s.yaw == pytest.approx(1.0)
    assert fh.HeadSlew(vel=1e9, acc=1e9).step(5.0, dt) == pytest.approx(fh.HEAD_YAW_MAX)  # inside the vendor limit


def test_the_track_coasts_then_holds_and_its_gate_grows_while_unseen():
    tr = PersonTrack(0.0, (2.0, 0.0))
    tr.vx = 1.0
    assert tr.predict(0.2) == pytest.approx((2.2, 0.0))
    assert tr.predict(5.0) == pytest.approx((2.0 + COAST_S, 0.0))  # held, not run on for 5 m
    assert tr.gate(0.0) < tr.gate(0.5) < tr.gate(10.0) == pytest.approx(2.0)


class _Gate:
    def __init__(self):
        self.closed, self.busy, self.moving, self.still = None, None, [], 0

    def check(self):
        if self.closed:
            raise RuntimeError(self.closed)

    def require_deadman(self):
        pass

    def head_busy(self):
        return self.busy

    def head_moving(self, who, until):
        self.moving.append(who)

    def head_still(self):
        self.still += 1


class _Robot:
    """A RealG2 stand-in: only what RobotHead may touch (no servo / arm path at all)."""

    def __init__(self):
        self.gate = _Gate()
        self.guard = types.SimpleNamespace(before_command=lambda: None)
        self.sent = []
        self.robot = types.SimpleNamespace(move_head_joint_servo=lambda q, dt: self.sent.append((list(q), dt)) or 0)
        self.speed_cap = None
        self.profile = None

    def joint_positions(self, names):
        assert list(names) == list(fh.HEAD_JOINTS)
        return [0.0, 0.01, -0.2]

    def servo(self, *a, **k):  # the arm path: must never be called
        raise AssertionError("RobotHead used the arm stream")


@pytest.fixture
def robot(monkeypatch):
    import roplay.robot.speed_cap as sc

    monkeypatch.setattr(sc, "current_cap", lambda r: 0.3)
    return _Robot()


def test_robot_head_sends_the_yaw_alone_at_the_cap_and_yields_to_stops(robot):
    h = fh.RobotHead(robot, dt=0.05, say_log=lambda s: None)
    assert h.slew.vel == pytest.approx(fh.FOLLOW_HEAD_VEL) == pytest.approx(0.66)  # the maker's, not the 0.3 cap (user 12-15)
    for _ in range(10):
        h(1.0)
    assert len(robot.sent) == 10
    assert all(q[1:] == [0.01, -0.2] and dt == 0.05 for q, dt in robot.sent)  # roll, pitch held as read
    assert max(abs(b[0][0] - a[0][0]) for a, b in zip(robot.sent, robot.sent[1:])) <= fh.FOLLOW_HEAD_VEL * 0.05 + 1e-9
    robot.gate.closed = "stop: console"
    h(1.0)
    robot.gate.closed, robot.gate.busy = None, "capture_view pid 9"
    h(1.0)
    assert len(robot.sent) == 10 and len(h.skipped) == 2  # no head step past a STOP or another head mover
    robot.gate.busy = None
    assert h.recentre(sleep=lambda s: None) and robot.sent[-1][0][0] == pytest.approx(0.0) and robot.gate.still == 1


def test_attach_is_off_by_default_and_recentres_after_a_follow(robot, monkeypatch):
    person = types.SimpleNamespace(head=None)
    driver = types.SimpleNamespace(person=person)
    tools = types.SimpleNamespace(on_end=[])
    monkeypatch.delenv(fh.FLAG_ENV, raising=False)
    assert fh.attach(driver, robot, tools) is None and person.head is None and tools.on_end == []
    monkeypatch.setenv(fh.FLAG_ENV, "1")
    h = fh.attach(driver, robot, tools, say_log=lambda s: None)
    assert person.head is h and len(tools.on_end) == 1
    for _ in range(5):
        person.head(0.5)
    tools.on_end[0]("go_to:shelf", None)  # not a follow: the head stays
    assert h.slew.yaw > 0
    tools.on_end[0]("follow", None)
    assert h.slew.yaw == pytest.approx(0.0)


def test_twin_the_turned_head_keeps_the_person_in_view_and_reacquires_sooner():
    """The bar for the flag: in view more of the time and back in view sooner than the fixed head, never closer."""
    rec = fh.twin_eval(speeds=(1.0,), modes=("fixed", "natural"))
    f, c = rec["summary"]["fixed"], rec["summary"]["natural"]  # what the flag runs (user 12-15)
    assert c["in_view_pct"] > f["in_view_pct"] and c["view_losses"] <= f["view_losses"]
    assert c["reacquire_s_median"] < f["reacquire_s_median"]
    assert c["min_gap_driving"] >= PED_STOP - 0.05 and f["min_gap_driving"] >= PED_STOP - 0.05


def test_twin_follow_stops_for_a_stopping_person_goes_on_and_says_when_it_lost_them():
    w, others, secs = fh.scenarios(1.0)["stop_go"]
    r = fh.run_follow(w, others, secs, "natural", 0.3)
    assert r.hold_gaps and min(r.hold_gaps) >= PED_STOP - 0.05 and max(r.hold_gaps) <= PED_RESUME + 0.05
    assert "following" in r.states[r.states.index("holding"):]  # went on once they walked on
    from roplay.runtime.navigation.twin_drive import Walker

    gone = Walker([(1.5, 0.0), (5.0, 0.0)], speed=1.0, hidden=[(3.0, 99.0)])
    r = fh.run_follow(gone, [], 20.0, "natural", 0.3)
    assert r.lost and r.said == [LOST_LINE]
    back = Walker([(1.5, 0.0), (3.5, 0.0), (3.5, -3.0)], speed=1.0, hidden=[(2.0, 3.6)])  # turned while hidden
    r = fh.run_follow(back, [], 15.0, "natural", 0.3)
    assert not r.lost and not math.isinf(max(r.reacquire_s or [0.0]))


def test_head_test_turns_left_right_and_back_and_reports_the_trail(robot):
    robot.yaw = 0.0
    sent = robot.robot.move_head_joint_servo
    robot.robot.move_head_joint_servo = lambda q, dt: (setattr(robot, "yaw", q[0]), sent(q, dt))[1]
    robot.joint_positions = lambda names: [robot.yaw] if list(names) == [fh.HEAD_YAW_JOINT] else [robot.yaw, 0.01, -0.2]
    t = [0.0]
    rec = fh.head_test(robot, sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])
    assert rec["ok"] and rec["trail_max_rad"] == 0.0 and robot.yaw == 0.0
    assert max(q[0] for q, _ in robot.sent) == pytest.approx(0.5) and min(q[0] for q, _ in robot.sent) == pytest.approx(-0.5)


def test_each_follow_holds_the_pitch_the_head_has_then_not_the_one_at_attach(robot, monkeypatch):
    """Review nav4: roll / pitch are read at a follow's first tick. Before the fix they were read once when the lane
    attached, so a follow after the head pitch changed (home's 0.3535 rad, a look) snapped it back to the old pitch."""
    now = {"q": [0.0, 0.01, -0.2]}
    monkeypatch.setattr(robot, "joint_positions", lambda names: list(now["q"]))
    h = fh.RobotHead(robot, dt=0.05, say_log=lambda s: None)
    now["q"] = [0.1, 0.0, 0.3535]  # the head moved after the lane attached
    h(0.5)
    assert robot.sent[-1][0][1:] == [0.0, 0.3535]  # pitch held where it is now
    assert abs(robot.sent[-1][0][0] - 0.1) <= fh.FOLLOW_HEAD_VEL * 0.05 + 1e-9  # the yaw slews from where it is now
    assert h.recentre(sleep=lambda s: None) and robot.sent[-1][0][0] == pytest.approx(0.1)  # back to its start
    now["q"] = [0.0, 0.0, 0.45]  # a look between two follows
    h(0.0)
    assert robot.sent[-1][0][1:] == [0.0, 0.45]
