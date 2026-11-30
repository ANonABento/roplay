"""The motion gate (roplay/runtime/g2/motion_gate.py) and Servo's use of it, against a fake GDK."""

import os
import sys
import time
import types

import pytest

G2 = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2")


@pytest.fixture
def gate(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    return motion_gate


def test_open_stop_pause_rearm(gate):
    assert gate.state() is None
    gate.pause("console")
    assert gate.state() == ("pause", "console")
    gate.stop("voice: stop")
    assert gate.state() == ("stop", "voice: stop")
    with pytest.raises(gate.MotionStopped):
        gate.check()
    gate.rearm()
    assert gate.state() is None
    gate.check()


def test_lost_heartbeat_latches_stop(gate, monkeypatch):
    gate.heartbeat()
    assert gate.state() is None
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    time.sleep(0.01)
    kind, why = gate.state()
    assert kind == "stop" and why.startswith("heartbeat lost")
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.5)
    gate.heartbeat()  # the link coming back does not reopen it
    assert gate.state()[0] == "stop"
    gate.rearm()
    assert gate.state() is None
    gate.heartbeat()
    gate.end_heartbeat()  # clean disconnect: nothing watched any more
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    assert gate.state() is None


class _Robot:
    """Follows each command one tick late, like the real arm lags its command at speed."""

    def __init__(self, q):
        self.q, self.sent, self.pending = dict(q), [], None

    def get_joint_states(self):
        return types.SimpleNamespace(states=[types.SimpleNamespace(name=n, position=v, velocity=0.0, effort=0.0)
                                             for n, v in self.q.items()])

    def joint_servo_control(self, req):
        if self.pending is not None:
            self.q.update(self.pending)
        self.pending = dict(zip(req.joint_names, req.joint_positions))
        self.sent.append(list(req.joint_positions))
        return 0


@pytest.fixture
def servo_mod(gate, monkeypatch):
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate as flat_gate
    monkeypatch.setattr(flat_gate, "DIR", gate.DIR)
    monkeypatch.setattr(g2common, "positions", lambda robot, names: [robot.q[n] for n in names])
    monkeypatch.setattr(g2common, "safe_limits", lambda robot: {n: (-1.0, 1.0) for n in robot.q})
    yield g2common, flat_gate
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)


def test_servo_freezes_where_the_arm_is_and_eases_back_in(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=1.0, rate=1000.0)  # 1 mrad per tick
    for _ in range(20):
        s.send([0.5])
    assert robot.sent[-1] == [pytest.approx(0.020)] and robot.q["j"] == pytest.approx(0.019)  # one tick behind
    gate.pause("console")
    for _ in range(5):
        s.send([0.5])
    assert robot.sent[-5:] == [[pytest.approx(0.019)]] * 5  # held where the arm WAS, not at its command
    assert s.stops == []  # still measuring the stop
    gate.rearm()
    s.send([0.5])
    assert robot.sent[-1][0] - 0.019 < 0.0002  # eases in: ~5 % of the step on the first tick
    for _ in range(400):
        s.send([0.5])
    assert robot.sent[-1][0] - robot.sent[-2][0] == pytest.approx(0.001)  # full speed again after the ramp
    assert len(s.stops) == 1 and s.stops[0]["kind"] == "pause"


def test_servo_stop_holds_then_raises(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.2})
    s = g2common.Servo(robot, ["j"], max_vel=1.0, rate=1000.0)
    gate.stop("STOP button")
    with pytest.raises(g2common.MotionStopped, match="STOP button"):
        s.send([0.9])
    assert all(x == [pytest.approx(0.2)] for x in robot.sent)  # only ever "stay where you are"
    assert len(s.stops) == 1 and s.stops[0]["kind"] == "stop"  # the stop was measured before raising


def test_pushed_arm(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=1.0, rate=1000.0)
    s.send([0.0])
    gate.pause("console")
    s.send([0.0])
    robot.q["j"], robot.pending = 0.05, None  # someone pushed it 50 mrad
    gate.rearm()
    s.send([0.0])
    assert s.cmd[0] == pytest.approx(0.05, abs=0.001)  # carries on from where it is, not a snap back
    gate.pause("console")
    s.send([0.0])
    robot.q["j"], robot.pending = 0.30, None  # pushed far: refuse
    gate.rearm()
    with pytest.raises(g2common.MotionStopped, match="moved"):
        s.send([0.0])
    assert gate.state()[0] == "stop"


def test_servo_reports_activity(servo_mod):
    g2common, gate = servo_mod
    s = g2common.Servo(_Robot({"j": 0.0}), ["j"], max_vel=1.0, rate=1000.0)
    s.send([0.1])
    assert gate.activity() == s.who


def test_servo_clock_stops_while_paused(servo_mod):
    g2common, gate = servo_mod
    s = g2common.Servo(_Robot({"j": 0.0}), ["j"], max_vel=1.0, rate=1000.0)
    c0 = s.clock()
    s.send([0.1])
    gate.pause("console")
    s.send([0.1])
    c1 = s.clock()
    for _ in range(50):  # ~50 ms held
        s.send([0.1])
    assert s.clock() - c1 < 0.002  # frozen while held
    gate.rearm()
    s.send([0.1])
    t = s.clock()
    for _ in range(100):  # 0.1 s into the 0.3 s ramp: the clock runs at ~1/3 speed
        s.send([0.1])
    assert 0.005 < s.clock() - t < 0.04
    time.sleep(0.35)
    t, w = s.clock(), time.perf_counter()
    time.sleep(0.05)
    assert s.clock() - t == pytest.approx(time.perf_counter() - w, abs=0.005)  # full rate after the ramp
    assert s.clock() - c0 < time.perf_counter() - w + 0.6  # the pause is not counted


def test_pause_never_downgrades_a_stop_and_reasons_add_up(gate):
    gate.pause("console PAUSE")
    gate.pause("console 2 PAUSE")
    assert gate.state() == ("pause", "console PAUSE + console 2 PAUSE")
    t = gate.closed_at()
    gate.pause("console 2 PAUSE")  # the same reason twice is one reason
    assert gate.state()[1].count("2") == 1 and gate.closed_at() == t  # still the first closing's time
    gate.stop("session ended")
    gate.pause("console PAUSE")
    assert gate.state() == ("stop", "session ended")
