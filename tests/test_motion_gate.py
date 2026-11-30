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
    def __init__(self, q):
        self.q, self.sent = dict(q), []

    def get_joint_states(self):
        return types.SimpleNamespace(states=[types.SimpleNamespace(name=n, position=v, velocity=0.0, effort=0.0)
                                             for n, v in self.q.items()])

    def joint_servo_control(self, req):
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


def test_servo_holds_on_pause_and_resumes(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.0})
    s = g2common.Servo(robot, ["j"], max_vel=1.0, rate=1000.0)  # 1 mrad per tick
    s.send([0.5])
    assert robot.sent[-1] == [pytest.approx(0.001)]
    gate.pause("console")
    for _ in range(5):
        s.send([0.5])
    assert robot.sent[-5:] == [[pytest.approx(0.001)]] * 5  # held, still streaming
    gate.rearm()
    s.send([0.5])
    assert robot.sent[-1] == [pytest.approx(0.002)]  # carries on, still step-capped


def test_servo_stop_holds_then_raises(servo_mod):
    g2common, gate = servo_mod
    robot = _Robot({"j": 0.2})
    s = g2common.Servo(robot, ["j"], max_vel=1.0, rate=1000.0)
    gate.stop("STOP button")
    with pytest.raises(g2common.MotionStopped, match="STOP button"):
        s.send([0.9])
    assert robot.sent == [[pytest.approx(0.2)]]  # the one command sent was "stay where you are"
