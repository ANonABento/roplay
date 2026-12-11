"""The head on its way back (12-11): an eyes look goes on at its last side shot while capture_view.py brings the
head back; its head-moving record (motion_gate.head_moving) holds every other capture, head move and arm or gripper
command until the head is back (motion_gate.wait_head). The gate and dead-man checks are unchanged."""

import os
import subprocess
import sys
import threading
import time
import types

import pytest
from test_motion_gate import _Robot, gate, servo_mod  # noqa: F401  (fixtures: a tmp gate, Servo on a fake GDK)


def _other_head_move(gate, until_s):
    """A live other process 'moving the head' for `until_s` s (its record, as capture_view writes it)."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    with open(gate._head_file(), "w") as f:
        f.write(f"{p.pid}\t{time.time() + until_s:.3f}\tcapture_view look sweep\n")
    return p


def test_a_head_move_record_holds_others_until_it_goes(gate):  # noqa: F811
    assert gate.head_busy() is None and gate.wait_head() < 0.01
    gate.head_moving("me", time.time() + 10)
    assert gate.head_busy() is None  # one's own: no wait
    gate.head_still()
    assert not os.path.exists(gate._head_file())
    procs = [_other_head_move(gate, 10)]
    try:
        assert "capture_view look sweep" in gate.head_busy()
        threading.Timer(0.3, os.unlink, (gate._head_file(),)).start()  # the head is back
        waited = gate.wait_head(timeout_s=5)
        assert 0.25 < waited < 2.0
        dead = _other_head_move(gate, 10)
        dead.kill()
        dead.wait()
        assert gate.head_busy() is None  # a dead process's record: stale
        procs.append(_other_head_move(gate, -1))  # past its own bound: stale
        assert gate.head_busy() is None
        procs.append(_other_head_move(gate, 10))
        with pytest.raises(gate.MotionStopped, match="still turning back"):
            gate.wait_head(timeout_s=0.2)
        gate.stop("console STOP")
        with pytest.raises(gate.MotionStopped, match="console STOP"):
            gate.wait_head(timeout_s=5)  # a mover: the STOP ends the wait
        with pytest.raises(gate.MotionStopped, match="still turning back"):
            gate.wait_head(timeout_s=0.2, gate=False)  # a read-only capture waits whatever the gate says
    finally:
        for p in procs:
            p.kill()


def test_an_arm_servo_waits_for_the_head_to_come_back(servo_mod):  # noqa: F811
    g2common, gate = servo_mod
    p = _other_head_move(gate, 10)
    try:
        threading.Timer(0.3, os.unlink, (gate._head_file(),)).start()
        t0 = time.time()
        g2common.Servo(_Robot({"j": 0.0}), ["j"], max_vel=0.3, rate=100.0)
        assert time.time() - t0 > 0.25
    finally:
        p.kill()


def test_realg2_waits_for_the_head_before_any_arm_or_gripper_command(gate, monkeypatch):  # noqa: F811
    from roplay.runtime.g2.real_g2 import RealG2, SafetyViolation

    said, refused = [], []
    me = types.SimpleNamespace(motion=True, gate=gate, who="RealG2 test", say_log=said.append,
                               _refuse=lambda why: refused.append(why) or (_ for _ in ()).throw(SafetyViolation(why)))
    p = _other_head_move(gate, 10)
    try:
        threading.Timer(0.3, os.unlink, (gate._head_file(),)).start()
        RealG2._need_motion(me)
        assert said and "waited" in said[0] and not refused
        p2 = _other_head_move(gate, 10)
        monkeypatch.setattr(gate, "HEAD_WAIT_S", 0.2)
        monkeypatch.setattr(gate.wait_head, "__defaults__", (0.2, True))
        with pytest.raises(SafetyViolation, match="still turning back"):
            RealG2._need_motion(me)
        p2.kill()
    finally:
        p.kill()
        gate.release_motion()


def test_capture_views_sweep_holds_the_head_record_and_comes_back_without_a_settle(servo_mod, monkeypatch):  # noqa: F811
    g2common, gate = servo_mod
    pytest.importorskip("cv2")
    sys.modules.pop("capture_view", None)
    import capture_view as cv

    robot = types.SimpleNamespace(q={"idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.3})
    robot.move_head_joint = lambda q, v: robot.q.update(zip(cv.HEAD, q))
    monkeypatch.setattr(cv, "positions", lambda r, names: [r.q[n] for n in names])
    monkeypatch.setattr(cv, "safe_limits", lambda r: {n: (-1.0, 1.0) for n in r.q})
    monkeypatch.setattr(cv, "health", lambda r: [])
    shots, sleeps, held = [], [], []

    def shot(r, c, cs, out, label, note, depth_frames=1):
        shots.append(label)
        with open(gate._head_file()) as f:
            held.append(f.read().split("\t")[0])

    monkeypatch.setattr(cv, "_shot", shot)
    real_sleep = time.sleep
    monkeypatch.setattr(cv.time, "sleep", lambda s: sleeps.append(s) or real_sleep(min(s, 0.001)))
    cv.head_sweep(robot, None, {}, "/tmp", "look", [0.6, -0.6], 0.3, side_label="side")
    assert shots == ["side_yaw+0.60", "side_yaw-0.60"] and held == [str(os.getpid())] * 2  # held while away
    assert not os.path.exists(gate._head_file()) and robot.q["idx11_head_joint1"] == 0.0  # back, record gone
    assert sleeps.count(cv.HEAD_SETTLE_S) == 2  # a settle before each shot, none after the way back
    sys.modules.pop("capture_view", None)
