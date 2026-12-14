"""The motion gate (roplay/runtime/g2/motion_gate.py) and Servo's use of it, against a fake GDK."""

import os
import sys
import time
import types
from pathlib import Path

import pytest

G2 = os.path.join(os.path.dirname(__file__), "..", "roplay", "runtime", "g2")


@pytest.fixture
def gate(tmp_path, monkeypatch):
    from roplay.runtime.g2 import motion_gate
    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setattr(motion_gate, "_active_t", 0.0)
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


def test_rearm_preserves_pause_when_its_timestamp_write_failed(gate, monkeypatch):
    write = gate._write

    def fail_pause_timestamp(path, value):
        if path == gate._pause_file():
            raise OSError("pause timestamp not saved")
        write(path, value)

    with monkeypatch.context() as m:
        m.setattr(gate, "_write", fail_pause_timestamp)
        with pytest.raises(OSError, match="timestamp not saved"):
            gate.pause("console")

    assert gate.state() == ("pause", "console")
    paused_at = gate.last_pause_time()
    assert paused_at == gate.closed_at()
    gate.rearm()
    assert gate.last_pause_time() == paused_at and gate.state() is None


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
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")  # a bench test: no console heartbeat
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
    flat_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)


def test_servo_freezes_where_the_arm_is_and_eases_back_in(servo_mod, monkeypatch):
    g2common, gate = servo_mod
    monkeypatch.setattr(g2common.Servo, "MAX_VEL", 1.0)  # (the 0.3 rad/s rule lifted: 1 mrad steps at 1 kHz)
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


def test_servo_caps_at_the_rule_and_keeps_the_step_direction(servo_mod):
    """0.3 rad/s whatever max_vel asks; a far target scales the whole step (the line towards it is
    kept), and each shortened tick is counted."""
    g2common, gate = servo_mod
    robot = _Robot({"a": 0.0, "b": 0.0})
    s = g2common.Servo(robot, ["a", "b"], max_vel=5.0, rate=100.0)
    assert s.max_step == pytest.approx(0.003)
    s.send([0.3, 0.1])  # 3:1
    a, b = robot.sent[-1]
    assert a == pytest.approx(0.003) and b == pytest.approx(0.001)  # per-joint clamping would give 0.003, 0.003
    assert s.clipped == 1
    s.send([a + 0.001, b])
    assert s.clipped == 1  # a legal step goes out as asked


def test_motion_needs_the_dead_man(servo_mod, monkeypatch):
    g2common, gate = servo_mod
    monkeypatch.delenv("ROPLAY_NO_DEADMAN")
    with pytest.raises(g2common.MotionStopped, match="dead-man"):
        g2common.Servo(_Robot({"j": 0.0}), ["j"])
    gate.heartbeat()
    g2common.Servo(_Robot({"j": 0.0}), ["j"])  # a console driving: fine
    monkeypatch.setattr(gate, "HB_TIMEOUT_S", 0.0)
    time.sleep(0.01)
    assert "old" in gate.deadman()
    gate.rearm()  # the CLI's rearm forgets the heartbeat: no dead-man until a console sends one
    assert "no console heartbeat" in gate.deadman()


def test_one_mover_at_a_time(gate, tmp_path):
    """A second process can't take the motion lock while this one holds it; it can once released."""
    import subprocess

    code = ("import sys; sys.path.insert(0, %r); import motion_gate as g; g.DIR = %r\n"
            "try:\n    g.own_motion('other')\n    print('took')\nexcept g.MotionOwned as e:\n    print('refused', e)\n"
            % (os.path.abspath(G2), str(tmp_path)))
    gate.release_motion()  # (an earlier test in this process may still hold one)
    gate.own_motion("me")
    gate.own_motion("me")  # idempotent in this process
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    assert out.startswith("refused") and "me pid" in out
    gate.release_motion()
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.startswith("took")


@pytest.mark.parametrize("first, second", [
    ("motion_gate", "roplay.runtime.g2.motion_gate"),
    ("roplay.runtime.g2.motion_gate", "motion_gate"),
])
def test_flat_and_package_imports_share_gate_records(tmp_path, first, second):
    """The onboard tools and package callers agree when they load in either order."""
    import subprocess

    code = """
import importlib
import os
import sys

first, second = (importlib.import_module(name) for name in sys.argv[1:])
assert first.DIR == second.DIR == os.environ['ROPLAY_GATE_DIR']
assert first is second
assert first.state() is None and second.state() is None

first.active('test motion', force=True)
assert second.activity() == 'test motion'
motion_at = first.last_motion_time()
assert motion_at is not None and second.last_motion_time() == motion_at

second.stop('test stop')
assert first.state() == ('stop', 'test stop')
try:
    first.check()
except second.MotionStopped as exc:
    assert str(exc) == 'stop: test stop'
else:
    raise AssertionError('gate check let a latched stop through')

first.rearm()
assert second.state() is None
"""
    pythonpath = os.pathsep.join((os.path.abspath(G2), str(Path(__file__).resolve().parents[1])))
    result = subprocess.run(
        [sys.executable, "-c", code, first, second],
        env={**os.environ, "PYTHONPATH": pythonpath, "ROPLAY_GATE_DIR": str(tmp_path)},
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_standalone_gate_cli(tmp_path):
    """The gate CLI can still run by filename with no RoPlay package or site imports."""
    import subprocess

    gate_script = tmp_path / "motion_gate.py"
    gate_script.write_bytes((Path(G2) / "motion_gate.py").read_bytes())
    command = [sys.executable, "-I", "-S", str(gate_script)]
    env = {**os.environ, "ROPLAY_GATE_DIR": str(tmp_path)}
    subprocess.run([*command, "stop", "test stop"], env=env, check=True, capture_output=True, timeout=10)
    result = subprocess.run([*command, "status"], env=env, check=True, capture_output=True, text=True, timeout=10)
    assert result.stdout.strip() == "STOP: test stop"


def test_gate_writes_from_many_threads(gate):
    """Heartbeats and MOVING records from several threads of one process (the console's handlers): the atomic
    write's temp file is per thread, so none of them finds it already renamed away (a raise in a stop path)."""
    import threading

    errors = []

    def beat():
        try:
            for _ in range(300):
                gate.heartbeat()
                gate.active("t", force=True)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=beat) for _ in range(8)]
    for th in ts:
        th.start()
    for th in ts:
        th.join()
    assert not errors
    assert gate.state() is None and gate.activity() == "t"


def test_owner_names_who_holds_the_robot_without_taking_it(gate, tmp_path):
    """The console asks before it opens the gate for home.py / drive.py: while another process holds the
    robot, an open gate lets THAT one move."""
    import subprocess

    gate.release_motion()
    assert gate.owner() is None
    code = ("import sys, time; sys.path.insert(0, %r); import motion_gate as g; g.DIR = %r\n"
            "g.own_motion('RealG2 loop'); print('held', flush=True); sys.stdin.read()\n" % (os.path.abspath(G2), str(tmp_path)))
    other = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "held"
        assert gate.owner().startswith("RealG2 loop pid ")
        with pytest.raises(gate.MotionOwned):
            gate.own_motion("me")  # (asking didn't take it, and didn't break theirs)
    finally:
        other.communicate("")
    assert gate.owner() is None  # the process ended: free, whatever its record still says
    gate.own_motion("me")
    assert gate.owner().startswith("me pid ")  # this process's own
    gate.release_motion()
    assert gate.owner() is None


def test_a_pause_never_overwrites_a_stop_written_meanwhile(gate, monkeypatch):
    """pause() reads, then writes: under the gate lock a stop can't land in between and be lost."""
    import threading

    gate.pause("console PAUSE")
    real_read, entered, go = gate._read, threading.Event(), threading.Event()

    def slow_read():
        r = real_read()
        entered.set()
        go.wait(2)
        return r

    monkeypatch.setattr(gate, "_read", slow_read)
    t = threading.Thread(target=gate.pause, args=("console 2 PAUSE",))
    t.start()
    entered.wait(2)
    s = threading.Thread(target=gate.stop, args=("console STOP",))
    s.start()
    time.sleep(0.05)
    assert s.is_alive()  # the stop waits for the pause's read-modify-write
    go.set()
    t.join(2)
    s.join(2)
    monkeypatch.setattr(gate, "_read", real_read)
    assert gate.state() == ("stop", "console STOP")


def test_last_motion_time_follows_the_moving_record(gate):
    assert gate.last_motion_time() is None
    gate.active("x", force=True)
    t = gate.last_motion_time()
    assert time.time() < t <= time.time() + gate.ACTIVE_EVERY_S + 0.01
    gate.active("gripper", force=True, until=time.time() + 5)
    assert gate.last_motion_time() > time.time() + 4


# --- audit 12-08 (B4): fail-closed dead-man and gate dir, who stopped it --------------------------------------
def test_gate_constants_pinned(gate):
    """A-class: the dead-man's timeout and the future-stamp tolerance (code, never config)."""
    assert gate.HB_TIMEOUT_S == 0.5
    assert 0 < gate.HB_FUTURE_TOL_S <= 0.1


def test_heartbeat_freshness_is_monotonic_not_wall_clock(gate, monkeypatch):
    """RT-06: a wall clock stepping (NTP) can't make a dead console look fresh, nor a fresh one dead."""
    gate.heartbeat()
    hb = os.path.join(gate.DIR, "roplay_motion_heartbeat")
    assert len(open(hb).read().split()) == 2  # wall + monotonic
    real = time.time
    monkeypatch.setattr(gate.time, "time", lambda: real() + 3600)  # the wall clock jumps an hour
    assert gate.deadman() is None and gate.state() is None  # still fresh: judged on the monotonic stamp
    monkeypatch.setattr(gate.time, "time", real)
    with open(hb, "w") as f:  # stamped 10 s in the future
        f.write(f"{real():.3f}\t{time.monotonic() + 10:.6f}\n")
    assert "future" in gate.deadman()
    kind, why = gate.state()
    assert kind == "stop" and "future" in why  # latched like any lost heartbeat


def test_legacy_heartbeat_from_the_future_is_stale(gate):
    """A heartbeat file without the monotonic stamp (an older writer): its mtime; a negative age is stale."""
    p = os.path.join(gate.DIR, "roplay_motion_heartbeat")
    with open(p, "w") as f:
        f.write(f"{time.time():.3f}\n")
    assert gate.deadman() is None
    os.utime(p, (time.time() + 60, time.time() + 60))  # mtime a minute ahead: the clock moved back
    assert "future" in gate.deadman()


def test_missing_gate_dir_is_a_stop_even_with_the_bench_opt_out(gate, monkeypatch, tmp_path):
    """RT-07: a gate dir that doesn't exist is no gate: STOP, never open; the dead-man refuses even opted out."""
    monkeypatch.setattr(gate, "DIR", str(tmp_path / "nope"))
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    kind, why = gate.state()
    assert kind == "stop" and "gate dir" in why
    assert "gate dir" in gate.deadman()


def test_one_gate_dir_rule(monkeypatch):
    """Every process resolves the gate dir the same way (motion_gate.gate_dir; arm_status uses it too)."""
    from roplay.runtime.g2 import arm_status, motion_gate

    assert motion_gate.gate_dir({"ROPLAY_GATE_DIR": "/x/y"}) == "/x/y"
    want = "/dev/shm" if (os.path.isdir("/dev/shm") or sys.platform.startswith("linux")) else "/tmp"
    assert motion_gate.gate_dir({}) == want
    assert arm_status.status_dir({}) == want and arm_status.status_dir({"ROPLAY_GATE_DIR": "/x/y"}) == "/x/y"
    monkeypatch.setattr(motion_gate.sys, "platform", "linux")
    monkeypatch.setattr(motion_gate.os.path, "isdir", lambda p: False)
    assert motion_gate.gate_dir({}) == "/dev/shm"  # Linux never falls back to /tmp: a missing /dev/shm is a STOP


def test_every_close_says_who_and_why(gate, capsys):
    """S8: the stop file keeps which process closed the gate; every close prints one line."""
    gate.stop("console STOP")
    assert gate.state() == ("stop", "console STOP")  # (the reader is unchanged)
    assert f"pid {os.getpid()}" in gate.closed_by()
    assert "[gate] STOP by" in capsys.readouterr().err
    gate.rearm()
    assert gate.closed_by() is None
    gate.pause("console PAUSE")
    assert "[gate] PAUSE by" in capsys.readouterr().err


def test_heartbeat_gap_stats_warn_near_the_dead_man(gate):
    """RT-05: the console's beat gaps; a p99 over half the timeout warns (once per period)."""
    st = gate.HeartbeatStats(every_s=10.0)
    t = 0.0
    for _ in range(50):
        t += 0.1
        assert st.beat(t) is None
    assert st.summary()["gap_p99_ms"] == pytest.approx(100.0, abs=1)
    warns = []
    for _ in range(20):
        t += 0.3  # a throttled tab / bad Wi-Fi: 6 s of it
        warns.append(st.beat(t))
    said = [w for w in warns if w]
    assert len(said) == 1 and "p99" in said[0]  # once per period
