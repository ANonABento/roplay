"""The robot-day speed ramp's stop-test override (roplay/runtime/g2/stop_test.py --ramp, g2common.Servo.allow_ramp).

Only stop_test.py, run as the main program from its own directory, with --ramp, a cap <= Servo.RAMP_MAX_VEL
(g2math.RAMP_CEILING: the vendor's fastest rated arm joint, a code constant) and the joint's own rated speed, a swing
inside the joint's rated acceleration, and the phrase typed at a terminal, may run a Servo above MAX_VEL (0.3); it then
needs the console's dead-man on every tick. Every other process and entry point stays at 0.3. The stop test
runs here as a subprocess over a fake vendor GDK (nothing touches hardware)."""

import glob
import json
import os
import pty
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
G2 = ROOT / "roplay" / "runtime" / "g2"
PY = sys.executable

FAKE_GDK = '''
import atexit, json, os, types
class GDKRes: kSuccess = 0
def gdk_init(): return 0
def gdk_release(): pass
class JointServoControlReq: pass
_NAMES = ([f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)] + [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)])
class _Robot:
    def __init__(self):
        self.q = {n: (-1.0 if n.endswith("joint4") else 0.0) for n in _NAMES}
        self.sent = []
    def get_joint_states(self):
        return {"states": [{"name": n, "position": v, "velocity": 0.0, "effort": 0.0, "error_code": 0}
                           for n, v in self.q.items()]}
    def get_joint_limits(self):
        return {n: {"min": -3.0, "max": 3.0} for n in self.q}
    def joint_servo_control(self, req):
        self.q.update(zip(req.joint_names, req.joint_positions))
        self.sent.append(list(req.joint_positions))
        return 0
    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")
    def get_whole_body_status(self):
        return {}
_R = _Robot()
def Robot(): return _R
@atexit.register
def _dump():
    with open(os.environ["FAKE_GDK_LOG"], "w") as f:
        json.dump(_R.sent, f)
'''


@pytest.fixture
def bench(tmp_path):
    """(env, paths) for a stop_test.py subprocess over the fake GDK; a console heartbeat thread (the dead-man)."""
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "agibot_gdk.py").write_text(FAKE_GDK)
    gate = tmp_path / "gate"
    gate.mkdir()
    data = tmp_path / "data"
    env = {k: v for k, v in os.environ.items() if k != "ROPLAY_NO_DEADMAN"}
    env.update(PYTHONPATH=str(fake), ROPLAY_GATE_DIR=str(gate), ROPLAY_DATA=str(data),
               FAKE_GDK_LOG=str(tmp_path / "sent.json"))
    stop = threading.Event()

    def console():  # the console's heartbeat, a few times a second, as while it drives
        while not stop.is_set():
            (gate / "roplay_motion_heartbeat").write_text(f"{time.time():.3f}\n")
            time.sleep(0.05)

    t = threading.Thread(target=console, daemon=True)
    t.start()
    time.sleep(0.1)
    yield env, tmp_path
    stop.set()
    t.join(1)


def _run(env, args, typed=None, script=G2 / "stop_test.py", timeout=90):
    """Run the stop test; `typed`: what the operator types at a terminal (None: stdin is not a terminal)."""
    if typed is None:
        p = subprocess.run([PY, str(script), *args], env=env, stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout + p.stderr
    master, slave = pty.openpty()
    p = subprocess.Popen([PY, str(script), *args], env=env, stdin=slave, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    os.close(slave)
    os.write(master, (typed + "\n").encode())
    try:
        out, _ = p.communicate(timeout=timeout)
    finally:
        os.close(master)
    return p.returncode, out


def _sent(tmp_path):
    f = tmp_path / "sent.json"
    return json.loads(f.read_text()) if f.exists() else []


def _peak_step(sent):
    return max((max(abs(a - b) for a, b in zip(x, y)) for x, y in zip(sent, sent[1:])), default=0.0)


SWING = ["--joints", "4", "--amp", "0.05", "--pauses", "0"]


def test_the_ramp_runs_the_stop_test_above_0_3_with_the_typed_phrase(bench):
    env, tmp = bench
    code, out = _run(env, ["--ramp", "--cap", "0.6", *SWING], typed="RAMP 0.60 EMPTY")
    assert code == 0, out
    assert "RAMP: this stop test's step cap is 0.60" in out
    res = json.loads(Path(glob.glob(str(tmp / "data" / "a1" / "stop_test_*.json"))[0]).read_text())
    assert res["speed_cap_rad_s"] == 0.6 and res["ramp"] is True and res["peak_rad_s"] == 0.5
    assert len(res["stops"]) == 1 and res["stops"][0]["kind"] == "stop"
    peak = _peak_step(_sent(tmp)) * 100
    assert 0.35 < peak <= 0.6 + 1e-9, peak  # above the 0.3 rule (the ramp), never above its cap


def test_the_stop_test_at_0_3_writes_its_cap(bench):
    env, tmp = bench
    code, out = _run(env, [*SWING])
    assert code == 0, out
    res = json.loads(Path(glob.glob(str(tmp / "data" / "a1" / "stop_test_*.json"))[0]).read_text())
    assert res["speed_cap_rad_s"] == 0.3 and res["ramp"] is False
    assert _peak_step(_sent(tmp)) * 100 <= 0.3 + 1e-9


@pytest.mark.parametrize("args, typed, why", [
    (["--cap", "0.6"], None, "only the speed ramp runs there (--ramp)"),  # no flag
    (["--ramp", "--cap", "5.0"], "RAMP 5.00 EMPTY", "the ramp's ceiling is 4.7 rad/s"),  # over the code constant
    (["--ramp", "--cap", "4.0"], "RAMP 4.00 EMPTY", "are rated to 3.6 rad/s"),  # over joint 4's own rating
    (["--ramp", "--cap", "0.6"], None, "stdin is not a terminal"),  # piped / scripted, not typed
    (["--ramp", "--cap", "0.6"], "RAMP 0.60", "not confirmed"),  # the workspace not confirmed EMPTY
    (["--ramp", "--cap", "0.6"], "RAMP 0.50 EMPTY", "not confirmed"),  # another step's phrase
])
def test_the_ramp_refuses_without_its_flag_ceiling_and_typed_confirmation(bench, args, typed, why):
    env, tmp = bench
    code, out = _run(env, [*args, *SWING], typed=typed)
    assert code != 0 and why in out, out
    assert _sent(tmp) == []  # nothing moved


def test_the_ramp_needs_the_consoles_dead_man_not_the_opt_out(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "agibot_gdk.py").write_text(FAKE_GDK)
    (tmp_path / "gate").mkdir()
    env = dict(os.environ, PYTHONPATH=str(fake), ROPLAY_GATE_DIR=str(tmp_path / "gate"), ROPLAY_DATA=str(tmp_path),
               FAKE_GDK_LOG=str(tmp_path / "sent.json"), ROPLAY_NO_DEADMAN="1")  # a bench opt-out, no console
    code, out = _run(env, ["--ramp", "--cap", "0.6", *SWING], typed="RAMP 0.60 EMPTY")
    assert code != 0 and "the ramp needs the console's dead-man" in out, out
    assert _sent(tmp_path) == []


def test_a_copy_of_the_stop_test_elsewhere_gets_no_ramp(bench):
    """Named stop_test.py but not the one next to g2common: refused."""
    env, tmp = bench
    other = tmp / "elsewhere"
    other.mkdir()
    (other / "stop_test.py").write_text((G2 / "stop_test.py").read_text())
    env = dict(env, PYTHONPATH=f"{env['PYTHONPATH']}{os.pathsep}{G2}")
    code, out = _run(env, ["--ramp", "--cap", "0.6", *SWING], typed="RAMP 0.60 EMPTY", script=other / "stop_test.py")
    assert code != 0 and "the ramp override is the stop test's only" in out, out
    assert _sent(tmp) == []


def test_the_dead_man_gone_mid_ramp_stops_the_arm(tmp_path):
    """The console stops driving mid-ramp (its heartbeat file gone: a normal run would carry on, the ramp may
    not): STOP latched with the reason, the arm held where it was, the run ends."""
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "agibot_gdk.py").write_text(FAKE_GDK)
    gate = tmp_path / "gate"
    gate.mkdir()
    hb = gate / "roplay_motion_heartbeat"
    env = {k: v for k, v in os.environ.items() if k != "ROPLAY_NO_DEADMAN"}
    env.update(PYTHONPATH=str(fake), ROPLAY_GATE_DIR=str(gate), ROPLAY_DATA=str(tmp_path / "data"),
               FAKE_GDK_LOG=str(tmp_path / "sent.json"))
    t_end = time.time() + 2.5

    def console():  # drives for 2.5 s (the swing is going by then), then its heartbeat is gone
        while time.time() < t_end:
            hb.write_text(f"{time.time():.3f}\n")
            time.sleep(0.05)
        hb.unlink()

    th = threading.Thread(target=console, daemon=True)
    th.start()
    time.sleep(0.1)
    code, out = _run(env, ["--ramp", "--cap", "0.6", "--joints", "4", "--amp", "0.05", "--pauses", "5"],
                     typed="RAMP 0.60 EMPTY")
    th.join(1)
    assert "ramp: no dead-man" in out, out
    assert (gate / "roplay_motion_stop").read_text().startswith("stop\tramp: no dead-man")
    res = json.loads(Path(glob.glob(str(tmp_path / "data" / "a1" / "stop_test_*.json"))[0]).read_text())
    assert res["ended"].startswith("STOP: ramp: no dead-man"), res["ended"]
    sent = _sent(tmp_path)
    assert _peak_step(sent) * 100 <= 0.6 + 1e-9 and len(sent) > 100


# --- in process: no other entry point gets above 0.3 -----------------------------------------------------------------
@pytest.fixture
def servo_mod(tmp_path, monkeypatch):
    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(str(G2))
    monkeypatch.setenv("ROPLAY_GATE_DIR", str(tmp_path))
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    monkeypatch.setattr(g2common.time, "sleep", lambda s: None)
    motion_gate.heartbeat()

    class Arm:
        def __init__(self):
            self.q = {"idx64_arm_r_joint4": -1.0}
            self.sent = []

        def get_joint_states(self):
            return {"states": [{"name": n, "position": v, "error_code": 0} for n, v in self.q.items()]}

        def get_joint_limits(self):
            return {n: {"min": -3.0, "max": 3.0} for n in self.q}

        def joint_servo_control(self, req):
            self.q.update(zip(req.joint_names, req.joint_positions))
            self.sent.append(list(req.joint_positions))
            return 0

    yield g2common, motion_gate, Arm()
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math"):
        sys.modules.pop(m, None)


def test_no_other_entry_point_can_raise_the_servo_ceiling(servo_mod):
    g2common, motion_gate, arm = servo_mod
    sv = g2common.Servo(arm, ["idx64_arm_r_joint4"], max_vel=2.0)
    assert sv.max_step == pytest.approx(0.3 / 100) and sv.ceiling() == 0.3
    phrase = g2common.ramp_phrase(1.0)
    with pytest.raises(ValueError, match="the stop test's only"):
        sv.allow_ramp(1.0, phrase)  # not stop_test.py
    sv._Servo__ramp = 2.0  # set from outside: not the stop test process, so the ceiling stays
    sv.max_step = 2.0 / 100  # (RealG2 sets max_step itself: send() clamps it to the ceiling)
    assert sv.ceiling() == 0.3
    for _ in range(5):
        sv.send([0.5])
    steps = [abs(b[0] - a[0]) for a, b in zip([[-1.0]] + arm.sent, arm.sent)]
    assert max(steps) == pytest.approx(0.3 / 100)
    assert g2common.Servo.RAMP_MAX_VEL == 4.7 and g2common.Servo.MAX_VEL == 0.3


def test_only_the_stop_test_calls_the_ramp_override():
    """Source check: allow_ramp is defined in g2common and called from stop_test.py only; nothing else names
    the private override; the ceiling is a code constant (no config / env reads it)."""
    calls, private = [], []
    for p in list((ROOT / "roplay").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        src = p.read_text(errors="ignore")
        if "allow_ramp(" in src:
            calls.append(p.relative_to(ROOT).as_posix())
        if "_Servo__ramp" in src:
            private.append(p.relative_to(ROOT).as_posix())
    assert sorted(calls) == ["roplay/runtime/g2/g2common.py", "roplay/runtime/g2/stop_test.py"], calls
    assert private == []
    g2c = (G2 / "g2common.py").read_text()
    # (12-12: the ramp's ceiling is g2math.RAMP_CEILING, a code constant = the vendor's fastest rated arm joint, above
    # HARD_CEILING on purpose: the ramp measures the stops that would lift it)
    assert re.search(r"^\s+RAMP_MAX_VEL = RAMP_CEILING\b", g2c, re.M) and "environ" not in g2c.split("RAMP_MAX_VEL =")[1][:200]
    assert re.search(r"^HARD_CEILING = 2\.0\b", (G2 / "g2math.py").read_text(), re.M)
    assert "RAMP_MAX_VEL" not in (ROOT / "configs" / "robots" / "agibot_g2_omnipicker.yaml").read_text()


def test_velocity_feedforward_sends_the_step_speed_and_zero_on_a_hold(servo_mod, monkeypatch):
    g2common, motion_gate, arm = servo_mod
    seen = []
    orig = arm.joint_servo_control

    def capture(req):
        seen.append(getattr(req, "joint_velocities", None))
        return orig(req)

    arm.joint_servo_control = capture
    off = g2common.Servo(arm, ["idx64_arm_r_joint4"])
    off.send([-0.9])
    assert seen[-1] is None  # default off: no velocities field set (as before)
    monkeypatch.setattr(g2common.Servo, "vel_ff", True)
    sv = g2common.Servo(arm, ["idx64_arm_r_joint4"])
    for _ in range(3):
        sv.send([0.0])  # far away: capped steps of 0.3 rad/s
    assert seen[-1] == [pytest.approx(0.3)]
    motion_gate.pause("test")
    n = len(seen)
    for _ in range(3):
        sv.send([0.0])  # a pause holds (no raise): the arm's own position, no target speed
    assert len(seen) > n and all(v is None for v in seen[n:])


# --- each hold's measured arm speed (12-08: the lookahead's command leads the arm by ~78 ms) ------------------------
def test_each_hold_records_the_arms_measured_speed_next_to_the_commands(bench):
    """--track: `arm_speed` is a short finite difference of the joint readings up to the hold ("fd"); `speed`
    stays the command's (compatibility) and is copied to `cmd_speed`; the HAL's joint velocity is saved too."""
    env, tmp = bench
    code, out = _run(env, ["--joints", "4", "--amp", "0.05", "--pauses", "1", "--lookahead", "--track"], timeout=120)
    assert code == 0, out
    res = json.loads(Path(sorted(glob.glob(str(tmp / "data" / "a1" / "stop_test_*[0-9].json")))[0]).read_text())
    assert len(res["stops"]) == 2
    for s in res["stops"]:
        assert s["cmd_speed"] == s["speed"] and s["arm_speed_src"] == "fd" and s["arm_speed_hal"] == 0.0
        # the fake arm is wherever it was sent: its measured speed is the command's, give or take the fit window
        assert abs(s["arm_speed"] - s["speed"]) < 0.08, s
    assert "(arm; command" in out
    # every hold has its own row in the trace (the ramp check's rollout starts there), the STOP's too
    trace = json.loads(Path(sorted(glob.glob(str(tmp / "data" / "a1" / "stop_test_*_trace.json")))[0]).read_text())
    rows, J = trace["rows"], 1
    holds = [r for i, r in enumerate(rows) if r[1] and (i == 0 or not rows[i - 1][1])]
    assert len(holds) == len(res["stops"])
    assert all(r[2 + J:2 + 2 * J] == r[2 + 2 * J:2 + 3 * J] for r in holds[-1:])  # the STOP's: cmd = the reading


def test_without_track_the_hold_reads_the_joints_once_for_the_hals_velocity(bench):
    env, tmp = bench
    code, out = _run(env, [*SWING])
    assert code == 0, out
    res = json.loads(Path(glob.glob(str(tmp / "data" / "a1" / "stop_test_*.json"))[0]).read_text())
    (s,) = res["stops"]
    assert s["arm_speed_src"] == "hal" and s["arm_speed"] == s["arm_speed_hal"] == 0.0  # (the fake's velocity)
    assert s["cmd_speed"] == s["speed"] and "track" not in res


def test_arm_speed_fit_is_a_short_finite_difference_that_drops_stale_readings():
    sys.path.insert(0, str(G2))
    from g2math import arm_speed_fit

    line = [(k * 0.02, [1.0 + 0.8 * k * 0.02, 2.0 - 1.5 * k * 0.02]) for k in range(10)]  # 0.8 and -1.5 rad/s
    assert arm_speed_fit(line, 0.18) == pytest.approx(1.5)  # the fastest joint
    assert arm_speed_fit(line[:3] + [(0.2, [9.0, 9.0])], 0.06) == pytest.approx(1.5)  # nothing after t_at
    stale = line[:8] + [(0.16, line[7][1])]  # the HAL hadn't updated: the last reading repeats the one before
    assert arm_speed_fit(stale, 0.16) == pytest.approx(1.5)
    assert arm_speed_fit(line[:1], 0.0) is None and arm_speed_fit(line, 0.18, window_s=0.001) is None


def test_joint_vel_fit_keeps_each_joints_sign():
    sys.path.insert(0, str(G2))
    from g2math import joint_vel_fit

    line = [(k * 0.02, [1.0 + 0.8 * k * 0.02, 2.0 - 1.5 * k * 0.02]) for k in range(10)]
    assert joint_vel_fit(line, 0.18) == [pytest.approx(0.8), pytest.approx(-1.5)]
    assert joint_vel_fit(line[:1], 0.0) is None
