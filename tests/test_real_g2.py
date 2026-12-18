"""RealG2, MeasuredRecorder and pick_place --real against a stubbed vendor GDK (agibot_gdk), on the Mac.

The fake arm trails its command like the real one (dead time + second-order joint, fitted: FakeArm); the
GDK's sleeps are skipped so a few seconds of 100 Hz streaming run in a blink."""

import json
import math
import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from tests._sim_clock import patch_sleep

ROOT = Path(__file__).resolve().parents[1]
G2 = str(ROOT / "roplay" / "runtime" / "g2")
SCENE = ROOT / "data" / "robot" / "a4" / "demo_table.yaml"
SNAP = ROOT / "data" / "robot" / "snap_1130" / "pose_tf.json"
R1, R2 = "idx61_arm_r_joint1", "idx62_arm_r_joint2"


class FakeArm:
    """The GDK Robot: joints that trail their command like the real arm, grippers, health.

    Joint response: the command reaches the joint after `dead` s, then a second-order joint (natural
    frequency `wn`, damping ratio `zeta`). Defaults: the median of the per-joint fits to the real arm's
    command/measured records (11-28 both arms, 11-30 right joint 7; docs/research/arm_lag_fit.md): dead
    ~30 ms, wn ~27 rad/s, zeta ~0.58 -> ~70 ms behind at low speed and ~10 % overshoot on a step, as measured.
    It replaced an unfitted first-order tau 80 ms (no dead time, no overshoot). Measured only up to ~0.35 rad/s
    and +-0.06 rad; a fake, not a prediction above that."""

    def __init__(self, joints, dead=0.03, wn=27.0, zeta=0.58, rate=100.0):
        self.q = dict(joints)
        self.c = dict(joints)
        self.v = {n: 0.0 for n in joints}
        self.dt = 1.0 / rate
        self.wn, self.zeta = wn, zeta
        self.delay = max(0, round(dead * rate))  # ticks
        self.pending = []  # commands not yet at the joints: (ticks left, {name: q})
        self.sent = []  # every servo command: (names, positions)
        self.grip = {"left": 0.0, "right": 0.0}
        self.grip_cmds = []
        self.on_send = None  # hook(arm) after each servo command
        self.refuse = False
        self.errors = {}

    def get_joint_states(self):
        return {"states": [{"name": n, "position": v, "velocity": 0.0, "effort": 0.0, "error_code": self.errors.get(n, 0)}
                           for n, v in self.q.items()]}

    def get_joint_limits(self):
        return {n: {"min": -3.0, "max": 3.0} for n in self.q}

    def joint_servo_control(self, req):
        if self.refuse:
            return 1
        self.pending.append([self.delay, dict(zip(req.joint_names, req.joint_positions))])
        while self.pending and self.pending[0][0] <= 0:
            self.c.update(self.pending.pop(0)[1])
        for p in self.pending:
            p[0] -= 1
        sub = 10  # one servo period in 1 ms steps (semi-implicit Euler)
        h = self.dt / sub
        for n in self.q:
            q, v = self.q[n], self.v[n]
            for _ in range(sub):
                v += h * (self.wn * self.wn * (self.c[n] - q) - 2 * self.zeta * self.wn * v)
                q += h * v
            self.q[n], self.v[n] = q, v
        self.sent.append((list(req.joint_names), list(req.joint_positions)))
        if self.on_send is not None:
            self.on_send(self)
        return 0

    def get_motion_control_status(self):
        return types.SimpleNamespace(error_code=0, error_msg="")

    def get_whole_body_status(self):
        return {}

    def get_end_state(self):
        mk = lambda s: {"names": [f"idx{'31' if s == 'left' else '71'}_gripper_{s[0]}_inner_joint1"],  # noqa: E731
                        "end_states": [{"position": self.grip[s], "effort": 0.0, "err_code": 0}]}
        return {"left_end_state": mk("left"), "right_end_state": mk("right")}

    def move_end_effector_joint(self, pos, vel, name):
        self.grip_cmds.append((name, pos[0]))
        self.grip[name.split("_")[0]] = pos[0]


def _fake_gdk(arm):
    g = types.ModuleType("agibot_gdk")
    g.JointServoControlReq = lambda: types.SimpleNamespace()
    g.GDKRes = types.SimpleNamespace(kSuccess=0)
    g.gdk_init = lambda: 0
    g.gdk_release = lambda: None
    g.Robot = lambda: arm
    return g


def _joints():
    j = json.loads(SNAP.read_text())["joints"]
    from roplay.embodiment.profile import load_profile

    return {n: float(j.get(n, 0.0)) for n in load_profile("agibot_g2_omnipicker").joints}


@pytest.fixture
def g2(tmp_path, monkeypatch):
    """(arm, real_g2 module, flat motion_gate): the flat modules imported fresh over a fake GDK, the
    gate on tmp_path, the dead-man opted out (a bench test), sleeps skipped."""
    arm = FakeArm(_joints())
    monkeypatch.setitem(sys.modules, "agibot_gdk", _fake_gdk(arm))
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    from roplay.runtime.g2 import motion_gate as pkg_gate

    monkeypatch.setattr(pkg_gate, "DIR", str(tmp_path))
    import g2common
    import real_g2

    # a simulated clock: a sleep moves it on at once (the time module: every sleep and perf_counter in the test)
    clk = [time.perf_counter()]
    monkeypatch.setattr(g2common.time, "perf_counter", lambda: clk[0])
    patch_sleep(monkeypatch, g2common, lambda s: clk.__setitem__(0, clk[0] + max(0.0, s)))
    yield arm, real_g2, motion_gate
    motion_gate.release_motion()
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)


def _robot(real_g2, arm, **kw):
    from roplay.sim.tabletop import load, to_scene

    return real_g2.RealG2(arm, to_scene(load(str(SCENE))), log=lambda *a: None, **kw)


def _line(q0, dq, n):
    """n samples of a straight joint-space line from q0 by dq (dict), min-jerk timed."""
    out = []
    for k in range(1, n + 1):
        s = k / n
        a = s * s * s * (10 - 15 * s + 6 * s * s)
        out.append({j: q0[j] + a * d for j, d in dq.items()})
    return out


def test_a_request_over_the_speed_rule_is_refused_not_slowed(g2):
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    r = _robot(real_g2, arm)
    q0 = r.commanded_positions([R1])[0]
    for k in range(1, 11):  # 0.29 rad/s: fine
        r.servo([R1], [q0 + 0.0029 * k])
    with pytest.raises(SafetyViolation, match="0.3 rad/s rule"):
        r.servo([R1], [q0 + 0.029 + 0.0045])  # 0.45 rad/s asked
    rc = r.receipt()
    assert rc["requested_top_speed_rad_s"] == pytest.approx(0.45, abs=0.01)
    assert rc["speed_cap_rad_s"] == 0.3 and not rc["ok"] and rc["violations"]
    assert all(abs(b - a) <= 0.003 + 1e-9 for (_, (a,)), (_, (b,)) in zip(arm.sent, arm.sent[1:]))


def test_live_receipt_keeps_the_stream_open_and_reports_the_final_counters(g2, monkeypatch):
    arm, real_g2, _ = g2
    robot = _robot(real_g2, arm)
    robot.servo([R1], robot.commanded_positions([R1]))
    active = robot._servo
    assert active is not None
    active.clipped = 2
    active.late = [0.001, 0.02]
    active.stops = [{"delay_ms": 3.45, "kind": "pause"}]

    def unexpected_call():
        pytest.fail("the live receipt must neither close the stream nor read robot health")

    with monkeypatch.context() as patch:
        patch.setattr(robot, "end_servo", unexpected_call)
        patch.setattr(robot, "health", unexpected_call)
        live = robot.receipt_now()
    assert robot._servo is active
    assert live["clipped_ticks"] == 2 and live["ticks"] == 2
    assert live["ticks_near_watchdog"] == 1 and live["tick_late_max_ms"] == 20.0
    assert live["stops"] == [{"delay_ms": 3.5, "kind": "pause"}]
    assert "health_after" not in live and "ok" not in live

    final = robot.receipt()
    assert robot._servo is None and not final["ok"]
    shared = live.keys() - {"entries", "servo_gaps", "moves", "servo_rt", "contact"}
    assert {key: live[key] for key in shared} == {key: final[key] for key in shared}


def test_pause_resume_keeps_to_the_planned_path(g2):
    """A PAUSE mid-move freezes the arm behind its command; on RESUME the commands go back onto the
    planned line and follow it (3:1 proportions kept), instead of cutting across (~65 mrad off before)."""
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    q0 = dict(zip([R1, R2], r.commanded_positions([R1, R2])))
    path = _line(q0, {R1: 0.45, R2: 0.15}, 300)  # peak ~0.28 rad/s on R1
    held = {"n": 0}

    def hook(a):
        if gate.state() is not None:
            held["n"] += 1
            if held["n"] >= 40:  # held 0.4 s, then RESUME
                gate.rearm()

    arm.on_send = hook
    for k, p in enumerate(path):
        if k == 140:
            gate.pause("console PAUSE")
        r.servo([R1, R2], [p[R1], p[R2]])
    r.end_servo()
    P = np.array([[q0[R1], q0[R2]]] + [[p[R1], p[R2]] for p in path])

    def off_line(x):  # distance (worst joint) from the planned polyline
        best = 1.0
        for a, b in zip(P, P[1:]):
            d = b - a
            t = 0.0 if not d.any() else float(np.clip(np.dot(x - a, d) / np.dot(d, d), 0, 1))
            best = min(best, float(np.max(np.abs(a + t * d - x))))
        return best

    worst = max(off_line(np.array(q)) for names, q in arm.sent if names == [R1, R2])
    assert held["n"] >= 40
    assert worst < 0.002, f"{worst * 1e3:.1f} mrad off the planned path"
    rc = r.receipt()
    assert rc["rejoins"] and rc["rejoins"][0]["from_mrad"] < 30
    assert rc["plan_gap_max_mrad"] < 3.0 and rc["clipped_ticks"] > 0 and rc["requested_top_speed_rad_s"] <= 0.3
    assert rc["ok"], rc


def test_the_tube_stops_a_command_off_the_rehearsed_path(g2):
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    r = _robot(real_g2, arm)
    q0 = r.commanded_positions([R1])[0]
    r.set_tube({"names": [R1], "q": [[q0 + 0.005 * k] for k in range(21)], "const": {}}, rad=0.02)  # to +0.1
    for k in range(1, 21):
        r.servo([R1], [q0 + 0.0025 * k])  # inside
    r.end_servo()
    with pytest.raises(SafetyViolation, match="left the rehearsed path"):
        r.move_joints([R1], [q0 + 0.2], vel=0.3)  # goes on past the rehearsed end
    assert r.receipt()["tube_max_mrad"] > 20


def test_the_tube_refuses_a_joint_the_rehearsal_did_not_record(g2):
    """A command to a joint outside the rehearsal's record was let through unchecked (from codex/rehearsal-
    cleanup 0208d9b): refused now."""
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    r = _robot(real_g2, arm)
    q1, q2 = r.commanded_positions([R1, R2])
    r.set_tube({"names": [R1], "q": [[q1], [q1 + 0.05]], "const": {}}, rad=0.02)
    r.servo([R1], [q1 + 0.002])  # recorded: checked, inside
    with pytest.raises(SafetyViolation, match="didn't record: " + R2):
        r.servo([R1, R2], [q1 + 0.004, q2 + 0.002])
    r.set_tube({"names": [R1], "q": [[q1]], "const": {R2: q2}}, rad=0.02)  # (a joint that didn't move: const)
    r.end_servo()


def test_one_mover_read_only_mirror_and_release(g2):
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    ro = _robot(real_g2, arm, motion=False)
    assert not gate.owns_motion()
    with pytest.raises(SafetyViolation, match="read-only"):
        ro.servo([R1], [ro.commanded_positions([R1])[0]])
    r = _robot(real_g2, arm)
    assert gate.owns_motion()
    r.release()
    assert not gate.owns_motion()
    r.servo([R1], [r.commanded_positions([R1])[0]])  # takes it again to move
    assert gate.owns_motion()


def test_a_failed_setup_lets_go_of_the_mover_lock(g2, monkeypatch):
    """RealG2 takes the one-mover lock first; when the rest of its setup fails (an unhealthy robot, a twin that
    won't build) the lock must not stay with the process: a long-lived one (voice) would lock out RESET's
    home.py. A lock the process already held stays held."""
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation

    gate.release_motion()
    arm.errors[R1] = 7
    with pytest.raises(SafetyViolation, match="not healthy"):
        _robot(real_g2, arm)
    assert not gate.owns_motion()
    arm.errors.clear()

    import roplay.sim.scene as scene_mod

    def boom(*a, **k):
        raise RuntimeError("the twin model is stale")

    monkeypatch.setattr(scene_mod, "build_scene", boom)
    with pytest.raises(RuntimeError, match="stale"):
        _robot(real_g2, arm)
    assert not gate.owns_motion()
    gate.own_motion("this process, before")
    with pytest.raises(RuntimeError, match="stale"):
        _robot(real_g2, arm)
    assert gate.owns_motion()


def test_real_motion_needs_the_dead_man(g2, monkeypatch):
    arm, real_g2, gate = g2
    monkeypatch.delenv("ROPLAY_NO_DEADMAN")
    with pytest.raises(gate.MotionStopped, match="dead-man"):
        _robot(real_g2, arm)
    _robot(real_g2, arm, motion=False)  # reading is fine
    gate.heartbeat()
    _robot(real_g2, arm)


def test_a_pause_during_a_gripper_command_waits_then_sends(g2):
    arm, real_g2, gate = g2
    r = _robot(real_g2, arm)
    gate.pause("console PAUSE")
    t = threading.Thread(target=r.command_end_effector, args=("right_tool", [-0.4]))
    t.start()
    time.sleep(0.1)
    assert t.is_alive() and not arm.grip_cmds  # waiting, not ended
    gate.rearm()
    t.join(2)
    assert arm.grip_cmds == [("right_tool", -0.4)]
    assert gate.last_motion_time() > time.time() + 1.0  # the fingers still moving: no fresh look yet
    gate.stop("console STOP")
    with pytest.raises(gate.MotionStopped):
        r.command_end_effector("right_tool", [0.0])
    assert not gate.owns_motion()  # a stop lets go of the lock: RESET's home.py may move the arm


def test_no_automatic_way_home_after_a_refusal(g2):
    arm, real_g2, gate = g2
    import g2common

    r = _robot(real_g2, arm)
    assert r.recover_blocker(ValueError("a bug")) is None
    assert r.recover_blocker(g2common.HalRefused("no")) and r.recover_blocker(g2common.OutOfRange("no"))
    assert r.recover_blocker(gate.MotionOwned("other"))
    arm.errors[R1] = 7
    assert "not healthy" in r.recover_blocker(ValueError("a bug"))


def test_measured_recorder_reads_in_the_slack_before_the_wait(g2, monkeypatch):
    """The read happens right after the command goes out and before the Servo waits for the next tick;
    a tick without room for a read is skipped, never delayed."""
    arm, real_g2, gate = g2
    import g2common

    from roplay.sim.trajrec import MeasuredRecorder

    r = _robot(real_g2, arm)
    events = []
    sleep = g2common.time.sleep
    patch_sleep(monkeypatch, g2common, lambda s: (events.append("sleep"), sleep(s)))

    def read():
        events.append("read")
        return list(arm.q), list(arm.q.values())

    rec = MeasuredRecorder(r, read, hz=1000.0)
    assert r.servo.__func__ is type(r).servo  # nothing wrapped around the command
    q0 = r.commanded_positions([R1])[0]
    for k in range(1, 6):
        events.append("cmd")
        rec._next = 0.0  # a sample is due at every tick here
        r.servo([R1], [q0 + 0.001 * k])
    assert events.count("read") >= 4
    i = events.index("read")
    assert events[i - 1] == "cmd" and "sleep" in events[i:]  # read after the command, before the wait
    n = len(rec.t)
    rec._next = 0.0
    monkeypatch.setattr(r._servo, "on_slack", lambda s: r._slack(0.0005))  # 0.5 ms left: no room
    r.servo([R1], [q0 + 0.006])
    assert len(rec.t) == n and rec.skipped >= 1
    rec.detach()
    assert r.on_slack is None
    d = rec.to_dict()
    assert d["measured"] and d["skipped_no_slack"] >= 1


# --- pick_place --real ---------------------------------------------------------------------------
def _eyes_look(tmp_path, t=None):
    """An eyes look of the demo table: <stamp>/scene.yaml + <stamp>/<x>_look/look.json."""
    d = tmp_path / "eyes" / "20261205_101010"
    (d / "20261205_101011_000_look").mkdir(parents=True)
    (d / "scene.yaml").write_text(SCENE.read_text())
    (d / "raw").mkdir()
    (d / "raw" / "look.json").write_text(json.dumps({"t": time.time() if t is None else t}))
    (d / "20261205_101011_000_look" / "look.json").write_text(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S")}))
    return d / "scene.yaml"


@pytest.fixture
def pp(g2, monkeypatch, tmp_path):
    from roplay.runtime.g2 import pick_place

    monkeypatch.setattr(pick_place, "DATA", tmp_path / "data")
    monkeypatch.setattr(pick_place, "HOME_FILE", tmp_path / "data" / "a1" / "last_home.json")
    return (*g2, pick_place)


def _logs(tmp_path):
    return [json.loads(p.read_text()) for p in sorted((tmp_path / "data" / "a1").glob("*.json"))
            if not p.name.endswith((".traj.json", ".gate.json")) and p.name != "last_home.json"]


def test_real_refuses_a_scene_that_is_not_a_fresh_look_and_logs_it(pp, tmp_path):
    arm, real_g2, gate, pick_place = pp
    assert pick_place.main([str(SCENE), "can_0", "--real"]) == 1  # the hand-measured demo table
    old = _eyes_look(tmp_path, t=time.time() - 1000)
    assert pick_place.main([str(old), "can_0", "--real"]) == 1  # 1000 s old
    logs = _logs(tmp_path)
    assert len(logs) == 2 and not arm.sent
    assert "not an eyes look" in logs[0]["fresh_look"]["before"]["why"]
    assert "old" in logs[1]["fresh_look"]["before"]["why"]


def test_real_refuses_a_look_older_than_the_last_motion(pp, tmp_path):
    arm, real_g2, gate, pick_place = pp
    sc = _eyes_look(tmp_path, t=time.time() - 5)
    gate.active("home.py", force=True)  # something moved after the look
    assert pick_place.main([str(sc), "can_0", "--real"]) == 1
    assert "moved" in _logs(tmp_path)[0]["fresh_look"]["before"]["why"]


def _canned(monkeypatch, ok=True, grip="top_0", run=None):
    """rehearse -> a passing rehearsal with a grip and a twin path; run_pick_place -> `run`."""
    from roplay.sim import rehearse as R

    def rehearse(meas, item, joints, **kw):
        names = sorted(joints)
        return {"item": item, "ok": ok, "why": "done", "pick": {"status": "done", "say": "x", "data": {"grip": grip}},
                "traj": {"hz": 25, "t": [0.0], "names": [], "q": [], "const": {n: joints[n] for n in names}, "stages": []}}

    monkeypatch.setattr(R, "rehearse", rehearse)
    monkeypatch.setattr(R, "run_pick_place", run)


@pytest.mark.parametrize("pause_at", ["after_rehearsal", "before_motion"])
def test_a_new_real_pick_does_not_start_after_pause_and_rearm(pp, tmp_path, monkeypatch, pause_at):
    arm, real_g2, gate, pick_place = pp
    from roplay.sim import rehearse as R

    _canned(monkeypatch, run=lambda *_: pytest.fail("a paused workspace must be looked at again"))

    def pause_and_rearm():
        gate.pause("console PAUSE")
        gate.rearm()

    if pause_at == "after_rehearsal":
        rehearse = R.rehearse

        def pause_while_rehearsing(*args, **kwargs):
            pause_and_rearm()
            return rehearse(*args, **kwargs)

        monkeypatch.setattr(R, "rehearse", pause_while_rehearsing)
    else:
        set_tube = real_g2.RealG2.set_tube

        def pause_after_installing_the_plan(robot, traj, **kwargs):
            set_tube(robot, traj, **kwargs)
            if traj is not None:
                pause_and_rearm()

        monkeypatch.setattr(real_g2.RealG2, "set_tube", pause_after_installing_the_plan)

    assert pick_place.main([str(_eyes_look(tmp_path, t=time.time() - 1)), "can_0", "--real"]) == 1
    assert not arm.sent and not arm.grip_cmds
    assert "paused" in _logs(tmp_path)[0]["fresh_look"][pause_at]["why"]


def test_real_runs_the_rehearsed_grip_in_the_tube_and_says_unchecked(pp, tmp_path, monkeypatch):
    arm, real_g2, gate, pick_place = pp
    seen = {}

    def run(robot, sk, item, home):
        seen.update(grip=sk.only_grip, tube=robot.tube is not None,
                    source={o.source for o in sk.perceive("table")})
        return {"item": item, "ok": True, "why": "done", "pick": {"status": "done", "say": "Holding."},
                "drop": {"status": "done", "say": "in the bin"}}

    _canned(monkeypatch, run=run)
    sc = _eyes_look(tmp_path)
    assert pick_place.main([str(sc), "can_0", "--real"]) == 0
    assert seen == {"grip": "top_0", "tube": True, "source": {"camera"}}
    log = _logs(tmp_path)[0]
    assert log["real"]["verdict"] == "done (unchecked)" and log["real"]["checked"] is False
    assert log["real"]["safety"]["speed_cap_rad_s"] == 0.3 and log["traj_file"]
    assert not gate.owns_motion()  # released at the end
    assert pick_place.real_summary({"item": "x", "ok": True, "why": "done"}, lambda o: "PASS x: done").startswith("DONE (unchecked)")


def test_a_hal_refusal_is_not_followed_by_an_automatic_way_home(pp, tmp_path, monkeypatch):
    arm, real_g2, gate, pick_place = pp
    import g2common

    from roplay.sim import rehearse as R

    def run(robot, sk, item, home):
        raise g2common.HalRefused("joint_servo_control returned non-zero")

    _canned(monkeypatch, run=run)
    monkeypatch.setattr(R, "recover", lambda *a, **k: pytest.fail("must not recover"))
    assert pick_place.main([str(_eyes_look(tmp_path)), "can_0", "--real"]) == 1
    real = _logs(tmp_path)[0]["real"]
    assert real["held_for_operator"] and "HalRefused" in real["no_recover"]


@pytest.mark.parametrize("exc", [KeyboardInterrupt, "term"])
def test_the_log_is_written_on_ctrl_c_and_sigterm(pp, tmp_path, monkeypatch, exc):
    arm, real_g2, gate, pick_place = pp

    def run(robot, sk, item, home):
        robot.servo([R1], robot.commanded_positions([R1]))
        if exc == "term":
            raise pick_place.Terminated("SIGTERM")
        raise exc()

    _canned(monkeypatch, run=run)
    assert pick_place.main([str(_eyes_look(tmp_path)), "can_0", "--real"]) == 130
    log = _logs(tmp_path)[0]
    assert log["error"].startswith(("KeyboardInterrupt", "Terminated")) and log["real"]["why"] == "not finished"
    assert log["real"]["safety"]["commands_checked"] == 1


def test_the_log_is_written_when_the_robot_cannot_start(pp, tmp_path, monkeypatch):
    arm, real_g2, gate, pick_place = pp
    monkeypatch.delenv("ROPLAY_NO_DEADMAN")  # no console: RealG2 refuses to start
    with pytest.raises(gate.MotionStopped):
        pick_place.main([str(_eyes_look(tmp_path)), "can_0", "--real"])
    assert "dead-man" in _logs(tmp_path)[0]["error"]


def test_a_new_move_a_little_off_the_last_command_is_joined_slowly_not_refused(monkeypatch, tmp_path):
    """Robot day 12-05: a hand-off asked 17 mrad in one 10 ms tick (cap 3) and the arm was stopped. A new
    stream up to JOIN_MAX_RAD off the last command is glided onto at half the cap (each step checked);
    further off is still refused."""
    import types

    from tests.test_a1 import G2, _SimGDK

    fake = types.ModuleType("agibot_gdk")
    fake.JointServoControlReq = lambda: types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "agibot_gdk", fake)
    monkeypatch.syspath_prepend(G2)
    monkeypatch.setenv("ROPLAY_NO_DEADMAN", "1")
    for m in ("g2common", "motion_gate", "g2math", "real_g2"):
        sys.modules.pop(m, None)
    import g2common
    import motion_gate
    import real_g2

    from roplay.robot.safety import SafetyViolation
    from roplay.sim.robot import SimRobot

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    hw = SimRobot(sensor_noise=False)
    gdk = _SimGDK(hw)
    patch_sleep(monkeypatch, g2common, lambda s: None)
    patch_sleep(monkeypatch, real_g2, gdk.sleep)
    try:
        r = real_g2.RealG2(gdk, hw.scene, log=lambda s: None)
        names = ["idx66_arm_r_joint6", "idx67_arm_r_joint7"]
        q0 = r.commanded_positions(names)
        r.servo(names, q0)
        r.end_servo()
        top0 = r.req_top_speed
        r.servo(names, [q0[0] - 0.0156, q0[1] + 0.0175])  # the 12-05 hand-off: a new stream 17.5 mrad off
        r.end_servo()
        assert [round(e.data["mrad"]) for e in r.entries("join")] == [18] and not r.violations
        assert max(r.req_top_speed, top0) <= 0.3 * 1.011  # the join itself kept the rule
        now = r.commanded_positions(names)
        assert abs(now[0] - (q0[0] - 0.0156)) < 1e-6 and abs(now[1] - (q0[1] + 0.0175)) < 1e-6
        with pytest.raises(SafetyViolation):
            r.servo(names, [now[0] + 0.08, now[1]])  # 80 mrad: not a hand-off, a bug: refused
    finally:
        motion_gate.release_motion()
        for m in ("g2common", "motion_gate", "g2math", "real_g2"):
            sys.modules.pop(m, None)


def test_two_cap_governor_on_realg2_slows_a_retimed_move_without_a_refusal(g2):
    """The two-cap speed (roplay.robot.speed_cap) on RealG2: the speed rule and the Servo's step cap
    follow the governor's cap of each tick. Here near 0.15 / clear 0.3 rad/s (both under the Servo's
    0.3 hard ceiling): someone walks in mid-move, the retimed commands slow on the falling cap, on the
    planned path, nothing refused."""
    arm, real_g2, gate = g2
    from roplay.embodiment.profile import load_profile
    from roplay.robot.speed_cap import Retimer, SpeedGovernor, WatchReading, current_cap, path_distance

    P = load_profile("agibot_g2_omnipicker")
    prof = P.model_copy(update={"control": P.control.model_copy(update={"max_joint_vel_rad_s": 0.15,
                                                                         "max_joint_vel_clear_rad_s": 0.3})})
    r = _robot(real_g2, arm, profile=prof)
    who = {"in": False}
    r.speed_cap = SpeedGovernor.from_profile(
        prof, lambda now: WatchReading(now, 0.5 if who["in"] else math.inf, math.inf), brake_accel=5.0)
    r.speed_cap.hold_s = 0.0
    names = [R1, R2]
    q0 = np.array(r.commanded_positions(names))
    s = np.arange(141) / 140
    path = q0 + (s ** 3 * (10 - 15 * s + 6 * s * s))[:, None] * np.array([0.3, 0.1])  # peak ~0.28 rad/s
    rt = Retimer(path, 100.0, accel=5.0)
    caps, k = [], 0
    while not rt.done:
        who["in"] = k >= 70
        caps.append(current_cap(r))
        r.servo(names, list(rt.next(caps[-1])))
        k += 1
    r.end_servo()
    sent = np.array([q for n, q in arm.sent if n == names])
    sp = np.max(np.abs(np.diff(np.vstack([q0, sent]), axis=0)), axis=1) * 100.0
    assert max(caps) == pytest.approx(0.3) and caps[-1] == pytest.approx(0.15)
    assert np.all(sp[: len(caps)] <= np.array(caps) * (1 + 1e-6) + 1e-9)
    assert max(path_distance(path, q) for q in sent) < 0.005
    rc = r.receipt()
    assert not rc["violations"] and rc["speed_cap_rad_s"] == pytest.approx(0.3) and rc["ok"], rc


def test_realg2_refuses_a_step_above_the_link_limit_and_the_check_is_cheap(g2):
    """NEAR's link-point limit (speed_caps.near_link_speed_m_s, 0.25 m/s) on RealG2: FK of each requested step
    on the mirror's model, an extra check after the joint rule. A step under the 0.3 rad/s joint cap that moves a
    link point faster is refused (never slowed); a timed move (roplay.motion.timing) passes; the check's cost is
    in the receipt, well under 1 ms per tick here (the Thor's budget: ~1 ms of the 10 ms tick)."""
    arm, real_g2, gate = g2
    from roplay.motion import timing
    from roplay.robot.safety import SafetyViolation

    r = _robot(real_g2, arm)
    names = list(r.profile.arms["right"].joints)
    q0 = np.array(r.commanded_positions(names))
    mid = np.array([sum(r.profile.safe_range(n)) / 2 for n in names])
    d = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]) * np.sign(mid - q0)
    timing.stream(r, names, np.array([q0, q0 + 0.3 * d]))  # timed under the link limit: fine
    rc = r.receipt()
    assert not rc["violations"] and rc["ok"], rc
    assert rc["link_speed_m_s"] == 0.25 and 0.0 < rc["link_check_ms_max"] < 1.0, rc
    q = np.array(r.commanded_positions(names))
    from roplay.robot.speed_cap import link_speed_for, robot_qpos

    ls = link_speed_for(r)
    steps = [s * np.array([a, b, c, e, 0, 0, 0]) * 0.29 / 100 for s in (1, -1) for a in (1, -1) for b in (1, -1)
             for c in (1, -1) for e in (1, -1)]
    step = max(steps, key=lambda x: ls.step(names, q, q + x, robot_qpos(r)))
    assert ls.step(names, q, q + step, robot_qpos(r)) * 100 > 0.25  # (the worst signs at this pose)
    r.servo(names, list(q))  # a stream (its first step would be joined: the hand-off glide, JOIN_MAX_RAD)
    with pytest.raises(SafetyViolation, match="link"):
        r.servo(names, list(q + step))  # 0.29 rad/s on the shoulder and elbow joints: the joint rule passes
    assert "link-point rule" in r.violations[-1]


def _twin_marked(vel=3.6):
    """A RallyTwin-style in-memory copy: the twin-only marker, a raised cap, no NEAR link limit."""
    from roplay.embodiment.profile import load_profile

    P = load_profile("agibot_g2_omnipicker")
    return P.model_copy(update={
        "control": P.control.model_copy(update={"max_joint_vel_rad_s": vel, "twin_vel_override": vel}),
        "speed_caps": P.speed_caps.model_copy(update={"near_link_speed_m_s": None})})


def test_realg2_refuses_a_twin_marked_profile_and_lets_go_of_the_arm(g2):
    arm, real_g2, gate = g2
    with pytest.raises(ValueError, match="twin_vel_override"):
        _robot(real_g2, arm, profile=_twin_marked())
    r = _robot(real_g2, arm)  # the motion lock was released: a real profile starts
    assert r.profile.control.twin_vel_override is None


def test_realg2_clips_at_the_bare_hard_ceiling_even_if_a_marked_profile_gets_in(g2):
    """Belt and braces: a marked profile swapped in after the start still gets RealG2's speed rule at 2.0 (the
    shared checks would allow 3.6 on it), and the Servo never sends a step above its own ceiling."""
    arm, real_g2, gate = g2
    from roplay.robot.safety import SafetyViolation
    from roplay.robot.speed_cap import current_cap

    r = _robot(real_g2, arm)
    r.profile = _twin_marked()
    assert current_cap(r) == 3.6  # what the shared path says on this copy
    q0 = r.commanded_positions([R1])[0]
    for k in range(1, 6):  # 1.9 rad/s: under 2.0
        r.servo([R1], [q0 + 0.019 * k])
    with pytest.raises(SafetyViolation, match="the 2 rad/s rule"):
        r.servo([R1], [q0 + 0.095 + 0.025])  # 2.5 rad/s asked
    ceil = real_g2.HARD_CEILING_RAD_S
    assert ceil == 2.0 and all(abs(b - a) <= ceil / 100.0 + 1e-9 for (_, (a,)), (_, (b,)) in zip(arm.sent, arm.sent[1:]))


def test_realg2_rally_top_is_per_robot_operator_only_and_capped(g2, monkeypatch):
    """12-17 (user: "arm can go higher" for ping pong): use_rally_top lifts THIS robot's operator-only joint rule to
    at most speed_caps.rally_top_rad_s (2.0); refused outside the operator-only session or above it; the profile file's
    session_top (every other program) stays 1.5; off again on None."""
    arm, real_g2, gate = g2
    from roplay.robot import speed_policy
    from roplay.robot.safety import SafetyViolation
    from roplay.robot.speed_cap import current_cap

    W7 = "idx67_arm_r_joint7"  # the wrist roll: a tiny lever, so the link-point limit stays out of the way
    monkeypatch.delenv("ROPLAY_OPERATOR_ONLY", raising=False)
    near = _robot(real_g2, arm)
    with pytest.raises(ValueError, match="operator-only"):
        near.use_rally_top(2.0)
    assert current_cap(near) == 0.3
    near.release()
    gate.rearm()
    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")
    r = _robot(real_g2, arm)
    assert current_cap(r) == 1.5 and r.rally_top is None
    for bad in (2.01, 2.5, 1.0):
        with pytest.raises(ValueError, match="ping pong top"):
            r.use_rally_top(bad)
    assert current_cap(r) == 1.5
    q0 = r.commanded_positions([W7])[0]
    for k in range(1, 6):  # 1.4 rad/s: under the session's own top
        r.servo([W7], [q0 + 0.014 * k])
    with pytest.raises(SafetyViolation, match="1.5 rad/s rule"):
        r.servo([W7], [q0 + 0.07 + 0.019])  # 1.9 rad/s at the session's own top: refused
    r.end_servo()
    gate.rearm()
    r.use_rally_top(2.0)
    assert current_cap(r) == 2.0 and r.rally_top == 2.0
    assert speed_policy.session_top(real_g2.load_profile("agibot_g2_omnipicker")) == 1.5  # the file: unchanged
    q0 = r.commanded_positions([W7])[0]
    for k in range(1, 6):  # 1.9 rad/s: under ping pong's 2.0
        r.servo([W7], [q0 + 0.019 * k])
    with pytest.raises(SafetyViolation, match="the 2 rad/s rule"):
        r.servo([W7], [q0 + 0.095 + 0.025])  # 2.5 rad/s asked
    r.end_servo()
    r.use_rally_top(None)
    assert current_cap(r) == 1.5 and r.rally_top is None
    r.release()


# --- pick_place --real --stop-at pregrasp (the reach check) ----------------------------------------
def test_pregrasp_cut_stops_where_the_line_into_the_grasp_begins():
    from roplay.runtime.g2.pick_place import pregrasp_cut

    seg = [{"j": 0.0, "_t": 0.0, "_stage": "pick:reach:a"}, {"j": 0.1, "_t": 0.1},
           {"j": 0.2, "_t": 0.2, "_stage": "pick:pre:a"}, {"j": 0.3, "_t": 0.3, "_stage": "pick:grasp:a"},
           {"j": 0.4, "_t": 0.4}]
    assert pregrasp_cut(seg) == [{"j": 0.0}, {"j": 0.1}, {"j": 0.2}, {"j": 0.3}]  # re-timed: no "_t"
    assert pregrasp_cut(seg[:3]) is None and pregrasp_cut(None) is None  # no grasp stage: no guess


def _reach_stubs(monkeypatch, seg):
    from roplay.runtime.g2 import pick_place
    from roplay.sim import rehearse as R
    from roplay.sim.skills import SimSkills

    seen = {"replayed": None, "recovered": False}

    def replay(self, samples, arm, kind, on_stage=None):
        seen["replayed"] = (list(samples), arm, kind)
        return samples[-1]

    def recover(robot, sk, home, out):
        seen["recovered"] = True
        out["recover"] = {"home_ok": True}

    _canned(monkeypatch, run=lambda *a, **k: pytest.fail("the reach check never runs the pick"))
    monkeypatch.setattr(R, "rehearsed_segment", lambda traj, prefix, **k: seg)
    monkeypatch.setattr(R, "recover", recover)
    monkeypatch.setattr(SimSkills, "_replay", replay)
    monkeypatch.setattr(pick_place, "rehearse_recover_now", lambda *a, **k: {"ok": True})
    monkeypatch.setenv("ROPLAY_CAPTURE_PY", "true")  # the capture command runs, does nothing, rc 0
    return seen


def test_reach_check_stops_at_the_pregrasp_shoots_and_goes_home(pp, tmp_path, monkeypatch):
    arm, real_g2, gate, pick_place = pp
    seg = [{"_stage": "pick:reach:can_0", "_t": 0.0, "x": 0.0}, {"_stage": "pick:grasp:can_0", "_t": 1.0, "x": 1.0},
           {"_t": 2.0, "x": 2.0}]
    seen = _reach_stubs(monkeypatch, seg)
    assert pick_place.main([str(_eyes_look(tmp_path)), "can_0", "--real", "--arms", "right", "--stop-at", "pregrasp"]) == 0
    samples, arm_name, kind = seen["replayed"]
    assert samples == [{"x": 0.0}, {"x": 1.0}] and arm_name == "right" and kind == "reach_check"
    assert seen["recovered"]
    real = _logs(tmp_path)[0]["real"]
    assert real["ok"] and real["capture_rc"] == 0 and real["shots"] and real["check"] == "reach to pre-grasp"


def test_reach_check_refuses_without_a_grasp_stage_to_cut_at(pp, tmp_path, monkeypatch):
    arm, real_g2, gate, pick_place = pp
    seen = _reach_stubs(monkeypatch, [{"_stage": "pick:reach:can_0", "x": 0.0}, {"x": 1.0}])
    assert pick_place.main([str(_eyes_look(tmp_path)), "can_0", "--real", "--stop-at", "pregrasp"]) == 1
    assert seen["replayed"] is None and not seen["recovered"] and not arm.sent
    assert "refused" in _logs(tmp_path)[0]["real"]["why"]


def test_stop_at_needs_real():
    from roplay.runtime.g2 import pick_place

    with pytest.raises(SystemExit):
        pick_place.main(["x.yaml", "can_0", "--stop-at", "pregrasp"])
