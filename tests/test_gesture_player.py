"""The robot gesture player (roplay/runtime/g2/gesture_player.py) and act(clip) on the real robot
(roplay/runtime/g2/real_gestures.py), against the stubbed vendor GDK of tests/test_real_g2.py (an arm that trails its
command, a head that goes where it is sent), on the Mac: nothing reaches a robot.

Every refusal path (not rehearsed, over the cap, not cleared, start mismatch, gate held, dead-man released mid-play,
STOP mid-play), a full play (head alone; arm and head together), and act from a brain turn."""

import json
import time
import types

import numpy as np
import pytest

from tests.test_real_g2 import FakeArm, _joints, g2  # noqa: F401  (the stubbed GDK and its fixture)

from roplay.runtime.g2 import gesture_player as GP


@pytest.fixture(autouse=True)
def _clear_step_on(monkeypatch):
    """These tests pin the clear step on (robot_play.yaml require_clearance: off on the robot since 12-12)."""
    from roplay.runtime.g2 import gesture_player as _GP

    real = _GP.load_config
    monkeypatch.setattr(_GP, "load_config", lambda *a, **k: {**real(*a, **k), "require_clearance": True})


HEAD = ["idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3"]
R_ARM = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]


class HeadArm(FakeArm):
    """The stubbed GDK Robot plus the vendor's head move: the head goes where it is sent (at once)."""

    def __init__(self, joints, **kw):
        super().__init__(joints, **kw)
        self.head_moves = []  # (target, speed sent)
        self.head_stream = []  # (row, control period) of the vendor's head servo stream
        self.on_head = None

    def move_head_joint(self, q, vel):
        self.head_moves.append((list(q), list(vel)))
        for n, v in zip(HEAD, q):
            self.q[n] = self.c[n] = float(v)
        if self.on_head is not None:
            self.on_head(self)

    def move_head_joint_servo(self, q, period):
        self.head_stream.append((list(q), float(period)))
        for n, v in zip(HEAD, q):
            self.q[n] = self.c[n] = float(v)
        if self.on_head is not None:
            self.on_head(self)
        return 0


@pytest.fixture
def rig(g2, monkeypatch):  # noqa: F811
    """(arm with a head, real_g2, the flat gate, a RealG2 on it)."""
    _, real_g2, gate = g2
    from roplay.sim.tabletop import load, to_scene
    from tests.test_real_g2 import SCENE

    import sys

    arm = HeadArm(_joints())
    sys.modules["agibot_gdk"].Robot = lambda: arm
    robot = real_g2.RealG2(arm, to_scene(load(str(SCENE))), log=lambda *a: None)
    gate.rearm()  # the gate open, as after START / GO
    yield arm, real_g2, gate, robot
    robot.release()


def _head_sent(arm):
    """Every head command the stub got: one-shot moves and streamed rows."""
    return arm.head_moves + arm.head_stream


def _cfg(**kw):
    return {**GP.load_config(), **kw}


def _plan(robot, names, rows, cap=None, start=None):
    """A plan as a rehearsal records it: rows from the robot's own joints now, made at the speed in use."""
    P = robot.profile
    every = list(P.joints)
    s = dict(zip(every, robot.joint_positions(every))) if start is None else start
    use = GP.speed_in_use(robot)
    return GP.Plan(list(names), 1.0 / P.control.joint_servo_rate_hz, np.asarray(rows, float), [[0, "play"]], s,
                   gesture="test", rehearsed=(use["cap_rad_s"] if cap is None else cap, use["link_m_s"]))


def _swing(robot, names, amp, n, col=-1):
    """n ticks of one joint out by `amp` and back (a min-jerk there and back), the others still."""
    q0 = np.array(robot.joint_positions(names), float)
    s = np.linspace(0.0, 1.0, n)
    a = amp * np.sin(np.pi * s) ** 2
    rows = np.repeat(q0[None], n, axis=0)
    rows[:, col] += a
    return rows


# --- refusals before anything moves ---------------------------------------------------------------------------------
def test_not_rehearsed_is_refused():
    cfg = _cfg()
    with pytest.raises(GP.PlayRefused, match="no commanded plan"):
        GP.plan_from_record({"spec": {}, "result": {}}, None)
    plan = GP.Plan(["x"], 0.01, np.zeros((3, 1)), [], {"x": 0.0})
    now = time.time()
    assert GP.check_rehearsal({"verdict": "refused", "ran": False, "say": "no room"}, now, plan, cfg)[0].startswith(
        "the rehearsal did not pass")
    assert any("touched" in w for w in GP.check_rehearsal({"verdict": "pass", "ran": True, "contacts": ["a|b"]}, now, plan, cfg))
    assert any("min old" in w for w in GP.check_rehearsal({"verdict": "pass", "ran": True}, now - 3600, plan, cfg))
    assert GP.check_rehearsal({"verdict": "pass", "ran": True, "plan_ticks": 3}, now, plan, cfg) == []


def test_over_the_cap_is_refused_and_nothing_moves(rig):
    arm, _, gate, robot = rig
    use = GP.speed_in_use(robot)
    assert use["mode"] == "near" and use["cap_rad_s"] == pytest.approx(0.3)
    fast = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.3, 60))  # ~0.5 rad/s peak at 100 Hz
    rec = GP.play(robot, fast, _cfg())
    assert not rec["ok"] and not rec["moved"] and "rad/s" in rec["why"] and rec["abort"]["kind"] == "refused"
    over = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.02, 200), cap=0.6)  # slow ticks, but rehearsed at 0.6 rad/s
    rec = GP.play(robot, over, _cfg())
    assert not rec["ok"] and "rehearsed at 0.6 rad/s" in rec["why"]
    assert not arm.sent  # nothing was streamed


def test_operator_speed_is_the_speed_in_use_not_a_constant(rig):
    """The operator-only session: the class speeds (session_top) and the operator link limit; a rehearsal at the
    transit class plays, the same one is refused at NEAR."""
    _, _, _, robot = rig
    P = robot.profile
    transit = GP.rehearsed_speed(P, "transit", None)
    near = GP.speed_for_mode(P, "near")
    op = GP.speed_for_mode(P, "operator")
    assert op["cap_rad_s"] > near["cap_rad_s"] and op["link_m_s"] == P.speed_caps.operator_link_speed_m_s
    assert GP.speed_fits(transit, op) is None and "rad/s" in GP.speed_fits(transit, near)
    robot.operator_only = True
    assert GP.speed_in_use(robot)["mode"] == "operator" and GP.speed_in_use(robot)["cap_rad_s"] == op["cap_rad_s"]
    robot.operator_only = False
    # (12-12: operator-mode gestures are timed under the vendor envelope, at most the operator mode's own caps: such a
    # rehearsal plays in operator mode and is refused at NEAR, which keeps its own class)
    assert GP.class_for_mode("operator") == "envelope" and GP.class_for_mode("near") == "near"
    env = GP.rehearsed_speed(P, "envelope", None)
    assert env == (op["cap_rad_s"], op["link_m_s"])
    assert GP.speed_fits(env, op) is None and "rad/s" in GP.speed_fits(env, near)


def test_start_mismatch_is_refused_with_the_joint(rig):
    arm, _, _, robot = rig
    plan = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.02, 200))
    # rehearsed from a pose 50 mrad away on the elbow (the robot moved since)
    plan.start = {**plan.start, R_ARM[3]: plan.start[R_ARM[3]] + 0.05}
    plan.q[:, 3] += 0.05
    rec = GP.play(robot, plan, _cfg())
    assert not rec["ok"] and not rec["moved"] and R_ARM[3] in rec["why"] and "rehearse again" in rec["why"]
    assert rec["abort"]["kind"] == "start" and rec["start"]["off_rad"] == pytest.approx(0.05, abs=1e-3)
    assert not arm.sent


@pytest.mark.parametrize("closed", ["stop", "pause", "start"])
def test_gate_held_is_refused(rig, closed):
    arm, _, gate, robot = rig
    getattr(gate, closed)("test")
    rec = GP.play(robot, _plan(robot, R_ARM, _swing(robot, R_ARM, 0.02, 200)), _cfg())
    assert not rec["ok"] and not rec["moved"] and "gate is closed" in rec["why"] and not arm.sent


def test_no_dead_man_is_refused(rig, monkeypatch):
    arm, _, gate, robot = rig
    monkeypatch.delenv("ROPLAY_NO_DEADMAN")
    rec = GP.play(robot, _plan(robot, R_ARM, _swing(robot, R_ARM, 0.02, 200)), _cfg())
    assert not rec["ok"] and rec["abort"]["kind"] == "deadman" and not arm.sent


def test_the_torso_is_refused_while_torso_motion_is_off(rig):
    _, _, _, robot = rig
    body = list(robot.profile.groups["body"])
    plan = _plan(robot, body[2:3], _swing(robot, body[2:3], 0.02, 200))
    rec = GP.play(robot, plan, _cfg(torso=False))
    assert not rec["ok"] and "torso" in rec["why"]


def test_a_torso_gesture_turns_torso_streaming_on_for_its_play_only(rig):
    """Robot 12-12: the talk session's RealG2 is made with torso off (table_live, ROPLAY_TORSO unset), so the bow was
    refused although robot_play.yaml clears torso motion. The play turns it on for itself and back after."""
    arm, _, _, robot = rig
    assert robot.torso is False
    body = list(robot.profile.groups["body"])
    plan = _plan(robot, body[2:3], _swing(robot, body[2:3], 0.02, 200))
    rec = GP.play(robot, plan, _cfg(torso=True))
    assert rec["ok"], rec["why"]
    assert [q for n, q in arm.sent if n == body[2:3]]  # the torso joint was streamed
    assert robot.torso is False  # and the RealG2 is back as its maker set it


# --- mid-play stops ---------------------------------------------------------------------------------------------------
def test_stop_mid_play_ends_it_and_says_so(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.05, 400))

    def hook(a):
        if len(a.sent) == 150:
            gate.stop("console STOP")

    arm.on_send = hook
    rec = GP.play(robot, plan, _cfg())
    assert not rec["ok"] and rec["moved"] and rec["abort"]["kind"] == "stop" and "console STOP" in rec["why"]
    assert not rec["fatal"] and rec["abort"]["at_tick"] < 400 and len(arm.sent) < 400
    assert gate.state()[0] == "stop" and not gate.owns_motion()  # RealG2 let go of the arm (RESET may home it)


def test_dead_man_released_mid_play_latches_stop(rig):
    arm, _, gate, robot = rig
    gate.heartbeat()
    plan = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.05, 400))

    def hook(a):
        if len(a.sent) == 120:  # the console went quiet: its last heartbeat is old now
            gate._write(gate._hb_file(), f"{time.time() - 5:.3f}\t{time.monotonic() - 5:.6f}\n")

    arm.on_send = hook
    rec = GP.play(robot, plan, _cfg())
    assert not rec["ok"] and rec["abort"]["kind"] == "deadman" and "heartbeat" in rec["why"]
    assert gate.state()[0] == "stop" and len(arm.sent) < 400


def test_pause_holds_the_play_and_resume_carries_on(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, R_ARM, _swing(robot, R_ARM, 0.05, 300))
    held = {"n": 0}

    def hook(a):
        if len(a.sent) == 100:
            gate.pause("console PAUSE")
        if gate.state() is not None:
            held["n"] += 1
            if held["n"] >= 30:
                gate.rearm()

    arm.on_send = hook
    rec = GP.play(robot, plan, _cfg())
    assert rec["ok"], rec["why"]
    assert held["n"] >= 30 and len(arm.sent) > 300  # held, then the rest of the plan


def test_stop_between_head_moves_ends_a_head_gesture(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 3))

    def head(a):
        if len(a.head_moves) == 2:
            gate.stop("console STOP")

    arm.on_head = head
    rec = GP.play(robot, plan, _cfg(head_mode="oneshot"))
    assert not rec["ok"] and rec["moved"] and rec["abort"]["kind"] == "stop"
    assert len(arm.head_moves) == 2 < rec["head"]["moves"]


# --- full plays ------------------------------------------------------------------------------------------------------
def test_a_head_gesture_plays_as_vendor_moves_under_the_cap(rig, tmp_path, monkeypatch):
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 2))
    seen = []
    rec = GP.play(robot, plan, _cfg(head_mode="oneshot"), on_progress=seen.append)
    assert rec["ok"], rec["why"]
    ratio = rec["head"]["command_peak_ratio"]
    assert arm.head_moves and all(v[0] * ratio <= 0.3 + 1e-9 for _, v in arm.head_moves)  # real peak <= the cap
    tops = np.array([q for q, _ in arm.head_moves])
    assert tops[:, 2].max() == pytest.approx(plan.q[:, 2].max(), abs=0.01)  # the nod's depth, within the path tolerance
    assert rec["tracking"]["head"]["path_max_mrad"] <= 10.0 + 1e-6
    assert seen[-1]["state"] == "done" and rec["speed"]["in_use"]["mode"] == "near"
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    path = GP.write_record(rec, _cfg())
    assert json.loads(open(path).read())["gesture"] == "test"


def test_an_arm_and_head_gesture_streams_the_arm_and_moves_the_head_beside_it(rig):
    arm, _, gate, robot = rig
    names = HEAD + R_ARM
    rows = np.hstack([_swing(robot, HEAD, 0.06, 400, col=0), _swing(robot, R_ARM, 0.05, 400)])
    plan = _plan(robot, names, rows)
    rec = GP.play(robot, plan, _cfg(head_mode="oneshot"))
    assert rec["ok"], rec["why"]
    arm_sent = [q for n, q in arm.sent if n == R_ARM]
    assert len(arm_sent) >= 400 and arm.head_moves  # every planned arm tick, through RealG2's guarded servo
    assert max(abs(a - b) for a, b in zip(arm_sent[-1], rows[-1, 3:])) < 1e-6
    assert rec["tracking"]["arm"]["max_mrad"] < 50 and rec["receipt"]["violations"] == []
    assert robot.tube is None  # the tube around the plan was taken away after


def test_the_head_send_and_the_arm_ticks_never_reach_the_vendor_at_once(rig):
    """The GDK is not safe from two threads (gesture_player GDK_LOCK_NOTE, robot 12-12 "response uuid mismatch" then
    SIGSEGV): a head move sent while an arm tick is in the vendor would overlap; with the lock none does."""
    import threading

    arm, _, gate, robot = rig
    inside, overlaps = threading.Lock(), []
    servo, head = arm.joint_servo_control, arm.move_head_joint

    def guarded(fn, hold_s):
        def call(*a):
            if not inside.acquire(blocking=False):
                overlaps.append(fn.__name__)
                return fn(*a)
            try:
                t_end = time.monotonic() + hold_s  # a vendor call that takes a while (a real wait: the rig's sleeps
                while time.monotonic() < t_end:    # are simulated) widens any window two threads could share
                    pass
                return fn(*a)
            finally:
                inside.release()
        return call

    arm.joint_servo_control = guarded(servo, 0.002)
    arm.move_head_joint = guarded(head, 0.003)
    names = HEAD + R_ARM
    rows = np.hstack([_swing(robot, HEAD, 0.06, 400, col=0), _swing(robot, R_ARM, 0.05, 400)])
    rec = GP.play(robot, _plan(robot, names, rows), _cfg(head_mode="oneshot"))
    assert rec["ok"], rec["why"]
    assert len(arm.head_moves) > 1 and overlaps == []
    assert rec["head"]["send_ms"]["n"] == len(arm.head_moves) and rec["head"]["send_ms"]["max"] >= 3.0


def test_the_head_keeps_inside_the_vendors_command_range():
    """The vendor refuses a head target past its own command limits (its motion-control model files: yaw +-1.2217,
    joint 2 +-0.3491, pitch +-0.4712; robot 12-12: a pitch of 0.4827 refused, bound 0.4712); safe_range keeps inside
    them as well as inside the margin, per joint, and the other joints keep their margin alone."""
    from roplay.embodiment.profile import load_profile
    from roplay.robot.safety import position_violations

    P = load_profile("agibot_g2_omnipicker")
    m = P.control.limit_margin_rad
    cmd = P.safety_rules.command_limits
    assert cmd == {"idx11_head_joint1": (-1.2217, 1.2217), "idx12_head_joint2": (-0.3491, 0.3491),
                   "idx13_head_joint3": (-0.4712, 0.4712)}
    for j, (c_lo, c_hi) in cmd.items():
        lo, hi = P.joints[j]
        assert P.safe_range(j) == pytest.approx((max(lo + m, c_lo), min(hi - m, c_hi)))
    assert P.safe_range("idx11_head_joint1") == pytest.approx((-1.2217, 1.2217))  # (0.78 x the reported limit)
    assert P.safe_range("idx12_head_joint2") == pytest.approx((-0.3491 + m, 0.3491 - m))  # (the margin binds there)
    assert position_violations(P, {"idx13_head_joint3": 0.4827})  # the nod's refused target is outside now
    assert position_violations(P, {"idx11_head_joint1": 1.3})  # a yaw the vendor refuses (0.9 x 1.5708 let it by)
    a_lo, a_hi = P.joints["idx21_arm_l_joint1"]
    m = P.control.limit_margin_rad
    assert P.safe_range("idx21_arm_l_joint1") == pytest.approx((a_lo + m, a_hi - m))


def test_a_head_gesture_streams_every_planned_row_at_the_plans_tick(rig):
    """head_mode stream (robot 12-12 probe): one vendor head-servo call a tick with the plan's own row and period, no
    one-shot moves, the record says so."""
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 2))
    rec = GP.play(robot, plan, _cfg(head_mode="stream"))
    assert rec["ok"], rec["why"]
    assert not arm.head_moves and len(arm.head_stream) == len(plan.q)
    assert np.allclose([q for q, _ in arm.head_stream], plan.q) and {p for _, p in arm.head_stream} == {plan.dt}
    assert rec["head"]["mode"] == "stream" and rec["head"]["ticks"] == len(plan.q)


def test_an_arm_and_head_gesture_streams_both_in_one_thread_tick_by_tick(rig):
    import threading

    arm, _, gate, robot = rig
    names = HEAD + R_ARM
    rows = np.hstack([_swing(robot, HEAD, 0.06, 400, col=0), _swing(robot, R_ARM, 0.05, 400)])
    threads = set()
    arm.on_head = lambda a: threads.add(threading.get_ident())
    rec = GP.play(robot, _plan(robot, names, rows), _cfg(head_mode="stream"))
    assert rec["ok"], rec["why"]
    arm_sent = [q for n, q in arm.sent if n == R_ARM]
    assert len(arm.head_stream) == len(rows) and len(arm_sent) >= len(rows) and not arm.head_moves
    assert threads == {threading.get_ident()}  # the head went from the play's own thread: no second GDK caller


def test_stop_mid_head_stream_ends_it(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 3))

    def head(a):
        if len(a.head_stream) == 100:
            gate.stop("console STOP")

    arm.on_head = head
    rec = GP.play(robot, plan, _cfg(head_mode="stream"))
    assert not rec["ok"] and rec["moved"] and rec["abort"]["kind"] == "stop"
    assert len(arm.head_stream) == 100


def test_a_head_that_does_not_follow_its_stream_stops_the_play(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, _swing(robot, HEAD, 0.08, 300, col=2))
    start = list(robot.joint_positions(HEAD))
    arm.on_head = lambda a: a.q.update(zip(HEAD, start))  # the vendor took the rows but the head stayed put
    rec = GP.play(robot, plan, _cfg(head_mode="stream"))
    assert not rec["ok"] and rec["abort"]["kind"] == "head" and "commanded path" in rec["why"]


def test_the_vendor_refusing_a_head_row_stops_the_play(rig):
    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, _swing(robot, HEAD, 0.08, 300, col=2))
    arm.move_head_joint_servo = lambda q, period: 1
    rec = GP.play(robot, plan, _cfg(head_mode="stream"))
    assert not rec["ok"] and rec["abort"]["kind"] == "head" and "refused tick 0" in rec["why"]


# --- a twin rehearsal, then the robot ---------------------------------------------------------------------------------
def _manifest(robot, name, names, amp_col, amp, real_ok):
    """A hand-made gesture over `names`, starting from the robot's own pose (no way in), timed under the NEAR caps."""
    from roplay.factory.gesture import timing as T
    from roplay.factory.gesture.skill import gesture_manifest

    P = robot.profile
    now = dict(zip(P.joints, robot.joint_positions(list(P.joints))))
    fps, dur = 30.0, 1.5
    t = np.arange(int(dur * fps) + 1) / fps
    Q = np.array([[now[j] for j in names]] * len(t))
    Q[:, amp_col] += amp * np.sin(np.pi * t / dur) ** 2
    tape = T.build_tape(names, Q, fps, T.caps_of(P))
    parts = sorted({"head" if n in HEAD else "r_arm" for n in names})
    m = gesture_manifest(name, tape, summary=f"{name} (test).", parts=parts, neutral=now, job="test",
                         core=[2, len(tape.knots) - 3])
    if real_ok:
        ver = m.verified_embodiments[P.embodiment_id].model_copy(update={"real_ok": True})
        m = m.model_copy(update={"verified_embodiments": {P.embodiment_id: ver}})
    return m


def _registry(tmp_path, robot):
    from roplay.factory.planner.stages import write_manifest

    d = tmp_path / "gestures"
    d.mkdir()
    write_manifest(d / "nod.yaml", _manifest(robot, "nod", HEAD, 2, 0.12, real_ok=True))
    write_manifest(d / "wave.yaml", _manifest(robot, "wave", HEAD + R_ARM, 9, 0.15, real_ok=False))
    return d


def test_act_from_a_brain_turn_plays_on_the_robot_and_refuses_what_is_not_cleared(rig, tmp_path):
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.orchestrator.brain import Brain
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.persona import load_all
    from roplay.runtime.g2.real_gestures import attach_real_gestures
    from tests.test_brain import ROLE, _box

    arm, _, gate, robot = rig
    tb, sk, w = _box()
    # (act is cosmetic: no second decide round after it, tools.COSMETIC_TOOLS -- one decision per turn here)
    script = [Decision("Hello!", "act", {"clip": "nod"}, calls=[("act", {"clip": "nod"})]),
              Decision("Hi!", "act", {"clip": "wave"}, calls=[("act", {"clip": "wave"})])]
    b = Brain(tb, ScriptedDecider(script), ROLE, load_all()["rookie"])
    rg = attach_real_gestures(types.SimpleNamespace(brain=b), robot, scene=W.table_meas("open"),
                              registry_dir=_registry(tmp_path, robot))
    assert {"nod", "wave"} <= set(b.tb.clips) and "act` on this robot: nod" in b.system
    b.hear("Hi")
    acts = [r for r in b.tb.log if r.tool == "act"]
    assert acts and acts[0].status == "done", acts[0].say
    assert _head_sent(arm) and not [n for n, _ in arm.sent if n == R_ARM]  # the nod: the head, no arm
    assert acts[0].data["speed"]["in_use"]["mode"] == "near"
    n_moves = len(_head_sent(arm))
    b.hear("Wave at me")
    acts = [r for r in b.tb.log if r.tool == "act"]
    assert acts[-1].status == "refused" and "hasn't been cleared" in acts[-1].say, [(a.args, a.status, a.say) for a in acts]
    assert len(_head_sent(arm)) == n_moves and not [n for n, _ in arm.sent if n == R_ARM]  # nothing moved
    # the same nod again from the same pose: the rehearsal is reused
    assert rg.acts.act("nod").status == "done" and len(rg.cache) == 1


def test_act_with_the_arms_busy_nods_instead_and_without_a_scene_refuses(rig, tmp_path):
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.runtime.g2.real_gestures import RealGestures

    arm, _, gate, robot = rig
    d = _registry(tmp_path, robot)
    # the wave cleared too (a copy of the file with real_ok): busy arms -> the nod
    import yaml

    data = yaml.safe_load((d / "wave.yaml").read_text())
    data["verified_embodiments"][robot.profile.embodiment_id]["real_ok"] = True
    (d / "wave.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    sk = types.SimpleNamespace(activity="pick:lift:can_0", act=lambda clip: None, look_meas=None)
    rg = RealGestures(robot, sk, d, scene=W.table_meas("open"))
    rc = rg.play("wave")
    assert rc.status == "done" and "nod instead" in rc.say and not [n for n, _ in arm.sent if n == R_ARM]
    sk.activity = ""
    rg2 = RealGestures(robot, sk, d, scene=None)  # no look anywhere: never rehearsed in a made-up space
    rc = rg2.play("nod")
    assert rc.status == "refused" and "no look" in rc.say
    # the arms free: the wave itself, rehearsed in the twin, the arm streamed and the head beside it
    rc = rg.play("wave")
    assert rc.status == "done" and "instead" not in rc.say, rc.say
    assert [n for n, _ in arm.sent if n == R_ARM] and rc.data["tracking"]["arm"]["max_mrad"] < 50


def test_the_console_player_plays_a_bench_record_and_prints_its_result(rig, tmp_path, monkeypatch, capsys):
    """gesture_player.main: what $ROPLAY_SKILL_CMD runs -- a bench rehearsal record in, the play, RESULT + the record."""
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    import yaml

    from roplay.factory.bench.spec import RunSpec
    from roplay.factory.gesture import worlds as W
    from roplay.runtime.g2.real_gestures import RealGestures
    from roplay.skills.manifest import parse_manifest

    arm, _, gate, robot = rig
    d = _registry(tmp_path, robot)
    P = robot.profile
    joints = dict(zip(P.joints, robot.joint_positions(list(P.joints))))
    m = parse_manifest(yaml.safe_load((d / "nod.yaml").read_text()))
    res, plan = RealGestures.rehearse_in_twin(m, W.table_meas("open"), joints, "near")
    assert res["verdict"] == "pass" and plan and res["plan_ticks"] == len(plan["q"])
    spec = RunSpec(skill="test/nod", scene="open", start="robot", joints={k: round(v, 6) for k, v in joints.items()})
    rec = {"key": "k", "spec": spec.model_dump(mode="json"), "manifest": str(d / "nod.yaml"),
           "digest": GP.file_digest_of(str(d / "nod.yaml")), "rehearsed_at": time.time(), "result": res, "plan": plan}
    (tmp_path / "rec.json").write_text(json.dumps(rec, default=str))
    robot.release()  # (the console's player is its own process: it makes its own RealG2)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    capsys.readouterr()
    assert GP.main([str(d / "nod.yaml"), "nod", str(tmp_path / "rec.json")]) == 0
    cap = capsys.readouterr()
    out = json.loads(cap.out.strip().splitlines()[-1][len("RESULT "):])
    assert out["ok"] and out["speed"]["in_use"]["mode"] == "near" and _head_sent(arm)
    assert out["record"], cap.err[-500:]
    saved = json.loads(open(out["record"]).read())
    assert saved["frames"]["meas"] and saved["tracking"]["head"]["path_max_mrad"] <= 10.0 + 1e-6
    assert not gate.owns_motion()  # the player let go of the robot
    # a manifest changed since: refused, nothing moved
    (d / "nod.yaml").write_text((d / "nod.yaml").read_text() + "\n")
    n = len(_head_sent(arm))
    assert GP.main([str(d / "nod.yaml"), "nod", str(tmp_path / "rec.json")]) == 1
    assert "changed" in capsys.readouterr().out and len(_head_sent(arm)) == n


# --- one measure of link-point speed for the timing and the player's check (robot 12-12) ----------------------------
WAIST, R_ARM3 = "idx05_body_joint5", "idx63_arm_r_joint3"  # (turned together these partly cancel at the right hand)


LOW_LINK_M_S = 0.3  # an operator link limit low enough that this short test gesture is timed by it (the link binds)


def _operator_link(monkeypatch, robot, v: float):
    """The operator-only link limit at `v` for this test: the robot's profile and every profile loaded meanwhile (the
    bench's retiming loads its own); the profile file is never written."""
    from roplay.embodiment import profile as prof

    def low(p):
        return p.model_copy(update={"speed_caps": p.speed_caps.model_copy(update={"operator_link_speed_m_s": v})})

    real = prof.load_profile
    monkeypatch.setattr(prof, "load_profile", lambda name: low(real(name)))
    monkeypatch.setattr(robot, "profile", low(robot.profile))


def test_a_torso_gesture_rehearsed_in_operator_mode_passes_the_players_link_check(rig, monkeypatch):
    """Robot 12-12: `thinking` (torso and arms) was rehearsed at the envelope class and passed in the twin; the player
    refused it on the robot: "a link point is asked 1.153 m/s; the robot allows 1 m/s now (operator)". Its tape was
    timed with every joint moving together, in the world (0.92 m/s: the torso turned against the arm there); the check
    measured the arm's own joints (the hand relative to the torso). Here a tape timed that old way, whose waist turns
    against its arm: the session's rehearsal (real_gestures -> bench run_gesture at the envelope class) times it by the
    one measure (speed_cap.LinkSpeed), and the plan passes check_plan's link check in operator mode."""
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture import timing as T
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import gesture_manifest
    from roplay.robot.speed_cap import LinkSpeed, link_speed_for
    from roplay.runtime.g2.real_gestures import RealGestures

    _, _, _, robot = rig
    robot.operator_only = True
    _operator_link(monkeypatch, robot, LOW_LINK_M_S)
    P = robot.profile
    use = GP.speed_in_use(robot)
    assert use["mode"] == "operator" and use["link_m_s"] == LOW_LINK_M_S
    names = [WAIST, R_ARM3]
    now = dict(zip(P.joints, robot.joint_positions(list(P.joints))))
    fps, dur = 30.0, 0.6  # (faster than the caps allow: the timing slows it, and the link limit binds)
    t = np.arange(int(dur * fps) + 1) / fps
    s = np.sin(np.pi * t / dur) ** 2
    Q = np.array([[now[j] for j in names]] * len(t))
    Q[:, 0] += 0.3 * s
    Q[:, 1] += 2.2 * 0.3 * s
    # the tape as the factory timed it before 12-12: link points measured with every joint moving together, in the world
    world, qpos = LinkSpeed(robot.m), np.array(robot.d.qpos)
    caps, _ = speeds.envelope_caps(P, names)
    old = lambda rows: world.path_steps(names, rows, qpos)  # noqa: E731
    tape = T.build_tape(names, Q, fps, caps, old)
    chk = T.check_caps(T.servo_samples(tape.knots, tape.tape_hz, caps.dt), tape.knots[0], caps, old)
    speed = {"class": speeds.ENVELOPE, "joint_speed_rad_s": round(chk["top_speed_rad_s"], 4),
             "link_speed_m_s": round(chk["top_link_m_s"], 4)}
    m = gesture_manifest("turn", tape, summary="turn (test).", parts=["torso", "r_arm"], neutral=now, job="test",
                         core=[1, len(tape.knots) - 2], speed=speed)
    res, plan = RealGestures.rehearse_in_twin(m, W.table_meas("open"), now, GP.class_for_mode(use["mode"]))
    assert res["verdict"] == "pass" and plan, res.get("say")
    pl = GP.Plan.of(plan, gesture="turn", rehearsed=GP.rehearsed_speed(P, speeds.ENVELOPE, None))
    full = np.vstack([[pl.start[n] for n in pl.names], pl.q])
    lim = float(use["link_m_s"])
    # the bug's shape: the hand in the world goes well under what the arm alone asks
    cols = [pl.names.index(n) for n in names]
    in_world = float(np.max(world.path_steps(names, full[:, cols], qpos))) / pl.dt
    arm_alone = float(np.max(world.path_steps([R_ARM3], full[:, [pl.names.index(R_ARM3)]], qpos))) / pl.dt
    assert in_world < 0.8 * arm_alone
    assert not [w for w in GP.check_plan(pl, robot, _cfg(torso=True), use) if "link point" in w]
    # the one measure takes the larger of the two, and the plan was timed under it, the limit binding
    top = float(np.max(link_speed_for(robot).path_steps(names, full[:, cols], qpos))) / pl.dt
    assert top == pytest.approx(max(in_world, arm_alone), rel=1e-6)
    assert 0.9 * lim < top <= lim * (1.0 + 1e-6)


def test_the_players_link_check_measures_the_torso_too(rig):
    """A torso-only plan (a bow) carries the hands: the player checks its link points too (before 12-12 it checked
    the arm columns only and passed any torso motion). A plan whose waist turns against its arm is measured on the arm
    alone as well, so the check is never less strict than before."""
    from roplay.robot.speed_cap import LinkSpeed, link_speed_for

    _, _, _, robot = rig
    robot.operator_only = True
    use = GP.speed_in_use(robot)
    lim = float(use["link_m_s"])
    ls, qpos = link_speed_for(robot), np.array(robot.d.qpos)
    fast = _plan(robot, [WAIST], _swing(robot, [WAIST], 0.5, 40), cap=use["cap_rad_s"])
    full = np.vstack([[fast.start[WAIST]], fast.q])
    top = float(np.max(ls.path_steps([WAIST], full, qpos))) / fast.dt
    assert top > lim  # (a 0.5 rad waist swing in 0.4 s carries the hands over the limit)
    assert any("link point" in w for w in GP.check_plan(fast, robot, _cfg(torso=True), use))
    # the waist against the arm: the arm's own joints alone are measured too
    names = [WAIST, R_ARM3]
    rows = _swing(robot, names, 0.0, 200)
    s = np.sin(np.pi * np.linspace(0.0, 1.0, 200)) ** 2
    rows[:, 0] += 0.05 * s
    rows[:, 1] += 2.2 * 0.05 * s
    world = LinkSpeed(robot.m)
    alone = world.path_steps([R_ARM3], rows[:, 1:], qpos)
    both = world.path_steps(names, rows, qpos)
    one = ls.path_steps(names, rows, qpos)
    assert float(np.max(both)) < float(np.max(alone))
    assert np.all(one >= alone - 1e-12) and np.all(one >= both - 1e-12)
