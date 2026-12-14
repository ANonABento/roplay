"""Character controller M0 (docs/research/character_controller_plan_1212.md §3): the ways in and out at the clip's own
speed class; `act` a job for barge-in (a stop holds it, other speech doesn't), head-only gestures included; no apology
for a gesture the person stopped, a grammatical one for one that genuinely failed; the next turn never waits for a
gesture; `rest` back to the console's start pose. No robot: the stubbed GDK of tests/test_real_g2.py and the twin."""

import json
import threading
import time
import types

import numpy as np
import pytest

from roplay.orchestrator.decider import Decision
from roplay.storage.schemas import Receipt
from tests.test_gesture_player import HEAD, R_ARM, _cfg, _plan, _registry, _swing, rig  # noqa: F401
from tests.test_real_g2 import g2  # noqa: F401
from tests.test_social_session import CFG, brain_with

PROFILE = "agibot_g2_omnipicker"


def _P():
    from roplay.embodiment.profile import load_profile

    return load_profile(PROFILE)


# --- 1. the ways at the clip's speed class ---------------------------------------------------------------------------
def test_way_samples_keep_every_joint_under_its_own_class_caps_bell_shaped():
    """The envelope class's per-joint caps (arm, torso, head differ): no joint over its own speed or acceleration, at
    rest at both ends, the end exact, one speed peak (a bell, no plateau of stops)."""
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture.timing import acc_of, way_samples

    P = _P()
    names = R_ARM[:3] + ["idx01_body_joint1"] + HEAD[:1]
    caps, _ = speeds.caps(P, speeds.ENVELOPE, names)
    a = np.zeros(len(names))
    b = np.array([0.9, -0.6, 0.4, 0.15, 0.3])
    Q = way_samples(np.vstack([a, b]), caps, 0.25)
    dt = caps.dt
    full = np.vstack([a, Q])
    v = np.diff(full, axis=0) / dt
    acc = np.diff(np.vstack([np.zeros(len(names)), v, np.zeros(len(names))]), axis=0) / dt
    vel_cap = np.broadcast_to(np.asarray(caps.vel, float), (len(names),))
    assert np.all(np.abs(v).max(axis=0) <= vel_cap * 1.001)
    tol = 1.0 + 0.02 + 1e-3  # roplay.motion.timing.CLASS_TOL: its documented hair
    assert np.all(np.abs(acc).max(axis=0) <= acc_of(caps) * tol)
    assert np.allclose(Q[-1], b) and np.abs(v[0]).max() < 0.05 and np.abs(v[-1]).max() < 0.05
    speed = np.abs(v / vel_cap).max(axis=1)
    k = int(np.argmax(speed))
    assert np.all(np.diff(speed[:k]) >= -1e-6) and np.all(np.diff(speed[k:]) <= 1e-6)  # one peak


def test_the_way_is_timed_at_the_clips_class_not_approach():
    """A skill timed under `envelope` gets ways under the envelope caps (much faster than the planners' approach class,
    0.38 rad/s); a NEAR skill's ways are exactly as before (NEAR's caps are the approach class at the NEAR cap)."""
    from roplay.factory.gesture import speeds
    from roplay.factory.gesture.skill import GestureSkill
    from roplay.factory.gesture.timing import way_samples
    from roplay.motion import timing as mt

    P = _P()
    names = R_ARM[:4]
    path = np.vstack([np.zeros(4), np.array([0.8, -0.5, 0.3, -0.4])])
    sk = GestureSkill.__new__(GestureSkill)
    sk.names = names
    sk.params = types.SimpleNamespace(speed={"class": speeds.ENVELOPE})
    caps, klass = sk.class_caps(P)
    assert klass == speeds.ENVELOPE
    env = way_samples(path, caps, 0.25)
    approach = mt.time_path(path, mt.limits(P, cls="approach"))
    assert np.abs(np.diff(env, axis=0)).max() / caps.dt > 1.0  # rad/s: far over approach's 0.38
    assert len(env) < 0.5 * len(approach)
    sk.params = types.SimpleNamespace(speed={})  # (no class recorded: NEAR)
    near_caps, klass = sk.class_caps(P)
    assert klass == speeds.NEAR
    near = way_samples(path, near_caps, mt.limits(P).jerk_time)
    assert abs(len(near) - len(mt.time_path(path, mt.limits(P)))) <= 2  # NEAR stays NEAR


# --- 2. barge-in: a gesture is a job ---------------------------------------------------------------------------------
class _Brain:
    """What BrainVoice reads of a brain, plus a gesture under way."""

    def __init__(self, gesture="act:wave"):
        from roplay.voice.table_live import StampedEvent

        self.cancel = StampedEvent(time.monotonic)
        self.gesture, self.stopped = gesture, []
        self.tb = None

    def gesture_job(self):
        return self.gesture

    def stop_gesture(self, why):
        self.stopped.append(why)


def _voice(brain):
    from roplay.voice.brain_link import BrainVoice

    bv = BrainVoice.__new__(BrainVoice)  # (only what the barge-in reads: no LLM, no toolbox)
    bv.brain, bv._tools, bv._worker, bv._busy = brain, [], None, False
    bv.job_items = lambda: []
    return bv


@pytest.mark.parametrize("words,stops", [("Stop!", True), ("wait, wait", True), ("No, not that.", True),
                                         ("Not that one", True), ("What a lovely day it is.", False),
                                         ("Can you tell me the time?", False)])
def test_speech_over_a_reply_while_a_gesture_plays_holds_it_only_for_a_stop(words, stops):
    """The reply is being spoken and a gesture plays: a stop word / "no" / a correction holds the reply and the arm
    (the "hold" hooks: the reflex trip) and cancels; anything else is queued and answered, the gesture carries on."""
    from roplay.voice.barge import BargeJudge
    from roplay.voice.loop import Interrupt

    bv = _voice(_Brain())
    i = Interrupt(max_pause_s=60)
    i.busy = True
    i.job = bv.tool_running
    trips = []
    i.on("hold", lambda: trips.append(i.hold_why))
    j = BargeJudge(i, hot=set, items=lambda: set())
    j.on_event("barge", 3, time.time(), "speech")
    gen = i.gen
    from roplay.voice.types import Audio, Transcript, Utterance

    audio = Audio(np.zeros(16000, np.float32), 16000)
    j.on_final(Utterance(audio, 3, time.time() - 1.0, time.time()), Transcript(words, None, "nemotron"))
    if stops:
        assert trips and i.gen == gen + 1 and not j.queued
    else:
        assert not trips and i.gen == gen and j.queued and j.queued[-1]["job"] == "act:wave"
        assert not i.paused  # the reply resumed


def test_a_stop_with_no_reply_running_reaches_the_gesture_other_words_dont():
    """No turn is being written (the gesture plays off the turn): "Stop." (a turn of its own) and a new turn
    "no, ..." hold it; a chatty new turn does not."""
    b = _Brain()
    bv = _voice(b)
    assert bv.tool_running() == "act:wave"
    bv.stop_heard("Stop.")
    assert len(b.stopped) == 1 and "act:wave" in b.stopped[0]
    assert not bv._cut_running("How are you today?", "a new turn") and len(b.stopped) == 1
    assert bv._cut_running("No, don't do that.", "a new turn") and len(b.stopped) == 2
    b.gesture = None  # nothing plays: nothing to stop
    assert not bv._cut_running("Stop.", "a stop phrase") and len(b.stopped) == 2


def test_a_head_only_gesture_obeys_the_reflex_hold_like_the_arm(rig):  # noqa: F811
    """Before 12-12 the head loop never asked the reflex hook (only RealG2.servo does): a stop word left a nod
    playing. Now the streamed head stops on the tick the hook says hold, as the arm does."""
    from roplay.runtime.g2 import gesture_player as GP

    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 2))
    calls = []
    robot.reflex = lambda now: calls.append(now) or ("the person said 'stop'" if len(calls) > 40 else None)
    rec = GP.play(robot, plan, _cfg(head_mode="stream"))
    assert not rec["ok"] and rec["moved"] and rec["abort"]["kind"] == "interrupted"
    # M2: the stop brakes along the plan within the head's vendor acceleration, then holds (no head row after it)
    b = rec["brake"]
    assert b["made"] and len(arm.head_stream) == 40 + b["ticks"] and calls[-1] == calls[40]
    robot.reflex = None


def test_a_oneshot_head_gesture_obeys_the_hold_before_its_next_move(rig):  # noqa: F811
    from roplay.runtime.g2 import gesture_player as GP

    arm, _, gate, robot = rig
    plan = _plan(robot, HEAD, np.vstack([_swing(robot, HEAD, 0.08, 150, col=2)] * 3))
    robot.reflex = lambda now: "stop" if arm.head_moves else None  # holds after the first move
    rec = GP.play(robot, plan, _cfg(head_mode="oneshot"))
    assert not rec["ok"] and rec["abort"]["kind"] == "interrupted" and len(arm.head_moves) == 1
    robot.reflex = None


# --- 3. the apology --------------------------------------------------------------------------------------------------
def test_no_apology_for_a_stopped_gesture_and_a_grammatical_one_for_a_failed_one():
    from roplay.social.session_live import owes_an_apology

    line = CFG["gesture_not_done_line"]
    assert "{" not in line and "couldn't do that" in line  # no "couldn't thinking"
    rc = lambda status, kind=None: Receipt(tool="act", status=status, say="", data={"abort": {"kind": kind}} if kind else {})  # noqa: E731
    assert owes_an_apology(rc("refused")) and owes_an_apology(rc("failed", "safety"))
    assert not owes_an_apology(rc("done")) and not owes_an_apology(rc("stopped", "interrupted"))
    # the player says "refused" for a play stopped before its first tick moved anything: still a stop
    assert not owes_an_apology(rc("refused", "interrupted")) and not owes_an_apology(rc("refused", "stop"))
    said = []
    b = brain_with(lambda m: Decision("ok"))
    b.progress = said.append
    b.runner = object()  # (off the turn: the line waits for the history)
    b.gesture_ended("thinking", rc("stopped", "interrupted"), False)
    b.gesture_ended("thinking", rc("refused"), True)  # held by the person: no apology whatever the player said
    assert said == []
    b.gesture_ended("thinking", rc("refused"), False)
    assert said == [line] and {"role": "assistant", "content": line} not in b.msgs
    b._flush_late_lines()  # (the brain's own thread, between turns)
    assert b.msgs[-1] == {"role": "assistant", "content": line}


# --- 4. the next turn never waits for a gesture ------------------------------------------------------------------------
def _slow_brain(release: threading.Event, script):
    from roplay.social.session_live import defer_gestures

    b = brain_with(lambda m: next(script))
    played = []

    def act(clip):
        played.append(clip)
        release.wait(10.0)
        return Receipt(tool="act", args={"clip": clip}, status="done", say=f"Played {clip}.")
    b.tb.skills.act = act
    defer_gestures(b, CFG)
    return b, played


def test_a_turn_with_a_gesture_returns_while_the_gesture_plays():
    release = threading.Event()
    script = iter([Decision("Hi there!", "act", {"clip": "wave"}, calls=[("act", {"clip": "wave"})]),
                   Decision("I'm fine.", "act", {"clip": "nod"}, calls=[("act", {"clip": "nod"})])])
    b, played = _slow_brain(release, script)
    try:
        t0 = time.monotonic()
        b.hear("hello")
        first = time.monotonic() - t0
        for _ in range(100):
            if played:
                break
            time.sleep(0.01)
        assert played == ["wave"] and b.runner.playing() == "wave" and first < 0.5
        assert b.gesture_job() == "act:wave"
        t0 = time.monotonic()
        b.hear("how are you?")  # the next turn while the wave still plays: its nod waits in the lane, not the turn
        assert time.monotonic() - t0 < 0.5 and played == ["wave"]
        acts = [r for r in b.tb.log if r.tool == "act"]
        assert acts[-1].status == "done" and acts[-1].data["lane"] == "queued"
    finally:
        release.set()
    assert b.runner.wait_idle(5.0) and played == ["wave", "nod"]


def test_brainvoice_answers_the_next_turn_without_waiting_for_the_gesture(caplog):
    """BrainVoice.stream: the second turn starts at once ("brain waiting for the last turn's tool" is never logged)."""
    import logging

    from roplay.voice.brain_link import BrainVoice

    release = threading.Event()
    script = iter([Decision("Hi there!", "act", {"clip": "wave"}, calls=[("act", {"clip": "wave"})]),
                   Decision("Fine, thanks.")])
    b, played = _slow_brain(release, script)
    bv = BrainVoice(b)
    try:
        with caplog.at_level(logging.INFO, logger="roplay.voice"):
            assert "Hi there!" in "".join(bv.stream("hello"))
            t0 = time.monotonic()
            out = "".join(bv.stream("how are you?"))
            took = time.monotonic() - t0
        assert "Fine, thanks." in out and took < 1.0 and b.runner.playing() == "wave"
        assert "waiting for the last turn's tool" not in caplog.text
    finally:
        release.set()
    assert b.runner.wait_idle(5.0)


def test_the_runner_queues_drops_repeats_and_a_stop_clears_the_queue():
    from roplay.orchestrator.next.body_lane import load_body_policy
    from roplay.social.gesture_runner import DROPPED, QUEUED, STARTED, GestureRunner

    release, ends, now = threading.Event(), [], [0.0]
    pol = load_body_policy()

    def play(clip):
        release.wait(5.0)
        return Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
    r = GestureRunner(play, pol, on_end=lambda c, rc, h: ends.append((c, h)), clock=lambda: now[0])
    assert r.submit("wave")[0] == STARTED
    assert r.submit("nod")[0] == QUEUED and r.submit("nod")[0] == DROPPED
    assert r.submit("wave")[0] == DROPPED  # under way
    for _ in range(100):
        if r.playing():
            break
        time.sleep(0.01)
    assert r.stop("the person said stop") == ["nod"] and r.halted()
    release.set()
    assert r.wait_idle(5.0) and ends == [("wave", True)] and r.halted() is None
    release.clear()
    r.submit("bow")
    for _ in range(100):
        if r.playing() == "bow":
            break
        time.sleep(0.01)
    r.submit("shrug")  # waits behind the bow ...
    now[0] += pol.defer_max_s + 1.0  # ... longer than the lane's defer_max_s
    release.set()
    assert r.wait_idle(5.0) and [c for c, _ in ends] == ["wave", "bow"]  # the shrug came too late: dropped
    assert r._thread is None  # an idle lane holds no thread


# --- 5. rest -----------------------------------------------------------------------------------------------------------
def test_rest_is_offered_in_the_enum_and_the_speech_rule_takes_act_rest():
    from roplay.models.dialects import written_calls
    from roplay.social.session_live import offer_gestures

    b = brain_with(lambda m: Decision("ok"), gestures=())
    offer_gestures(b, ["nod", "rest"], CFG)
    tools = b.tb.schemas(exclude=("say",))
    assert "rest" in tools[0]["function"]["parameters"]["properties"]["clip"]["enum"]
    assert CFG["rest_rule"] in tools[0]["function"]["parameters"]["properties"]["clip"]["description"]  # (fix1 C)
    text, calls = written_calls("Okay, settling back. act:rest", tools)
    assert calls == [("act", {"clip": "rest"})] and "act" not in text


def test_start_pose_is_the_consoles_choice(tmp_path, monkeypatch):
    from roplay.runtime.g2 import start_pose as SP

    monkeypatch.delenv("ROPLAY_START_POSE", raising=False)
    assert SP.start_pose_name(tmp_path) == "default" and SP.start_pose_joints(tmp_path) is None
    (tmp_path / "poses.json").write_text(json.dumps({"tucked": {"joints": {"idx61_arm_r_joint1": 0.5}}}))
    (tmp_path / "console.json").write_text(json.dumps({"start_pose": "tucked"}))
    j = SP.start_pose_joints(tmp_path)
    assert SP.start_pose_name(tmp_path) == "tucked" and j["idx61_arm_r_joint1"] == 0.5
    assert "idx13_head_joint3" in j and "idx01_body_joint1" in j  # home.REST fills the torso and the head


def test_rest_from_a_wave_stopped_half_way_passes_in_the_twin():
    """The plan's own rehearsal checks (gesture_player.check_rehearsal) on `rest` rehearsed from the joints a wave
    held at when stopped half-way, at both classes a session uses; the plan ends at the start pose."""
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.factory.gesture.skill import rest_manifest
    from roplay.runtime.g2 import gesture_player as GP
    from roplay.runtime.g2.real_gestures import RealGestures

    start = {**W.neutral_pose(), **(W.start_joints(W.REFERENCE, _P()) or {})}
    stopped = dict(start)
    stopped.update({"idx61_arm_r_joint1": start["idx61_arm_r_joint1"] + 0.5, "idx64_arm_r_joint4":
                    start["idx64_arm_r_joint4"] - 0.4, "idx13_head_joint3": start["idx13_head_joint3"] + 0.15})
    for klass in ("envelope", "near"):
        res, plan = RealGestures.rehearse_in_twin(rest_manifest(start), W.table_meas("open"), stopped, klass)
        p = GP.Plan.of(plan)
        assert GP.check_rehearsal(res, time.time(), p, GP.load_config()) == [], res.get("say")
        end = dict(zip(p.names, p.q[-1]))
        assert max(abs(end[n] - start[n]) for n in end) < 1e-4 and res["ways"]["in"]["class"] == klass


def test_act_rest_on_the_robot_goes_to_the_start_pose_and_needs_no_clearance(rig, tmp_path):  # noqa: F811
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.runtime.g2.real_gestures import RealGestures

    arm, _, gate, robot = rig
    P = robot.profile
    now = dict(zip(P.joints, robot.joint_positions(list(P.joints))))
    pose = {j: now[j] for j in R_ARM + HEAD}
    pose["idx61_arm_r_joint1"] += 0.05
    pose["idx13_head_joint3"] += 0.03
    sk = types.SimpleNamespace(activity="", act=lambda clip: None, look_meas=None)
    reg = _registry(tmp_path, robot)
    rg = RealGestures(robot, sk, reg, scene=W.table_meas("open"), cfg=_cfg(rest=True),
                      rest_pose=lambda: pose)
    assert "rest" in rg.gestures and "rest" not in rg.cleared()
    rc = rg.play("rest")
    assert rc.status == "done", rc.say
    got = dict(zip(R_ARM + HEAD, robot.joint_positions(R_ARM + HEAD)))
    assert max(abs(got[j] - pose[j]) for j in pose) < 0.01
    assert rg.play("rest").say == "Already at the start pose."
    off = RealGestures(robot, sk, reg, scene=W.table_meas("open"), cfg=_cfg(rest=False),
                       rest_pose=lambda: pose)
    assert "rest" not in off.gestures
    none = RealGestures(robot, sk, reg, scene=W.table_meas("open"), cfg=_cfg(rest=True),
                        rest_pose=lambda: None)
    assert "rest" not in none.gestures  # no start pose saved: never a guessed one
