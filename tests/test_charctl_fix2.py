"""charctl-fix2 (robot session 12-12 19:08-19:12, Mateo, operator mode, the vendor's contact detection ON):

1. the vendor wave was refused on every play: its stroke, rehearsed at vendor_limits in an operator-only twin, was held
   to the operator link limit (1 m/s) the robot does not apply under the vendor's limits. A vendor_limits rehearsal's
   twin now enforces the vendor's per-joint limits (SimRobot.vendor_caps, as RealG2.use_vendor_limits), the skill
   compares per joint, and the pre-rehearsal's class (`class_now`) is the play's before the first play too. With the
   interlock off at play, a vendor_limits plan is still refused before anything moves;
2. `thinking` dropped ~1 s into its hold after a short reply: character.yaml `min_hold_s`;
3. "thinking" heard as "dinking": the offered gestures are boosted / prompted words, never re-check triggers.
"""

from __future__ import annotations

import types

import numpy as np
import pytest
import yaml

from tests.test_charctl_m1 import FACTORY, VENDOR, _events, _held_plan, _rg, _twin_rg, needs_vendor, rig  # noqa: F401
from tests.test_charctl_vsafety import _answer, _chained_fast, _phased_rg
from tests.test_gesture_player import R_ARM, _cfg
from tests.test_real_g2 import g2  # noqa: F401
from tests.test_vendor_safety import vrig  # noqa: F401

from roplay.factory.gesture import clip_phases as C
from roplay.runtime.g2 import gesture_player as GP

WAVE = VENDOR / "vendor_wave_one_hand.yaml"


# --- 1. the vendor wave at vendor_limits ------------------------------------------------------------------------------
@needs_vendor
@pytest.mark.skipif(not FACTORY.is_dir(), reason="the factory registry is not on this machine")
def test_the_vendor_wave_passes_at_vendor_limits_in_an_operator_only_twin(monkeypatch):
    """The robot's refusal, reproduced: before the fix the stroke failed 'a link point reaches 1.13 m/s; this robot
    enforces 1 m/s' (the operator link limit of an operator-only twin)."""
    from roplay.factory.gesture import worlds as W

    monkeypatch.setenv("ROPLAY_OPERATOR_ONLY", "1")  # (the session's setting: every twin reads it when made)
    rg, rest = _twin_rg(C.load_config())
    res, plan, bad = rg._chained("wave", rg.phased("wave"), W.table_meas("open", 0), rest, "vendor_limits")
    assert not bad, bad
    assert all(v["verdict"] == "pass" for v in res["pieces"].values())
    assert plan.rehearsed == GP.rehearsed_speed(rg.r.profile, "vendor_limits", None)  # (4.7 rad/s, no link limit)


@needs_vendor
def test_too_fast_for_compares_each_joint_with_its_own_vendor_limit():
    from roplay.embodiment.profile import load_profile
    from roplay.factory.gesture.skill import GestureSkill
    from roplay.factory.gesture.speeds import vendor_limits_joint_caps
    from roplay.factory.planner.skill import PROFILE
    from roplay.skills.manifest import parse_manifest

    P = load_profile(PROFILE)
    sk = GestureSkill(parse_manifest(yaml.safe_load(WAVE.read_text()), str(WAVE)))
    assert sk.params.speed["class"] == "vendor_limits"
    caps = vendor_limits_joint_caps(P)
    robot = types.SimpleNamespace(profile=P, vendor_caps=dict(caps), cap=max(caps.values()))
    assert sk.too_fast_for(robot, robot) is None  # every joint under its own vendor limit
    per = sk.joint_peaks(sk.knots, 1.0 / P.control.joint_servo_rate_hz)
    k = int(np.argmax(per))
    j = sk.names[k]
    assert per[k] < robot.cap  # (under the one top speed: a uniform check would let it through)
    robot.vendor_caps = {**caps, j: 0.5 * float(per[k])}
    why = sk.too_fast_for(robot, robot)
    assert why and j in why and "vendor limit" in why
    # a robot not under the vendor's limits: the one cap and the link limit, as before
    plain = types.SimpleNamespace(profile=P, cap=1.5, operator_only=True)
    assert "enforces 1.5 rad/s" in sk.too_fast_for(plain, plain)


def test_a_vendor_limits_twin_enforces_each_joints_vendor_limit_per_tick():
    from roplay.factory.bench.run import vendor_twin_caps
    from roplay.factory.gesture import worlds as W
    from roplay.embodiment.profile import load_profile
    from roplay.factory.planner.skill import PROFILE
    from roplay.robot.safety import SafetyViolation

    P = load_profile(PROFILE)
    caps = vendor_twin_caps(P, "vendor_limits", None)
    assert caps and set(R_ARM) <= set(caps)
    assert vendor_twin_caps(P, "envelope", None) is None and vendor_twin_caps(P, "vendor_limits", 1.0) is None
    r = W.twin(W.table_meas("open", 0), None, P)
    r.vendor_caps = caps
    j = R_ARM[-1]
    dt = 1.0 / P.control.joint_servo_rate_hz
    q = float(r.joint_positions([j])[0])
    r.servo([j], [q + 0.9 * caps[j] * dt])  # under its own limit: sent
    with pytest.raises(SafetyViolation, match=j):
        r.servo([j], [q + 0.9 * caps[j] * dt + 1.2 * caps[j] * dt])  # past it: refused


def test_class_now_is_vendor_limits_before_the_first_play_without_a_vendor_call(vrig, tmp_path, monkeypatch):
    from roplay.runtime.g2 import vendor_safety as VS

    gate, make = vrig
    arm, robot = make(operator=True, enabled=True, sensitivity=2)
    rg = _phased_rg(robot, tmp_path, [])
    monkeypatch.setattr(VS, "read_contact", lambda g: (_ for _ in ()).throw(AssertionError("a vendor call")))
    assert rg.last_class is None and rg.class_now() == "vendor_limits"
    rg.cfg = {**rg.cfg, "vendor_limits": False}  # switched off: the session's class, as before
    assert rg.class_now() == "envelope"


def test_class_now_in_near_mode_stays_near(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=False)
    assert _phased_rg(robot, tmp_path, []).class_now() == "near"


def test_interlock_off_at_play_after_a_vendor_limits_pre_rehearsal_never_plays_the_vendor_plan(vrig, tmp_path):
    gate, make = vrig
    arm, robot = make(operator=True, enabled=False)  # the contact detection reads OFF at play
    seen = []
    rg = _phased_rg(robot, tmp_path, seen)
    every = list(robot.profile.joints)
    here = dict(zip(every, robot.joint_positions(every)))
    assert rg.class_now() == "vendor_limits"  # the pre-rehearsal guesses the vendor class ...
    rg.warm("wave", rg.scene_now(), here, rg.class_now())
    assert {k for _, k in seen} == {"vendor_limits"}
    seen.clear()
    rc = rg._play_one("wave", _answer)  # ... the play reads the interlock: off -> rehearsed again at the session's class
    assert {k for _, k in seen} == {"envelope"}
    assert rc.status == "refused" and not arm.sent  # (that stroke is too fast for the session's caps)
    # a vendor_limits plan handed to the player with the interlock off: refused before it moves
    rec = GP.play(robot, _chained_fast(robot, 10), _cfg())
    assert not rec["ok"] and not rec.get("moved") and not arm.sent
    assert robot.vendor_caps is None


# --- 2. the minimum hold ----------------------------------------------------------------------------------------------
def test_the_config_min_hold_is_the_vendor_clips_own_still_span():
    hold = C.load_config()["holds"]["thinking"]
    assert 0.0 < float(hold["min_hold_s"]) < float(hold["max_hold_s"])


@needs_vendor
def test_min_hold_s_matches_the_vendor_thinking_tape():
    from roplay.factory.gesture.skill import GestureParams
    from roplay.factory.gesture.timing import decode

    f = VENDOR / "vendor_thinking.yaml"
    p = GestureParams.model_validate(yaml.safe_load(f.read_text())["params"])
    K = decode(p.knots)
    cut = C.phases_of("vendor_thinking", p, C.load_config())
    s = C.speed_profile(K, p.tape_hz)
    still = s <= C.STILL_RATIO * s.max()
    k = cut.relax
    while k > cut.ready and still[k - 1]:
        k -= 1
    assert C.load_config()["holds"]["thinking"]["min_hold_s"] == pytest.approx((cut.relax - k) / p.tape_hz)


def _min_hold_rg(robot, tmp_path, least):
    char = {"holds": {"thinking": {"hold_while": ["thinking", "speaking"], "release_on": ["next_act"],
                                   "min_hold_s": least, "max_hold_s": 3.0}}, "piece_cache": 4}
    return _rg(robot, tmp_path, char)


def test_a_short_reply_still_holds_the_pose_min_hold_s(rig, tmp_path):
    arm, _, gate, robot = rig
    rg = _min_hold_rg(robot, tmp_path, 0.5)
    ev, st = _events(speaking=False)  # the reply is already over when the hold starts
    rg.events = ev
    n_hold = int(round(3.0 / 0.01))
    t = {"now": 0.0}
    robot.now = lambda: t["now"]  # (the robot's clock: one tick per row)
    arm.on_send = lambda a: t.update(now=len(a.sent) * 0.01)
    rec = GP.play(robot, _held_plan(robot, n_hold), _cfg(), hold=rg.hold_for("thinking"))
    held = rec["holds"][0]["released_at"] - 60
    assert rec["ok"] and 48 <= held <= 52  # ~0.5 s of a still pose, then down


def test_a_waiting_act_or_a_stop_ends_the_minimum_hold_at_once(rig, tmp_path):
    arm, _, gate, robot = rig
    rg = _min_hold_rg(robot, tmp_path, 2.0)
    ev, st = _events(speaking=False, waiting=True)  # another gesture waits: release_on next_act
    rg.events = ev
    rec = GP.play(robot, _held_plan(robot, 300), _cfg(), hold=rg.hold_for("thinking"))
    assert rec["ok"] and rec["holds"][0]["released_at"] == 60
    # a STOP during the minimum hold: the player's gate ends it, nothing waits for the hold
    gate.rearm()
    arm.sent.clear()
    st.update(waiting=False)
    arm.on_send = lambda a: gate.stop("console STOP") if len(a.sent) == 70 else None
    rec = GP.play(robot, _held_plan(robot, 300), _cfg(), hold=rg.hold_for("thinking"))
    assert not rec["ok"] and rec["abort"]["kind"] == "stop"
    assert rec["abort"]["at_tick"] < 60 + 200 and len(arm.sent) < 60 + 200  # (inside the 2 s minimum hold)


# --- 3. the gesture names as hot words ---------------------------------------------------------------------------------
def test_offered_gestures_are_boosted_and_prompted_but_trigger_no_recheck():
    from roplay.voice import recheck
    from roplay.voice.vocab import Vocab

    clips = ["bow", "nod", "thinking", "wave", "shake_head", "look_around_head", "rest"]
    v = Vocab.for_session(None, gestures=clips)
    base = Vocab.for_session(None)
    words = v.words()
    assert {"thinking", "shake head", "look around head", "rest"} <= set(words)  # the Nemotron boost / Whisper prompt
    assert v.targets() == base.words()  # re-check and barge targets unchanged
    hot, known = recheck.hot_tokens(v.targets()), recheck.known_tokens(v.known())
    assert "thinking" in known and "nod" in known
    # 12-12 19:10: Nemotron heard "thinking" right; the near miss thinking~thanks sent it to Whisper -> "dinking"
    said = "Can you do a thinking pose?"
    assert recheck.reason(said, hot) is not None
    assert recheck.reason(said, hot, known=known) is None
    # no new re-check: a text that did not re-check before does not now
    for text in ("I am looking at the head of the table", "Can you rest now", "Shake it", "Wave to me"):
        before = recheck.reason(text, recheck.hot_tokens(base.words()))
        assert (recheck.reason(text, hot, known=known) is None) or before is not None, text


def test_the_session_vocab_takes_the_clips_offered_to_the_brain():
    from roplay.voice.vocab import gesture_words

    assert gesture_words(["shake_head", "wave", "", "wave"]) == ["shake head", "wave"]
