"""Sight turns (roplay.orchestrator.sight): the glance as a brain turn; the scheduler (period, triggers, skip when
nothing changed); the pose gate; gestures through act; the console's sight lines. Fast: fake deciders and frames."""

import json
import logging

import numpy as np
import pytest

from roplay.orchestrator.brain import Brain
from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.orchestrator.sight import (ACTED, NOTHING, GestureActs, SightLane, SightNotes, Strip, load_sight_config,
                                       parse_reply, switch)
from roplay.persona import load_all
from roplay.social.glance import ChangeGate, Scheduler, load_policy
from roplay.social.pose_gate import APPEARED, HAND_UP, PoseGate
from roplay.social.pose_source import PersonPose, PoseFrame
from tests.test_brain import ROLE, _box


class Recorder(ScriptedDecider):
    def __init__(self, script):
        super().__init__(script)
        self.seen = []

    def decide(self, messages, tools):
        self.seen.append((messages, tools))
        return super().decide(messages, tools)


def _strip(t=10.0, k=3):
    return Strip([b"\xff\xd8jpeg%d" % i for i in range(k)], [t - 1.5, t - 0.75, t][-k:], t, 1.5)


def _brain(script):
    tb, sk, w = _box()
    dec = Recorder(script)
    return Brain(tb, dec, ROLE, load_all()["rookie"]), dec, sk


def test_nothing_leaves_the_history_untouched():
    b, dec, sk = _brain([Decision("nothing")])
    b.hear("Hi")  # (the scripted decider has no more lines after: an empty answer ends the turn)
    before = json.dumps(b.msgs)
    r = b.see(_strip())
    assert r.kind == NOTHING and json.dumps(b.msgs) == before
    # the request carried the frames, the sight text and the state; only act was offered
    msgs, tools = dec.seen[-1]
    parts = msgs[-1]["content"]
    assert [p["type"] for p in parts] == ["image_url"] * 3 + ["text"]
    assert parts[-1]["text"].startswith("[state]") and "[sight] Nobody spoke." in parts[-1]["text"]  # the question last
    assert [t["function"]["name"] for t in tools] == ["act"]


def test_a_reaction_keeps_text_only_in_the_history():
    d = Decision("say: Hello there! | saw: a person waving at me\ngesture: wave")
    b, dec, sk = _brain([d])
    b.tb.clips = ["wave"]
    r = b.see(_strip())
    assert r.kind == ACTED and r.said == "Hello there!" and r.seen == "a person waving at me"
    assert r.calls == ["act(clip=wave)"] and r.receipts[0].tool == "act"
    hist = b.msgs[-3:]
    assert hist[0] == {"role": "user", "content": "[sight] You looked (3 frames, the last 1.5 s) and saw: a person "
                                                  "waving at me."}
    assert hist[1]["content"] == "Hello there!" and hist[1]["tool_calls"][0]["function"]["name"] == "act"
    assert hist[2]["role"] == "tool"
    assert "image_url" not in json.dumps(b.msgs)  # never the frames


def test_a_real_tool_from_sight_is_dropped():
    b, dec, sk = _brain([Decision("say: Sure. | saw: someone pointing", "fetch", {"item": "fries"})])
    r = b.see(_strip())
    assert r.dropped == ["fetch"] and r.calls == [] and r.said == "Sure."
    assert not any(c[0] in ("go_to", "pick") for c in sk.calls)


def test_parse_reply_forms():
    cfg = load_sight_config()
    assert parse_reply("gesture: wave | saw: two people waving", ["wave"], cfg) == ("", "wave", "two people waving", "")
    assert parse_reply("say: Hi! | saw: a man\ngesture: nod", ["nod"], cfg) == ("Hi!", "nod", "a man", "")
    assert parse_reply("gesture: smile", ["nod"], cfg)[3].startswith("gesture 'smile'")
    assert parse_reply("Hello there!", ["nod"], cfg) == ("", "", "", "no answer form")
    assert parse_reply("nothing", ["nod"], cfg) == ("", "", "", "")
    b, _, _ = _brain([Decision("Nothing.")])
    assert b.see(_strip()).kind == NOTHING


def test_state_block_unchanged_without_notes():
    b, _, _ = _brain([])
    plain = b._state()
    b.sight_notes = SightNotes(lambda: 5.0)
    assert b._state() == plain  # no notes: byte for byte
    b.sight_notes.add(1.0, "a person came up to you")
    assert b._state() == plain + "\nSeen without you: 4 s ago a person came up to you."


def test_switch_env_wins(monkeypatch):
    monkeypatch.setenv("ROPLAY_SIGHT", "1")
    assert switch("sight", False)
    monkeypatch.setenv("ROPLAY_SIGHT", "0")
    assert not switch("sight", True)
    monkeypatch.delenv("ROPLAY_SIGHT")
    assert switch("sight", True) and not switch("sight", False)


# --- the scheduler ------------------------------------------------------------------------------------------------
def _sched(**kw):
    from dataclasses import replace

    return Scheduler(replace(load_policy(), **kw))


def test_period_slots_and_skips():
    s = _sched(skip_no_change=False)
    assert s.step(0.0, person=False).why == "no person"
    assert s.step(1.0, person=True) is None  # not due before the period
    g = s.step(2.0, person=True)
    assert g.go and g.why == "period"
    assert s.step(4.0, person=True).why == "a glance is running"
    s.done()
    assert s.step(6.0, person=True, states=["speaking"]).why == "busy: speaking"
    assert s.step(6.5, person=True) is None
    assert s.step(8.0, person=True).go
    s.done()
    assert s.step(10.0, person=True, arms_moving=True).why == "own arms moving"


def test_trigger_glances_at_once_and_respects_the_gap():
    s = _sched(skip_no_change=False)
    assert s.step(0.0, person=True).go
    s.done()
    assert s.trigger(HAND_UP, 0.7)
    g = s.step(0.7, person=True)
    assert g.go and g.why == "trigger: hand_up"
    s.done()
    assert not s.trigger(APPEARED, 1.0)  # within trigger_gap_s
    assert s.step(1.0, person=True) is None
    assert s.step(2.0, person=True).why == "period"  # the period's clock went on


def test_skip_when_nothing_changed():
    s = _sched(skip_no_change=True)
    still = np.full((60, 96), 100, np.uint8)
    assert s.step(0.0, person=True, thumbs=lambda: [still]).go  # no reference yet: a glance
    s.done([still])
    sk = s.step(2.0, person=True, thumbs=lambda: [still])
    assert not sk.go and sk.why == "no change" and sk.change == 0.0
    moved = still.copy()
    moved[20:40, 40:60] = 200  # a hand-sized patch
    assert s.step(4.0, person=True, thumbs=lambda: [moved]).go


def test_change_gate_ignores_the_robots_own_arms():
    g = ChangeGate({"thumb_px": 96, "pixel_delta": 20, "min_share": 0.0045})
    a = np.zeros((60, 96), np.uint8)
    g.glanced([a])
    b = a.copy()
    b[30:, :] = 255  # the arm came into view
    g.arms_moved()
    assert g.changed([b]) == (False, 0.0)  # the new view is the reference
    assert g.changed([b])[0] is False


# --- the pose gate --------------------------------------------------------------------------------------------------
def _person(t, wrist_y=300.0, nose_y=100.0):
    kp = {"nose": [320, nose_y], "l_sho": [360, 150], "r_sho": [280, 150], "l_hip": [350, 300], "r_hip": [290, 300],
          "l_wri": [420, wrist_y], "r_wri": [260, 300], "l_elb": [380, 220], "r_elb": [270, 220]}
    p = PersonPose({k: np.array(v, float) for k, v in kp.items()}, {k: 0.9 for k in kp}, 0.9)
    return PoseFrame(t, (640, 400), [p])


def test_pose_gate_triggers_on_arrival_and_a_hand_going_up():
    g = PoseGate({**load_policy().triggers, "appeared": True})
    v = g.feed(_person(0.0))
    assert v.person and APPEARED in v.triggers
    trig = []
    for i in range(1, 15):
        trig += g.feed(_person(i * 0.1, wrist_y=300.0 if i < 10 else 100.0)).triggers
    assert HAND_UP in trig
    assert not g.feed(PoseFrame(2.0, (640, 400), [])).person


# --- gestures through act -------------------------------------------------------------------------------------------
def test_gesture_acts_routes_registered_gestures():
    class Body:
        gestures = {"wave": ("r_arm",)}

        def __init__(self):
            self.played = []

        def from_brain(self, clip, now):
            self.played.append((clip, now))
            return "played"

    tb, sk, _ = _box()
    body = Body()
    g = GestureActs(sk, body)
    assert g.act("wave") == "played" and body.played == [("wave", 0.0)]
    assert g.act("shrug").tool == "act"  # not a gesture: the skills' own act
    g.t = 3.0  # attributes go through to the wrapped skills
    assert sk.t == 3.0 and g.now() == 3.0


# --- the lane and its log lines ---------------------------------------------------------------------------------------
class _Pose:
    def __init__(self):
        self.person = True

    def detect(self, rgb, t):
        return _person(t) if self.person else PoseFrame(t, (640, 400), [])

    def close(self):
        pass


def test_lane_glances_skips_and_logs(caplog, tmp_path):
    b, dec, sk = _brain([Decision("say: Hi! | saw: a person waving\ngesture: wave")])
    b.tb.clips = ["wave"]
    clock = {"t": 0.0}
    rng = np.random.default_rng(0)
    img = {"f": rng.integers(0, 255, (400, 640, 3), dtype=np.uint8)}
    pose = _Pose()
    lane = SightLane(b, lambda: (clock["t"], img["f"]), pose, out=tmp_path, wall=lambda: 1.0e9 + clock["t"])
    caplog.set_level(logging.INFO, logger="roplay.voice")
    got = []
    for i in range(100):  # 10 s at 10 Hz
        clock["t"] = round(i * 0.1, 2)
        r = lane.tick(clock["t"])
        if r is not None:
            got.append(r)
    lines = [json.loads(r.getMessage().split("sight   ", 1)[1]) for r in caplog.records if "[voice] sight" in r.getMessage()]
    glances = [x for x in lines if x["kind"] == "glance"]
    assert glances and glances[0]["said"] == "Hi!" and glances[0]["calls"] == ["act(clip=wave)"]
    assert len(glances[0]["frames"]) == 3 and (tmp_path / glances[0]["frames"][0]).is_file()
    assert any(x["kind"] == "skip" and x["why"] == "cooldown after a reaction" for x in lines)
    assert any(x["kind"] == "skip" and x["why"] == "no change" for x in lines)  # the same frame, after the cooldown
    pose.person = False
    for i in range(100, 140):
        clock["t"] = round(i * 0.1, 2)
        img["f"] = rng.integers(0, 255, (400, 640, 3), dtype=np.uint8)
        lane.tick(clock["t"])
    lines = [json.loads(r.getMessage().split("sight   ", 1)[1]) for r in caplog.records if "[voice] sight" in r.getMessage()]
    no_person = [x for x in lines if x["kind"] == "skip" and x["why"] == "no person"]
    assert len(no_person) == 1  # a run of the same reason is logged once (then every skip_log_every_s)


def test_voicelog_reads_sight_lines():
    from roplay.runtime.g2.console import voicelog

    rec = {"kind": "glance", "t": 3.2, "why": "trigger: hand_up", "said": "Hi!", "calls": ["act(clip=wave)"],
           "seen": "a person waving", "frames": ["20261210_120000/00000_0.jpg"], "latency_ms": 710, "answer": "acted"}
    p = voicelog.parse("2026-12-10 12:00:03,200 [voice] sight   " + json.dumps(rec))
    assert p["ev"]["k"] == "sight" and p["ev"]["said"] == "Hi!" and p["lvl"] == "info"
    assert voicelog.parse("2026-12-10 12:00:03,200 [voice] sight   on: sight turns every 2 s")["ev"] is None


@pytest.mark.parametrize("name", ["session", "table"])
def test_builders_unchanged_with_the_switches_off(name, monkeypatch):
    """conftest turns both off: the toolbox's clips and the prompt are the persona's, as before."""
    from roplay.orchestrator.sight import attach_twin

    class S:
        brain, idle_hooks = _brain([])[0], []
    s = S()
    system, clips = s.brain.system, list(s.brain.tb.clips)
    out = attach_twin(s, type("R", (), {"sees_truth": True})(), None)
    assert out == {"body": None, "sight": None} and s.brain.system == system and s.brain.tb.clips == clips
    assert s.idle_hooks == []


def test_twin_table_session_plays_a_registered_gesture(monkeypatch):
    """ROPLAY_GESTURES=1: the table session offers the registry's gestures to act and the twin plays one (about 4 s)."""
    from roplay.orchestrator.sight import gesture_registry_dir

    if not (gesture_registry_dir() / "nod.yaml").is_file():
        pytest.skip("no gesture registry on this machine")
    monkeypatch.setenv("ROPLAY_GESTURES", "1")
    from roplay.orchestrator.table_bench import SCENE
    from roplay.orchestrator.table_job import table_session
    from roplay.sim.tabletop import load

    s = table_session(load(SCENE), "rookie", [(0.0, "Hi there!")],
                      ScriptedDecider([Decision("Hello!", "act", {"clip": "nod"}, calls=[("act", {"clip": "nod"})])]))
    assert "nod" in s.brain.tb.clips and "Gestures you can play with `act`" in s.brain.system
    s.run(timeout=60)
    r = [x for x in s.brain.tb.log if x.tool == "act"]
    assert r and r[0].status == "done" and r[0].t_end - r[0].t_start > 1.0  # played in the twin, not just recorded
