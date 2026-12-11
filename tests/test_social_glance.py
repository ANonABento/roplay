"""The glance (roplay.social.glance), the common sense door (senses.py) and the clip bench's replay of the schedule.
Fast: a fake model, no VLM, no clips."""

from __future__ import annotations

import numpy as np
import pytest

from roplay.social.clip_bench import schedule, thor_latency
from roplay.social.glance import (GESTURE, INVALID, NOTE, NOTHING, SAY, Glancer, GlancePolicy, MotionGate, VlmReply,
                                  build_prompt, load_config, load_policy, parse_answer, pick_strip)
from roplay.social.senses import GlanceSense, Reaction, SenseLane

GESTURES = {"wave": "Wave hello.", "bow": "Bow back.", "nod": "Nod once."}


@pytest.mark.parametrize("text,kind,arg", [
    ("nothing", NOTHING, ""), ("Nothing.", NOTHING, ""), ("gesture: wave", GESTURE, "wave"),
    ("Gesture: Bow", GESTURE, "bow"), ("`gesture: nod`", GESTURE, "nod"), ('say: "Hello there!"', SAY, "Hello there!"),
    ("note: a person is waiting at the counter", NOTE, "a person is waiting at the counter"),
    ("Answer: say: Hi!", SAY, "Hi!"), ("I think\ngesture: wave", GESTURE, "wave"),
])
def test_parse_answer(text, kind, arg):
    a = parse_answer(text, list(GESTURES))
    assert a.kind == kind
    assert arg == {GESTURE: a.gesture, SAY: a.say, NOTE: a.note, NOTHING: ""}[kind]


@pytest.mark.parametrize("text", ["gesture: dance", "The person is waving.", "", "say:"])
def test_unusable_answers_are_invalid_and_do_nothing(text):
    a = parse_answer(text, list(GESTURES))
    assert a.kind == INVALID and not a.acts and a.text() == ""


def test_only_the_conclusion_reaches_the_brain():
    assert "wave" in parse_answer("gesture: wave", list(GESTURES)).text()
    assert parse_answer("nothing", list(GESTURES)).text() == ""


def test_prompt_is_open_lists_registry_gestures_and_no_events():
    cfg = load_config()
    system, prompt = build_prompt(cfg, GESTURES, 3, 1.5)
    for g in GESTURES:
        assert f"- {g}:" in system
    assert "3 photos" in system and "1.5 seconds" in system
    for event in ("bowed", "waved", "approached"):
        assert event not in system.lower()
    s1, _ = build_prompt(cfg, GESTURES, 1, 1.5)
    assert "one photo" in s1


def test_pick_strip_spans_the_window_oldest_first():
    frames = [(round(0.1 * i, 3), np.full((4, 4, 3), i, np.uint8)) for i in range(40)]
    s = pick_strip(frames, 3.0, 3, 1.5)
    assert [t for t, _ in s] == [1.5, 2.2, 3.0]  # 2.25 is between two frames: the earlier
    assert [t for t, _ in pick_strip(frames, 3.0, 1, 1.5)] == [3.0]
    assert len(pick_strip(frames[:2], 0.1, 3, 1.5)) == 2  # not enough history: what there is, no repeats


def _policy(**kw) -> GlancePolicy:
    d = dict(period_s=2.0, skip_when=["listening", "deciding", "speaking"], quiet_after_s=1.0,
             blind_when_arms_move=True, max_in_flight=1, stale_after_s=3.0, cooldown_s=6.0, on_conversation="finish")
    d.update(kw)
    return GlancePolicy(**d)


def test_policy_gives_the_conversation_priority():
    p = _policy()
    assert p.may_start(0.0, ["listening"])[0] is False
    assert p.may_start(0.5, [])[0] is False  # quiet after the conversation
    assert p.may_start(1.1, [])[0] is True
    assert p.may_start(1.1, [], arms_moving=True)[0] is False
    p.last_start = 1.1
    assert p.may_start(2.0, [])[0] is False and p.may_start(3.2, [])[0] is True
    p.in_flight = 1
    assert p.may_start(10.0, [])[0] is False


def test_policy_drops_stale_answers_and_cools_down():
    p = _policy()
    act = parse_answer("gesture: wave", list(GESTURES))
    assert p.may_act(5.0, 1.0, act)[0] is False  # 4 s old
    assert p.may_act(5.0, 4.0, act)[0] is True
    p.last_act = 5.0
    assert p.may_act(8.0, 7.5, act)[0] is False
    assert p.may_act(8.0, 7.5, parse_answer("note: someone waits", list(GESTURES)))[0] is True


def test_policy_file_loads():
    p = load_policy()
    assert "listening" in p.skip_when and p.max_in_flight == 1


def test_motion_gate():
    g = MotionGate({"motion_px": 6.0, "motion_side_px": 32, "person_seen": True, "idle_every_s": 10.0})
    a, b = np.zeros((40, 64, 3), np.uint8), np.full((40, 64, 3), 80, np.uint8)
    assert g.check(a, 0.0)[0]  # first look
    g.glanced(a, 0.0)
    assert not g.check(a, 1.0)[0]
    assert g.check(a, 1.0, person_seen=True)[0]
    assert g.check(b, 1.0)[0]
    assert g.check(a, 10.5)[0]  # idle check


class FakeModel:
    name = "fake"

    def __init__(self, answers, s=0.4):
        self.answers, self.s, self.calls = list(answers), s, []

    def ask(self, jpegs, system, prompt, max_tokens):
        self.calls.append(len(jpegs))
        return VlmReply(self.answers.pop(0) if self.answers else "nothing", self.s, 300 * len(jpegs), 3)

    def close(self):
        pass


def test_glancer_end_to_end_with_a_fake_model():
    cfg = load_config()
    m = FakeModel(["gesture: wave", "gesture: wave", "say: Hello!"])
    g = Glancer(m, cfg, _policy(), GESTURES, k=3, span_s=1.5)
    rng = np.random.default_rng(0)
    for i in range(30):
        g.see(rng.integers(0, 255, (40, 64, 3), dtype=np.uint8), 0.1 * i)
    first = g.tick(2.9, person_seen=True)
    assert first is not None and first.answer.gesture == "wave" and first.acted and m.calls == [3]
    assert g.tick(3.5, person_seen=True) is None  # period
    assert g.tick(5.0, ["speaking"], person_seen=True) is None  # conversation
    second = g.tick(7.0, person_seen=True)  # no new frame since 2.9 s: stale, not acted on
    assert second is not None and not second.acted


def test_glance_sense_and_lane_dedupe_against_pose():
    class PoseLike:
        name = "pose"

        def look(self, rgb, t, now, states=(), arms_moving=False):
            return [Reaction(now, "pose", "waved", gesture="wave", note="the person waved at you")] if t == 1.0 else []

        def close(self):
            pass

    asked, told, said = [], [], []

    class Body:
        def request(self, g, now, why=""):
            asked.append((g, now, why))

    m = FakeModel(["gesture: wave", "say: Can I help you?"], s=0.3)
    gl = GlanceSense(Glancer(m, load_config(), _policy(period_s=1.0, cooldown_s=0.0), GESTURES, k=1),
                     person_seen=lambda: True)
    lane = SenseLane([PoseLike(), gl], body=Body(), say=lambda t, s: said.append(s), tell=lambda t, n: told.append(n))
    img = np.zeros((40, 64, 3), np.uint8)
    lane.step(img, 1.0, 1.0)
    lane.step(img, 2.5, 2.5)
    assert [a[0] for a in asked] == ["wave"]  # the glance's wave 1.5 s after the pose watcher's was dropped
    assert said == ["Can I help you?"] and m.calls == [1, 1]
    assert "the person waved at you" in told


def test_schedule_one_in_flight_and_period():
    rows = [{"t": float(t), "open": True, "s": 2.5} for t in range(1, 11)]
    s = schedule(rows, 1.0, lambda r: r["s"])
    assert [r["t"] for r in s] == [1.0, 4.0, 7.0, 10.0]  # each waits for the last answer
    s2 = schedule(rows, 2.0, lambda r: 0.4)
    assert [r["t"] for r in s2] == [1.0, 3.0, 5.0, 7.0, 9.0]
    assert [r["t"] for r in schedule(rows, 2.0, lambda r: 0.4, phase=2.0)] == [2.0, 4.0, 6.0, 8.0, 10.0]


def test_thor_estimate_grows_with_frames_and_words():
    one = thor_latency({"frames_t": [0.0], "gen_tokens": 2})
    three = thor_latency({"frames_t": [0.0, 0.7, 1.5], "gen_tokens": 2})
    say = thor_latency({"frames_t": [0.0], "gen_tokens": 15})
    assert 0.1 < one < three < 1.5 and say > one
