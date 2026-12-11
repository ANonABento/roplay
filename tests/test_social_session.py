"""The social session (checkpoint 1.5): speech turns that see, the social brain, the gesture seam, the live session.
No model, no robot: scripted deciders, fake frames, a fake gesture player."""

import sys
import time
import types

import numpy as np
import pytest

from roplay.orchestrator.decider import Decision, PrefetchDecider, ScriptedDecider
from roplay.orchestrator.reflex import Ears
from roplay.social import gesture_seam
from roplay.social.session_live import SocialLive, offer_gestures, social_brain
from roplay.social.speech_sight import FrameTap, SeeingDecider, load_session_config, speech_sight_on
from roplay.social.speech_sight_bench import StubSkills, first_number, score

CFG = load_session_config()
RGB = np.full((400, 640, 3), 120, np.uint8)


def has_image(msg) -> bool:
    c = msg.get("content")
    return isinstance(c, list) and any(x.get("type") == "image_url" for x in c)


def brain_with(decide, gestures=("wave", "nod", "bow", "shake_head")):
    b = social_brain("default", StubSkills(), ScriptedDecider(decide), Ears(), CFG)
    offer_gestures(b, list(gestures), CFG)
    return b


def test_speech_turn_carries_the_newest_frame_and_the_history_stays_text():
    seen = []
    b = brain_with(lambda m: seen.append(m) or Decision("Five fingers.", "act", {"clip": "nod"}))
    now = [10.0]
    b.decider = SeeingDecider(b.decider, lambda: (now[0] - 0.05, RGB), lambda: now[0], "Person", CFG)
    t = b.hear("How many fingers am I holding up?")
    last = seen[0][-1]
    assert has_image(last) and last["content"][0]["text"] == CFG["speech_sight"]["caption"]
    assert last["content"][-1]["text"].startswith("Person: How many fingers")
    assert all(isinstance(m.get("content"), str) for m in b.msgs)  # the history: text only
    assert t.said == ["Five fingers."] and t.calls == ["act(clip=nod)"]
    assert b.decider.seen[-1]["attached"] and b.decider.seen[-1]["age_s"] == pytest.approx(0.05)


def test_stale_or_missing_frame_goes_as_text_and_sight_turns_are_left_alone():
    seen = []
    b = brain_with(lambda m: seen.append(m) or Decision("Hi!"))
    d = SeeingDecider(b.decider, lambda: (0.0, RGB), lambda: CFG["speech_sight"]["max_age_s"] + 1.0, "Person", CFG)
    b.decider = d
    b.hear("hello")
    assert not has_image(seen[-1][-1]) and "old" in d.seen[-1]["why"]
    d2 = SeeingDecider(ScriptedDecider([Decision("x")]), lambda: None, lambda: 0.0, "Person", CFG)
    assert not has_image(d2.with_frame([{"role": "user", "content": "Person: hi"}])[-1])
    assert d2.seen[-1]["why"] == "no head frame"
    sight = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "[sight]"}]}]
    assert d2.with_frame(sight) is sight
    harness = [{"role": "user", "content": "[harness] A person walked up."}]
    assert d2.with_frame(harness) is harness


def test_one_frame_per_line_so_the_prefetch_still_hits():
    """prepare() and hear() send the same picture: the prefetched request is taken over (PrefetchDecider key)."""
    frames = iter([(0.0, RGB), (0.0, RGB[::-1].copy())])  # a second read would differ
    inner = PrefetchDecider(ScriptedDecider(lambda m: Decision("Hello there!")))
    b = brain_with(lambda m: Decision("unused"))
    b.decider = SeeingDecider(inner, lambda: next(frames), lambda: 0.0, "Person", CFG)
    assert b.prepare("hi robot")
    b.hear("hi robot")
    assert inner.hits == 1 and inner.misses == 0 and len(b.decider.seen) == 1


def test_switches(monkeypatch):
    monkeypatch.setenv("ROPLAY_SPEECH_SIGHT", "0")
    assert not speech_sight_on(CFG)
    monkeypatch.setenv("ROPLAY_SPEECH_SIGHT", "1")
    assert speech_sight_on(CFG)
    assert not speech_sight_on({**CFG, "speech_sight": {**CFG["speech_sight"], "rule": "off"}})
    tap = FrameTap(lambda: (1.0, RGB))
    assert tap.newest() is None and tap() is not None and tap.newest()[0] == 1.0


def test_social_brain_offers_only_gestures_and_is_honest_without_them():
    b = brain_with(lambda m: Decision("ok"))
    names = [t["function"]["name"] for t in b.tb.schemas(exclude=("say",))]
    assert names == ["act"]
    enum = b.tb.schemas(exclude=("say",))[0]["function"]["parameters"]["properties"]["clip"]["enum"]
    assert set(enum) == {"wave", "nod", "bow", "shake_head"}
    assert "wave" in b.system and "order" not in b.system.lower() and "bin" not in b.system
    r = b.tb.call("act", {"clip": "dance"})
    assert r.status == "refused"  # no faked dance
    offer_gestures(b, [], CFG)
    assert b.tb.schemas(exclude=("say",)) == [] and CFG["no_gestures_line"] in b.system
    offer_gestures(b, ["wave"], CFG)  # the player came up after all: act is back
    assert [t["function"]["name"] for t in b.tb.schemas(exclude=("say",))] == ["act"]
    st = b._state()
    assert st.startswith("[state]") and "Order" not in st and CFG["body_free"] in st


def test_gesture_seam_real_player_missing_or_present(monkeypatch):
    b = brain_with(lambda m: Decision("ok"))
    cfg = {**CFG, "gestures": {**CFG["gestures"], "real_player": "roplay.runtime.g2.no_such_player_xyz:attach"}}
    g = gesture_seam.attach(b, None, None, None, cfg, real=True)
    assert g.names == [] and g.kind == "none" and "no gesture player" in g.why
    mod = types.ModuleType("fake_gesture_player_xyz")
    got = {}

    class Handle:
        names = ["wave", "nod"]
        playing = False

    def attach_real_gestures(brain, robot, registry, speed=None):  # its own signature: the seam passes what it names
        got.update(brain=brain, robot=robot, registry=registry)
        return Handle()
    mod.attach_real_gestures = attach_real_gestures
    monkeypatch.setitem(sys.modules, "fake_gesture_player_xyz", mod)
    cfg = {**CFG, "gestures": {**CFG["gestures"], "real_player": "fake_gesture_player_xyz:attach_real_gestures"}}
    g = gesture_seam.attach(b, "ROBOT", None, None, cfg, real=True)
    assert g.kind == "real" and g.names == ["wave", "nod"] and got["robot"] == "ROBOT" and not g.playing()

    def needs_more(brain, robot, speed_cap):
        return []
    mod.attach_real_gestures = needs_more
    g = gesture_seam.attach(b, "ROBOT", None, None, cfg, real=True)
    assert g.names == [] and "speed_cap" in g.why


def test_live_social_session_on_the_twin(monkeypatch, tmp_path):
    """SocialLive.open on the twin arm, a fake player, fake head frames: sight lane on by this mode's default (the
    env var unset), speech turns see; close() stops the lane and writes the record."""
    import roplay.social.session_live as sl

    monkeypatch.delenv("ROPLAY_SIGHT", raising=False)
    monkeypatch.setattr(sl, "DATA", tmp_path)
    played = []

    def player(brain, robot, skills):
        brain.tb.skills.act = lambda clip: played.append(clip) or __import__("roplay.storage.schemas", fromlist=["Receipt"]).Receipt(
            tool="act", args={"clip": clip}, status="done", say=f"Played {clip}.")
        return ["wave", "nod"]
    asked = []
    dec = ScriptedDecider(lambda m: asked.append(m) or Decision("Hello!", "act", {"clip": "wave"}))
    frames = lambda: (time.monotonic(), RGB)  # noqa: E731
    s = SocialLive.open("default", dec, arm="twin", player=player, frames=frames, depth=lambda: None)
    try:
        assert s.sight is not None and s.seeing is not None and s.out["gestures"]["names"] == ["wave", "nod"]
        for _ in range(50):  # the lane's thread reads a frame (10 Hz)
            if s.seeing._frames() is not None:
                break
            time.sleep(0.05)
        t = s.brain.hear("hi")
        assert t.calls == ["act(clip=wave)"] and played == ["wave"]
        assert has_image(asked[0][-1]) and all(isinstance(m["content"], str) for m in s.brain.msgs)
        assert s.item_words() == []
    finally:
        s.close()
    assert list(tmp_path.glob("social/*_live_twin.json"))


def test_bench_scoring():
    assert first_number("You are holding up five fingers.") == 5
    assert first_number("I see 3 fingers") == 3
    assert first_number("You're not holding up any fingers.") == 0
    assert score({"answer": 10}, "Ten fingers!") and not score({"answer": 2}, "Three.")
    assert score({"answer": ["egg"]}, "An egg with a face.") and score({"answer": None}, "x") is None
