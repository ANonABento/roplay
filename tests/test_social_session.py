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
from tests.test_gesture_player import _registry, rig  # noqa: F401  (the stubbed GDK rig)
from tests.test_real_g2 import g2  # noqa: F401


@pytest.fixture(autouse=True)
def _clear_step_on(monkeypatch):
    """These tests pin the clear step on (robot_play.yaml require_clearance: off on the robot since 12-12)."""
    from roplay.runtime.g2 import gesture_player as _GP

    real = _GP.load_config
    monkeypatch.setattr(_GP, "load_config", lambda *a, **k: {**real(*a, **k), "require_clearance": True})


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
    assert gesture_seam.load_real_player(CFG["gestures"]["real_player"]) is not None  # the merged player is found
    mod = types.ModuleType("fake_gesture_player_xyz")
    got = {}

    class RG:  # the real player's surface (real_gestures.RealGestures) the seam uses
        def cleared(self):
            return ["nod"]

    def attach_real_gestures(session_or_skills, robot, *, scene=None, head_owner=None, registry_dir=None):
        got.update(brain=session_or_skills.brain, robot=robot, scene=scene, registry_dir=registry_dir)
        return RG()
    mod.attach_real_gestures = attach_real_gestures
    monkeypatch.setitem(sys.modules, "fake_gesture_player_xyz", mod)
    cfg = {**CFG, "gestures": {**CFG["gestures"], "real_player": "fake_gesture_player_xyz:attach_real_gestures"},
           "prerehearse": {**CFG["prerehearse"], "on": False}}
    g = gesture_seam.attach(b, "ROBOT", None, "MEAS", cfg, real=True)
    assert g.kind == "real" and g.names == ["nod"] and got["robot"] == "ROBOT" and got["scene"] == "MEAS"
    assert got["brain"] is b and not g.playing()
    b.tb.skills.activity = "gesture:nod"
    assert g.playing()

    def fails(session_or_skills, robot, **kw):
        raise RuntimeError("no scene")
    mod.attach_real_gestures = fails
    g = gesture_seam.attach(b, "ROBOT", None, None, cfg, real=True)
    assert g.names == [] and "no scene" in g.why


def test_real_gestures_prerehearsed_so_the_first_act_does_not_wait(rig, tmp_path, monkeypatch):  # noqa: F811
    """The merged player (real_gestures) on the stubbed GDK: only the cleared nod is offered; the pre-rehearsal
    rehearses it from the pose now, so the brain's act(nod) plays from the kept rehearsal (no second rehearsal)."""
    from tests.test_factory_bench import _twin_or_skip

    _twin_or_skip()
    from roplay.factory.gesture import worlds as W
    from roplay.runtime.g2.real_gestures import RealGestures

    arm, _, gate, robot = rig
    ran = []
    real = RealGestures.rehearse_in_twin
    monkeypatch.setattr(RealGestures, "rehearse_in_twin", staticmethod(lambda *a: ran.append(a[0].name) or real(*a)))
    monkeypatch.setenv("ROPLAY_GESTURE_REGISTRY", str(_registry(tmp_path, robot)))
    b = brain_with(lambda m: Decision("Hello!", "act", {"clip": "nod"}), gestures=())
    b.tb.skills.activity = ""
    cfg = {**CFG, "prerehearse": {**CFG["prerehearse"], "on": False}}  # the pass is run here, not on its thread
    g = gesture_seam.attach(b, robot, b.tb.skills, W.table_meas("open"), cfg, real=True)
    offer_gestures(b, g.names, CFG)
    assert g.names == ["nod"] and "wave" not in b.system
    pre = gesture_seam.PreRehearse(g.handle, robot, W.table_meas("open"), CFG["prerehearse"], busy=lambda: False)
    done = pre.pass_once()
    assert [x["gesture"] for x in done] == ["nod"] and done[0]["verdict"] == "pass" and ran == ["nod"]
    t = b.hear("Hi")
    acts = [r for r in b.tb.log if r.tool == "act"]
    assert t.calls == ["act(clip=nod)"] and acts[-1].status == "done", acts[-1].say
    assert ran == ["nod"] and arm.head_stream  # played from the kept rehearsal (streamed: robot_play.yaml head_mode)
    assert pre._kick.is_set()  # the robot moved: a new pass is due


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
        assert s.brain.runner.wait_idle(5.0)  # (the gesture plays off the turn: gesture_runner)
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


def test_a_gesture_that_went_with_the_words_and_did_not_happen_is_owned_up_to():
    """Robot 12-12: "Can you bow?" -> "I just did!" while the bow was refused. The robot says so at once and the history
    keeps it, so the next turn knows. (Gestures in the turn: session.yaml gesture_off_the_turn off.)"""
    from roplay.social.session_live import defer_gestures
    from roplay.storage.schemas import Receipt

    order = []
    script = iter([Decision("", "act", {"clip": "bow"}, calls=[("act", {"clip": "bow"})]), Decision("I just did!")])
    b = brain_with(lambda m: next(script))
    sk = b.tb.skills
    sk.act = lambda clip: order.append(f"play {clip}") or Receipt(tool="act", args={"clip": clip}, status="refused",
                                                                    say="I didn't bow: refused before moving")
    b.speech = lambda piece: order.append(f"say {piece.strip()}")
    defer_gestures(b, {**CFG, "gesture_off_the_turn": False})
    b.hear("Can you bow?")
    line = CFG["gesture_not_done_line"]
    assert order[-2:] == ["play bow", f"say {line}"]
    assert b.msgs[-1] == {"role": "assistant", "content": line}


def test_a_gesture_asked_before_any_words_plays_with_them():
    """Gemma's pattern after a gesture turn: the call alone, then the words in a second decision. The gesture is held
    back until the turn has its words (DeferredActs), not played first; with words it plays at once, after them."""
    from roplay.social.session_live import defer_gestures

    order = []
    script = iter([Decision("", "act", {"clip": "nod"}, calls=[("act", {"clip": "nod"})]), Decision("Going well, thanks!"),
                   Decision("Hi!", "act", {"clip": "wave"}, calls=[("act", {"clip": "wave"})])])
    b = brain_with(lambda m: next(script))
    sk = b.tb.skills
    sk.act = lambda clip: order.append(f"play {clip}") or StubSkills.act(sk, clip)
    b.speech = lambda piece: order.append(f"say {piece.strip()}")
    defer_gestures(b, CFG)
    t = b.hear("How's your day going?")
    assert b.runner.wait_idle(5.0)
    said = " ".join(x[4:] for x in order if x.startswith("say ")).split()
    assert order[-1] == "play nod" and order.count("play nod") == 1 and said == "Going well, thanks!".split()
    assert t.said == ["Going well, thanks!"]
    assert any(CFG["deferred_receipt"].format(clip="nod") in str(m.get("content")) for m in b.msgs)
    order.clear()
    b.hear("hello")
    assert b.runner.wait_idle(5.0)
    assert order[-1] == "play wave" and order[0] == "say Hi!"
