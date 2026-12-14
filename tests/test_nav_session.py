"""Checkpoint 2, milestone N1 (docs/research/navigation_plan_1212.md §6, §9): the nav tools in the social session.
"go to the shelf" runs off the turn; a stop word stops the base within the bar (< 0.35 s after the stop word, the
voice's ASR end-of-word share counted); other speech is answered while it drives; the end is said off the turn.
No model, no robot: scripted deciders, the twin's kinematic base in real time."""

from __future__ import annotations

import time

import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.runtime.navigation.base_limits import SPEEDS, Limits
from roplay.social import nav_lane
from roplay.social.nav_stop_bench import ASR_STOP_S, STOP_BAR_S, drive_then_stop
from roplay.storage.schemas import Receipt
from tests.test_social_session import CFG, brain_with

NAV_CFG = {**CFG, "nav": {**CFG["nav"], "default": True}}


def _decide(go):
    """A scripted brain: the person's line -> `go` (a Decision); a tool's receipt -> nothing more."""
    def decide(msgs):
        last = msgs[-1]
        if last.get("role") == "tool":
            return Decision("")
        text = last["content"] if isinstance(last["content"], str) else ""
        return go(text)
    return decide


def _brain(go, speed="ceiling", speedup=1.0):
    cfg = {**NAV_CFG, "nav": {**NAV_CFG["nav"], "speed": speed, "speedup": speedup}}
    b = brain_with(_decide(go))
    b.cfg = cfg
    driver, venue = nav_lane.twin_driver(cfg)
    tools = nav_lane.NavTools(nav_lane.venue_places(venue, cfg["nav"]["place_aliases"]), driver,
                              on_done=b.say_aside)
    nav_lane.wire(b, tools, cfg)
    return b, tools, driver


def test_nav_is_off_by_default_and_the_session_is_unchanged(monkeypatch):
    monkeypatch.delenv("ROPLAY_NAV", raising=False)
    assert not nav_lane.nav_on(CFG)
    monkeypatch.setenv("ROPLAY_NAV", "1")
    assert nav_lane.nav_on(CFG)
    b = brain_with(lambda m: Decision(""))
    assert set(b.tb.specs) == {"act"} and b.gesture_job() is None


def test_speed_is_a_setting_default_ours(monkeypatch):
    monkeypatch.delenv("ROPLAY_NAV_SPEED", raising=False)
    assert nav_lane.nav_limits(CFG) == Limits.ceiling() and Limits.ceiling().vx == pytest.approx(0.3)
    monkeypatch.setenv("ROPLAY_NAV_SPEED", "vendor")
    assert nav_lane.nav_limits(CFG) == Limits.vendor() and Limits.vendor().vx == pytest.approx(0.7)
    with pytest.raises(ValueError):
        Limits.named("fast")
    assert set(SPEEDS) == {"ceiling", "vendor"}


def test_tools_are_offered_with_the_places_as_an_enum_and_the_prompt_says_so():
    b, tools, _ = _brain(lambda t: Decision(""))
    sch = {s["function"]["name"]: s["function"] for s in b.tb.schemas()}
    assert {"act", "go_to", "follow", "remember_place"} <= set(sch)
    assert sch["go_to"]["parameters"]["properties"]["place"]["enum"] == tools.places.names()
    assert "shelf" in sch["go_to"]["parameters"]["properties"]["place"]["enum"]
    assert "go_to" in b.system and "act" in b.system


def test_go_to_returns_at_once_drives_off_the_turn_and_says_its_end():
    b, tools, driver = _brain(lambda t: Decision("On it.", "go_to", {"place": "the drink shelf"},
                                                 calls=[("go_to", {"place": "the drink shelf"})]), speedup=20.0)
    said = []
    b.speech = said.append
    t0 = time.monotonic()
    turn = b.hear("go to the drink shelf")
    assert time.monotonic() - t0 < 0.5  # the receipt, not the drive
    r = next(x for x in b.tb.log if x.tool == "go_to")
    assert r.status == "done" and r.say == "On my way to the shelf." and r.data["running"]
    assert b.gesture_job() == "go_to:shelf" and turn.calls == ["go_to(place=the drink shelf)"]
    assert "moving (go_to:shelf" in b._state()
    res = tools.wait(30.0)
    assert res.status == "done" and b.gesture_job() is None
    assert any("I'm at the shelf." in s for s in said)


def test_follow_with_no_person_source_is_refused_honestly():
    from roplay.runtime.navigation.nav_tools import NO_FOLLOW_LINE

    b, tools, driver = _brain(lambda t: Decision(""))
    r = b.tb.call("follow", {})
    assert r.status == "refused" and r.say == NO_FOLLOW_LINE and tools.job() is None


def test_unknown_place_is_refused_with_the_list_and_remember_place_adds_one():
    b, tools, driver = _brain(lambda t: Decision(""))
    r = b.tb.call("go_to", {"place": "the moon"})
    assert r.status == "refused" and "I know:" in r.say and "shelf" in r.say and tools.job() is None
    r = b.tb.call("remember_place", {"name": "the corner"})
    assert r.status == "done" and r.say == "Got it: this is the corner."
    assert "corner" in {s["function"]["name"]: s["function"] for s in b.tb.schemas()}["go_to"]["parameters"][
        "properties"]["place"]["enum"]


@pytest.mark.parametrize("speed", SPEEDS)
def test_a_stop_word_stops_the_drive_within_the_bar_and_chat_does_not(speed):
    """The twin session's "go to the shelf" ... "stop" (the voice loop's stop phrase -> BrainVoice.stop_heard):
    the drive loop's brake tick within one tick of the words' transcript; + the ASR's end-of-word share < the bar."""
    r = drive_then_stop(speed, chat_first=True)
    assert r["chat_kept_driving"] and r["stopped"]
    assert r["transcript_to_brake_s"] <= 0.1  # one 50 ms drive tick + thread wake-up
    assert r["word_to_brake_s"] < STOP_BAR_S
    lim = Limits.named(speed)
    assert r["v_at_stop"] >= 0.9 * lim.vx and 0 < r["roll_m"] <= lim.stop_distance(lim.vx) + 1e-6


def test_a_stop_while_a_reply_is_spoken_trips_the_reflex_and_stops_the_base(monkeypatch, tmp_path):
    """The live twin session (SocialLive.open, nav on): a stop word judged over a reply in progress runs the "hold"
    hooks (run.py: reflex.trip); the reflex's on_trip stops the base too."""
    import roplay.social.session_live as sl
    from roplay.social.session_live import SocialLive

    monkeypatch.setenv("ROPLAY_NAV", "1")
    monkeypatch.setenv("ROPLAY_SIGHT", "0")
    monkeypatch.setenv("ROPLAY_SPEECH_SIGHT", "0")
    monkeypatch.setattr(sl, "DATA", tmp_path)

    def player(brain, robot, skills):
        brain.tb.skills.act = lambda clip: Receipt(tool="act", args={"clip": clip}, status="done", say="ok")
        return ["wave"]
    dec = ScriptedDecider(_decide(lambda t: Decision("Sure.", "go_to", {"place": "shelf"},
                                                     calls=[("go_to", {"place": "shelf"})])))
    s = SocialLive.open("default", dec, arm="twin", player=player, frames=None)
    try:
        assert s.nav is not None and s.out["nav"]["offered"] and "shelf" in s.out["nav"]["places"]
        s.brain.hear("go to the shelf")
        time.sleep(1.0)
        assert s.brain.gesture_job() == "go_to:shelf" and s.reflex.moving()
        s.reflex.trip("stop")  # the "hold" hook of a stop word over the reply
        s.nav.wait(5.0)
        assert s.nav.job() is None and any("stop go_to:shelf: hold: stop" in x for x in s.nav.log)
    finally:
        out = s.close()
    assert "nav_log" in out


def test_attach_on_a_session_pause_stops_the_base_and_the_real_arm_offers_nothing():
    """nav_lane.attach on a session: the console's PAUSE stops the base, then the session's own on_system runs; the
    real arm has no driver yet: nothing offered."""
    from roplay.voice.table_live import LiveReflex

    b = brain_with(lambda m: Decision(""))
    seen = []

    class S:
        brain, reflex, real, out = b, LiveReflex(), False, {}
        on_system = staticmethod(seen.append)
    s = S()
    cfg = {**NAV_CFG, "nav": {**NAV_CFG["nav"], "speedup": 1.0}}
    tools = nav_lane.attach(s, cfg)
    assert tools is not None and s.out["nav"]["speed"]["vx"] == pytest.approx(0.3)
    tools.go_to("shelf")
    assert tools.job() == "go_to:shelf" and s.reflex.moving()
    s.on_system("pause")
    tools.wait(5.0)
    assert tools.job() is None and seen == ["pause"] and "console: paused" in tools.log[0]
    real = S()
    real.real, real.out = True, {}
    assert nav_lane.attach(real, cfg) is None and real.out["nav"]["offered"] is False


def test_the_table_session_takes_a_place_as_said():
    """N9: the table toolbox's go_to takes only its stations; "the drink shelf" reaches it as `shelf` (the venue's
    places, session.yaml aliases), an unknown place still reaches it as said (its own refusal and list)."""
    from roplay.runtime.navigation.n9_twin import place_words
    from roplay.sim.venue import load_venue

    calls = []

    class TB:
        def choices(self, kind):
            return ["counter", "shelf", "drinks"] if kind == "place" else None

        def call(self, name, args=None):
            calls.append((name, dict(args or {})))
    tb = TB()
    place_words(tb, nav_lane.venue_places(load_venue(CFG["nav"]["venue"]), CFG["nav"]["place_aliases"]))
    tb.call("go_to", {"place": "the drink shelf"})
    tb.call("look", {"place": "Drinks"})
    tb.call("go_to", {"place": "the moon"})
    tb.call("fetch", {"item": "ginger ale"})
    assert calls == [("go_to", {"place": "shelf"}), ("look", {"place": "drinks"}), ("go_to", {"place": "the moon"}),
                     ("fetch", {"item": "ginger ale"})]
