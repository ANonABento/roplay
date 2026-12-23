"""Audit B5 (docs/research/magic_numbers_audit_1208.md): voice + brain.

- VO-02 / VO-01 (12-08 user decision): while a job runs (the arm fetching), speech stops it only for a stop word,
  a "no", a correction or words naming an item / the bin; bystander chatter is heard and answered after the job;
  a pause with no words (a cough) never cancels it.
- S8: every cancel says who/why; the arm's holds carry it.
- RT-50 wiring: RealG2.check_scene before set_scene; a refused look is said and the arm stays in service.
- Eyes self-checks (B1) reach the receipt: no table / no bin said as such.
- VO-03 echo loudness per session, VO-09/S10 vocab from the eyes, VO-14/23 derived waits, VO-34 the 'can' nudge.
"""

import ast
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from roplay.orchestrator.decider import Decision, ScriptedDecider
from roplay.voice import table_live
from roplay.voice.barge import BargeJudge
from roplay.voice.brain_link import BrainVoice, set_cancel
from roplay.voice.loop import Interrupt, job_interrupt, loud, names_item
from roplay.voice.table_live import TableLive
from roplay.voice.types import Audio, Transcript, Utterance

ROOT = Path(__file__).resolve().parents[1]
SCENE = str(ROOT / "data" / "robot" / "a4" / "demo_table.yaml")
RATE = 16000
ITEMS = {"can", "cup", "white cube", "soda can"}


def quiet_audio(s=1.0):
    rng = np.random.default_rng(1)
    return Audio((0.003 * rng.standard_normal(int(s * RATE))).astype(np.float32), RATE)


def turn_at(peak, ratio, s=1.2):
    rng = np.random.default_rng(7)
    x = (peak / ratio) * rng.standard_normal(int(s * RATE))
    a, b = int(0.3 * RATE), int(0.8 * RATE)
    x[a:b] *= peak / float(np.sqrt(np.mean(x[a:b] ** 2)))
    return Audio(x.astype(np.float32), RATE)


def final(j, text, t0, t1, audio, sid=7):
    j.on_final(Utterance(audio, sid, t0, t1), Transcript(text, None, "nemotron"))


@pytest.fixture
def moving():
    """A fetch running (the arm moving), a progress line playing, a barge turn 7 open; holds recorded."""
    i = Interrupt(max_pause_s=60)
    i.busy = True
    i.recent = lambda a, b: "Here goes."
    job = ["fetch"]
    i.job = lambda: job[0]
    held = []
    i.on("hold", lambda: held.append(i.hold_why))
    j = BargeJudge(i, hot=lambda: {"clear", "table", "hello"}, items=lambda: ITEMS)
    j.on_event("barge", 7, 100.0, "speech")
    assert i.paused
    return i, j, held, job


# -- VO-02: what stops a running job --------------------------------------------------------------------
@pytest.mark.parametrize("text,stops", [
    ("stop", True), ("Wait!", True), ("hold on", True), ("No.", True), ("no, not that one", True),
    ("wait wait wait the other one", True), ("the other one", True), ("Not the can, the cup.", True),
    ("The cup!", True), ("put the can in the bin", True), ("that soda can please", True),
    ("Did you see that game last night?", False), ("Can you believe it?", False), ("That's so cool.", False),
    ("I can do it later", False), ("hello there", False), ("look at it go", False),
])
def test_job_interrupt_words(text, stops):
    assert (job_interrupt(text, ITEMS) is not None) == stops, job_interrupt(text, ITEMS)


def test_a_modal_can_never_names_the_can():
    assert names_item("Can you put it down", {"can"}) is None
    assert names_item("I can't see", {"can"}) is None
    assert names_item("the can", {"can"}) == "can" and names_item("Can.", {"can"}) == "can"
    assert names_item("two cans", {"can"}) == "can"
    assert names_item("Can", {"can"}, open_end=True) is None  # a partial: "Can..." may go on "...you"


def test_bystander_sentence_during_motion_does_not_cancel(moving):
    i, j, held, _ = moving
    j.on_partial("did you see")
    j.on_partial("did you see that game last")
    assert not held and i.gen == 0  # no hold: the arm moves on
    final(j, "Did you see that game last night?", 100.0, 102.0, quiet_audio())
    assert i.gen == 0 and not i.paused and not held
    assert 7 not in i.skip  # heard: answered after the job, not dropped
    assert j.queued and j.queued[-1]["text"].startswith("Did you see") and j.queued[-1]["job"] == "fetch"


def test_a_new_bystander_turn_during_the_job_is_queued_not_a_cancel(moving):
    i, j, held, _ = moving
    i.resume("x")
    final(j, "That robot is so slow, isn't it?", 101.0, 102.5, quiet_audio(), sid=9)
    assert i.gen == 0 and 9 not in i.skip and j.queued
    assert i.queued == {9: "fetch"}  # marked for run_streaming's recency check


class _Answered:
    def __init__(self):
        self.heard = []

    def stream(self, text):
        self.heard.append(text)
        yield "Sure."


class _Tts:
    def stream(self, text, voice):
        yield Audio(np.zeros(240, np.float32), 24000)


class _Out:
    def play(self, a):
        pass

    def wait(self):
        pass


def test_words_heard_during_a_job_are_answered_after_it_only_while_recent(moving, caplog):
    """12-15 robot log: "Maybe that's gonna do that." (06:14:21, bystander talk during the fetch) was answered at
    06:17:42 with "Hmm, I'm not sure what you mean.", and "Reset material." cleared the order. Left-for-later words
    older than QUEUED_STALE_S when the job ends are dropped (logged); recent ones are still answered."""
    import logging

    from roplay.voice.loop import QUEUED_STALE_S, run_streaming

    i, j, held, _ = moving
    now = time.time()
    final(j, "Maybe that's gonna do that.", now - 201.0, now - 200.0, quiet_audio(), sid=7)  # the paused turn
    final(j, "Is it going to work?", now - 3.0, now - 2.0, quiet_audio(), sid=8)  # a new turn, near the job's end
    assert i.queued == {7: "fetch", 8: "fetch"} and i.gen == 0
    i.busy = False  # the job and its reply are over: the queued turns come up
    respond = _Answered()
    turns = [(Utterance(quiet_audio(), 7, now - 201.0, now - 200.0), Transcript("Maybe that's gonna do that.")),
             (Utterance(quiet_audio(), 8, now - 3.0, now - 2.0), Transcript("Is it going to work?"))]
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        list(run_streaming(iter(turns), respond, _Tts(), _Out(), None, interrupt=i))
    assert respond.heard == ["Is it going to work?"]  # only the recent one
    assert any("too old to answer" in r.getMessage() and "Maybe that" in r.getMessage() for r in caplog.records)
    assert not i.queued and QUEUED_STALE_S == 10.0
    # a turn never left for later is answered however long it took to get to it
    respond.heard.clear()
    list(run_streaming(iter([(Utterance(quiet_audio(), 9, now - 60, now - 59), Transcript("Hello there."))]),
                       respond, _Tts(), _Out(), None, interrupt=i))
    assert respond.heard == ["Hello there."]


def test_stop_word_during_motion_holds_at_once_and_cancels(moving):
    i, j, held, _ = moving
    j.on_partial("wait")
    assert held and "stop word" in held[-1]  # the arm's hold hook ran on the partial, with the words (S8)
    assert i.gen == 1 and i.last_cut["source"] == "stop word" and i.last_cut["job"] == "fetch"


def test_naming_an_item_during_motion_cancels(moving):
    i, j, held, _ = moving
    final(j, "No, the cup!", 100.0, 101.0, quiet_audio())
    assert held and i.gen == 1 and i.last_cut["text"] == "No, the cup!"
    assert 7 not in i.skip  # the brain gets the correction as the next turn


def test_echo_during_motion_is_still_echo(moving):
    i, j, held, _ = moving
    final(j, "Here goes.", 100.0, 100.8, quiet_audio())
    assert i.skip[7] == "echo" and i.gen == 0 and not held


def test_outside_a_job_any_real_sentence_still_cuts_the_reply(moving):
    i, j, held, job = moving
    job[0] = None  # only talking
    final(j, "Did you see that game last night?", 100.0, 102.0, quiet_audio())
    assert i.gen == 1 and i.last_cut["source"] == "speech"


# -- VO-01: a pause with no words ---------------------------------------------------------------------
def test_a_cough_pause_during_a_job_does_not_cancel():
    i = Interrupt(max_pause_s=0.05)
    i.busy = True
    i.job = lambda: "fetch"
    cancels = []
    i.on("cancel", lambda: cancels.append(1))
    assert i.pause("begin")  # a VAD onset (a cough), not quiet
    threading.Event().wait(0.3)
    assert not i.paused and i.gen == 0 and not cancels  # resumed: the speech and the job carry on


def test_a_cough_pause_while_only_talking_still_times_out():
    i = Interrupt(max_pause_s=0.05)
    i.busy = True
    assert i.pause("begin")
    threading.Event().wait(0.3)
    assert i.gen == 1 and i.last_cut["source"] == "timeout"


def test_a_held_stop_word_that_never_finishes_still_cancels_the_job():
    i = Interrupt(max_pause_s=0.05)
    i.busy = True
    i.job = lambda: "fetch"
    assert i.pause("barge")
    i.hold("stop word: 'wait'")
    threading.Event().wait(0.3)
    assert i.gen == 1  # words were heard (a stop word): the timeout confirms it


def test_the_pause_window_grows_with_the_sessions_stt_lag():
    i = Interrupt()
    assert i.pause_window() == 3.0
    for lag in (2.9, 3.4, 3.8, 3.1):
        i.note_first_words(lag)
    assert i.pause_window() == pytest.approx(4.8)  # p95 3.8 + 1.0 margin
    for _ in range(10):
        i.note_first_words(20.0)
    assert i.pause_window() == 8.0  # capped


# -- VO-03: echo loudness from this session's own echo ----------------------------------------------
def test_echo_level_raises_the_loud_thresholds_with_floors_and_caps():
    i = Interrupt()
    assert i.echo.thresholds() == (2.3, 7e-3)  # nothing measured: the 11-30 floors
    echo = turn_at(11.3e-3, 4.8)  # 12-08's "I can only put"
    assert loud(echo.samples)  # loud by the fixed rule (that's how it cancelled a reply)
    i.echo.add(echo.samples, RATE)
    ratio, peak = i.echo.thresholds()
    assert peak > 11.3e-3 and ratio > 4.8
    assert not loud(echo.samples, RATE, ratio, peak)  # the same echo is no longer "loud"
    assert loud(turn_at(0.025, 12.0).samples, RATE, ratio, peak)  # a person close by still is
    i.echo.add(turn_at(0.2, 40.0).samples, RATE)  # absurdly loud echo: capped, a person can still cut in
    assert i.echo.thresholds() == (8.0, 0.03)


def test_an_echo_turn_feeds_the_echo_level():
    i = Interrupt(max_pause_s=60)
    i.busy = True
    i.recent = lambda a, b: "I can only put things from the table into the bin!"
    j = BargeJudge(i)
    j.on_event("barge", 3, 10.0, "speech")
    final(j, "I can only put", 10.0, 11.0, turn_at(11.3e-3, 4.8), sid=3)
    assert i.skip[3] == "echo" and len(i.echo.peaks) == 1


# -- S8: who/why on every cancel ----------------------------------------------------------------------
def _table(monkeypatch, tmp_path, decide=lambda m: Decision("hi")):
    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = TableLive.open(SCENE, "rookie", ScriptedDecider(decide), arm="twin")
    return t, BrainVoice(t.brain)


def test_brain_cancel_and_holds_say_why(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    set_cancel(t.brain.cancel, "stop word: 'wait' during fetch")
    assert t.brain.cancel.why == "stop word: 'wait' during fetch" and t.brain.cancel.history
    set_cancel(t.brain.cancel, "later")  # already set: the first reason stands (not turned into a pause's)
    assert t.brain.cancel.why.startswith("stop word")
    assert t.reflex(1.0) == "the person cut in" and t.reflex.held[-1]["cut"].startswith("stop word")


def test_the_reflex_trip_carries_the_words(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    t.reflex.moving = lambda: True
    t.reflex.trip("stop word: 'stop!'")
    assert t.brain.cancel.is_set() and t.brain.cancel.why == "hold: stop word: 'stop!'"


def test_a_stream_closed_by_a_barge_sets_the_cancel_with_its_reason(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path,
                   decide=lambda m: threading.Event().wait(0.5) or Decision("Sure thing, here it comes right now."))
    stop = lambda: True  # noqa: E731
    stop.why = lambda: "correction: 'not that one' during fetch"
    list(bv.stream("hi", stop=stop))
    bv._worker.join(10)
    assert t.brain.cancel.why == "correction: 'not that one' during fetch"


def test_tool_running_names_the_job_not_say(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    seen = []
    orig = t._call

    def spy(name, args=None):
        seen.append((name, bv.tool_running()))
        return orig(name, args)
    t._call = spy
    bv.brain.tb.call("say", {"text": "hi"})
    bv.brain.tb.call("order", {"items": "can"})
    assert ("order", "order") in seen and all(n != "say" or r is None for n, r in seen)
    assert bv.tool_running() is None


def test_the_job_stays_the_job_through_its_own_steps(monkeypatch, tmp_path):
    """A fetch runs its look / pick steps through the same tool wrapper: the job must not end with a step."""
    from roplay.storage.schemas import Receipt

    t, bv = _table(monkeypatch, tmp_path)
    seen = []

    def call(name, args=None):
        if name == "fetch":
            bv.brain.tb.call("look", {"place": "table"})  # a step, nested
            seen.append(bv.tool_running())
        return Receipt(tool=name, args={}, status="done", say="ok")
    t._call = call
    bv.brain.tb.call("fetch", {"item": "can"})
    assert seen == ["fetch"] and bv.tool_running() is None


# -- RT-50 wiring: check_scene before set_scene -----------------------------------------------------------
def _real_ish(monkeypatch, tmp_path, rep):
    """The twin table session with the real-arm path of _adopt and a robot whose check_scene says `rep`."""
    from roplay.runtime.g2.eyes_look import LookResult

    t, bv = _table(monkeypatch, tmp_path)
    t.real = True
    calls = []
    t.robot.check_scene = lambda scene, taken_at=None, need_bin=True: calls.append(need_bin) or rep
    t.robot.set_scene = lambda *a, **k: calls.append("set")

    class Eyes:
        timeout_s = 5.0

        def look(self, phrase):
            return LookResult("chosen", phrase, scene=SCENE, chosen="can_0", hits=[{"oid": "can_0"}], secs=1.0)
    t._use_eyes(Eyes())
    monkeypatch.setattr(t, "_settle", lambda *a, **k: None)
    return t, calls


def test_a_refused_scene_is_said_and_the_arm_stays_in_service(monkeypatch, tmp_path):
    t, calls = _real_ish(monkeypatch, tmp_path, {"ok": False, "why": "I can't see the bin", "problems": ["no bin"],
                                                 "warnings": [], "bin_absent": "placeholder"})
    r = t._look_for("can")
    assert r is not None and r.status == "failed" and "I can't see the bin" in r.say and "arm is fine" in r.say
    assert t.down is None and "set" not in calls and calls == [True]  # the cleanup job needs a bin
    assert t.out["scene_checks"][-1]["ok"] is False and t.out["scene_refusals"]


def test_a_passing_scene_is_adopted_with_its_check(monkeypatch, tmp_path):
    t, calls = _real_ish(monkeypatch, tmp_path, {"ok": True, "why": None, "problems": [], "warnings": ["moved 4 cm"],
                                                 "bin_absent": None})
    monkeypatch.setattr(t.skills, "gp", t.skills.gp, raising=False)
    try:
        t._look_for("can")
    except Exception:  # noqa: BLE001 -- (the twin robot isn't a RealG2: the planner rebuild may not fit it)
        pass
    assert calls[:2] == [True, "set"] and t.out["scene_checks"][-1]["ok"]


def test_scene_rejected_from_the_arm_keeps_it_in_service(monkeypatch, tmp_path):
    from roplay.robot.safety import SafetyViolation

    class SceneRejected(SafetyViolation):
        pass

    t, bv = _table(monkeypatch, tmp_path)
    t.real = True
    monkeypatch.setattr(t, "_stale", lambda: None)

    def call(name, args=None):
        raise SceneRejected("the table's near edge reads 0.95 m ahead")
    t._call = call
    r = t.call("place", {"item": "can", "where": "table"})
    assert r.status == "failed" and "near edge" in r.say and t.down is None and "held_for_operator" not in t.out


def test_stale_joints_take_the_arm_out_of_service_and_say_why(monkeypatch, tmp_path):
    class MotionStopped(RuntimeError):
        pass

    class StaleJoints(MotionStopped):
        pass

    t, bv = _table(monkeypatch, tmp_path)
    t.real = True
    monkeypatch.setattr(t, "_stale", lambda: None)

    def call(name, args=None):
        raise StaleJoints("joint states unchanged for 12 ticks while commanded to move")
    t._call = call
    r = t.call("place", {"item": "can", "where": "table"})
    assert r.status == "failed" and "joint readings" in t.down and "joint readings" in r.say
    assert t.out["held_for_operator"]


def test_the_named_arm_errors_are_real_exception_classes():
    """VO-29: the errors matched by name must exist under those names (a rename would silently turn an operator
    stop into a 'software error' with an automatic retreat)."""
    names = set()
    for f in list((ROOT / "roplay" / "runtime" / "g2").glob("*.py")) + [ROOT / "roplay" / "robot" / "safety.py"]:
        names |= {n.name for n in ast.walk(ast.parse(f.read_text())) if isinstance(n, ast.ClassDef)}
    wanted = set(table_live.NO_RECOVER) | {table_live.SCENE_REFUSED, table_live.STALE_JOINTS}
    assert wanted <= names, wanted - names


# -- the eyes' self-checks reach the receipt ----------------------------------------------------------------
def test_no_table_is_said_as_no_table(tmp_path):
    from roplay.runtime.g2.eyes_look import finish

    d = tmp_path / "20261208_120000" / "120001_look"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"no_table": True, "say": "I can't see the table",
                                               "checks": [{"id": "S3", "level": "error", "what": "no work surface",
                                                           "say": "I can't see the table"}]}))
    tail = f"table: NONE SEEN; bin none seen\nNO TABLE: I can't see the table (look: {d}; no scene written)\n"
    r = finish("the can", None, 2, time.time(), tail)
    assert r.kind == "error" and r.no_table and r.say == "I can't see the table" and r.checks
    assert "no table" in r.why and r.to_dict()["no_table"]


def test_no_bin_and_s1_come_back_with_the_look(tmp_path):
    from roplay.runtime.g2.eyes_look import finish

    d = tmp_path / "20261208_120000"
    (d / "120001_look").mkdir(parents=True)
    (d / "scene.yaml").write_text(Path(SCENE).read_text())
    (d / "120001_look" / "look.json").write_text(json.dumps({"hits": [], "chosen": None, "checks": [
        {"id": "S1", "level": "warn", "what": "2 things on the plane left out"}]}))
    (d / "120001_look" / "result.json").write_text(json.dumps({"say": "I can't see the bin", "bin_absent": True}))
    r = finish("the can", str(d / "scene.yaml"), 2, time.time())
    assert r.kind == "none" and r.bin_absent and r.say == "I can't see the bin" and r.checks[0]["id"] == "S1"
    assert "I can't see the bin" in r.why


def test_the_look_receipt_says_no_table_and_what_the_eyes_say(monkeypatch, tmp_path):
    from roplay.runtime.g2.eyes_look import LookResult

    t, bv = _table(monkeypatch, tmp_path)
    res = [LookResult("error", "the can", why="no table in view", no_table=True, say="I can't see the table")]

    class Eyes:
        timeout_s = 5.0

        def look(self, phrase):
            return res[0]
    t._use_eyes(Eyes())
    r = t._look_for("can")
    assert r.status == "failed" and "I can't see the table" in r.say and r.data["look"] == "no_table"
    assert "nothing" not in r.say.lower().split("nothing moved")[0]  # not "nothing matches"
    res[0] = LookResult("none", "the can", scene=SCENE, say="I can't see the bin", bin_absent=True)
    r = t._look_for("can")
    assert "can't see 'the can'" in r.say and "My eyes also say: I can't see the bin" in r.say
    assert t.looks[-1]["say"] == "I can't see the bin"  # in the session record (the console's looks)


def test_a_named_item_past_reach_is_said_as_seen_but_too_far(monkeypatch, tmp_path):
    """The eyes' hit for a thing on the table out of reach (objects.Hit.far): the receipt says seen + how far, to move
    it closer; without it, "I can't see". Nothing moves either way."""
    from roplay.runtime.g2.eyes_look import LookResult

    t, bv = _table(monkeypatch, tmp_path)
    hits = [[{"oid": "", "score": 0.0, "why": "out of reach: 'red can' 0.90 is obj_7, 16 cm past", "far": "obj_7", "past_m": 0.16}]]

    class Eyes:
        timeout_s = 5.0

        def look(self, phrase):
            return LookResult("none", phrase, scene=SCENE, hits=hits[0])
    t._use_eyes(Eyes())
    t._want = "red can"
    r = t._look_for("red can")
    assert r.status == "failed" and "I can see" in r.say and "16 cm too far" in r.say and "closer" in r.say and "Nothing moved" in r.say
    hits[0] = []
    r = t._look_for("red can")
    assert "I can't see" in r.say and "too far" not in r.say


# -- S10: the vocab covers what the eyes see -------------------------------------------------------------------
def test_each_look_adds_its_item_names_to_the_ears(monkeypatch, tmp_path):
    from roplay.runtime.g2.eyes_look import LookResult
    from roplay.voice.vocab import Vocab

    t, bv = _table(monkeypatch, tmp_path)

    class Eyes:
        timeout_s = 5.0

        def look(self, phrase):
            return LookResult("none", phrase, scene=SCENE)
    t._use_eyes(Eyes())
    assert "can" in t.seen_words and "cup" in t.seen_words  # the object library's names, before any look
    v = Vocab.for_session()
    got = []
    v.on_change(got.append)
    t.on_words = lambda words: v.add_words("scene", words)
    t._want = "red mug"
    t._look_for("red mug")
    kinds = {it.kind.replace("_", " ") for it in table_live._scene_items(SCENE)}
    assert kinds <= set(t.seen_words) and "red mug" in t.seen_words
    assert got and "red mug" in [w.lower() for w in got[-1]] and "red mug" in t.item_words()


# -- VO-14 / VO-23: waits from this session's measurements ----------------------------------------------------
def test_waits_derive_from_measured_times(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    assert t.frame_wait_s() == table_live.FRAME_WAIT_MAX_S and t.look_expect_s() is None  # unmeasured: as before
    t.capture_secs = [0.4, 0.5, 0.6]
    assert t.frame_wait_s() == table_live.FRAME_WAIT_MIN_S
    t.capture_secs = [3.0, 4.0, 5.0]
    assert t.frame_wait_s() == pytest.approx(15.0)
    t.look_secs = [10.0, 12.0, 11.0]
    assert t.look_expect_s() == pytest.approx(24.0)


def test_a_slow_look_is_said_once(monkeypatch, tmp_path):
    from roplay.runtime.g2.eyes_look import LookResult

    t, bv = _table(monkeypatch, tmp_path)
    said = []
    t.brain.progress = said.append

    class Eyes:
        timeout_s = 5.0

        def look(self, phrase):
            threading.Event().wait(0.4)
            return LookResult("none", phrase, scene=SCENE, secs=0.4)
    t._use_eyes(Eyes())
    t.look_secs = [0.05, 0.05, 0.05]  # this session's looks: 50 ms; this one takes 400 ms
    t._eyes_look_now("the can")
    assert table_live.SLOW_LOOK_LINE in said and t.out["slow_looks"]


def test_a_hung_frame_capture_is_not_waited_for_30_s(monkeypatch, tmp_path):
    t, bv = _table(monkeypatch, tmp_path)
    t.capture_secs = [0.1, 0.1, 0.1]
    monkeypatch.setattr(table_live, "FRAME_WAIT_MIN_S", 0.2)
    b = {"frame": None, "done": threading.Event()}
    t0 = time.time()
    t._wait_before(b)
    assert time.time() - t0 < 2.0 and "camera took over" in t.frame_why and t.out["slow_frames"]


# -- VO-34: the 'can' verb, and a claimed job with nothing written down -----------------------------------
def test_can_you_is_not_the_can_and_a_claim_without_a_tool_nudges(monkeypatch, tmp_path):
    from roplay.orchestrator.brain import Step, Turn

    t, bv = _table(monkeypatch, tmp_path)
    b = t.brain
    assert b.tb._menu_word("can")  # the table has a can
    assert not b._unfinished(Turn("Can you tell me a joke?"))  # 12-08: an extra decision for this
    assert b._unfinished(Turn("The can, please."))
    b.tb.open_menu = True
    claim = Turn("hmm")
    claim.steps.append(Step(Decision("Sure, putting it in the bin now!")))
    assert b._unfinished(claim)
    refusal = Turn("hmm")
    refusal.steps.append(Step(Decision("Sorry, I can't put people in the bin.")))
    assert not b._unfinished(refusal)


# -- B3's preflight at the real session's start -----------------------------------------------------------------
def test_preflight_warnings_are_logged_and_kept(monkeypatch, tmp_path, caplog):
    t, bv = _table(monkeypatch, tmp_path)
    from roplay.motion import preflight

    monkeypatch.setattr(preflight, "report", lambda profile, **k: {"warnings": ["gripper calib x = None"],
                                                                   "timing_backend": "toppra"})
    with caplog.at_level("WARNING", logger="roplay.voice"):
        out = t.preflight()
    assert out["warnings"] == ["gripper calib x = None"] and t.out["preflight"] is out
    assert "preflight WARNING: gripper calib x = None" in caplog.text
    assert "pick" in out["library"]["actions"]
    assert any("30 mm" in r or "~30 mm" in r for r in out["library"]["rules_not_enforced"])
