"""The one system state (roplay.voice.system_state): the voice follows the motion gate -- PAUSE cuts
the reply, answers nothing and starts no tool; RESUME carries on; STOP (or SIGTERM) ends the session
cleanly and runs its finishers (the session log). No hardware: the gate is a fake or files in tmp."""

import os
import signal
import threading
import time
import types

import numpy as np
import pytest

from roplay.voice import system_state as ss
from roplay.voice.loop import Interrupt, answer, run_streaming
from roplay.voice.system_state import MUTED, PAUSE, RUN, STOP, Ending, SystemState, classify, follow
from roplay.voice.types import Audio, Transcript, Utterance

T0 = 1000.0


class Gate:
    """A fake motion gate: set .v to None or (kind, reason, closed_at)."""

    def __init__(self, v=None):
        self.v = v

    def __call__(self):
        return self.v


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def test_classify_maps_the_gate_to_the_voice():
    assert classify(None, T0)[0] == RUN
    assert classify(("start", "press START", T0 + 1), T0)[0] == RUN  # nothing running: the voice talks
    assert classify(("pause", "console PAUSE", T0 + 1), T0) == (PAUSE, "console PAUSE")
    assert classify(("stop", "console STOP", T0 + 1), T0)[0] == STOP
    assert classify(("stop", "session ended", T0 + 1), T0)[0] == STOP
    assert classify(("stop", "stop", T0 + 1), T0)[0] == STOP  # motion_gate.py stop
    # stops the operator didn't choose as the end: the voice holds with the arm until RESET
    for why in ("heartbeat lost (0.7 s)", "task cancelled (RESET while paused)", "arm moved 40 mrad while paused"):
        assert classify(("stop", why, T0 + 1), T0)[0] == PAUSE
    # END SESSION's stop, still latched when the next session starts: old news
    assert classify(("stop", "session ended", T0 - 5), T0)[0] == RUN


def test_pause_resume_stop_run_the_hooks_once_and_stop_is_final():
    g, clock = Gate(), Clock()
    s = SystemState(read=g, clock=clock)
    seen = []
    for k in ("pause", "resume", "stop"):
        s.on(k, lambda k=k: seen.append(k))
    assert s.poll() == RUN and s.blocked() is None and seen == []
    g.v = ("pause", "console PAUSE", T0 + 1)
    clock.t = T0 + 1
    assert s.poll() == PAUSE and s.poll() == PAUSE and seen == ["pause"]
    assert "PAUSE" in s.blocked()
    g.v = ("pause", "console PAUSE + console PAUSE", T0 + 1)  # a second console's pause: no new change
    s.poll()
    g.v, clock.t = None, T0 + 4  # RESUME
    assert s.poll() == RUN and seen == ["pause", "resume"] and s.resumed_at == T0 + 4
    g.v = ("stop", "task cancelled (RESET while paused)", T0 + 5)
    s.poll()
    g.v = ("start", "at start pose 'default'", T0 + 9)  # RESET done: talking again
    assert s.poll() == RUN and seen == ["pause", "resume", "pause", "resume"]
    g.v = ("stop", "session ended", T0 + 20)
    assert s.poll() == STOP and s.ended.is_set() and seen[-1] == "stop"
    g.v = None
    assert s.poll() == STOP and seen.count("stop") == 1  # final


def test_an_unreadable_gate_holds_the_voice():
    def broken():
        raise OSError("no /dev/shm")
    s = SystemState(read=broken, clock=Clock())
    assert s.poll() == PAUSE


def test_turns_heard_while_paused_get_no_answer():
    clock = Clock()
    s = SystemState(read=Gate(), clock=clock)
    mid = Utterance(Audio(np.zeros(16000, np.float32), 16000), 1, t_begin=T0 + 2, t_end=T0 + 5)
    g = Gate(("pause", "console PAUSE", T0 + 1))
    s.read = g
    clock.t = T0 + 1
    s.poll()
    assert s.skip(mid) == "system PAUSE"
    g.v, clock.t = None, T0 + 4
    s.poll()
    assert s.skip(mid) == "heard while the system was paused"  # began before RESUME
    after = Utterance(Audio(np.zeros(16000, np.float32), 16000), 2, t_begin=T0 + 4.5, t_end=T0 + 6)
    assert s.skip(after) is None


class _Tts:
    def stream(self, text, voice):
        yield Audio(np.zeros(2400, np.float32), 24000)


class _Out:
    def __init__(self):
        self.played, self.cancels = 0, 0

    def play(self, a):
        self.played += 1

    def wait(self):
        pass

    def cancel(self):
        self.cancels += 1


def _turn(text, t_begin, sid=0):
    return (Utterance(Audio(np.zeros(16000, np.float32), 16000), sid, t_begin=t_begin, t_end=t_begin + 1),
            Transcript(text))


def test_run_streaming_answers_only_while_running_and_returns_on_stop():
    g, clock = Gate(), Clock(time.time())
    s = SystemState(read=g, clock=clock)
    heard = []

    def respond(text):
        heard.append(text)
        return "Okay."

    def turns():
        yield _turn("one burger", clock.t)
        g.v, clock.t = ("pause", "console PAUSE", clock.t), clock.t + 1
        s.poll()
        yield _turn("are you there", clock.t)  # paused: no answer
        g.v, clock.t = None, clock.t + 2
        s.poll()
        yield _turn("started during the pause", clock.t - 1.5)  # began before RESUME: no answer
        yield _turn("two fries", clock.t + 0.5)
        g.v = ("stop", "console STOP", clock.t + 1)
        s.poll()
        yield _turn("never answered", clock.t + 2)
        raise AssertionError("the loop must return once the session is stopping")

    out = list(run_streaming(turns(), respond, _Tts(), _Out(), None, system=s))
    assert heard == ["one burger", "two fries"] and out == ["Okay.", "Okay."]


def test_pause_cuts_the_reply_in_progress():
    """PAUSE mid-reply: the pieces after it are never voiced, the speaker drops what is queued, and
    the brain's history keeps what was heard."""
    g = Gate()
    s = SystemState(read=g)
    i, out = Interrupt(), _Out()
    follow(s, interrupt=i, out=out)
    cut = []

    class Respond:
        def stream(self, text):
            yield "First sentence here. "
            g.v = ("pause", "console PAUSE", time.time())
            s.poll()  # the watcher sees the PAUSE while the reply is being written
            yield "Second sentence never said. "
            yield "Nor this one."

        def interrupted(self, heard):
            cut.append(heard)

    utt, tr = _turn("tell me a story", time.time() - 1)
    answer(utt, tr, Respond(), _Tts(), out, None, interrupt=i, system=s)
    assert out.played == 1 and out.cancels >= 1 and cut  # interrupted() was called
    assert not i.busy


def test_follow_wires_brain_face_and_ending():
    class Brain:
        cancel = threading.Event()

    class Respond:
        brain = Brain()
        blocked = staticmethod(lambda: None)

    class Face:
        def __init__(self):
            self.sent = []

        def send(self, **m):
            self.sent.append(m)

    class End:
        why = None

        def begin(self, why):
            End.why = why

    g = Gate()
    s = SystemState(read=g)
    r, face, out, said = Respond(), Face(), _Out(), threading.Event()
    follow(s, interrupt=Interrupt(), out=out, respond=r, face=face, say=said.set, ending=End())
    assert r.blocked() is None
    g.v = ("pause", "console PAUSE", time.time())
    s.poll()
    assert r.brain.cancel.is_set() and out.cancels and face.sent[-1]["emotion"] == "tired" and r.blocked()
    g.v = None
    s.poll()
    assert said.wait(2) and face.sent[-1]["emotion"] == "neutral" and r.blocked() is None
    g.v = ("stop", "session ended", time.time() + 1)
    s.poll()
    assert End.why == "session ended"


def test_a_paused_tool_brain_starts_no_tool():
    from roplay.voice.brain_link import BrainVoice

    calls = []

    class Tb:
        log = []

        def call(self, name, args=None):
            calls.append(name)
            return "ran"

    class Brain:
        tb, cancel, decider = Tb(), threading.Event(), object()

    bv = BrainVoice(Brain())
    bv.blocked = lambda: "system PAUSE (console PAUSE)"
    r = Brain.tb.call("fetch", {"item": "can"})
    assert r.status == "refused" and calls == [] and Brain.cancel.is_set() and Brain.tb.log == [r]
    bv.blocked = lambda: None
    assert Brain.tb.call("fetch", {"item": "can"}) == "ran" and calls == ["fetch"]


def test_ending_runs_finishers_within_the_deadline_then_exits():
    exits, ran = [], []
    e = Ending(deadline_s=0.5, exit=exits.append)
    e.add("log", lambda: ran.append("log"))
    e.add("hang", lambda: time.sleep(30))  # a stuck finisher can't keep the process alive
    e.add("late", lambda: ran.append("late"))
    t0 = time.monotonic()
    e.begin("console STOP").join(5)
    e.begin("again")  # once only
    assert ran[0] == "log" and exits == [0] and time.monotonic() - t0 < 2


def test_sigterm_ends_the_session_like_stop():
    """12-04: `kill -TERM` did nothing and no session log was written. Now the handler only marks
    STOP and starts the Ending (its own thread), which writes the log and exits."""
    exits, saved = [], threading.Event()
    s = SystemState(read=Gate())
    e = Ending(deadline_s=5, exit=exits.append)
    e.add("arm", saved.set)
    prev = signal.getsignal(signal.SIGTERM)
    try:
        e.on_signals(s)
        os.kill(os.getpid(), signal.SIGTERM)
        for _ in range(100):  # the handler runs between bytecodes of this (main) thread
            if e.done.is_set():
                break
            time.sleep(0.02)
    finally:
        signal.signal(signal.SIGTERM, prev)
    assert s.stopped and s.why == "SIGTERM" and saved.is_set() and exits == [0]


def test_the_real_gate_files(monkeypatch, tmp_path):
    from roplay.runtime.g2 import motion_gate

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    s = SystemState(t0=time.time() - 1)
    assert s.poll() == RUN
    motion_gate.pause("console PAUSE")
    assert s.poll() == PAUSE and s.why == "console PAUSE"
    motion_gate.rearm()
    assert s.poll() == RUN
    motion_gate.stop("console STOP")
    assert s.poll() == STOP


def test_resume_line_from_the_persona():
    class C:
        lines = {"resume": ["I'm back."]}

    class P:
        character = C()

    assert ss.resume_line(P()) == "I'm back." and ss.resume_line(None) is None


def test_console_reads_the_system_lines():
    from roplay.runtime.g2.console import voicelog

    assert voicelog.event("voice", "[voice] system  PAUSE (console PAUSE): reply cut, not answering, no new tool") \
        == {"k": "system", "mode": "pause", "why": "console PAUSE"}
    assert voicelog.event("voice", "[voice] system  RESUME (gate open) after 3.0 s")["mode"] == "run"
    assert voicelog.event("voice", "[voice] system  STOP (SIGTERM): ending the session")["mode"] == "stop"


@pytest.mark.parametrize("arm", ["twin"])
def test_table_close_writes_the_log_before_going_home(monkeypatch, tmp_path, arm):
    """The log is written before the way home, so a session killed on the way still has one."""
    from roplay.voice import table_live

    monkeypatch.setattr(table_live, "DATA", tmp_path)
    t = table_live.TableLive.__new__(table_live.TableLive)
    seen = []

    class Brain:
        turns, cancel = [], threading.Event()

        class persona:
            persona_id = "rookie"

    t.brain, t.reflex, t.real, t.down, t.out = Brain(), table_live.LiveReflex(), False, None, {}
    t.t0, t._closed, t._log_path, t.scene_path, t.skills = time.time(), False, None, "x.yaml", None

    class Robot:
        reflex = None

    t.robot, t.home = Robot(), {}

    def home(*a):
        seen.append(sorted(p.name for p in (tmp_path / "a4").glob("*_live_twin.json")))
        a[-1]["home_ok"] = True
    monkeypatch.setattr("roplay.sim.rehearse._home", home)
    t.close(None)
    files = list((tmp_path / "a4").glob("*_live_twin.json"))
    assert len(seen[0]) == 1 and len(files) == 1 and '"home_ok": true' in files[0].read_text()


def test_console_session_shows_the_voice_paused(tmp_path, monkeypatch):
    pytest.importorskip("aiohttp")
    import asyncio

    from roplay.runtime.g2 import motion_gate
    from roplay.runtime.g2.console import voicelog
    from roplay.runtime.g2.console.server import Console

    monkeypatch.setattr(motion_gate, "DIR", str(tmp_path))
    c = Console(str(tmp_path / "none.log"), "http://127.0.0.1:9", data=str(tmp_path))
    c.session = {"persona": "rookie", "role": "cleanup", "since": time.time(), "ready": True}
    T = "2026-12-04 10:00:"
    asyncio.run(c.ingest(voicelog.parse(T + "01,000 [voice] system  PAUSE (console PAUSE): reply cut, not answering")))
    assert c.session_msg()["voice"] == "paused"
    asyncio.run(c.ingest(voicelog.parse(T + "05,000 [voice] system  RESUME (gate open) after 4.0 s")))
    assert c.session_msg()["voice"] == "live"
    asyncio.run(c.ingest(voicelog.parse(T + "09,000 [voice] system  STOP (console STOP): ending the session")))
    assert c.session_msg()["voice"] == "ending"


# --- the console's Ready: muted until Go (--hold-file) -------------------------------------------------
def test_muted_until_go_then_the_greeting_once(tmp_path):
    """Ready: models loaded, the gate at START, the hold file there -> MUTED: no answer, nothing said, no
    tool. Go removes the file: RUN, the "go" hooks once (the greeting, not the resume line), and speech
    that began while muted gets no answer. Without a hold file (a loop started by hand) never muted."""
    hold = tmp_path / "roplay_voice_hold"
    hold.write_text("1\n")
    g, clock = Gate(("start", "at start pose 'default'", T0 + 1)), Clock()
    s = SystemState(read=g, clock=clock, hold=str(hold))
    seen = []
    for k in ("pause", "resume", "stop", "mute", "go"):
        s.on(k, lambda k=k: seen.append(k))
    assert s.poll() == MUTED and s.muted and "MUTED" in s.blocked() and seen == ["mute"]
    utt = types.SimpleNamespace(t_begin=T0 + 2)
    assert s.skip(utt) == "system MUTED"
    clock.t = T0 + 5
    hold.unlink()  # Go
    g.v = None  # (the console opened the gate first)
    assert s.poll() == RUN and seen == ["mute", "go"] and s.blocked() is None
    assert s.skip(utt) == "heard while the system was paused"  # began while muted
    assert s.skip(types.SimpleNamespace(t_begin=T0 + 6)) is None
    g.v = ("pause", "console PAUSE", T0 + 7)
    s.poll()
    g.v = None
    s.poll()
    assert seen == ["mute", "go", "pause", "resume"]  # PAUSE / RESUME as before, after Go

    s2 = SystemState(read=Gate(("start", "x", T0 + 1)), clock=Clock(), hold=str(tmp_path / "none"))
    assert s2.poll() == RUN  # no hold file: never muted
    assert SystemState(read=Gate(("start", "x", T0 + 1)), clock=Clock()).poll() == RUN  # no --hold-file at all
    hold.write_text("1\n")
    s3 = SystemState(read=Gate(("stop", "console STOP", T0 + 1)), clock=Clock(), hold=str(hold))
    assert s3.poll() == STOP  # a STOP while muted still ends the session


def test_follow_mutes_without_a_word_and_go_greets(tmp_path):
    """MUTED cuts like a pause and ends a pause for the brain (the gate is back at START: nothing holds on
    it, so a real move mustn't wait for a RESUME that never comes); GO runs the greeting on its own thread."""
    told = []

    class Brain:
        cancel = threading.Event()

        def on_system(self, what):
            told.append(what)

    class Respond:
        brain = Brain()
        blocked = staticmethod(lambda: None)

    hold = tmp_path / "hold"
    g = Gate(("stop", "heartbeat lost (0.7 s)", time.time() + 5))  # a hold before Go: the voice pauses with it
    s = SystemState(read=g, hold=str(hold))
    out, said, greeted = _Out(), threading.Event(), threading.Event()
    r = Respond()
    follow(s, interrupt=Interrupt(), out=out, respond=r, say=said.set, go=greeted.set)
    s.poll()
    assert s.paused and told == ["pause"]
    hold.write_text("1\n")
    g.v = ("start", "at start pose 'default'", time.time() + 6)  # RESET: back at START, still before Go
    s.poll()
    assert s.muted and told == ["pause", "resume"] and r.blocked() and out.cancels and not said.is_set()
    hold.unlink()
    g.v = None
    s.poll()
    assert greeted.wait(2) and not said.is_set() and r.blocked() is None  # the greeting, no resume line
