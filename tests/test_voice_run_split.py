"""roplay.runtime.g2.voice.run.main, pinned for its split into parts (12-22): every path of main() runs here on
recording stand-ins, and the calls it makes -- which, in what order, with what -- must equal the trace taken from the
code before the split (tests/fixtures/voice_run_main_trace.json). The stand-ins are set on the `run` module and on the
modules main() imports from as it goes, so a part that looked a name up some other way would miss them.

A wanted change to main()'s behaviour: re-take the trace and read its diff:

    ROPLAY_VOICE_RUN_TRACE=write python -m pytest tests/test_voice_run_split.py
"""

from __future__ import annotations

import argparse
import atexit
import json
import logging
import os
import re
import sys
import threading
import types
from pathlib import Path

import pytest

from roplay.runtime.g2.voice import run as R

REPO = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).parent / "fixtures" / "voice_run_main_trace.json"


class Exited(Exception):
    """os._exit, stood in for."""


class World:
    """The stand-ins of one main() run and what they recorded."""

    def __init__(self, tmp: Path):
        self.tmp, self.ev = tmp, []
        self.n_brain = 0
        self.requests = []  # the warm hold's next sessions (park)
        self.blocked = False
        self.fail_build_at = None
        self.utterances = []
        self.hooks, self.vocabs = [], []
        self.listener = self.listener_kw = self.endpoint = self.mic_sink = self.quick = self.sessions = None
        self.interrupt = self.live_respond = self.judge_kw = self.follow_kw = self.off_turn = None

    # -- recording
    def lab(self, x):
        if x is None or isinstance(x, (bool, int)):
            return x
        if isinstance(x, float):
            return "<time>" if x > 1e9 else x
        if isinstance(x, str):
            x = x.replace(str(self.tmp), "<tmp>").replace(str(REPO), "<repo>")
            return re.sub(r"\d{8}_\d{6}", "<stamp>", x)
        if isinstance(x, argparse.Namespace):
            return f"<args {x.cmd} vocab={x.vocab!r} greet={x.greet} save={self.lab(x.save_dir)}>"
        if getattr(x, "_label", None):
            return f"<{x._label}>"
        if isinstance(x, (list, tuple)):
            return [self.lab(v) for v in x]
        if isinstance(x, (set, frozenset)):
            return sorted(self.lab(v) for v in x)
        if isinstance(x, dict):
            return {str(k): self.lab(v) for k, v in x.items()}
        if callable(x) and not isinstance(x, type):
            return "<fn>"
        return f"<{type(x).__name__}>" if not isinstance(x, type) else f"<class {x.__name__}>"

    def __call__(self, name, *a, **kw):
        e = [name]
        if a:
            e.append([self.lab(v) for v in a])
        if kw:
            e.append({k: self.lab(v) for k, v in sorted(kw.items())})
        self.ev.append(e)

    def fake(self, label, methods=(), **attrs):
        """A named stand-in with only the given methods (main() asks hasattr a lot): each records its call."""
        ns = types.SimpleNamespace(_label=label, **attrs)
        for m in methods:
            name, ret = m if isinstance(m, tuple) else (m, None)
            setattr(ns, name, self._method(f"{label}.{name}", ret))
        return ns

    def _method(self, name, ret):
        def call(*a, **kw):
            self(name, *a, **kw)
            return ret() if callable(ret) else ret
        return call

    def fn(self, name, ret=None):
        return self._method(name, ret)

    # -- what the run's own callbacks do, called once everything is wired (from run_streaming)
    def exercise(self):
        self("-- callbacks")
        self._listener_callbacks()
        self._mic_callbacks()
        self._interrupt_callbacks()
        self._session_callbacks()
        self("-- callbacks end")

    def _listener_callbacks(self):
        kw, lis = self.listener_kw or {}, self.listener
        utt = types.SimpleNamespace(stream_id=7, audio=types.SimpleNamespace(seconds=2.0), silence_ms=500)
        if kw.get("final_when"):
            self("final_when ->", kw["final_when"](utt, "the cola"))
        if kw.get("final_prompt"):
            self("final_prompt ->", kw["final_prompt"]())
        if kw.get("recites"):
            self("recites ->", kw["recites"]("some text", "a prompt"))
        if kw.get("on_end"):
            kw["on_end"]()
        if lis is not None and getattr(lis, "on_peek", None):
            lis.on_peek("some words")

    def _mic_callbacks(self):
        if self.endpoint is not None:
            self("endpoint ->", self.endpoint("AUDIO"))
        if self.quick is not None:
            self("quick ->", self.quick())
        if self.mic_sink is None:
            return
        self.mic_sink("begin", 1)
        self.mic_sink("barge", 2)
        self.mic_sink("audio", 3)
        if self.sessions is not None:
            self.sessions.deaf.set()
            self.mic_sink("begin", 4)
            self.mic_sink("audio", 5)
            self.sessions.deaf.clear()
            self.mic_sink("audio", 6)  # (still deaf: the utterance began while parked)
            self.mic_sink("begin", 7)

    def _interrupt_callbacks(self):
        if self.interrupt is not None:
            self.interrupt.hold_why, self.interrupt.speaking = "stop", "what the robot is saying"
            for ev, hook in list(self.hooks):
                self("hook", ev)
                hook()
            self("job ->", self.interrupt.job())
        if self.live_respond is not None:
            self("live_respond ->", self.live_respond())
        if self.judge_kw:
            self("judge.hot ->", self.judge_kw["hot"]())
            self("judge.items ->", self.judge_kw["items"]())
        for k in ("go", "say"):
            if (self.follow_kw or {}).get(k):
                self("follow." + k)
                self.follow_kw[k]()
        if self.off_turn is not None:
            self.off_turn("sorry")

    def _session_callbacks(self):
        if self.vocabs:
            self("vocab change", self.vocabs[-1]._label)
            for cb in list(self.vocabs[-1].cbs):
                cb(["fresh", "words"])
            if (self.listener_kw or {}).get("final_prompt"):
                self("final_prompt ->", self.listener_kw["final_prompt"]())
        t = self.sessions.table if self.sessions is not None else None
        if t is not None:
            if t.known_words:
                self("table.known_words ->", t.known_words())
            if t.on_words:
                t.on_words(["mug"])


class Face:
    _label = "face"

    def __init__(self, w):
        self.w = w
        self.on_chunk, self.heard, self.send = w.fn("face.on_chunk"), w.fn("face.heard"), w.fn("face.send")

    def __call__(self, *a, **kw):
        self.w("face()", *a, **kw)

    def tap(self, listener):
        self.w("face.tap", listener)
        sink = self.w.fn("tap-sink")
        sink._label = "tap-sink"
        return sink


class Vocab:
    def __init__(self, w, n):
        self.w, self._label, self.cbs, self.extra = w, f"vocab{n}", [], []

    def words(self, layers=None):
        self.w(f"{self._label}.words", layers)
        return [f"cola{self._label[-1]}", "burger", *self.extra]

    def describe(self):
        return f"described {self._label}"

    def targets(self):
        return [f"cola{self._label[-1]}", "cheeseburger"]

    def known(self):
        return ["wave", "nod"]

    def on_change(self, cb):
        self.w(f"{self._label}.on_change", cb)
        self.cbs.append(cb)

    def add_words(self, layer, words):
        self.w(f"{self._label}.add_words", layer, words)
        self.extra += list(words)


class Sessions:
    """warm.Sessions, stood in for: open() builds, park() hands out the scripted next requests."""
    _label = "sessions"
    w = None

    def __init__(self, argv, build, hold_of, warm_s):
        w = self.w
        w("Sessions", argv, warm_s=warm_s)
        self.argv, self.build, self.hold_of = list(argv), build, hold_of
        self.deaf, self.served = threading.Event(), 0
        self.respond = self.table = self.system = self.ending = None
        self.install_signals, self.finish = w.fn("sessions.install_signals"), w.fn("sessions.finish")
        self.turns, self.drain = w.fn("sessions.turns", "<session turns>"), w.fn("sessions.drain", 2)
        w.sessions = self

    def open(self, argv=None):
        w = self.w
        if argv is not None:
            self.argv = list(argv)
        w("sessions.open", argv, hold=self.hold_of(self.argv))
        n = self.served + 1
        self.system, self.ending = system(w, f"system{n}"), ending(w, f"ending{n}")
        self.respond, self.table = None, None
        self.respond, self.table = self.build(self.argv)
        self.served = n
        return self.respond, self.table

    def park(self):
        self.w("sessions.park")
        return self.w.requests.pop(0) if self.w.requests else None


def system(w, label):
    return w.fake(label, ["start", "end", ("blocked", lambda: w.blocked)], why=f"why of {label}")


def ending(w, label):
    return w.fake(label, [("begin", lambda: w.fake(label + ".begun", ["join"]))])


def brain(w):
    """run._build_brain's stand-in: a new (respond, table) per session; a scripted failure exits as a step does."""
    def build(args, prof, face, ending=None):
        w.n_brain += 1
        n = w.n_brain
        w("_build_brain", args, prof, face, ending)
        if w.fail_build_at == n:
            raise SystemExit(1)
        respond = w.fake(f"respond{n}", ["prepare", ("tool_running", f"tool of {n}"), "greeted"],
                         brain=types.SimpleNamespace(role="not a RoleProfile", tb=types.SimpleNamespace(clips=["wave"])))
        table = w.fake(f"table{n}", [("ready_hold", True), ("item_words", lambda: [f"can{n}"]), "close"],
                       reflex=w.fake(f"reflex{n}", ["trip"]), known_words=None, on_words=None, seen_words=["cup"])
        return respond, table
    return build


def patch_run(w, mp):
    """The `run` module's own names main() calls."""
    voice = w.fake("voice")
    mp.setattr(R, "setup_logging", w.fn("setup_logging"))
    mp.setattr(R, "load_voices", w.fn("load_voices", lambda: {"default": voice, "rookie": voice}))
    mp.setattr(R, "make_stt", lambda name, fb=None: (w("make_stt", name, fb), w.fake(
        f"stt:{name}", [("transcribe", lambda: types.SimpleNamespace(backend="fake", text="heard"))]))[1])
    chunk = lambda: w.fake("chunk", samples=__import__("numpy").zeros(4, dtype="float32"), rate=16000)
    mp.setattr(R, "make_tts", lambda name, fb=None, **kw: (w("make_tts", name, fb, **kw), w.fake(
        f"tts:{name}", [("stream", lambda: [chunk(), chunk()]), ("warm", 3)], phrases={"a": 1}))[1])
    mp.setattr(R, "read_wav", w.fn("read_wav", lambda: w.fake("wav", seconds=1.25)))
    mp.setattr(R, "stage", lambda name, t0, **kw: w("stage", name, **kw))
    mp.setattr(R, "timed_load", lambda name, load: (w("timed_load", name), load())[1])
    mp.setattr(R, "_build_brain", brain(w))
    mp.setattr(R, "_session", lambda hold=None: (w("_session", hold), (system(w, "system"), ending(w, "ending")))[1])
    mp.setattr(R, "start_greeting", w.fn("start_greeting", lambda: w.fake("greeting-job")))
    mp.setattr(R, "save_turns", w.fn("save_turns", "<saved turns>"))
    mp.setattr(R, "run_streaming", lambda *a, **kw: (w("run_streaming", *a, **kw), w.exercise(), iter(()))[2])
    mp.setattr(R, "run", w.fn("run", lambda: iter(())))
    mp.setattr(R, "session_models", w.fn("session_models", lambda: [{"slot": "stt"}]))
    mp.setattr(R, "make_filler", w.fn("make_filler", lambda: w.fake("filler")))
    for name in ("write_wav", "speak", "bench_stt", "greet", "announce_ready", "_record_voice", "_record_watch"):
        mp.setattr(R, name, w.fn(name))
    mp.setattr(R, "recited", w.fn("recited", True))
    mp.setattr(R, "gdk_interaction", w.fn("gdk_interaction", lambda: w.fake("gdk")))

    class Interrupt(R.Interrupt):
        _label = "interrupt"

        def __init__(self):
            super().__init__()
            w.interrupt = self

        def on(self, ev, hook):
            w("interrupt.on", ev, hook)
            w.hooks.append((ev, hook))

    mp.setattr(R, "Interrupt", Interrupt)


def patch_process(w, mp):
    """The process's own: exit, atexit, logging, the servo boot, the persona, the face, the speakers and mics."""
    from roplay import persona
    from roplay.models import provenance
    from roplay.runtime.g2 import servo_rt
    from roplay.runtime.g2.face import client
    from roplay.runtime.g2.voice import audio_in, audio_out, hal_audio, warm
    from roplay.sim import gl

    def exit_(code):
        w("os._exit", code)
        raise Exited(code)

    mp.setattr(os, "_exit", exit_)
    mp.setattr(atexit, "register", w.fn("atexit.register"))
    mp.setattr(servo_rt, "boot", lambda: {"policy": "off"})
    mp.setattr(gl, "configure", w.fn("gl.configure"))

    def load_persona(which):
        w("load_persona", which)
        if which == "default":
            raise ValueError("no such profile")
        return w.fake("prof")

    mp.setattr(persona, "load_persona", load_persona)
    mp.setattr(provenance, "line", lambda entries: f"line of {len(entries)}")
    mp.setattr(client, "FaceLink", lambda: (w("FaceLink"), Face(w))[1])
    mp.setattr(hal_audio, "HalSpeaker", w.fn("HalSpeaker", lambda: w.fake("out", ["cancel", "resume", "play", "wait"])))
    mp.setattr(hal_audio, "HalMic", w.fn("HalMic"))
    mp.setattr(audio_out, "G2Speaker", w.fn("G2Speaker", lambda: w.fake("g2out", ["play", "wait"])))
    mp.setattr(audio_in, "G2AudioIn", w.fn("G2AudioIn", lambda: w.fake("g2mic", [("utterances", lambda: w.utterances)])))
    Sessions.w = w
    mp.setattr(warm, "Sessions", Sessions)
    mp.setattr(warm, "switch_log", w.fn("switch_log"))

    class Log(logging.Handler):
        def emit(self, record):
            msg = re.sub(r"\d+\.\d+ s", "<dt> s", record.getMessage())
            w("log", record.levelname, msg)

    lg, h = logging.getLogger("roplay.voice"), Log()
    was = lg.level, lg.disabled
    lg.setLevel(logging.INFO)  # (setLevel, not the attribute: it drops the logger's cached "is INFO on" answers)
    lg.disabled = False
    lg.addHandler(h)

    def undo():
        lg.removeHandler(h)
        lg.setLevel(was[0])
        lg.disabled = was[1]
    return undo


def patch_models(w, mp):
    """The HAL path's models and words: the STT loads, the pool, the vocab, the end-of-turn model."""
    import concurrent.futures

    from roplay import role
    from roplay.models import registry as model_registry
    from roplay.voice import recheck, registry, vocab

    def load(backends, name, **kw):
        w("_load", name, **kw)
        return w.fake(f"model:{name}", ["set_boost"])

    mp.setattr(registry, "_load", load)

    class Pool:
        def __init__(self, **kw):
            w("pool", **kw)

        def submit(self, fn, *a):
            w("pool.submit")
            got = fn(*a)
            return types.SimpleNamespace(result=lambda: got)

        def shutdown(self, **kw):
            w("pool.shutdown", **kw)

    mp.setattr(concurrent.futures, "ThreadPoolExecutor", Pool)
    mp.setitem(sys.modules, "transformers", types.SimpleNamespace(WhisperFeatureExtractor=object, pipeline=object))
    mp.setattr(role, "load_role", w.fn("load_role", lambda: w.fake("role")))
    mp.setattr(vocab, "load_edits", lambda path: (w("load_edits", path), {"fast_food": "edits-ff", "cleanup": "edits-cl"})[1])

    def for_session(role_, persona_, lists, edits=None, gestures=None):
        w("Vocab.for_session", role_, persona_, lists, edits=edits, gestures=gestures)
        w.vocabs.append(Vocab(w, len(w.vocabs) + 1))
        return w.vocabs[-1]

    mp.setattr(vocab.Vocab, "for_session", staticmethod(for_session))
    mp.setattr(recheck, "reason", lambda text, hot, **kw: (w("recheck.reason", text, hot, **kw), "a reason")[1])
    smart = w.fn("smart-turn", True)
    mp.setattr(model_registry, "registry", lambda kind: (w("registry", kind), types.SimpleNamespace(
        factory=lambda name: (w("factory", name), lambda: smart)[1]))[1])


def patch_hal(w, mp):
    """The HAL path's wiring: the listener, the segmenter or the board, the barge judge, the system state."""
    from roplay.runtime.g2.voice import agc, front_link, segment
    from roplay.voice import barge, brain_link, persona_live, sight_live, streaming, system_state

    def listener(*a, **kw):
        w("StreamingListener", *a, **kw)
        w.listener_kw = kw
        lis = w.listener = w.fn("listener()")  # (with no face it is the mic's sink itself)
        lis._label, lis.turns, lis.peek = "listener", w.fn("listener.turns", "<listener turns>"), w.fn("listener.peek")
        lis.on_peek, lis.on_partial, lis.on_final, lis.out = None, None, None, w.fake("listener.out")
        return lis

    mp.setattr(streaming, "StreamingListener", listener)

    def segmenter(sink, **kw):
        w("Segmenter", sink, **kw)
        w.mic_sink, w.endpoint = sink, kw.get("endpoint")
        seg = w.fake("seg")
        w.quick = lambda: getattr(seg, "quick_end", lambda: "no quick_end set")()
        return seg

    mp.setattr(segment, "Segmenter", segmenter)
    mp.setattr(segment, "Mvdr", lambda **kw: (w("Mvdr", **kw), w.fake("beam", ["save"]))[1])

    def board(sink, **kw):
        w("BoardFront", sink, **kw)
        w.mic_sink, w.endpoint, w.quick = sink, kw.get("endpoint"), kw.get("quick")
        return w.fake("board", conn=object())

    mp.setattr(front_link, "BoardFront", board)
    mp.setattr(agc, "maybe_agc", lambda sink, how: (w("maybe_agc", how), sink)[1])
    mp.setitem(sys.modules, "roplay.runtime.g2.voice.dtln_aec",
               types.SimpleNamespace(DtlnAec=w.fn("DtlnAec", lambda: w.fake("dtln"))))

    def hold_hook(out, prof):
        w("hold_hook", out, prof)
        on_hold = w.fn("on_hold")
        on_hold._label, on_hold.cancel_pending = "on_hold", w.fn("on_hold.cancel_pending")
        return on_hold

    mp.setattr(persona_live, "hold_hook", hold_hook)
    mp.setattr(persona_live, "wire_face", w.fn("wire_face"))
    mp.setattr(sight_live, "set_voice", lambda i, live: (w("set_voice", i, live), setattr(w, "live_respond", live))[0])

    def judge(interrupt, **kw):
        w("BargeJudge", interrupt, **kw)
        w.judge_kw = kw
        return w.fake("judge", ["on_event", "on_partial", "on_final", ("is_barge", True)])

    mp.setattr(barge, "BargeJudge", judge)
    mp.setattr(system_state, "follow", lambda s, **kw: (w("follow", s, **kw), setattr(w, "follow_kw", kw))[0])
    mp.setattr(system_state, "resume_line", w.fn("resume_line", "I'm back."))
    mp.setattr(brain_link, "set_off_turn_speaker", lambda f: (w("set_off_turn_speaker", f), setattr(w, "off_turn", f))[0])


@pytest.fixture
def world(monkeypatch, tmp_path):
    w = World(tmp_path)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("ROPLAY_LOG_FILE", raising=False)
    patch_run(w, monkeypatch)
    undo = patch_process(w, monkeypatch)
    patch_models(w, monkeypatch)
    patch_hal(w, monkeypatch)
    yield w
    undo()


HAL = ["loop", "--io", "hal", "--persona", "rookie", "--brain", "tools", "--stt", "nemotron", "--final-stt", "parakeet",
       "--endpoint", "smart", "--dtln", "a_dtln_prefix", "--vocab", "drinks", "--warm-s", "5"]
PLAIN = ["--persona", "rookie", "--final-stt", "", "--endpoint", "silence", "--dtln", "", "--face", "none"]
VENDOR = ["--io", "vendor", "--persona", "rookie"]


def utterances():
    def utt(t):
        return types.SimpleNamespace(audio=types.SimpleNamespace(seconds=1.5, _label="utt-audio"), t_begin=t, t_end=t + 1.5)
    return [utt(10.0), utt(20.0)]


# name -> (argv, what to set on the world first); <tmp> in an argv is the test's tmp dir
CASES = {
    "hal warm: two sessions, the second by a parked request, then the hold runs out": (
        [*HAL, "--save-dir", "<tmp>/turns"],
        {"requests": [{"argv": [*HAL[:-4], "--vocab", "desserts", "--greet", "off", "--recheck-slow", "--filler-after", "0",
                                "--scenario", "cleanup"], "log": "<tmp>/next.log", "out": "<tmp>/next.out"}]}),
    "hal warm: started muted, mean beam, every turn re-checked, no face": (
        [*HAL[:-2], "--beam", "mean", "--recheck", "all", "--face", "none", "--hold-file", "<tmp>/hold", "--volume", "30"],
        {"blocked": True}),
    "hal warm: the first session's brain fails": (HAL, {"fail_build_at": 1}),
    "hal warm: the next session's brain fails": (HAL, {"fail_build_at": 2, "requests": [{"argv": HAL}]}),
    "hal warm: whole-utterance stt on the voice board": (
        ["loop", "--io", "hal", "--stt", "parakeet", "--front", "board", "--endpoint", "smart", "--persona", "rookie",
         "--final-stt", "whisper", "--brain", "llm"], {}),
    "hal listen: no session hold, no speaker": (["listen", "--io", "hal", "--stt", "nemotron", *PLAIN], {}),
    "hal listen: the default persona has no profile": (
        ["listen", "--stt", "parakeet", "--final-stt", "parakeet", "--endpoint", "smart", "--dtln", "", "--no-fallback"], {}),
    "vendor loop: streaming stt, our segmenter on the raw mics": (["loop", "--stt", "nemotron", "--mic", "raw", *VENDOR], {}),
    "vendor listen: streaming stt, turns saved": (
        ["listen", "--stt", "nemotron", "--save-dir", "<tmp>/t", "--no-fallback", *VENDOR], {}),
    "vendor loop: utterance stt": (["loop", "--stt", "parakeet", "--tts", "kokoro", "--language", "zh", *VENDOR], {}),
    "vendor loop: the qwen3 sidecar voice": (["loop", "--stt", "parakeet", "--tts", "qwen3fast", *VENDOR], {}),
    "vendor listen: utterance stt, turns saved": (
        ["listen", "--stt", "parakeet", "--save-dir", "<tmp>/t", *VENDOR], {"utterances": utterances()}),
    "say on the hal speaker": (["say", "Hello there.", "--persona", "rookie", "--tts", "kokoro"], {}),
    "say with a copy kept, vendor speaker": (
        ["say", "Hello there.", "--out", "<tmp>/say.wav", "--volume", "40", "--no-fallback", *VENDOR], {}),
    "bench with copies kept": (["bench", "--out", "<tmp>/bench", "--face", "none", "--persona", "rookie"], {}),
    "transcribe": (["transcribe", "clip.wav", "--stt", "whisper", "--persona", "rookie"], {}),
    "transcribe, one backend": (["transcribe", "clip.wav", "--stt", "whisper", "--no-fallback"], {}),
    "bench-stt": (["bench-stt", "--persona", "rookie"], {}),
    "an unknown persona": (["loop", "--persona", "nobody"], {}),
    "an unknown scenario": (["loop", "--persona", "rookie", "--scenario", "no_such_scenario"], {}),
}


def run_case(w, name):
    argv, setup = CASES[name]
    fill = lambda v: v.replace("<tmp>", str(w.tmp)) if isinstance(v, str) else v
    for k, v in setup.items():
        if k == "requests":
            v = [{rk: [fill(x) for x in rv] if isinstance(rv, list) else fill(rv) for rk, rv in r.items()} for r in v]
        setattr(w, k, v)
    try:
        end = ["returned", w.lab(R.main([fill(a) for a in argv]))]
    except SystemExit as e:
        end = ["SystemExit", e.code]
    except Exited as e:
        end = ["os._exit", e.args[0]]
    return {"end": end, "trace": w.ev}


def parser_surface():
    """run.py's options: every flag, its choices and its fixed defaults (the model defaults are configs/models.yaml's)."""
    from_models = {"stt", "stt_fallback", "endpoint", "llm_model", "final_stt", "dtln", "tts", "decider_url", "llm_url", "agc"}
    return sorted([a.dest, list(a.option_strings), list(a.choices) if a.choices else None, a.nargs,
                   getattr(a.type, "__name__", None), None if a.dest in from_models else a.default]
                  for a in R.build_parser()._actions)


def golden():
    return json.loads(GOLDEN.read_text())


def dump(cases) -> str:
    """The trace file: one call (or one option) per line, so a re-take reads as a diff of calls."""
    out = []
    for key in sorted(cases):
        v = cases[key]
        rows = v if isinstance(v, list) else v["trace"]
        head = {} if isinstance(v, list) else {k: x for k, x in sorted(v.items()) if k != "trace"}
        body = ",\n".join("  " + json.dumps(r, sort_keys=True) for r in rows)
        out.append(f" {json.dumps(key)}: " + (f"[\n{body}\n ]" if isinstance(v, list) else
                                              f"{json.dumps(head, sort_keys=True)[:-1]}, \"trace\": [\n{body}\n ]}}"))
    return "{\n" + ",\n".join(out) + "\n}\n"


WRITE = os.environ.get("ROPLAY_VOICE_RUN_TRACE") == "write"


def check(key, got):
    got = json.loads(json.dumps(got))  # (tuples -> lists, as read back)
    if WRITE:
        have = golden() if GOLDEN.exists() else {}
        have[key] = got
        GOLDEN.write_text(dump(have))
        return
    want = golden()[key]
    if isinstance(got, dict) and got != want:  # the first call that differs says more than the whole diff
        for i, (g, x) in enumerate(zip(got["trace"], want["trace"])):
            assert g == x, f"{key}: call {i} differs"
    assert got == want


@pytest.mark.parametrize("name", list(CASES))
def test_main_makes_the_same_calls_in_the_same_order_as_before_the_split(world, name, capsys):
    got = run_case(world, name)
    got["stdout"] = capsys.readouterr().out
    check(name, got)


def test_the_options_are_the_same_as_before_the_split():
    check("parser", parser_surface())


def test_every_path_is_pinned_and_none_is_stale():
    assert set(golden()) == set(CASES) | {"parser"} | {"brain: " + k for k in BRAINS}


def test_the_parts_of_main_read_the_run_module_s_names_when_called(world, monkeypatch):
    """A name set on the `run` module by a test (or at run time) is the one main()'s parts use: here the brain's
    builder, swapped after import, is what the warm hold's sessions call."""
    seen = []
    build = brain(world)
    monkeypatch.setattr(R, "_build_brain", lambda *a, **kw: (seen.append(a[0].vocab), build(*a, **kw))[1])
    world.requests = [{"argv": [*HAL[:-4], "--vocab", "desserts"]}]
    R.main(list(HAL))
    assert seen == ["drinks", "desserts"]


# -- _build_brain (one session's brain and table job), pinned the same way

def patch_brain(w, mp):
    from roplay import role, skillsets, switch
    from roplay.models import registry as model_registry
    from roplay.orchestrator import decider
    from roplay.rally import live as rally_live
    from roplay.social import session_live
    from roplay.switch import live as switch_live
    from roplay.voice import brain_link, persona_live, table_live

    def opened(label, **attrs):
        def open_(*a, **kw):
            w(f"{label}.open", *a, **kw)
            if w.fail_build_at == label:
                raise RuntimeError(f"the gate is\\n closed for {label}")
            return w.fake(label, [("item_words", ["can"]), ("hear_items", "heard")], brain=w.fake(label + ".brain"), **attrs)
        return staticmethod(open_)

    gestures = {"kind": "cleared", "names": ["wave", "nod"], "why": ""}
    mp.setattr(table_live.TableLive, "open", opened(
        "TableLive", out={"gestures": gestures, "preflight": {"warnings": w.blocked or []}},
        eyes=w.fake("eyes") if w.utterances else None))
    mp.setattr(session_live.SocialLive, "open", opened(
        "SocialLive", gestures=types.SimpleNamespace(kind="none", names=[], why="not cleared"), sight=None, seeing=object()))
    mp.setattr(rally_live.RallyLive, "open", opened("RallyLive", voice=w.fake("rally-voice")))
    mp.setattr(switch, "mode", lambda: w.requests or "off")
    mp.setattr(switch_live, "build_switching", w.fn("build_switching", lambda: (w.fake("sw-respond"), w.fake("sw-table"))))
    mp.setattr(model_registry, "make", lambda kind, **kw: (w("make", kind, **kw), w.fake(
        f"made:{kind}", brain=w.fake("chat.brain", persona="P", tb=types.SimpleNamespace(world="W"))))[1])
    mp.setattr(decider, "PrefetchDecider", w.fn("PrefetchDecider", lambda: w.fake("dec")))
    mp.setattr(skillsets, "for_session", w.fn("skillsets.for_session", lambda: w.fake("skill-set")))
    mp.setattr(brain_link, "BrainVoice", lambda b: (w("BrainVoice", b), w.fake("brain-voice", brain=w.fake(
        "bv.brain", persona="P", tb=types.SimpleNamespace(world="W"))))[1])
    mp.setattr(brain_link, "stub_brain", w.fn("stub_brain", lambda: w.fake("stub-brain")))
    mp.setattr(persona_live, "receipt_face", w.fn("receipt_face", lambda: w.fake("receipt-face")))
    mp.setattr(persona_live, "reply_style", w.fn("reply_style", ("a style", 140)))
    mp.setattr(role, "load_role", w.fn("load_role", lambda: w.fake("role", system_prompt="the role's prompt", role_id="rid")))


@pytest.fixture
def brain_world(monkeypatch, tmp_path):
    w = World(tmp_path)
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path / "data"))
    for k in ("ROPLAY_READY_PLANS", "ROPLAY_OPERATOR_ONLY"):
        monkeypatch.setenv(k, "unset")
    undo = patch_process(w, monkeypatch)
    for name in ("session_models", "_observe", "_record", "_close_on_exit"):
        monkeypatch.setattr(R, name, w.fn(name, "<its return>"))
    monkeypatch.setattr(R, "eyes_check", w.fn("eyes_check", lambda: w.endpoint))
    monkeypatch.setattr(R, "compose_system", w.fn("compose_system", "SYSTEM"))
    monkeypatch.setattr(R, "MOOD_STYLE", " +MOOD")
    monkeypatch.setattr(R, "DECIDER_TIMEOUT_S", 7.5)  # (set on the module after import: read when called)
    (tmp_path / "prompt.txt").write_text("  an edited persona prompt \n")
    yield w, monkeypatch
    undo()


TOOLS = ["loop", "--brain", "tools", "--persona", "rookie", "--decider-url", "http://decider"]
# name -> (argv, _build_brain's prof / face / ending given?, what to set on the world first: `utterances` = the table
# has eyes, `endpoint` = why they can't look, `blocked` = the preflight's warnings, `requests` = the switch mode,
# `fail_build_at` = whose open fails)
BRAINS = {
    "echo": (["loop"], "pfe", {}),
    "cleanup on the twin, both arms, ready plans, operator speed": (
        [*TOOLS, "--scenario", "cleanup", "--arms", "both", "--ready-plans", "on", "--speed", "operator", "--skill-set", "{}"],
        "pfe", {"blocked": ["w1", "w2"]}),
    "cleanup on the real arm, eyes fine, the caller adds the close": (
        [*TOOLS, "--scenario", "cleanup", "--arm", "real", "--ready-plans", "off"], "", {"utterances": [1]}),
    "cleanup, the eyes can't look": (
        [*TOOLS, "--scenario", "cleanup", "--eyes", "twin"], "pfe", {"utterances": [1], "endpoint": "no camera"}),
    "cleanup, the arm doesn't start": ([*TOOLS, "--scenario", "cleanup"], "pfe", {"fail_build_at": "TableLive"}),
    "social": ([*TOOLS, "--scenario", "social", "--speed", "operator", "--arm", "real"], "pfe", {}),
    "social, the arm doesn't start": ([*TOOLS, "--scenario", "social"], "p", {"fail_build_at": "SocialLive"}),
    "ping pong": ([*TOOLS, "--scenario", "ping_pong"], "pe", {}),
    "ping pong, the arm doesn't start": ([*TOOLS, "--scenario", "ping_pong"], "pfe", {"fail_build_at": "RallyLive"}),
    "tools on the stand-in brain": ([*TOOLS, "--scenario", "fast_food"], "pf", {}),
    "tools on the stand-in brain, no profile, no face": ([*TOOLS], "", {}),
    "tools, the scenario switch on": ([*TOOLS, "--scenario", "cleanup"], "pfe", {"requests": "auto"}),
    "llm": (["loop", "--brain", "llm", "--persona", "rookie", "--llm-url", "http://llm", "--llm-model", "m"], "pf", {}),
    "llm, an edited persona prompt, no profile": (
        ["loop", "--brain", "llm", "--persona-prompt", "<tmp>/prompt.txt", "--scenario", "cleanup"], "", {}),
}


@pytest.mark.parametrize("name", list(BRAINS))
def test_build_brain_makes_the_same_calls_in_the_same_order_as_before_its_split(brain_world, name):
    from roplay.scenario import resolve

    w, mp = brain_world
    argv, given, setup = BRAINS[name]
    for k, v in setup.items():
        setattr(w, k, v)
    patch_brain(w, mp)
    args = R.build_parser().parse_args([a.replace("<tmp>", str(w.tmp)) for a in argv])
    args.scenario = args.role = resolve(args.scenario, args.role)
    prof = types.SimpleNamespace(_label="prof", character=types.SimpleNamespace(prompt="the profile's prompt"))
    got = {}
    try:
        respond, table = R._build_brain(R.anchor_file_opts(args), prof if "p" in given else None,
                                        Face(w) if "f" in given else None, w.fake("ending") if "e" in given else None)
        got["end"] = ["returned", w.lab(respond), w.lab(table)]
        got["set"] = {"job_items": w.lab(getattr(respond, "job_items", None)), "hear_as": w.lab(getattr(respond, "hear_as", None)),
                      "on_receipt": w.lab(getattr(getattr(respond, "brain", None), "on_receipt", None)),
                      "models": w.lab(getattr(table, "models", None))}
    except SystemExit as e:
        got["end"] = ["SystemExit", e.code]
    got["env"] = [os.environ["ROPLAY_READY_PLANS"], os.environ["ROPLAY_OPERATOR_ONLY"]]
    got["trace"] = w.ev
    check("brain: " + name, got)
