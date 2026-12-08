"""The opening line written by the session's LLM from scenario x persona (roplay.voice.greeting): good,
bad, slow and failing LLMs, the cache and its key, the fallback order, and the greeting reaching the
echo checks' speaker memory."""

from __future__ import annotations

import random
import time
from types import SimpleNamespace

import numpy as np
import pytest

from roplay.persona import load_persona
from roplay.scenario import load_all, load_scenario
from roplay.voice import greeting as G
from roplay.voice.types import Audio

GOOD = "What do you want off the table? Spit it out."


@pytest.fixture
def cleanup():
    return load_scenario("cleanup")


@pytest.fixture
def hothead():
    return load_persona("hothead")


class FakeLLM:
    def __init__(self, reply=GOOD, delay=0.0, error=None):
        self.reply, self.delay, self.error, self.calls = reply, delay, error, []

    def __call__(self, messages):
        self.calls.append(messages)
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.reply


def job(sc, p, llm, tmp_path, **kw):
    cache = G.GreetCache(sc.scenario_id, p.persona_id, tmp_path)
    return G.GreetingJob(sc, p, llm, "fake-model", cache=cache, others=load_all().values(),
                         rng=random.Random(0), **kw).start()


def test_prompt_has_the_job_the_character_and_the_rules(cleanup, hothead):
    msgs = G.build_messages(cleanup, hothead)
    text = msgs[-1]["content"]
    assert "Clean up" in text and "bin" in text and cleanup.job.greeting in text  # the job
    assert "short fuse" in text and "What do you want?" in text and "Impatient" in text  # the hothead
    assert "Mention at least one of: job, table, bin" in text and "no emojis" in text


def test_good_line_is_used_and_cached(cleanup, hothead, tmp_path):
    llm = FakeLLM('"What do you want off the table? Spit it out."')  # quotes come off
    assert job(cleanup, hothead, llm, tmp_path).line() == (GOOD, "llm")
    assert len(llm.calls) == 1
    key = G.inputs_key(cleanup, hothead, "fake-model")
    assert G.GreetCache("cleanup", "hothead", tmp_path).lines(key) == [GOOD]


@pytest.mark.parametrize("bad", [
    "",                                                               # empty
    "**What** do you want off the table?",                            # markdown
    "What do you want off the table? \U0001F620",                     # emoji
    "Yeah yeah, the table, the bin, whatever you want, I will put every last thing in it for you now.",  # long
    "Look at the table. Pick one. It goes in the bin.",             # 3 sentences
    "Hi! Welcome in. Want a burger and fries?",                       # another job's things
    "What do you want?",                                              # doesn't invite this job
])
def test_bad_line_falls_back_to_the_scenario_greeting(cleanup, hothead, tmp_path, bad):
    llm = FakeLLM(bad)
    assert job(cleanup, hothead, llm, tmp_path).line() == (cleanup.job.greeting, "scenario")
    assert G.GreetCache("cleanup", "hothead", tmp_path).lines(G.inputs_key(cleanup, hothead, "fake-model")) == []


def test_llm_error_falls_back(cleanup, hothead, tmp_path):
    llm = FakeLLM(error=ConnectionRefusedError("no server"))
    assert job(cleanup, hothead, llm, tmp_path).line() == (cleanup.job.greeting, "scenario")


def test_slow_llm_never_delays_past_the_budget_and_still_fills_the_cache(cleanup, hothead, tmp_path):
    llm = FakeLLM(delay=0.6)
    j = job(cleanup, hothead, llm, tmp_path, budget_s=0.15)
    t0 = time.time()
    assert j.line() == (cleanup.job.greeting, "scenario")
    assert time.time() - t0 < 0.4
    j._done.wait(2)  # the line arrives late: it is kept for the next session
    assert G.GreetCache("cleanup", "hothead", tmp_path).lines(j.key) == [GOOD]


def test_budget_counts_from_the_start_not_from_the_greeting(cleanup, hothead, tmp_path):
    j = job(cleanup, hothead, FakeLLM(delay=0.1), tmp_path, budget_s=0.5)
    time.sleep(0.3)  # the models load meanwhile
    assert j.line() == (GOOD, "llm")


def test_full_cache_is_used_without_the_llm(cleanup, hothead, tmp_path):
    key = G.inputs_key(cleanup, hothead, "fake-model")
    c = G.GreetCache("cleanup", "hothead", tmp_path)
    lines = ["Table. What goes in the bin?", "Yeah? Name it and it's in the bin.", "What's coming off the table?"]
    for x in lines:
        c.add(key, x)
    llm = FakeLLM()
    picked = {job(cleanup, hothead, llm, tmp_path).line() for _ in range(5)}
    assert llm.calls == [] and all(s == "cache" and t in lines for t, s in picked)
    assert len(c.lines(key)) == G.VARIANTS


def test_cache_fills_to_variants_then_stops_asking(cleanup, hothead, tmp_path):
    replies = iter([GOOD, "Yeah? What goes in the bin?", "Fine. What's coming off the table?", "never asked"])
    llm = FakeLLM()
    for _ in range(4):
        llm.reply = next(replies)
        job(cleanup, hothead, llm, tmp_path).line()
    assert len(llm.calls) == G.VARIANTS


def test_part_cache_covers_a_failing_llm(cleanup, hothead, tmp_path):
    G.GreetCache("cleanup", "hothead", tmp_path).add(G.inputs_key(cleanup, hothead, "fake-model"), GOOD)
    assert job(cleanup, hothead, FakeLLM("**bad**"), tmp_path).line() == (GOOD, "cache")


def test_changed_inputs_start_a_new_cache(cleanup, hothead, tmp_path):
    job(cleanup, hothead, FakeLLM(), tmp_path).line()
    k0 = G.inputs_key(cleanup, hothead, "fake-model")
    edited = load_persona("hothead", {"character": {"prompt": "You are calm and polite."}})
    assert G.inputs_key(cleanup, edited, "fake-model") != k0
    assert G.inputs_key(cleanup, hothead, "other-model") != k0
    sc2 = cleanup.model_copy(update={"summary": "Something else."})
    assert G.inputs_key(sc2, hothead, "fake-model") != k0
    llm = FakeLLM("Calm down. What goes in the bin?")
    assert job(cleanup, edited, llm, tmp_path).line() == ("Calm down. What goes in the bin?", "llm")
    assert len(llm.calls) == 1  # the old persona's line was not reused
    assert G.GreetCache("cleanup", "hothead", tmp_path).lines(k0) == []  # replaced by the new set


def test_fallback_order_scenario_then_persona_then_off(cleanup, hothead, tmp_path):
    assert job(cleanup, hothead, None, tmp_path).line() == (cleanup.job.greeting, "scenario")  # no LLM (echo)
    bare = cleanup.model_copy(update={"job": cleanup.job.model_copy(update={"greeting": ""})})
    text, src = job(bare, hothead, FakeLLM(error=TimeoutError()), tmp_path).line()
    assert src == "persona" and text in hothead.character.lines["greet"]
    quiet = load_persona("hothead", {"behaviour": {"greets_first": False}})
    llm = FakeLLM()
    assert job(cleanup, quiet, llm, tmp_path).line() == ("", "off") and llm.calls == []
    assert job(cleanup, quiet, llm, tmp_path, always=True).line() == (GOOD, "llm")


def test_scenario_words_and_the_other_jobs():
    sc = load_all()
    assert G.job_words(sc["default"]) == [] and not G.must_mention(sc["default"])  # chat only: anything fits
    assert {"burger", "fry", "order"} <= G.foreign_words(sc["cleanup"], sc.values())
    assert "table" not in G.foreign_words(sc["cleanup"], sc.values())  # its own, though ping pong has one too
    for s in sc.values():  # every scenario's own greeting passes its own check
        assert G.check(G.clean(s.job.greeting), s, G.foreign_words(s, sc.values())) is None, s.scenario_id


def test_clean():
    assert G.clean("<think>hm</think>\nRobot: “What’s on the table?”\nextra") == "What's on the table?"
    assert G.clean("  ...hey.   What goes in the bin.  ") == "...hey. What goes in the bin."


def test_session_llm_follows_the_brain():
    chat, mid = G.session_llm("tools", "http://robot:18090/v1/chat/completions")
    assert chat is not None and "robot:18090" in mid
    assert G.session_llm("echo") == (None, "")


def test_openai_chat_sends_the_candidates_extra(monkeypatch):
    seen = {}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"choices": [{"message": {"content": "Hi."}}]}'

    def urlopen(req, timeout):
        import json
        seen["body"], seen["timeout"] = json.loads(req.data), timeout
        return R()

    monkeypatch.setattr(G.urllib.request, "urlopen", urlopen)
    chat = G.openai_chat("http://x/v1/chat/completions", "local", {"cache_prompt": None, "k": 1})
    assert chat([{"role": "user", "content": "hi"}]) == "Hi."
    assert seen["body"]["k"] == 1 and "cache_prompt" not in seen["body"] and seen["timeout"] == G.BUDGET_S


class _TTS:
    def stream(self, text, voice):
        for _ in range(3):
            yield Audio(np.zeros(1600, np.float32), 16000)  # 0.1 s each


class _Out:
    def __init__(self):
        self.played = 0

    def play(self, chunk):
        self.played += 1

    def wait(self):
        pass


def test_greeting_reaches_the_speaker_memory_and_the_brain(cleanup, hothead, tmp_path, caplog):
    from roplay.runtime.g2.voice.run import greet
    from roplay.voice.loop import Interrupt, own_words

    interrupt, greeted = Interrupt(), []
    respond = SimpleNamespace(greeted=greeted.append)
    args = SimpleNamespace(greet="auto", role="cleanup", scenario="cleanup")
    j = job(cleanup, hothead, FakeLLM(), tmp_path)
    t0 = time.time()
    with caplog.at_level("INFO", logger="roplay.voice"):
        greet(args, hothead, respond, _TTS(), _Out(), None, None, j, interrupt.memory)
    assert greeted == [GOOD]
    assert f"[voice] greet   {GOOD!r} (source=llm)" in caplog.text
    heard = interrupt.recent(t0, time.time() + 0.5)
    assert heard == GOOD and own_words("off the table spit it out", heard)  # its echo is the robot's own words


def test_resume_line_reaches_the_speaker_memory():
    from roplay.voice.loop import Interrupt, speak

    interrupt = Interrupt()
    t0 = time.time()
    speak("I'm back. Where were we?", _TTS(), _Out(), None, wait=False, memory=interrupt.memory)
    assert interrupt.recent(t0, time.time()) == "I'm back. Where were we?"


def test_voicelog_reads_the_greeting():
    from roplay.runtime.g2.console.voicelog import parse

    d = parse("2026-12-08 10:00:00,123 [voice] greet   \"What's on the table? Error-free.\" (source=llm)")
    assert d["ev"] == {"k": "greet", "text": "What's on the table? Error-free.", "source": "llm"}
    assert d["lvl"] == "info"  # the robot's own words, even with "error" in them
    assert parse("2026-12-08 10:00:00,123 [voice] greet   'Hi!'")["ev"]["source"] == ""
    w = parse("2026-12-08 10:00:00,123 [voice] greet   llm gave no line after 3.0 s (URLError): fallback")
    assert w["ev"] is None and w["lvl"] == "warn"


def test_start_greeting_never_raises(hothead, monkeypatch, tmp_path):
    monkeypatch.setenv("ROPLAY_DATA", str(tmp_path))
    j = G.start_greeting("no_such_scenario", hothead, "echo")
    assert j.line()[1] in ("persona", "scenario")
    j = G.start_greeting("cleanup", hothead, "echo")
    assert j.line() == (load_scenario("cleanup").job.greeting, "scenario")
