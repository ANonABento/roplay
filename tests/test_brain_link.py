"""The tool-using Brain as the voice loop's respond (roplay.voice.brain_link)."""

import threading

from roplay.orchestrator.decider import DecisionStream
from roplay.voice.brain_link import BrainVoice, stub_brain
from roplay.voice.loop import Interrupt, answer, clauses
from roplay.voice.types import Audio, Transcript, Utterance

import numpy as np


def _call(name, args, index=0):
    return {"choices": [{"delta": {"tool_calls": [{"index": index, "function": {"name": name, "arguments": args}}]}}]}


class Scripted:
    """Streams scripted replies word by word; `gate` (optional) blocks after the first `hold` words."""

    def __init__(self, replies, gate=None, hold=3):
        self.replies, self.gate, self.hold, self.i, self.stop = list(replies), gate, hold, 0, []
        self.closed = []

    def decide(self, messages, tools):
        raise AssertionError("should stream")

    def stream(self, messages, tools, max_sentences=3, soft_chars=160):
        text, call = self.replies[self.i] if self.i < len(self.replies) else ("", None)
        self.i += 1
        gate, hold, closed = self.gate, self.hold, self.closed

        def chunks():
            try:
                for k, w in enumerate(text.split(" ")):
                    if gate is not None and k == hold:
                        gate.wait(5)
                    yield {"choices": [{"delta": {"content": (" " if k else "") + w}}]}
                for k, c in enumerate([call] if isinstance(call, tuple) else call or []):
                    yield _call(*c, index=k)  # a list: several tool calls in one reply
            finally:
                closed.append(True)
        return DecisionStream(chunks(), 0)


def test_speech_from_every_step_reaches_the_voice_with_spaces_kept():
    dec = Scripted([("Fine. One burger.", ("order", '{"items": "burger"}')),
                    ("Getting it.", ("fetch", '{"item": "burger"}')),
                    ("Here, one burger.", None)])
    bv = BrainVoice(stub_brain("fast_food_counter", "hothead", decider=dec))
    pieces = list(bv.stream("A burger please"))
    text = "".join(pieces)
    assert "Fine. One burger." in text and "Getting it." in text and "Here, one burger." in text
    assert "Fine. One burger. Getting it. Here, one burger." == " ".join(text.split())
    assert "  " not in text
    assert bv.last_turn.calls[:2] == ["order(items=burger)", "fetch(item=burger)"]


def test_an_llm_that_goes_quiet_past_its_timeout_gets_a_spoken_retry_line():
    """12-11: a decider timeout (60 s then; 15 s now: run.DECIDER_TIMEOUT_S) failed the turn in silence."""
    import socket
    import urllib.error

    from roplay.voice import brain_link as bl

    class Quiet(Scripted):
        def stream(self, messages, tools, max_sentences=3, soft_chars=160):
            raise urllib.error.URLError(socket.timeout("timed out"))

    bv = BrainVoice(stub_brain("fast_food_counter", "hothead", decider=Quiet([])))
    assert "".join(bv.stream("A burger please")).strip() == bl.TIMEOUT_LINE

    class Broken(Scripted):
        def stream(self, messages, tools, max_sentences=3, soft_chars=160):
            raise ValueError("bad reply")

    bv = BrainVoice(stub_brain("fast_food_counter", "hothead", decider=Broken([])))
    assert "".join(bv.stream("A burger please")).strip() == ""  # any other failure: as before
    from roplay.runtime.g2.voice import run

    assert run.DECIDER_TIMEOUT_S <= 20


def test_first_words_go_out_before_any_punctuation():
    gate = threading.Event()
    dec = Scripted([("Alright one large soda coming right up.", None)], gate=gate, hold=3)
    bv = BrainVoice(stub_brain("fast_food_counter", "hothead", decider=dec))
    got = []
    for piece in clauses(bv.stream("soda")):
        got.append(piece)
        if len(got) == 1:
            assert not gate.is_set()  # spoken while the model is still writing, no comma yet
            gate.set()
    assert got[0].split()[:2] == ["Alright", "one"] and " ".join(got).endswith("coming right up.")


def test_barge_in_stops_the_reply_and_its_tool_and_history_keeps_what_was_heard():
    gate = threading.Event()
    dec = Scripted([("Fine. One burger and fries for you.", ("order", '{"items": "burger, fries"}'))],
                   gate=gate, hold=3)
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)
    bv = BrainVoice(brain)
    s = bv.stream("burger and fries")
    first = next(s)
    s.close()  # what answer() does when the customer cuts in
    gate.set()
    bv._worker.join(5)
    bv.interrupted(first.strip())
    assert brain.tb.world.order.items == []  # the order tool never ran
    last = [m for m in brain.msgs if m["role"] == "assistant"][-1]
    assert last["content"].startswith(first.strip()) and last["content"].endswith("—")
    assert "tool_calls" not in last
    # the next turn works and starts from a clean slate
    dec.replies.append(("Okay, just fries.", ("order", '{"items": "fries"}')))
    dec.gate = None
    assert "just fries" in "".join(bv.stream("just fries"))


class _Tts:
    def stream(self, text, voice):
        yield Audio(np.zeros(240, np.float32), 24000)


class _Out:
    def __init__(self):
        self.n = 0

    def play(self, a):
        self.n += 1

    def wait(self):
        pass


def test_answer_speaks_the_brains_turn():
    dec = Scripted([("Fine. One burger.", ("order", '{"items": "burger"}')), ("", None)])
    bv = BrainVoice(stub_brain("fast_food_counter", "hothead", decider=dec))
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000))
    out = _Out()
    reply = answer(utt, Transcript("A burger"), bv, _Tts(), out, voice=None, interrupt=Interrupt())
    assert reply == "Fine. One burger." and out.n >= 1
    assert bv.last_turn.calls[0] == "order(items=burger)"


class _Inner(Scripted):
    """A streaming decider with open_chunks, counting requests (what PrefetchDecider wraps)."""

    def __init__(self, replies):
        super().__init__(replies)
        self.opened = []

    def open_chunks(self, messages, tools):
        self.opened.append(messages[-1]["content"])
        ds = self.stream(messages, tools)
        return iter(ds.chunks), (lambda: None)


def _prefetching(replies):
    from roplay.orchestrator.decider import PrefetchDecider

    inner = _Inner(replies)
    dec = PrefetchDecider(inner)
    return inner, dec, BrainVoice(stub_brain("fast_food_counter", "hothead", decider=dec))


def test_prefetch_on_the_peek_is_taken_over_when_the_final_has_the_same_words():
    inner, dec, bv = _prefetching([("Fine. One burger.", ("order", '{"items": "burger"}')), ("", None)])
    bv.prepare("a burger please")
    import time
    time.sleep(0.05)
    text = "".join(bv.stream("A burger, please."))  # same words, punctuation differs
    assert "One burger." in text and dec.hits == 1 and dec.misses == 0
    assert len(inner.opened) == 1  # the first step was sent once (prefetched), later steps as usual
    assert bv.last_turn.calls == ["order(items=burger)"] and "a burger please" in inner.opened[0]


def test_prefetch_is_dropped_when_the_final_differs_and_nothing_was_done():
    inner, dec, bv = _prefetching([("Fine. One burger.", ("order", '{"items": "burger"}')),
                                   ("Fine. Burger and fries.", ("order", '{"items": "burger, fries"}')), ("", None)])
    bv.prepare("a burger")
    import time
    time.sleep(0.05)
    assert bv.brain.tb.world.order.items == []  # a guess never acts
    text = "".join(bv.stream("a burger and fries"))
    assert dec.misses == 1 and dec.hits == 0 and "Burger and fries." in text
    assert "a burger and fries" in bv.brain.msgs[0]["content"] and len(bv.brain.msgs) >= 2


def test_the_prefetched_decision_hands_its_item_to_the_sessions_prelook_and_is_still_taken_over():
    import threading

    from roplay.orchestrator.decider import Decision
    from roplay.voice.brain_link import intent_item

    inner, dec, bv = _prefetching([("Fine. One burger.", ("order", '{"items": "burger and fries"}')), ("", None)])
    got, done = [], threading.Event()
    bv.brain.prelook = lambda item: (got.append(item), done.set())
    bv.prepare("a burger and fries")
    assert done.wait(5) and got == ["burger"]  # the first item named, before the turn is final
    assert bv.brain.tb.world.order.items == []  # still nothing done: a peek is not a take-over
    text = "".join(bv.stream("A burger and fries."))
    assert "One burger." in text and dec.hits == 1 and len(inner.opened) == 1
    assert intent_item(Decision("", "fetch", {"item": "the white cube"})) == "the white cube"
    assert intent_item(Decision("", "order", {"items": "none"})) is None
    assert intent_item(Decision("", "act", {"clip": "nod"})) is None and intent_item(None) is None


def _late_peek(dec):
    """The prefetched decision comes back only after the turn's final transcript (12-15 robot logs: every fast turn)."""
    import threading

    gate, real_peek = threading.Event(), dec.peek

    def peek(timeout_s=3.0):
        d = real_peek(timeout_s)
        gate.wait(5)
        return d

    dec.peek = peek
    return gate


def test_prelook_still_starts_when_the_turn_took_the_prefetch_over_before_its_decision_was_read():
    import threading

    inner, dec, bv = _prefetching([("The can, okay?", ("order", '{"items": "can"}')), ("", None)])
    gate = _late_peek(dec)
    got, done = [], threading.Event()
    bv.brain.prelook = lambda item: (got.append(item), done.set())
    bv.prepare("yes put the can")
    text = "".join(bv.stream("Yes, put the can."))  # the same words: taken over before the watch read the decision
    gate.set()
    assert "The can, okay?" in text and dec.hits == 1
    assert done.wait(5) and got == ["can"]  # the look still starts while the read-back is said and answered


def test_no_late_prelook_when_the_final_words_differ_or_a_new_turn_is_prepared():
    import threading

    inner, dec, bv = _prefetching([("The can, okay?", ("order", '{"items": "can"}')),
                                   ("The cup, okay?", ("order", '{"items": "cup"}')), ("", None)])
    gate = _late_peek(dec)
    got = []
    bv.brain.prelook = got.append
    bv.prepare("put the can")
    "".join(bv.stream("put the cup"))  # other words: the prefetch was dropped
    gate.set()
    threading.Event().wait(0.2)
    assert got == []


def test_no_prelook_while_blocked():
    import threading

    inner, dec, bv = _prefetching([("Fine.", ("order", '{"items": "burger"}')), ("", None)])
    got = []
    bv.brain.prelook = got.append
    bv.blocked = lambda: "system PAUSE"
    bv.prepare("a burger")  # blocked: not even prefetched
    assert dec._pending is None
    bv.blocked = lambda: None
    assert dec.peek(0.01) is None  # nothing prefetched
    ev = threading.Event()
    bv.brain.prelook = lambda item: (got.append(item), ev.set())
    bv.prepare("a burger")
    assert ev.wait(5) and got == ["burger"]


def test_listener_peek_finishes_a_copy_once_per_silence_and_the_real_final_still_runs():
    import time

    from roplay.voice.streaming import StreamingListener

    class Sess:
        def __init__(self, words=None):
            self.words = list(words or [])
            self.finished = False

        def feed(self, a):
            self.words.append(f"w{len(self.words)}")
            return " ".join(self.words[:-1])  # the live partial trails by one word (lookahead)

        def fork(self):
            return Sess(self.words)

        def finish(self, language=None):
            self.finished = True
            return Transcript(" ".join(self.words), language, "fake")

    made = []

    class Stt:
        def session(self):
            made.append(Sess())
            return made[-1]

    peeks = []
    lst = StreamingListener(Stt(), on_peek=peeks.append)
    chunk = Audio(np.zeros(160, np.float32), 16000)
    lst("begin")
    lst("audio", chunk)
    lst("audio", chunk)
    lst.peek()
    lst.peek()  # a re-check with nothing new said: no second peek
    utt = Utterance(Audio(np.zeros(320, np.float32), 16000))
    lst("end", utt)
    u, tr = next(lst.turns())
    time.sleep(0.1)
    assert peeks == ["w0 w1"]  # the copy has the last word the partial ("w0") didn't
    assert tr.text == "w0 w1" and made[0].finished  # the real session was finished as usual


class _SlowRespond:
    def __init__(self, delay, reply="Okay, one burger."):
        self.delay, self.reply = delay, reply

    def stream(self, text):
        import time
        time.sleep(self.delay)
        yield self.reply


class _RecTts:
    def __init__(self):
        self.said = []

    def stream(self, text, voice):
        self.said.append(text)
        yield Audio(np.zeros(2400, np.float32), 24000)


def test_filler_plays_only_when_the_reply_is_late_and_first():
    import time

    from roplay.voice.loop import filler_picker

    for delay, want in ((0.3, ["Mm-hm.", "Okay, one burger."]), (0.0, ["Okay, one burger."])):
        tts, out = _RecTts(), _Out()
        utt = Utterance(Audio(np.zeros(1600, np.float32), 16000), t_end=time.time())
        reply = answer(utt, Transcript("burger"), _SlowRespond(delay), tts, out, None, interrupt=Interrupt(),
                       filler=filler_picker(["Mm-hm."]), filler_after_s=0.1, filler_wait_s=0.1)
        time.sleep(0.15)  # a cancelled timer must not fire late
        assert tts.said == want and reply == "Okay, one burger."


def test_no_filler_once_the_words_exist_even_if_their_audio_is_slow():
    """12-02: the brain's words were ready in 6 ms and "One sec!" played anyway, because the filler
    waited for reply *audio*; the reply then queued behind it."""
    import time

    from roplay.voice.loop import filler_picker

    class SlowTts(_RecTts):
        def stream(self, text, voice):
            time.sleep(0.3)  # an uncached first piece
            yield from super().stream(text, voice)

    tts = SlowTts()
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000), t_end=time.time())
    answer(utt, Transcript("burger"), _SlowRespond(0.0), tts, _Out(), None, interrupt=Interrupt(),
           filler=filler_picker(["Mm-hm."]), filler_after_s=0.1, filler_wait_s=0.1)
    time.sleep(0.15)
    assert tts.said == ["Okay, one burger."]


def test_a_slow_transcript_alone_does_not_trigger_the_filler():
    """The recheck took 1.1-1.6 s on most turns: the timer, counted from the end of speech, was
    overdue before the brain had started. The brain now gets ``filler_wait_s`` of its own."""
    import time

    from roplay.voice.loop import filler_picker

    tts = _RecTts()
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000), t_end=time.time() - 1.2)  # STT took 1.2 s
    answer(utt, Transcript("burger"), _SlowRespond(0.1), tts, _Out(), None, interrupt=Interrupt(),
           filler=filler_picker(["Mm-hm."]), filler_after_s=0.8, filler_wait_s=0.3)
    time.sleep(0.35)
    assert tts.said == ["Okay, one burger."]


def test_after_a_filler_the_reply_drops_its_leading_interjection():
    import time

    from roplay.voice.loop import filler_picker

    tts = _RecTts()
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000), t_end=time.time())
    reply = answer(utt, Transcript("no cheese"), _SlowRespond(0.3, "Oh! I'm so sorry, no cheese then."), tts, _Out(),
                   None, interrupt=Interrupt(), filler=filler_picker(["Mm-hm."]), filler_after_s=0.1, filler_wait_s=0.1)
    assert tts.said == ["Mm-hm.", "I'm so sorry,", "no cheese then."] and reply == "I'm so sorry, no cheese then."


def test_filler_picker_rotates_and_only_offers_ready_lines():
    from roplay.voice.loop import filler_picker

    pick = filler_picker(["A.", "B.", "C."], ready=lambda t: t != "C.", min_gap_s=0)
    got = [pick() for _ in range(4)]
    assert "C." not in got and all(a != b for a, b in zip(got, got[1:]))
    assert filler_picker(["A."], ready=lambda t: False)() is None
    pick = filler_picker(["A.", "B.", "C.", "D."], min_gap_s=0)
    got = [pick() for _ in range(8)]
    assert all(len({a, b, c}) == 3 for a, b, c in zip(got, got[1:], got[2:]))  # none of the last two again


def test_filler_picker_is_rare_not_a_tic():
    from roplay.voice.loop import filler_picker

    t = [0.0]
    pick = filler_picker(["A.", "B."], min_gap_s=15, clock=lambda: t[0])
    assert pick() == "B."
    t[0] = 10.0
    assert pick() is None  # the turn after: the face's "thinking" covers it
    t[0] = 16.0
    assert pick() == "A."


def test_a_lone_interjection_is_never_a_piece_of_its_own():
    from roplay.voice.loop import clauses, drop_interjection, interjection_only

    toks = ["Oh", "!", " I'm so", " sorry,", " I'll get", " a burger", " with no cheese.", " Here."]
    assert list(clauses(iter(toks))) == ["Oh! I'm so sorry,", "I'll get a burger with no cheese.", "Here."]
    assert list(clauses(iter(["Hello!", " How can I help?"]))) == ["Hello!", "How can I help?"]  # a word, not a sound
    assert list(clauses(iter(["Oh!"]))) == ["Oh!"]
    assert interjection_only("Oh, hmm...") and not interjection_only("Oh no") and not interjection_only("")
    assert drop_interjection("Oh! I'm so sorry.") == "I'm so sorry."
    assert drop_interjection("Hmm... let me see") == "Let me see"
    assert drop_interjection("Oh!") == "Oh!"  # nothing left: keep it
    assert drop_interjection("Well-done burger, coming up.") == "Well-done burger, coming up."
    assert drop_interjection("Ohio is far.") == "Ohio is far."
    assert drop_interjection("Oh no, sorry.") == "Oh no, sorry."
    assert drop_interjection("Sure! One burger.") == "Sure! One burger."


def test_gemma_call_syntax_without_its_opening_tag_is_never_spoken():
    from roplay.orchestrator.decider import spoken_part

    leak = 'Coming right up! call:fetch{item:<|"|>burger<|"|>}<tool_call|><|tool_response>'  # 12-02 capture
    assert spoken_part(leak, final=True) == "Coming right up! "
    assert spoken_part('call:fetch{item:<|"|>burger<|"|>}<tool_call|>', final=True) == ""
    assert spoken_part("I'll call: no, wait.", final=True) == "I'll call: no, wait."  # words, not a call


def test_a_line_already_said_this_turn_is_not_said_again():
    dec = Scripted([("You're very welcome! Have a wonderful day!", ("act", '{"clip": "small_nod"}')),
                    ("You're very welcome! Have a wonderful day!", None)])  # what Gemma did (12-02)
    bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec))
    text = " ".join("".join(bv.stream("That's all, thanks!")).split())
    assert text == "You're very welcome! Have a wonderful day!"
    # a later step that only starts the same way is still said, whole
    dec2 = Scripted([("Here you go.", ("recall", '{"item": "burger"}')), ("Here you go, and enjoy!", None)])
    bv2 = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec2))
    assert " ".join("".join(bv2.stream("thanks")).split()) == "Here you go. Here you go, and enjoy!"


def test_the_robot_log_12_08_says_one_answer_per_line():
    """12-08 robot (rookie, Gemma, --brain tools): each reply came with `act` call(s); the act's receipt got
    another round and its padding was spoken too ("... I'm sorry! I'm just waiting for your instructions.")."""
    pad = ("I'm sorry! I'm just waiting for your instructions.", ("act", '{"clip": "small_nod"}'))
    for heard, first in (
            ("Could I get a glass of milk?", ("I'm sorry, I can't do that.", ("act", '{"clip": "attentive_idle"}'))),
            ("Can you get me? I can also.", ("I'm sorry, I didn't quite understand that.",
                                             [("act", '{"clip": "attentive_idle"}'), ("act", '{"clip": "small_nod"}')]))):
        dec = Scripted([first, pad])
        bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec))
        text = " ".join("".join(bv.stream(heard)).split())
        assert text == first[0] and dec.i == 1, heard
        n = 1 if isinstance(first[1], tuple) else len(first[1])
        assert bv.last_turn.calls[:1] == ["act(clip=attentive_idle)"] and len(bv.last_turn.calls) == n
    # a clip and a real call in one reply: the real one still runs and gets its follow-up round
    dec = Scripted([("A burger, coming up.", [("act", '{"clip": "small_nod"}'), ("order", '{"items": "burger"}')]),
                    ("", ("fetch", '{"item": "burger"}')), ("", ("hand_over", "{}")), ("Enjoy!", None)])
    bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec))
    text = " ".join("".join(bv.stream("A burger please")).split())
    assert text == "A burger, coming up. Enjoy!"
    assert bv.last_turn.calls == ["act(clip=small_nod)", "order(items=burger)", "fetch(item=burger)", "hand_over()"]


def test_stray_backtick_fragments_are_not_read_out():
    from roplay.voice.loop import speakable

    assert speakable("We have burgers, fries, and soda!\n\n`a") == "We have burgers, fries, and soda!"
    assert speakable("Use `act` now") == "Use now"


def test_gemma_leaks_seen_at_the_table_are_never_spoken():
    """Table job bench 2026-12-01 (burnout): a bare 'thought' line, a backticked brace call and a
    call cut off at the end were all in what would be spoken."""
    from roplay.orchestrator.decider import parse_message, spoken_part

    tools = ["act", "order", "fetch"]
    d = parse_message({"content": "Fine.\n\n`act{clip: 'slouched_idle'}`"}, tools)
    assert (d.say, d.tool, d.args) == ("Fine.", "act", {"clip": "slouched_idle"})
    assert parse_message({"content": "I don't see a banana.\n\nthought"}, tools).say == "I don't see a banana."
    assert parse_message({"content": "Fine.\n\n`act"}, tools).say == "Fine."
    assert parse_message({"content": "Ok.\norder(items='can')"}, tools).args == {"items": "can"}
    assert parse_message({"content": "I thought so too."}, tools).say == "I thought so too."
    assert spoken_part("Fine.\n\n`act{clip: 'x'}`", final=True).strip() == "Fine."
    assert parse_message({"content": "I don't see a banana.\n<eos>"}, tools).say == "I don't see a banana."


def test_a_barge_in_during_a_long_tool_cuts_the_turn_at_once_and_the_next_turn_is_answered():
    """12-04 robot day (table_live, twin arm): 'Put the can in the bin.' -> the brain spoke, then ran
    fetch (the twin took 20+ s). 'Wait, not that one.' cut in during the fetch, but the voice
    thread sat waiting for the brain's next piece until the tool ended, so the barge-in neither
    cancelled the brain nor held the arm, and the turn was answered 23 s late, on the next speech.
    Now: the wait checks the barge-in, the brain is cancelled, the arm holds (LiveReflex sees the
    cancel even though the trip came while nothing moved), and the next turn is answered at once."""
    import logging
    import time

    from roplay.storage.schemas import Receipt
    from roplay.voice.table_live import LiveReflex

    dec = Scripted([("Putting the can in the bin.", ("fetch", '{"item": "burger"}')),
                    ("Okay, leaving it there.", None)])
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)
    reflex = LiveReflex()
    reflex.cancelled = brain.cancel.is_set  # as TableLive wires it
    started, ended = threading.Event(), {}

    def slow_fetch(name, args=None):  # the twin's fetch: planning, then a long move; holds on the reflex
        started.set()
        time.sleep(0.8)  # planning: no control ticks, so the barge-in's trip (at 0.3 s) is old news by now
        t0 = time.monotonic()
        while time.monotonic() - t0 < 20.0:
            if (why := reflex(time.monotonic())) is not None:
                ended["held"] = time.monotonic()
                return Receipt(tool=name, args=dict(args or {}), status="stopped", say=f"Stopped ({why}).")
            time.sleep(0.02)
        ended["done"] = time.monotonic()
        return Receipt(tool=name, args=dict(args or {}), status="ok", say="Done.")

    brain.tb.call = slow_fetch
    bv = BrainVoice(brain)
    interrupt = Interrupt()
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000))
    res = {}

    def turn1():
        res["r1"] = answer(utt, Transcript("Put the can in the bin."), bv, _Tts(), _Out(), voice=None,
                           interrupt=interrupt)
        res["t1"] = time.monotonic()

    th = threading.Thread(target=turn1, daemon=True)
    logs = []
    h = logging.Handler()
    h.emit = lambda rec: logs.append(rec.getMessage())
    lg = logging.getLogger("roplay.voice")
    level = lg.level
    lg.setLevel(logging.INFO)
    lg.addHandler(h)
    try:
        th.start()
        assert started.wait(5), "the fetch never started"
        time.sleep(0.3)  # the arm is busy; then the person cuts in
        reflex.trip("the person started talking")  # the barge-in hold: nothing "moving" yet -> old news
        t_cut = time.monotonic()
        interrupt.fire("customer said 'Wait, not that'")
        th.join(2.0)
        assert not th.is_alive(), "answer() still waiting for the tool after the barge-in"
        assert res["t1"] - t_cut < 1.0
        brain_worker = bv._worker
        brain_worker.join(2.0)
        assert "held" in ended and ended["held"] - t_cut < 1.5  # the fetch held, not ran out its 20 s
        assert brain.cancel.is_set()
        # the console's robot line: a cut reply is still logged as a respond line (after the cut)
        cut = [i for i, m in enumerate(logs) if "barge   cut after" in m]
        said = [i for i, m in enumerate(logs) if m.startswith("[voice] respond") and "Putting the can" in m]
        assert cut and said and said[0] > cut[0]
        t2 = time.monotonic()
        r2 = answer(utt, Transcript("Wait, not that one."), bv, _Tts(), _Out(), voice=None, interrupt=interrupt)
        assert r2 == "Okay, leaving it there." and time.monotonic() - t2 < 1.0
        assert bv.last_turn.calls == []
        assert not brain.cancel.is_set()
    finally:
        lg.removeHandler(h)
        lg.setLevel(level)


class _Capped(Scripted):
    """Like Scripted, but the stream honours the brain's cap (as OpenAIDecider does)."""

    def stream(self, messages, tools, max_sentences=3, soft_chars=160):
        ds = super().stream(messages, tools)
        return DecisionStream(ds.chunks, max_sentences, soft_chars)


def test_the_spoken_line_is_capped_and_its_tool_still_runs():
    """12-04 robot day: the Rookie's reply ran 6 sentences / 12 s, saying the same thing twice."""
    rant = ("Oh! I'm sorry, I can't do that! I can only put things into the bin. I'm so sorry! I'm still "
            "learning! I can only put things from the table into the bin.")
    dec = _Capped([(rant, ("order", '{"items": "burger"}')), ("", None)])
    bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec))
    text = " ".join("".join(bv.stream("A burger")).split())
    assert text == "Oh! I'm sorry, I can't do that! I can only put things into the bin."
    assert bv.last_turn.calls[0] == "order(items=burger)"


def test_a_long_tool_gets_short_progress_lines_and_is_logged(caplog):
    """12-04: after 'Understood!' the twin's fetch ran 80+ s with nothing said and nothing logged."""
    import logging
    import time as _t

    dec = Scripted([("Understood!", ("order", '{"items": "burger"}')), ("All done.", None)])
    brain = stub_brain("fast_food_counter", "rookie", decider=dec)
    inner = brain.tb.call

    def slow(name, args=None):
        _t.sleep(0.9)
        return inner(name, args)

    brain.tb.call = slow
    bv = BrainVoice(brain, progress_after_s=0.2, progress_every_s=0.3)
    brain.persona.character.lines["working"] = ["Still on it!"]
    bv.working = ["Still on it!"]
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        text = "".join(bv.stream("A burger")).strip()
    n = text.count("Still on it!")
    assert text.startswith("Understood!") and text.rstrip().endswith("All done.") and 1 <= n <= 3
    logs = " ".join(r.getMessage() for r in caplog.records)
    assert "order(items=burger) started" in logs and "order(items=burger) done in" in logs


def test_no_progress_line_for_a_quick_tool():
    dec = Scripted([("Fine.", ("order", '{"items": "burger"}')), ("Done.", None)])
    bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec), progress_after_s=0.5)
    assert " ".join("".join(bv.stream("A burger")).split()) == "Fine. Done."


def test_progress_line_starts_its_own_sentence():
    bv = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=Scripted([])), progress_after_s=0,
                    progress_every_s=0)
    bv.working = ["One sec."]
    bv._tool = ("fetch(item=can)", bv.clock() - 5)
    bv._last = "Getting the can"
    assert bv._progress() == ". One sec."
    assert bv._progress() == " One sec."


def _detached_move(replies):
    """A brain whose `fetch` is a long move that holds when the brain's cancel is set, left running
    with no reply attached: the reply was cut (a console PAUSE) and the cancel lifted again (RESUME)."""
    import time

    from roplay.storage.schemas import Receipt

    brain = stub_brain("fast_food_counter", "hothead", decider=Scripted(replies))
    seen = {}
    moving = threading.Event()

    def fetch(name, args=None):
        if name != "fetch":
            return Receipt(tool=name, args=dict(args or {}), status="done", say="Done.")
        moving.set()
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            if brain.cancel.is_set():
                seen["fetch"] = "held"
                return Receipt(tool=name, args=dict(args or {}), status="stopped", say="Stopped: the person cut in.")
            time.sleep(0.01)
        seen["fetch"] = "ran to its end"
        return Receipt(tool=name, args=dict(args or {}), status="done", say="Done.")
    brain.tb.call = fetch
    bv = BrainVoice(brain, join_s=3.0)
    s = bv.stream("put the burger in the bin", stop=lambda: False)
    next(s)
    assert moving.wait(5)
    s.close()  # the PAUSE cut the reply (this sets the cancel) ...
    brain.cancel.clear()  # ... and RESUME lifted it: the move carries on, detached
    assert bv._worker.is_alive() and "fetch" not in seen
    return brain, bv, seen


def test_a_new_turn_stops_a_move_left_running_after_a_resume():
    """Robot path: PAUSE then RESUME mid-move, then "Wait, not that one." The turn used to wait out the
    worker (30 s) and be dropped, with the arm still moving and no cancel set. B5's rule (a stop word, a no,
    a correction or an item named stops a job) holds for a job with no reply attached too."""
    brain, bv, seen = _detached_move([("On it.", ("fetch", '{"item": "burger"}')), ("Which one then?", None)])
    said = "".join(bv.stream("Wait, not that one.", stop=lambda: False))
    assert seen.get("fetch") == "held"
    assert "Which one then?" in said  # and their words reached the brain (the cut turn decided nothing more)
    assert "Wait, not that one." in [m["content"] for m in brain.msgs if m["role"] == "user"][-1]


def test_a_stop_phrase_stops_a_move_left_running_after_a_resume():
    from roplay.voice.loop import run_streaming

    brain, bv, seen = _detached_move([("On it.", ("fetch", '{"item": "burger"}')), ("Fine.", None)])
    utt = Utterance(Audio(np.zeros(16000, np.float32), 16000))
    assert list(run_streaming(iter([(utt, Transcript("Stop."))]), bv, _Tts(), _Out(), None)) == []  # nothing to answer
    bv._worker.join(5)
    assert seen.get("fetch") == "held"
    bv.stop_heard()  # nothing running: nothing happens
    assert not brain.cancel.is_set() or seen["fetch"] == "held"


class _Tts:
    def stream(self, text, voice):
        yield Audio(np.zeros(240, np.float32), 24000)


class _Out:
    def __init__(self):
        self.n = 0

    def play(self, a):
        self.n += 1

    def wait(self):
        pass




def test_chatter_does_not_stop_a_move_left_running_after_a_resume():
    """B5 (12-08 decision, audit VO-02): bystanders talking next to the robot never stop a job -- with no
    reply attached either. The turn waits for the job, as it did."""
    brain, bv, seen = _detached_move([("On it.", ("fetch", '{"item": "burger"}')), ("Sure.", None)])
    bv.join_s = 0.3
    "".join(bv.stream("Did you see that game last night?", stop=lambda: False))
    assert not brain.cancel.is_set() and "fetch" not in seen and bv._worker.is_alive()
    assert bv._cut_running("No, the other one.", "a new turn") and brain.cancel.is_set()  # a "no" does
    bv._worker.join(5)
    assert seen.get("fetch") == "held"


def _retrying_fetch(brain, tries=2):
    """A fetch that runs its steps through the toolbox (look, pick) with their progress lines; every pick but the
    last slips (the 12-15 robot log: the can's fetch, 4 minutes in one turn)."""
    from roplay.storage.schemas import Receipt

    tb = brain.tb
    picks = []

    def call(name, args=None):
        a = {k: str(v) for k, v in dict(args or {}).items()}
        if name == "fetch":
            for _ in range(tries):
                tb.call("look", {"place": "table"})  # (through BrainVoice's wrapper, as TableLive's steps go)
                if tb.call("pick", {"item": a.get("item", "")}).status == "done":
                    return Receipt(tool=name, args=a, status="done", say="In the bin.")
            return Receipt(tool=name, args=a, status="failed", say="Gave up.")
        if name == "look":
            brain.progress("Let me take a look.")
            return Receipt(tool=name, args=a, status="done", say="Seen.")
        if name == "pick":
            brain.progress("Practising it first.")
            brain.progress("Here goes.")
            picks.append(1)
            ok = len(picks) >= tries
            return Receipt(tool=name, args=a, status="done" if ok else "failed", say="Held." if ok else "It slipped.")
        return Receipt(tool=name, args=a, status="done", say="Done.")
    tb.call = call


def test_a_jobs_progress_lines_are_each_said_once_when_they_happen_and_the_reply_logs_only_whats_new(caplog):
    """12-15 robot log: during a fetch every tool's `said` was the whole turn so far, the retry's progress lines
    were dropped as 'said already in this reply', and the final reply was logged as the whole 4-minute turn
    ('Let me take a look. ... Here goes. The cube is in the bin.'), which the console showed again as one line."""
    import logging

    dec = Scripted([("", ("fetch", '{"item": "can"}')), ("The can is in the bin.", None)])
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)
    _retrying_fetch(brain)
    bv = BrainVoice(brain)
    tts = _RecTts()
    utt = Utterance(Audio(np.zeros(1600, np.float32), 16000))
    with caplog.at_level(logging.INFO, logger="roplay.voice"):
        reply = answer(utt, Transcript("go on then"), bv, tts, _Out(), voice=None, interrupt=Interrupt())
    # every line spoken once, as it happened -- the second try's lines too
    assert tts.said == ["Let me take a look.", "Practising it first.", "Here goes.",
                        "Let me take a look.", "Practising it first.", "Here goes.", "The can is in the bin."]
    assert reply.endswith("The can is in the bin.")
    logs = [r.getMessage() for r in caplog.records]
    started = [m for m in logs if m.startswith("[voice] tool") and " started" in m]
    # each tool's start logs only what was said since the last tool started
    assert started == ["[voice] tool    fetch(item=can) started", "[voice] tool    look(place=table) started",
                       "[voice] tool    pick(item=can) started; said 'Let me take a look.'",
                       "[voice] tool    look(place=table) started; said 'Practising it first. Here goes.'",
                       "[voice] tool    pick(item=can) started; said 'Let me take a look.'"]
    replies = [m for m in logs if m.startswith("[voice] respond")]
    assert len(replies) == 1 and replies[0].endswith("reply='The can is in the bin.'")  # the outcome only


def test_a_tools_first_line_right_after_the_same_words_is_not_said_twice():
    """The brain says "Let me take a look." and calls the fetch, whose look's own first line is the same: said once.
    A sentence repeated inside one part of the reply is still dropped (12-08)."""
    from roplay.voice.loop import repeat_scope

    dec = Scripted([("Let me take a look.", ("fetch", '{"item": "can"}')), ("Done.", None)])
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)
    _retrying_fetch(brain, tries=1)
    tts = _RecTts()
    answer(Utterance(Audio(np.zeros(1600, np.float32), 16000)), Transcript("go on then"), BrainVoice(brain), tts,
           _Out(), voice=None, interrupt=Interrupt())
    assert tts.said == ["Let me take a look.", "Practising it first.", "Here goes.", "Done."]
    assert repeat_scope(["A b. C d.", "E f."], 1) == ["C d.", "E f."] and repeat_scope(["A b."], 0) == ["A b."]


def test_a_progress_line_after_the_brains_words_never_makes_a_lone_full_stop():
    """12-15: 'Let me try again.. Let me take a look' -- the progress line read the last piece as the voice had
    read it (lagging behind, mid-sentence), not as the brain handed it over, and went out as '. Let me take a look.'"""
    dec = Scripted([("Okay so it slipped. Let me try again.", ("fetch", '{"item": "can"}')), ("", None)])
    brain = stub_brain("fast_food_counter", "hothead", decider=dec)
    _retrying_fetch(brain, tries=1)
    bv = BrainVoice(brain)
    s = bv.stream("go on then")
    first = next(s)  # the voice is busy with the first words ...
    bv._worker.join(5)  # ... while the brain finishes its line and the fetch says its lines
    text = first + "".join(s)
    assert ".." not in text.replace(" ", "") and "again. Let me take a look." in " ".join(text.split())
