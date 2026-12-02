"""The tool-using Brain as the voice loop's respond (roplay.voice.brain_link)."""

import threading

from roplay.orchestrator.decider import DecisionStream
from roplay.voice.brain_link import BrainVoice, stub_brain
from roplay.voice.loop import Interrupt, answer, clauses
from roplay.voice.types import Audio, Transcript, Utterance

import numpy as np


def _call(name, args):
    return {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": name, "arguments": args}}]}}]}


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
                if call:
                    yield _call(*call)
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
    dec2 = Scripted([("Here you go.", ("act", '{"clip": "small_nod"}')), ("Here you go, and enjoy!", None)])
    bv2 = BrainVoice(stub_brain("fast_food_counter", "rookie", decider=dec2))
    assert " ".join("".join(bv2.stream("thanks")).split()) == "Here you go. Here you go, and enjoy!"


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
