"""Barge-in judgement (roplay.voice.barge): every case here happened live on the G2 or sits
right next to one that did. Times are wall seconds; the robot's words play on a timeline."""

import numpy as np
import pytest

from roplay.voice.barge import BargeJudge, keep_skipped
from roplay.voice.loop import Interrupt
from roplay.voice.types import Audio, Transcript, Utterance

RATE = 16000


def quiet_audio(s=1.0):
    """At the floor, like the echo-only clips (and like plenty of real, distant customers)."""
    rng = np.random.default_rng(1)
    return Audio((0.003 * rng.standard_normal(int(s * RATE))).astype(np.float32), RATE)


def loud_audio(s=1.5):
    x = quiet_audio(s).samples.copy()
    x[int(0.3 * RATE):int(1.2 * RATE)] *= 4.0
    return Audio(x, RATE)


class Robot:
    """A reply playing: ``words`` spread evenly over [t0, t1]; ``recent`` like answer()'s."""

    def __init__(self, text, t0, t1):
        self.w, self.t0, self.t1 = text.split(), t0, t1

    def recent(self, a, b):
        def k(t):
            return int(len(self.w) * min(1.0, max(0.0, (t - self.t0) / (self.t1 - self.t0))))
        return " ".join(self.w[k(a):k(b)])


@pytest.fixture
def live():
    """A reply in progress, paused for barge turn 7 (started at t=102.5)."""
    i = Interrupt(max_pause_s=60)
    i.busy = True
    robot = Robot("We don't have that on the menu, sorry. How about a regular or double burger instead?", 98.0, 104.0)
    i.recent = robot.recent
    j = BargeJudge(i, hot=lambda: {"coke", "burger", "fries"})
    j.on_event("barge", 7, 102.5, "speech")
    assert i.paused and j.turn == 7
    return i, j


def final(j, text, t0, t1, audio, sid=7):
    j.on_final(Utterance(audio, sid, t0, t1), Transcript(text, None, "nemotron"))


def test_customer_repeating_the_offer_is_not_echo(live):
    """11:30 live: dropped as echo, the robot went quiet."""
    i, j = live
    gen = i.gen
    final(j, "A double burger, please.", 102.5, 103.9, quiet_audio())
    assert 7 not in i.skip and i.gen == gen + 1  # reply cancelled, the order gets an answer


def test_customer_repeating_the_offer_without_please(live):
    i, j = live
    final(j, "I double burger.", 102.5, 103.9, quiet_audio())
    assert 7 not in i.skip


def test_quiet_robot_words_in_the_same_seconds_are_echo(live):
    i, j = live
    gen = i.gen
    final(j, "regular or double burger", 102.4, 103.6, quiet_audio())
    assert i.skip[7] == "echo" and not i.paused and i.gen == gen  # resumed, not cancelled


def test_robot_words_from_earlier_are_not_echo(live):
    """Same words, but the robot said them seconds before the turn: the customer quoting it."""
    i, j = live
    final(j, "don't have that on the menu", 103.5, 105.0, quiet_audio())
    assert 7 not in i.skip


def test_loud_run_of_the_robots_words_in_its_seconds_is_echo(live):
    """Was "a loud turn is never echo" (11-30 levels). 12-08 at volume 30 echo turns peaked 2.9x
    and 4.8x the floor: 2+ of the robot's words in a run, in the seconds it said them, are echo
    at any level."""
    i, j = live
    gen = i.gen
    final(j, "regular or double burger", 102.4, 103.6, loud_audio())
    assert i.skip[7] == "echo" and i.gen == gen


def test_loud_turn_with_other_words_is_the_customer(live):
    """A loud turn over the robot that isn't (mostly) its own words still cuts in, also when it
    shares a word or two with what the robot is saying."""
    i, j = live
    gen = i.gen
    final(j, "No, a regular burger with cheese", 102.4, 103.6, loud_audio())
    assert 7 not in i.skip and i.gen == gen + 1


def test_one_loud_word_of_the_robots_is_the_customer(live):
    """One word is never judged echo when loud ("Burger." / "Coke." over the robot)."""
    i, j = live
    gen = i.gen
    final(j, "Burger.", 103.0, 103.5, loud_audio())
    assert 7 not in i.skip and i.gen == gen + 1


def test_nothing_heard_over_the_robot_resumes(live):
    """11:13 and 11:23 live: noise-floor clips (the re-check is skipped, recheck.reason)."""
    i, j = live
    final(j, "", 102.5, 103.3, quiet_audio())
    assert i.skip[7] == "nothing" and not i.paused


def test_backchannel_mid_reply_is_skipped_but_not_at_its_end(live):
    i, j = live
    final(j, "Yeah.", 102.5, 103.0, quiet_audio())
    assert i.skip[7] == "backchannel" and not i.paused
    utt = Utterance(quiet_audio(), 7, 102.5, 103.0)
    i.done_t = 106.0  # the reply went on 3 s: it was a backchannel
    assert not keep_skipped(i, utt, "backchannel", "Yeah.")
    i.done_t = 103.6  # the reply ended as they spoke: an answer to it
    assert keep_skipped(i, utt, "backchannel", "Yeah.")
    i.done_t = 90.0  # an older reply's end says nothing about this one
    assert not keep_skipped(i, utt, "backchannel", "Yeah.")
    i.done_t = 103.6
    assert not keep_skipped(i, utt, "echo", "regular or double burger")  # echo is never answered
    assert not keep_skipped(i, utt, "nothing", "")


def test_reply_ending_first_makes_it_a_new_turn(live):
    """The pause was still open when the reply finished: "Yes." is an answer, not a barge."""
    i, j = live
    i.reply_over()
    i.busy = False
    assert not i.paused and i.done_t is not None
    final(j, "Yes.", 102.5, 104.4, quiet_audio())
    assert 7 not in i.skip


def test_real_interruption_cancels(live):
    i, j = live
    gen = i.gen
    j.on_partial("No no,")
    assert i.held and i.gen == gen  # a real word: the speaker stops, not cancelled yet
    j.on_partial("No no, I didn't")
    assert i.gen == gen + 1  # 3+ words: cancelled


def test_stop_phrase_cancels(live):
    i, j = live
    gen = i.gen
    final(j, "Wait.", 102.5, 103.0, quiet_audio())
    assert i.gen == gen + 1 and 7 not in i.skip  # (run_streaming never answers a stop phrase)


def test_one_stray_word_resumes_but_a_menu_word_cancels(live):
    i, j = live
    final(j, "Clear.", 102.5, 103.0, quiet_audio())
    assert i.skip[7] == "stray"
    i.skip.clear()
    i.busy = True
    j.on_event("barge", 8, 104.0, "speech")
    gen = i.gen
    final(j, "Coke.", 104.0, 104.6, quiet_audio(), sid=8)
    assert i.gen == gen + 1 and 8 not in i.skip


def test_turn_started_while_thinking_pauses_and_is_judged():
    i = Interrupt(max_pause_s=60)
    i.busy = True  # generating, nothing played yet
    j = BargeJudge(i)
    j.on_event("begin", 3, 50.0)
    assert i.paused and j.turn == 3
    gen = i.gen
    final(j, "and a large fries", 50.0, 51.5, quiet_audio(), sid=3)
    assert i.gen == gen + 1  # they kept talking: the reply to the half order is dropped


def test_idle_turns_are_not_touched():
    i = Interrupt()
    j = BargeJudge(i)
    j.on_event("begin", 1, 10.0)  # nothing playing
    assert not i.paused and j.turn is None
    final(j, "Yes.", 10.0, 10.6, quiet_audio(), sid=1)
    assert not i.skip and i.gen == 0


def test_loudness_rule():
    from roplay.voice.loop import loud

    assert loud(loud_audio().samples) and not loud(quiet_audio().samples)
    steady = 0.01 * np.sin(np.linspace(0, 3000, RATE)).astype(np.float32)  # talking throughout, no gap
    assert loud(steady)  # clearly loud even with no quiet stretch to compare against


# -- 12-08 replay: the robot heard its own voice and answered it --------------------------------
# live_20261208_102551.log (cleanup, rookie, volume 30): "I'm sorry, I can't do that." then "I can
# only put things from the table into the bin!"; the board barged on "Do that." (cancelled gen 2),
# then on "I can only put" (cancelled gen 3, and the brain answered it). The saved echo turns
# peaked 7.2e-3 at 2.9x their floor and 11.3e-3 at 4.8x: louder than loud()'s 11-30 bounds.

def turn_at(peak, ratio, s=1.2):
    """Synthetic turn audio at a saved turn's level: floor noise, its loudest stretch at ``peak`` rms."""
    rng = np.random.default_rng(7)
    x = (peak / ratio) * rng.standard_normal(int(s * RATE))
    a, b = int(0.3 * RATE), int(0.8 * RATE)
    x[a:b] *= peak / float(np.sqrt(np.mean(x[a:b] ** 2)))
    return Audio(x.astype(np.float32), RATE)


ECHO_1 = (7.2e-3, 2.9)  # "Do that."
ECHO_2 = (11.3e-3, 4.8)  # "I can only put"
SORRY = ("I'm sorry, I can't do that.", 1.2)
ONLY = ("I can only put things from the table into the bin!", 3.0)


def test_saved_echo_levels_are_loud_by_the_old_rule():
    """The fixtures stand for the 12-08 clips: both pass loud(), so loudness alone let them through."""
    from roplay.voice.loop import loud

    assert loud(turn_at(*ECHO_1).samples) and loud(turn_at(*ECHO_2).samples)


def played(i, spans, t0, published_s):
    """A reply that started playing at ``t0`` and was cut once ``published_s`` of it had gone to the
    speaker (the HAL plays that out: the tail): into the speaker memory, as answer() does at its end."""
    from roplay.voice.loop import timed_words

    heard = lambda t: min(published_s, max(0.0, t - t0))  # noqa: E731
    i.memory.add(timed_words(spans, heard, t0 - 1.0, t0 + 30.0))


def test_1208_do_that_during_the_reply_is_echo():
    """Turn 1: "Do that." over the reply that had just said "...can't do that.", 2.9x the floor."""
    i = Interrupt(max_pause_s=60)
    i.busy = True
    i.live = Robot("I'm sorry, I can't do that. I can only put things from the table into the bin!",
                   100.0, 104.2).recent
    j = BargeJudge(i, hot=lambda: {"cup", "bin"})
    j.on_event("barge", 7, 101.6, "speech")
    gen = i.gen
    final(j, "Do that.", 100.9, 101.6, turn_at(*ECHO_1))
    assert i.skip[7] == "echo" and i.gen == gen and not i.paused  # resumed, not cancelled


def test_1208_tail_of_a_cancelled_reply_during_the_next_one_is_echo():
    """Turn 2: the reply was cut (the tail played on ~0.37 s), the next reply started (mark() reset
    the played record), and the tail's "I can only put" barged in: partial, then final at 4.8x."""
    import time

    now = time.time()
    t0 = now - 2.5
    i = Interrupt(max_pause_s=60)
    played(i, [SORRY, ONLY], t0, 2.27)  # cut at 1.9 s + LEAD_S and HAL latency
    i.busy = True  # the next reply: nothing of it played yet
    i.live = lambda a, b: ""
    j = BargeJudge(i, hot=lambda: {"cup", "bin"})
    j.on_event("barge", 8, now, "speech")
    gen = i.gen
    j.on_partial("I can only")
    assert not i.held and i.gen == gen  # 12-08: this partial cancelled generation 3
    final(j, "I can only put", t0 + 1.1, t0 + 2.3, turn_at(*ECHO_2), sid=8)
    assert i.skip[8] == "echo" and i.gen == gen


def test_1208_real_customer_still_cuts_in_over_the_same_reply():
    """The same moment, but the customer says something else, as loud as the echo was."""
    import time

    now = time.time()
    t0 = now - 2.5
    i = Interrupt(max_pause_s=60)
    played(i, [SORRY, ONLY], t0, 2.27)
    i.busy = True
    i.live = lambda a, b: ""
    j = BargeJudge(i, hot=lambda: {"cup", "bin"})
    j.on_event("barge", 8, now, "speech")
    gen = i.gen
    j.on_partial("No, put the")
    assert i.gen == gen + 1  # 3+ words that aren't the robot's: cancelled
    assert 8 not in i.skip


class _Tts:
    def __init__(self):
        self.said = []

    def stream(self, text, voice):
        self.said.append(text)
        yield Audio(np.zeros(int(0.3 * RATE * len(text.split())), np.float32), RATE)


class _Out:
    """A speaker paced in real time from the first play, like the HAL: ``mark()`` forgets."""

    def __init__(self):
        self.played, self.next, self.lat = [], 0.0, 0.12

    def mark(self):
        self.played = []

    def play(self, a):
        import time

        self.next = max(self.next, time.time())
        self.played.append((self.next, a.seconds))
        self.next += a.seconds

    def wait(self):
        pass

    def heard_s(self, t):
        return sum(max(0.0, min(d, t - (tp + self.lat))) for tp, d in self.played)


def test_speaker_memory_outlives_the_next_replys_mark():
    """Root cause 2: the echo check only knew the reply in progress. A reply still playing out
    when the next one starts is remembered (answer() archives it before the next mark())."""
    import time

    from roplay.voice.loop import answer

    i, out, tts, got = Interrupt(), _Out(), _Tts(), {}
    utt = Utterance(Audio(np.zeros(RATE, np.float32), RATE), t_end=time.time())
    t = time.time()
    answer(utt, Transcript("hi"), lambda _x: "I can only put things in the bin.", tts, out, None, interrupt=i)
    orig = out.wait
    out.wait = lambda: got.setdefault("r", i.recent(t, t + 4.0))
    answer(utt, Transcript("Do that."), lambda _x: "Okay.", tts, out, None, interrupt=i)
    out.wait = orig
    assert "only put things" in got["r"], got
    assert "only put things" in i.recent(t, t + 4.0) and i.live is None


def test_1208_brain_never_gets_the_robots_own_words():
    """Root cause 3: "I can only put" reached the brain as a customer turn. Dropped (echo-dropped)
    in run_streaming; a real customer turn right after is answered."""
    import time

    from roplay.voice.loop import run_streaming

    now = time.time()
    t0 = now - 3.0
    i = Interrupt()
    played(i, [SORRY, ONLY], t0, 2.27)
    asked = []

    def respond(text):
        asked.append(text)
        return "Okay."

    turns = [(Utterance(turn_at(*ECHO_2), 9, t0 + 1.1, t0 + 2.3), Transcript("I can only put", None, "nemotron")),
             (Utterance(turn_at(*ECHO_2), 10, now - 0.2, now), Transcript("Put the cup in the bin.", None, "nemotron"))]
    list(run_streaming(iter(turns), respond, _Tts(), _Out(), None, interrupt=i))
    assert asked == ["Put the cup in the bin."]


def test_customer_repeating_the_robot_after_it_reaches_the_brain():
    """The guard is about the seconds the words played, not "said lately": "the cup" said by the
    customer after the robot asked "...the cup or the bottle?" is answered."""
    import time

    from roplay.voice.loop import run_streaming

    now = time.time()
    t0 = now - 3.0
    i = Interrupt()
    played(i, [("Should I bin the cup or the bottle?", 2.0)], t0, 2.0)
    asked = []
    turns = [(Utterance(turn_at(*ECHO_1), 11, t0 + 2.6, t0 + 3.0), Transcript("The bottle.", None, "nemotron"))]
    list(run_streaming(iter(turns), lambda x: asked.append(x) or "Okay.", _Tts(), _Out(), None, interrupt=i))
    assert asked == ["The bottle."]


def test_repeated_sentence_in_one_reply_is_said_once():
    import time

    from roplay.voice.loop import answer

    tts = _Tts()
    utt = Utterance(Audio(np.zeros(RATE, np.float32), RATE), t_end=time.time())
    reply = ("I can only put things from the table into the bin! I'm so sorry! "
             "I can only put things from the table into the bin.")
    got = answer(utt, Transcript("Throw it."), lambda _x: reply, tts, _Out(), None, interrupt=Interrupt())
    assert got == "I can only put things from the table into the bin! I'm so sorry!"
    assert sum("only put" in s for s in tts.said) == 1
