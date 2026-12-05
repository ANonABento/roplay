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


def test_loud_turn_is_never_echo(live):
    i, j = live
    final(j, "regular or double burger", 102.4, 103.6, loud_audio())
    assert 7 not in i.skip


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
