"""Barge-in judgement: what the customer's words during a reply mean for that reply.

The front-end reports a turn that starts over the robot's voice (``barge``) or while a reply is
being generated (``begin`` while busy). The reply is paused (nothing audible changes yet) and
the turn is judged as its words arrive:

    words                                   reply                  the turn itself
    -------------------------------------   --------------------   ---------------------------
    a stop phrase / 3+ words / final words  hold, then cancel      answered (stop: not answered)
      worth cutting for ("No.", "Coke.")
    nothing / a backchannel / one stray     resume                 skipped -- unless the reply
      word                                                         ended as they spoke (an answer)
    the robot's own words in the same       resume                 skipped (echo)
      seconds it said them: 2+ words in a
      run at any level, one word if quiet

Rules learned live on the G2 (11-30), each pinned by a test in tests/test_barge.py:
- Over the robot, nothing heard = nothing said: both such turns were clips at the noise floor,
  and Whisper re-checks made up words that cancelled good replies (handled in recheck.reason).
- Echo is only the robot's words *in the same seconds* and *as a run* (*quiet* for one word): a fuzzy match
  against the last few seconds dropped "A double burger, please." said right after the robot
  offered "...or double burger instead?", and the robot went silent. In that whole day the fuzzy
  rule never caught a real echo (with the board's canceller, leaks transcribe as nothing).
- 12-08 (volume 30): echo is not always quiet. "Do that." and "I can only put" peaked 2.9x and 4.8x
  the floor and cancelled replies; a run of 2+ of the robot's words in the turn's seconds is echo
  at any level. The words come from the speaker's memory of the last seconds (all replies, a
  cancelled reply's tail included), not just the reply in progress.
- A reply that finishes while its pause is still open ends the pause: the customer's turn is
  then an ordinary turn, never "a backchannel over the robot".
- A short answer that lands as the reply ends ("Yes." to "...anything else?") is answered.

While a job runs (``Interrupt.job()``: a tool that may move the arm -- a fetch, a look) the rules above still
judge echo / nothing / backchannels, but words only stop the job when they are about it (12-08 user decision,
audit VO-02/VO-01; ``loop.job_interrupt``): a stop word ("wait", "stop", "hold on"), a "no", a correction
("not that one", "the other one"), or a sentence naming an item or the bin. Those hold the speaker and the arm
at once (partials too) and cancel the turn. Anything else -- bystanders chatting next to the robot -- is heard
and queued: the reply and the job carry on, and the turn is answered after the job. A pause with no words
never cancels a job (``Interrupt._timeout``).
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Set

from roplay.voice.loop import (ECHO_SLACK_S, QUEUED_STALE_S, Interrupt, is_backchannel, is_stop, job_interrupt, loud,
                               own_words, recited, worth_cutting)
from roplay.voice.types import Transcript, Utterance

log = logging.getLogger("roplay.voice")

PARTIAL_LOOKBACK_S = 1.0  # a partial's words began before the barge fired (board VAD + STT lag)
ANSWER_WINDOW_S = 1.0  # a skipped short turn ending this close to the reply's end is an answer


class BargeJudge:
    def __init__(self, interrupt: Interrupt, hot: Callable[[], Set[str]] = set,
                 items: Optional[Callable[[], Set[str]]] = None):
        """``hot``: the STT hot words (4+ letters) -- one of them alone is worth cutting a reply for.
        ``items``: the names of what the job is about (the table's items as the eyes saw them, the order's
        words; any length: "can", "cup") -- naming one stops a running job. Default: ``hot``."""
        self.i = interrupt
        self.hot = hot
        self.items = items if items is not None else hot
        self.turn: Optional[int] = None  # the turn the reply was paused for
        self.barge_ids: Set[int] = set()
        self.queued: list = []  # turns heard during a job and answered after it: {t, text, job}
        self._lag_for: Optional[float] = None  # the pause whose first-words lag was noted

    # -- front-end events --------------------------------------------------------------------
    def on_event(self, kind: str, sid: int, *rest) -> None:
        """``barge`` (sid, t, how) or ``begin`` (sid, t) from the front-end."""
        if kind == "barge":
            self.barge_ids.add(sid)
            if len(self.barge_ids) > 200:
                self.barge_ids.discard(min(self.barge_ids))
        if kind == "barge" or (kind == "begin" and self.i.busy):
            # a barge opened on loudness alone may be noise: listen, change nothing audible
            quiet = kind == "barge" and len(rest) > 1 and rest[1] == "loud"
            if self.i.pause(kind if not quiet else "loud over the robot", quiet=quiet):
                self.turn = sid

    def is_barge(self, sid: int) -> bool:
        return sid in self.barge_ids

    # -- judgement ---------------------------------------------------------------------------
    def why_ignore(self, text: str, t0: float, t1: float, audio=None) -> Optional[str]:
        """Why these words need no reaction: "nothing", "backchannel", "echo"; None = they do."""
        if is_stop(text):
            return None
        if not text.strip() or not any(c.isalnum() for c in text):
            return "nothing"
        if is_backchannel(text):
            return "backchannel"
        said = self.i.recent(t0 - ECHO_SLACK_S, t1 + ECHO_SLACK_S)
        if own_words(text, said):
            # 2+ words that are a run of what the speaker played in these very seconds: echo,
            # loud or not. 12-08 at volume 30 the echo turns peaked 7.2e-3 and 11.3e-3 (2.9x and
            # 4.8x the floor), past loud()'s 11-30 thresholds; "Do that." / "I can only put"
            # cancelled two replies and went to the brain. Its level is this session's echo level (VO-03)
            if audio is not None:
                self.i.echo.add(audio.samples, audio.rate)
            return "echo"
        if (audio is None or not loud(audio.samples, audio.rate, *self.i.echo.thresholds())) \
                and recited(text, said, fuzzy=False):
            return "echo"  # one quiet word of the robot's: echo; one loud word is the customer
        return None

    def _skip_reason(self, text: str, t0: float, t1: float, audio, final: bool) -> Optional[str]:
        why = self.why_ignore(text, t0, t1, audio)
        if why is None and final and not worth_cutting(text, self.hot()):
            why = "stray"
        return why

    def decide(self, text: str, final: bool, t0: float, t1: float, audio=None,
               sid: Optional[int] = None) -> Optional[str]:
        """Words heard while the reply is paused. Returns why the turn must not be answered. ``sid``: the turn's id
        (a final's: a turn left for after the job is marked with it)."""
        if not self.i.paused:
            return None
        why = self._skip_reason(text, t0, t1, audio, final)
        if why:
            if final:
                self.i.resume(f"{text!r}: {why}")
            return why
        job = self.i.job()
        if job:
            stop = job_interrupt(text, self.items(), final=final)
            if stop is None:  # not about the job: it carries on; the words are answered after it (if still recent)
                if final:
                    self._queue(text, job, sid)
                    self.i.resume(f"{text!r}: not about the job ({job} carries on); answered after it")
                return None
            self.i.hold(f"{stop}: {text!r}")  # the speaker stops, and the arm holds (the "hold" hooks)
            if final or stop in ("stop word", "no") or len(text.split()) >= 3:
                self.i.confirm(f"{stop}: {text!r} during {job}", source=_source(stop), text=text)
            return None
        self.i.hold(f"the person said {text!r}")
        if final or (len(text.split()) >= 3 and not is_stop(text)):
            self.i.confirm(f"customer said {text!r}", source="stop word" if is_stop(text) else "speech", text=text)
        return None

    def _queue(self, text: str, job: str, sid: Optional[int] = None) -> None:
        self.queued = (self.queued + [{"t": time.time(), "text": text, "job": job}])[-50:]
        if sid is not None:  # run_streaming answers it after the job only while it's recent (QUEUED_STALE_S)
            self.i.queued[sid] = job
            while len(self.i.queued) > 50:
                self.i.queued.pop(next(iter(self.i.queued)))
        log.info("[voice] barge   %r during %s: not a stop word, an item or a correction -- heard, answered after "
                 "the job if it ends within %.0f s (the arm carries on)", text, job, QUEUED_STALE_S)

    def on_partial(self, text: str) -> None:
        if self.i.paused and self._lag_for != self.i.t and text.strip():
            self._lag_for = self.i.t  # the pause's first words: how long they took (Interrupt.pause_window)
            self.i.note_first_words(time.time() - self.i.t)
        self.decide(text, False, self.i.t - PARTIAL_LOOKBACK_S, time.time())

    def on_final(self, utt: Utterance, tr: Transcript) -> None:
        if self.turn == utt.stream_id:  # the turn the reply was paused for
            self.turn = None
            if self.i.paused and (why := self.decide(tr.text, True, utt.t_begin, utt.t_end, utt.audio,
                                                     sid=utt.stream_id)):
                self.i.skip[utt.stream_id] = why
        elif self.i.busy and not self.i.paused:
            # a turn that began before this reply did ("No." ... "Stop."): it must not wait
            # behind the reply -- cancel it, and the brain gets both lines in a row
            why = self._skip_reason(tr.text, utt.t_begin, utt.t_end, utt.audio, True)
            job = self.i.job()
            stop = job_interrupt(tr.text, self.items()) if job and not why else None
            if why:
                self.i.skip[utt.stream_id] = why
            elif job and stop is None:
                self._queue(tr.text, job, utt.stream_id)  # the job carries on; the turn waits its turn
            else:
                self.i.confirm(f"new turn {tr.text!r} during the reply" + (f" ({stop}, during {job})" if job else ""),
                               source=_source(stop) if job else ("stop word" if is_stop(tr.text) else "speech"),
                               text=tr.text)


def _source(stop: Optional[str]) -> str:
    """S8's source of a cancel from job_interrupt's reason."""
    return "stop word" if stop in ("stop word", "no") else "correction" if stop == "correction" else "speech"


def keep_skipped(interrupt: Interrupt, utt: Utterance, why: str, text: str) -> bool:
    """A turn judged skippable while the reply played: answer it after all when it was a short
    answer that landed as the reply ended (the reply finished after the turn began and no more
    than ``ANSWER_WINDOW_S`` after it ended). Echo and nothing are never answered."""
    done = interrupt.done_t
    return (why in ("backchannel", "stray") and bool(text.strip()) and done is not None
            and utt.t_begin <= done <= utt.t_end + ANSWER_WINDOW_S)
