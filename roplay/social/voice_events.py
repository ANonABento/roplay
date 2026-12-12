"""The voice loop's events, as flags the gesture thread reads (character controller plan 12-12 §2.3, M1).

A phased gesture's hold (configs/gestures/character.yaml `holds`, roplay.runtime.g2.chain) lasts while some events are
on: `thinking` holds its hand at the chin while the brain thinks and while the robot speaks, and lets go when the
speech ends or another gesture is waiting. Nothing here is written by the reply path: every event is read from state
the voice loop already keeps (no added latency):

    thinking   a turn is being written and no words of it exist yet   BrainVoice: _busy and nothing in _spoken
    speaking   the reply is being written or played (TTS)             Interrupt.busy, once the turn has words
    listening  the person talks over the robot                        Interrupt.paused
    next_act   another gesture waits to play                          GestureRunner.waiting()

The voice loop's holders are the ones run.py registers for the sight lane (roplay.voice.sight_live.set_voice): the
Interrupt and a function returning the live BrainVoice. Absent (a test, a session without a voice): nothing is on.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional, Set

THINKING, SPEAKING, LISTENING, NEXT_ACT = "thinking", "speaking", "listening", "next_act"
EVENTS = (THINKING, SPEAKING, LISTENING, NEXT_ACT)


class VoiceEvents:
    """`active()` -> the events on now; `keep_holding(hold_while, release_on)` -> a hold goes on."""

    def __init__(self, interrupt: Optional[Callable[[], object]] = None, respond: Optional[Callable[[], object]] = None,
                 next_act: Callable[[], bool] = lambda: False):
        """interrupt() -> the voice loop's Interrupt; respond() -> the live BrainVoice (default: run.py's holders,
        sight_live.set_voice); next_act() -> a gesture waits to play."""
        self._interrupt, self._respond, self.next_act = interrupt, respond, next_act

    def _holders(self):
        if self._interrupt is not None or self._respond is not None:
            i = self._interrupt() if self._interrupt is not None else None
            r = self._respond() if self._respond is not None else None
            return i, r
        from roplay.voice import sight_live

        v = sight_live._voice
        i, rf = v.get("interrupt"), v.get("respond")
        return i, (rf() if callable(rf) else None)

    def active(self) -> Set[str]:
        out: Set[str] = set()
        i, r = self._holders()
        turn = bool(getattr(r, "_busy", False))
        words = bool(getattr(r, "_spoken", None))
        if turn and not words:
            out.add(THINKING)
        if i is not None and getattr(i, "busy", False) and (words or not turn):
            out.add(SPEAKING)
        if i is not None and getattr(i, "paused", False):
            out.add(LISTENING)
        try:
            if self.next_act():
                out.add(NEXT_ACT)
        except Exception:  # noqa: BLE001 -- a read for a hold: none
            pass
        return out

    def released(self, release_on: Iterable[str]) -> bool:
        """A `release_on` event is on: a hold lets go now, even inside its min_hold_s (character.yaml `holds`)."""
        return bool(self.active() & set(release_on))

    def keep_holding(self, hold_while: Iterable[str], release_on: Iterable[str] = ()) -> bool:
        """A hold goes on while any `hold_while` event is on and no `release_on` event is."""
        now = self.active()
        return bool(now & set(hold_while)) and not (now & set(release_on))
