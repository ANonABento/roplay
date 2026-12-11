"""The reflex lane and the ears.

- `Ears`: customer lines as the brain gets them -- the words arrive once the line is over and
  transcribed (onset + speaking time + STT), but the *fact* that someone is talking is known
  after the voice detector's delay.
- `Reflex`: called every control tick while the robot moves. Once a line's detector delay has
  passed it says "hold": the robot freezes in place (no LLM involved), the persona's
  interruption clip plays, and the brain gets the words when they're ready.
- `ScriptedCustomer`: the twin's customer -- lines at set times, or when the robot reaches a
  stage ("pick:lift" = while lifting something).

On the robot the voice board provides the detector events (VAD + barge-in) and STT; the twin
models their delays with the numbers below.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple, Union

DETECT_S = 0.25  # voice detector: speech onset -> "someone is talking" (Silero-class VAD + barge-in check)
WORD_S = 0.3  # speaking time per word
STT_S = 0.3  # end of the line -> transcript
STALE_S = 0.5  # a line detected longer ago than this was heard while idle: don't hold for it later


@dataclass
class Line:
    text: str
    onset: float  # backend clock

    @property
    def detected(self) -> float:
        return self.onset + DETECT_S

    @property
    def ready(self) -> float:
        return self.onset + WORD_S * len(self.text.split()) + STT_S


class Ears:
    def __init__(self):
        self.lines: List[Line] = []
        self._taken = 0

    def hear(self, text: str, onset: float) -> Line:
        ln = Line(text, onset)
        self.lines.append(ln)
        return ln

    def take(self, now: float) -> List[str]:
        """Lines whose transcript is ready and that the brain hasn't had yet."""
        out = []
        while self._taken < len(self.lines) and self.lines[self._taken].ready <= now:
            out.append(self.lines[self._taken].text)
            self._taken += 1
        return out

    def pending(self) -> bool:
        return self._taken < len(self.lines)

    def next_ready(self) -> Optional[float]:
        return self.lines[self._taken].ready if self.pending() else None


Trigger = Union[float, str]  # seconds on the backend clock, or an activity prefix ("pick:lift")


@dataclass
class ScriptedCustomer:
    script: Sequence[Tuple[Trigger, str]]
    ears: Ears = field(default_factory=Ears)
    said: int = 0

    def poll(self, now: float, activity: str = "") -> None:
        """Say the next line(s) whose trigger has come (one line at a time, in order)."""
        while self.said < len(self.script):
            trig, text = self.script[self.said]
            hit = now >= trig if isinstance(trig, (int, float)) else activity.startswith(trig)
            if not hit:
                return
            self.ears.hear(text, now)
            self.said += 1

    def done(self) -> bool:
        return self.said >= len(self.script)

    def next_time(self) -> Optional[float]:
        if self.done():
            return None
        trig = self.script[self.said][0]
        return float(trig) if isinstance(trig, (int, float)) else None


class Reflex:
    """The hook the robot calls every control tick while moving. Holds once per customer line,
    `DETECT_S` after it starts; `on_hold(line)` plays the persona's clip."""

    def __init__(self, customer: ScriptedCustomer, activity: Callable[[], str] = lambda: "",
                 on_hold: Optional[Callable[[Line], None]] = None):
        self.customer, self.activity, self.on_hold = customer, activity, on_hold
        self.held: List[Tuple[Line, float]] = []  # (line, when the hold fired)
        self._acted = 0

    def __call__(self, now: float) -> Optional[str]:
        self.customer.poll(now, self.activity())
        lines = self.customer.ears.lines
        if self._acted < len(lines) and lines[self._acted].detected <= now:
            ln = lines[self._acted]
            self._acted = len(lines)
            if now - ln.detected > STALE_S:  # said while nothing was moving: no hold needed
                return None
            self.held.append((ln, now))
            if self.on_hold:
                self.on_hold(ln)
            return f"customer started talking ({ln.text!r})"
        return None

    def mark_heard_while_idle(self) -> None:
        """Lines that started while nothing was moving don't need a hold."""
        self._acted = len(self.customer.ears.lines)
