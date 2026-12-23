"""The table job's stop signals (roplay.voice.table_live): StampedEvent, the brain's cancel that remembers when and why it was set, and
LiveReflex, the reflex the robot polls on every arm tick. Moved here from table_live.py as they were.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from roplay.voice.table_common import STALE_S, log


class StampedEvent(threading.Event):
    """threading.Event that remembers when it was set (the brain's cancel; the first set until it is cleared):
    a cancel set while the system was paused is the pause's, not the person's."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        super().__init__()
        self.clock = clock
        self.set_at: Optional[float] = None
        self.why: Optional[str] = None  # who/what set it (S8): "stop word: ...", "console: ...", "hold: ..."
        self.history: List[Tuple[float, str]] = []

    def set(self, why: str = "") -> None:
        """Setting it again while it is set keeps the first stamp and reason: the pause's own cut (one more
        set()) must not turn a cancel the person made before it into the system's, which RESUME then clears
        (and the move would carry on). Every set is in `history`."""
        now = self.clock()
        if not self.is_set():
            self.set_at, self.why = now, why or "unspecified"
            log.info("[voice] cancel  the brain's turn: %s", self.why)
        else:
            log.info("[voice] cancel  (already cancelled: %s) also: %s", self.why, why or "unspecified")
        self.history = (self.history + [(round(now, 3), why or "unspecified")])[-100:]
        super().set()


class LiveReflex:
    """The robot's reflex hook for a live session. `trip()` comes from the voice loop's thread; the
    robot calls the hook every control tick while it moves (the brain's thread) and holds when it
    returns a reason. A trip while nothing moves is dropped after `STALE_S` -- the next move must
    not stop for words said before it began."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._trip: Optional[tuple] = None  # (why, when)
        self.held: List[Dict[str, Any]] = []  # each hold: why, robot time
        self.moving: Callable[[], bool] = lambda: False
        self.on_trip: Optional[Callable[[], None]] = None  # while moving: stop the brain deciding
        # the brain's turn was cut (the person barged in, maybe while the move was still being
        # planned, when a trip is dropped as old news): the move in flight holds too -- their words
        # come next, and the next turn must not wait out a whole fetch (12-04 robot day)
        self.cancelled: Callable[[], bool] = lambda: False
        self.paused_at: Optional[float] = None  # a system PAUSE (console) began: its cancels aren't the person's
        self.cancel_why: Callable[[], str] = lambda: ""  # why the brain's turn was cut (S8: logged with each hold)
        self.last_why = ""  # the last trip's words

    def system_cancel(self, set_at: Optional[float]) -> bool:
        """Was a cancel set at `set_at` the system pause's (set while paused)?"""
        return set_at is not None and self.paused_at is not None and set_at >= self.paused_at

    def trip(self, why: str = "the person started talking") -> None:
        with self._lock:
            self._trip = (why, self.clock())
            self.last_why = why
        if self.moving():
            log.info("[voice] arm     hold: %s", why)
            if self.on_trip is not None:
                self.on_trip()

    def __call__(self, now: float) -> Optional[str]:
        with self._lock:
            t, self._trip = self._trip, None
        if t is None or self.clock() - t[1] > STALE_S:
            if not self.cancelled():
                return None
            t = ("the person cut in",)
        rec = {"why": t[0], "t": round(now, 3)}
        cut = self.cancel_why()
        if cut:  # S8: who/what cut the turn the arm holds for
            rec["cut"] = cut
            if cut.startswith("timeout"):
                rec["wordless"] = True
                log.warning("[voice] arm     WORDLESS hold (S8): %s", cut)
        self.held.append(rec)
        log.info("[voice] arm     held: %s%s", t[0], f" ({cut})" if cut else "")
        return t[0]
