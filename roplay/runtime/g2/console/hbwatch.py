"""The dead-man's health as the robot sees it (console r3 12-14 item 1): heartbeat gaps per source and as the gate counts
them, and the console's own event-loop lag, over the last minute.

Why: motion_gate latches STOP when no heartbeat came for HB_TIMEOUT_S (0.5 s). Three things can make that gap: the
browser (a throttled or frozen tab), the link (Wi-Fi, the ssh tunnel), and this server's event loop (a heartbeat waits
unread while the loop is busy). The operator sees, before pressing START, the last gap and the worst gap of the last
minute of what the gate counted, and the breakdown per source, so a run never stops "for no reason".

Pure bookkeeping on the monotonic clock: no I/O, no task. The console feeds it on each heartbeat it passes to the gate
and once per gate-loop tick (the loop lag); it rides the 1 Hz lease message (no new message, nothing polls).
"""
from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

from roplay.runtime.g2 import motion_gate

WINDOW_S = 60.0  # "worst in the last minute"
EVERY_S = 0.1  # both beaters' period: the page's worker (console_app/src/lib/link.ts) and scripts/console_beater.py
DEADMAN_S = motion_gate.HB_TIMEOUT_S  # the gate's rule (motion_gate.py, never changed here)
WARN_S = DEADMAN_S / 2  # as motion_gate.HeartbeatStats: over half the dead-man is a warning
HELPER = "helper"  # the source name of the laptop's heartbeat helper (/hb)


def ms(s: Optional[float]) -> Optional[int]:
    return None if s is None else round(s * 1e3)


class Gaps:
    """One stream's gaps: the last one, and the worst within WINDOW_S (an open gap, nothing since the last beat, counts)
    with how long ago it ended (0: still open)."""

    def __init__(self) -> None:
        self.last_t: Optional[float] = None
        self.last_gap: Optional[float] = None
        self.window: Deque[Tuple[float, float]] = deque()  # (when it ended, gap)

    def add(self, now: float) -> None:
        if self.last_t is not None:
            self.add_gap(now, now - self.last_t)
        self.last_t = now

    def add_gap(self, now: float, gap: float) -> None:
        self.last_gap = gap
        self.window.append((now, gap))
        self.prune(now)

    def prune(self, now: float) -> None:
        while self.window and now - self.window[0][0] > WINDOW_S:
            self.window.popleft()

    def worst_at(self, now: float, open_gap: bool = True) -> Tuple[Optional[float], Optional[float]]:
        """(the worst gap, how long ago it ended) within WINDOW_S; `open_gap`: the wait for the next beat counts."""
        self.prune(now)
        w: Tuple[Optional[float], Optional[float]] = (None, None)
        for t, g in self.window:
            if w[0] is None or g >= w[0]:
                w = (g, now - t)
        if open_gap and self.last_t is not None and (w[0] is None or now - self.last_t > w[0]):
            w = (now - self.last_t, 0.0)
        return w

    def summary(self, now: float, open_gap: bool = True) -> Dict[str, Optional[int]]:
        worst, ago = self.worst_at(now, open_gap)
        return {"last_ms": ms(self.last_gap), "worst_ms": ms(worst), "worst_ago_ms": ms(ago),
                "age_ms": None if self.last_t is None else ms(now - self.last_t)}


class HbWatch:
    def __init__(self) -> None:
        self.gate = Gaps()  # every beat the gate counted (pages and a counted helper, merged): what the dead-man judges
        self.sources: Dict[str, Gaps] = {}  # page id or HELPER -> its own beats (counted or not)
        self.loop = Gaps()  # the event loop's lag: how late a tick woke (a beat waits unread that long)
        self.helper_counted: Optional[bool] = None  # None: no helper connected
        # when a page's socket closed (a reload, a link drop, or a tab Chrome froze: freezing closes the page's socket and
        # it reconnects as a new page, measured r3): the page names a reconnect as the cause of a gap near one
        self.closes: Deque[float] = deque()

    def beat(self, source: str, counted: bool, now: float) -> None:
        self.sources.setdefault(source, Gaps()).add(now)
        if counted:
            self.gate.add(now)

    def forget(self, source: str, now: Optional[float] = None) -> None:
        """A source gone; `now`: a page's socket closed then (kept WINDOW_S)."""
        self.sources.pop(source, None)
        if now is not None:
            self.closes.append(now)
            while self.closes and now - self.closes[0] > WINDOW_S:
                self.closes.popleft()

    def lag(self, late_s: float, now: float) -> None:
        """A loop tick that woke `late_s` after it was due (the gate loop, every 0.1 s with a page open)."""
        self.loop.add_gap(now, max(0.0, late_s))

    def summary(self, now: float) -> Dict[str, Any]:
        """For the page (the control chip, the Session page's Robot ready): the gate's view, each source's, the loop's."""
        return {
            "gate": self.gate.summary(now),
            "sources": {k: v.summary(now) for k, v in self.sources.items()},
            "helper": None if self.helper_counted is None else {"counted": self.helper_counted},
            "loop": self.loop.summary(now, open_gap=False),  # (lag has no open gap)
            "closes_ago_ms": [ms(now - t) for t in self.closes if now - t <= WINDOW_S],
            "rule": {"every_ms": ms(EVERY_S), "deadman_ms": ms(DEADMAN_S), "warn_ms": ms(WARN_S),
                     "window_s": round(WINDOW_S)},
        }
