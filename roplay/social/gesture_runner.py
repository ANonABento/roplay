"""`act(<gesture>)` off the brain's turn: the gesture plays on its own thread, so neither the reply nor the next turn
waits for it (character controller plan 12-12, M0: "the next turn never waits for a gesture").

Before: a gesture played inside the brain's turn (the `act` tool, or a deferred gesture in SocialBrain.hear's
finally), and BrainVoice.stream held the next turn until it ended ("brain waiting for the last turn's tool to finish"):
robot 12-12, one turn's LLM call started 5.7 s late behind an 8 s nod. Now `submit` hands the gesture to this runner
and returns at once; the brain gets a receipt that says it is under way.

- One gesture at a time (one mover: the robot's motion lock). A gesture asked while one plays is queued (the body
  lane's `defer`, configs/social/body_language.yaml) and starts when the body is free, unless it waited longer than
  the lane's `defer_max_s` by then (dropped). The same gesture (or one of its substitutes) asked while it is already
  playing or queued is not queued twice (the lane's repeat rule, without its after-end gap: "wave again" is honoured).
- `stop(why)`: a person's stop word, "no" or correction (BrainVoice, the barge-in judge). The queue is dropped and the
  gesture under way is `halted` until it ends: the session's reflex hook reads `halted()` (SocialLive), so the arm and
  the head hold on their next tick, even one that has not started moving yet (still being rehearsed).
- `on_end(clip, receipt, halted)`: after every gesture (the brain owns up to one that genuinely did not happen).
- `layer(clip) -> bool` (character controller M3): a head gesture asked while another plays is first offered to that
  play, to go over its hold (roplay.runtime.g2.head_layer: only a pre-checked pair is taken); taken -> LAYERED, nothing
  queued (so a held gesture is not let go for it). Not taken: queued as above. One the hold ends before is handed back
  by the player and queued then.

Tasks are untouched: only `act` goes through here; a fetch still runs in the turn and the next turn waits for it.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional, Tuple

log = logging.getLogger("roplay.voice")
STARTED, QUEUED, DROPPED, LAYERED = "started", "queued", "dropped", "layered"


class GestureRunner:
    """The gesture lane's one thread (module doc). `play(clip) -> Receipt`: the session's own act (the real player's
    rehearse -> check -> play, or the twin's body lane); `policy`: the body lane's rules (defer_max_s, substitutes)."""

    def __init__(self, play: Callable[[str], object], policy, *,
                 on_end: Optional[Callable[[str, object, bool], None]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 layer: Optional[Callable[[str], bool]] = None):
        self.play, self.policy, self.on_end, self.clock, self.layer = play, policy, on_end, clock, layer
        self._lock = threading.Lock()
        self._queue: Deque[Tuple[float, str]] = deque()
        self.current: Optional[str] = None
        self._halt: Optional[str] = None  # why the gesture under way must hold (stop()), until it ends
        self._closed = False
        self._thread: Optional[threading.Thread] = None
        self.log: List[Dict] = []  # every submit / start / end / drop, for the session record

    # --- what the session reads ------------------------------------------------------------------------------------
    def playing(self) -> Optional[str]:
        """The gesture under way (being rehearsed or moving), else None."""
        return self.current

    def busy(self) -> Optional[str]:
        """The gesture under way, else the first one waiting, else None (the barge-in's job while a gesture lives)."""
        with self._lock:
            return self.current or (self._queue[0][1] if self._queue else None)

    def waiting(self) -> bool:
        """Another gesture waits behind the one under way (a held gesture lets go for it: voice_events NEXT_ACT)."""
        with self._lock:
            return bool(self._queue)

    def halted(self) -> Optional[str]:
        """Why the gesture under way must hold now (a stop came while it played), else None."""
        return self._halt

    # --- requests --------------------------------------------------------------------------------------------------
    def _same(self, clip: str) -> set:
        return {clip, *self.policy.substitutes.get(clip, ())}

    def submit(self, clip: str) -> Tuple[str, str]:
        """(STARTED | QUEUED | DROPPED, why). Never waits for a gesture."""
        with self._lock:
            now = self.clock()
            same = self._same(clip)
            if self.current in same or any(c in same for _, c in self._queue):
                verdict, why = DROPPED, f"{clip} is already under way"
            elif self._layered(clip):
                verdict, why = LAYERED, f"over {self.current}'s hold"
            else:
                verdict, why = (QUEUED, f"after {self.current or self._queue[-1][1]}") if (
                    self.current or self._queue) else (STARTED, "the body is free")
                self._queue.append((now, clip))
                self._ensure_thread()
            self.log.append({"t": round(now, 3), "what": verdict, "clip": clip, "why": why})
        log.info("[voice] gesture %s %s (%s)", clip, verdict, why)
        return verdict, why

    def _layered(self, clip: str) -> bool:
        """(under the lock) `clip` taken by the gesture under way to go over its hold (module doc)."""
        if self.layer is None or self.current is None or self._queue or self._halt is not None:
            return False
        try:
            return bool(self.layer(clip))
        except Exception:  # noqa: BLE001 -- an offer that fails: queued, as before
            log.exception("[voice] gesture %s: the layer offer failed", clip)
            return False

    def stop(self, why: str) -> List[str]:
        """A person's stop: drop the queue and hold the gesture under way (module doc). Returns what was dropped."""
        with self._lock:
            dropped = [c for _, c in self._queue]
            self._queue.clear()
            if self.current is not None:
                self._halt = why
            self.log.append({"t": round(self.clock(), 3), "what": "stop", "why": why, "current": self.current,
                             "dropped": dropped})
        if self.current is not None or dropped:
            log.info("[voice] gesture stop (%s): %s held%s", why, self.current or "nothing",
                     f"; dropped {', '.join(dropped)}" if dropped else "")
        return dropped

    def wait_idle(self, timeout: float) -> bool:
        """True once nothing plays or waits (tests; a session's close)."""
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self.busy() is None:
                return True
            time.sleep(0.01)
        return self.busy() is None

    def close(self, join_s: float) -> None:
        with self._lock:
            self._closed = True
            self._queue.clear()
            th = self._thread
        if th is not None:
            th.join(join_s)

    # --- the thread ------------------------------------------------------------------------------------------------
    def _ensure_thread(self) -> None:
        """(under the lock) A thread while anything waits; it ends when the queue is empty (`_next`), so an idle
        session holds none."""
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._run, daemon=True, name="gesture-runner")
            self._thread.start()

    def _next(self) -> Optional[str]:
        with self._lock:
            if self._closed or not self._queue:
                self._thread = None  # (under the lock: a submit from now on starts a new one)
                return None
            asked, clip = self._queue.popleft()
            waited = self.clock() - asked
            if waited > self.policy.defer_max_s:  # the lane's rule: a deferred gesture this old is no answer any more
                self.log.append({"t": round(self.clock(), 3), "what": DROPPED, "clip": clip, "why": "too late"})
                log.info("[voice] gesture %s dropped: waited %.1f s (defer_max_s %.0f)", clip, waited,
                         self.policy.defer_max_s)
                return ""
            self.current, self._halt = clip, None
            self.log.append({"t": round(self.clock(), 3), "what": "start", "clip": clip, "waited_s": round(waited, 3)})
            return clip

    def _run(self) -> None:
        from roplay.storage.schemas import Receipt

        while True:
            clip = self._next()
            if clip is None:
                return
            if not clip:
                continue
            try:
                r = self.play(clip)
            except Exception as e:  # noqa: BLE001 -- a gesture's failure is its receipt, never the lane's end
                log.exception("[voice] gesture %s raised", clip)
                r = Receipt(tool="act", args={"clip": clip}, status="failed", say=f"{type(e).__name__}: {e}"[:300])
            with self._lock:
                halted = self._halt
                self.log.append({"t": round(self.clock(), 3), "what": "end", "clip": clip,
                                 "status": getattr(r, "status", "?"), "halted": halted})
            try:
                if self.on_end is not None:
                    self.on_end(clip, r, bool(halted))
            except Exception:  # noqa: BLE001
                log.exception("[voice] gesture end hook failed")
            finally:
                with self._lock:  # (after the end hook: "idle" means its apology was said too)
                    self.current, self._halt = None, None
