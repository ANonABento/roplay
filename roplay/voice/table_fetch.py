"""TableLive's eyes tools: look, pick and fetch with a fresh look per item, and the queue of one request's items.

Moved here from roplay/voice/table_live.py as it was (a mixin of TableLive: the state is set in TableLive.__init__).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from roplay.voice.table_common import CLEAR_WORD, QUEUE_MAX, log


class FetchMixin:
    """TableLive's eyes tools. (TableLive's methods, moved as they were.)"""

    def _eyes_look(self, args: Dict[str, Any]):
        """`look` (the fetch's step, or the brain's own): a fresh eyes look for what is wanted."""
        word = self._want or self._looked_for
        if word is None:
            return self._guarded("look", args)  # nothing named yet: the table as last seen
        if self.brain.tb.world.holding is None and (self._look_ok() or word != self._looked_for):
            r = self._look_for(word)
            if r is not None:
                self.brain.tb.log.append(r)
                return r
        return self._guarded("look", args)

    def _eyes_pick(self, args: Dict[str, Any]):
        """`pick`: on a stale look, or one that wasn't for this item, look again first."""
        tb = self.brain.tb
        item = str(args.get("item", ""))
        word = self.labels.get(item) or tb.learn(item) or tb._menu_word(item) or item
        if tb.world.holding is None and (self._look_ok() or word != self._looked_for):
            r = self._look_for(word)
            if r is not None:
                r = r.model_copy(update={"tool": "pick", "args": {"item": item}})
                tb.log.append(r)
                return r
        if item not in self.labels:  # an id from an older look, or a word: the word finds it now
            args = dict(args, item=word)
        try:
            return self._guarded("pick", args)
        finally:
            self._look_valid = False  # the arm may have moved: the next pick looks again
            if hasattr(self.skills, "look_meas"):
                self.skills.look_meas = None

    def _eyes_fetch(self, args: Dict[str, Any]):
        """`fetch`, and then the rest of the order, one item at a time (module doc: a queue): each one a
        fresh fetch -- its own look, rehearsal, pick, drop and drop check. An item that doesn't go in the bin
        (after its fetch's own fresh look and retry) is skipped and the queue goes on (`_skippable`); it stops
        at a failure it can't go past, when the person speaks, on PAUSE / STOP, or when the session ends. One
        receipt for the brain: what went in, what was skipped and why, and how the last one went (not "done"
        unless everything went in)."""
        tb = self.brain.tb
        done: List[str] = []
        skipped: List[Tuple[str, str]] = []  # (the item's words, why it didn't go in) -- skipped, the queue went on
        r = self._fetch_one(args)
        if not self.queue:
            return r
        why_stop = None
        for _ in range(QUEUE_MAX - 1):
            if r.status == "done":
                done.append(self._said_word(args))
            elif self._skippable(r):
                # robot policy (not the persona's): the fetch already looked again and tried once more
                # (tools._pick_again); that item is skipped -- said plainly -- and the order goes on
                skipped.append((self._said_word(args), r.say))
                self._skip.add(tb._menu_word(str(args.get("item", ""))) or str(args.get("item", "")))
            else:
                break
            nxt = self._next_queued()
            if nxt is None:
                break
            why_stop = self._queue_stop()
            if why_stop:
                break
            if r.status == "done":
                self._say(f"{done[-1][0].upper()}{done[-1][1:]} is in.")  # one line per item that went in
            else:
                self._say(f"I couldn't get {skipped[-1][0]}; going on with the next one.")
            self._quiet = True
            args = {"item": nxt}
            try:
                r = self._fetch_one(args)
            finally:
                self._quiet = False
        else:
            if r.status == "done":
                done.append(self._said_word(args))
        self._skip.clear()
        if len(done) + len(skipped) <= 1 and not why_stop:
            return r  # one item (in, or not): its own receipt says how it went
        self.out.setdefault("queues", []).append({"t": round(time.time() - self.t0, 1), "done": done,
                                                  "skipped": [w for w, _ in skipped], "last": r.status,
                                                  "stopped": why_stop,
                                                  "stopped_by": getattr(self.brain.cancel, "why", None)
                                                  if why_stop == "the person spoke" else None})
        went = f"In the bin, each one checked: {', '.join(done)}." if done else ""
        missed = " ".join(f"Couldn't get {w}: {why}" for w, why in skipped)
        if why_stop:
            say = f"{went} {missed} Stopped before the next item ({why_stop}); still to do: {tb.todo()}."
        elif r.status == "done" or (skipped and r.say == skipped[-1][1]):
            say = f"{went} {missed}"
        else:
            say = f"{went} {missed} Then: {r.say}"
        status = r.status if not skipped or r.status != "done" else "failed"  # (not all of it went in: not "done")
        return r.model_copy(update={"say": " ".join(say.split()), "status": status,
                                    "data": dict(r.data or {}, queue_done=done, queue_skipped=[w for w, _ in skipped],
                                                 queue_stopped=why_stop)})

    def _skippable(self, r) -> bool:
        """A fetch that failed in a way the order can go on past (the item is skipped): the hand is empty, the arm
        is in service, nobody cut in. Not a stop, not a held item, not the arm out of service."""
        return (r.status == "failed" and self.brain.tb.world.holding is None and not self.down
                and not self._closed and not self.brain.cancel.is_set())

    @staticmethod
    def _said_word(args) -> str:
        """How the person called the item a fetch went for ('the white cube'), for a progress line."""
        it = str(args.get("item", ""))
        return "the thing" if it == CLEAR_WORD else f"the {it}"

    def _next_queued(self) -> Optional[str]:
        """The order's next item still to fetch (None: the order is done, or the hand isn't empty)."""
        from roplay.orchestrator.tools import PICK_CAP

        tb = self.brain.tb
        if tb.world.holding is not None or tb.world.order.served:
            return None
        return next((m for m in tb._missing() if tb.failed_picks.get(m, 0) < PICK_CAP and m not in self._skip), None)

    def _queue_stop(self) -> Optional[str]:
        """Why the order's next item must not start now (None: go on)."""
        if self._closed:
            return "the session is ending"
        if self.down:
            return f"the arm is out of service ({self.down})"
        if self.reflex.paused_at is not None or self._paused_since_look:
            return "the system was paused"
        if self.brain.cancel.is_set():
            return "the person spoke"
        return None

    def _fetch_one(self, args: Dict[str, Any]):
        """One `fetch`: the look happens in its look step (after the job's own checks, so a fetch the job
        refuses costs no look). A real pick that didn't start after its rehearsal because the look
        went stale (a pause, too old) looks again, once."""
        tb = self.brain.tb
        self._want = tb.learn(str(args.get("item", ""))) or str(args.get("item", ""))
        try:
            for attempt in range(2):
                self.not_now, self._not_now_gate = None, False
                r = self._guarded("fetch", args)
                if not (self.not_now and r.status == "failed"):
                    break
                word = tb._menu_word(self._want or "")
                if word and tb.failed_picks.get(word):  # it didn't try (either time): not a failed pick
                    tb.failed_picks[word] -= 1
                    if not tb.failed_picks[word]:
                        del tb.failed_picks[word]
                if attempt or self._not_now_gate or self._closed:  # (a closed gate: another look doesn't open it)
                    break
                log.info("[voice] eyes    looking again: %s", self.not_now)
        finally:
            self._want = None
        if self.real and r.status == "done" and not (r.data or {}).get("checked"):  # nobody saw it land: say so
            word = tb._menu_word(str(args.get("item", ""))) or str(args.get("item", ""))
            r.say = (f"The {word} should be in the bin (done, unchecked: I couldn't see into the bin, so say you "
                     f"think it's in).")
            r.data = dict(r.data or {}, verdict="done (unchecked)", checked=False)
        return r
