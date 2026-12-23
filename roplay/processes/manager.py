"""The process manager, one per voice session (docs/research/processes_design_1216.md section 3.2).

M0: observe only. Today's running things keep being started and stopped exactly where they are; thin adapters
(roplay.processes.adapters) tell the manager when one starts, what it is doing and how it ended. The manager keeps a
table of what runs, which body parts each holds (recorded, never enforced: the one-mover lock, the head owner and the
body lane still decide), logs a line per start / status change / end, and gives a snapshot (the console, M1).

The hooks never wait. `began` / `note` / `ended` only append a tuple to a deque (no lock, no logging, no object
building; ~1 us). A writer thread ("processes", nice 10 on Linux) drains the deque every `period_s`, builds the
receipts, reads each running process's status line (reads only, no lock a mover holds) and logs. A stop, a stream
tick or a reply never waits for the manager; nothing here is called on a 100 Hz path.

    m = ProcessManager("social")
    rid = m.began(proc, {"job": "go_to:shelf"})   # from the wrapped thing's own thread
    m.note(rid, "blocked by a chair")
    m.ended(rid, "done", "I'm at the shelf.")
    m.snapshot(); m.lines(); m.close()
"""

from __future__ import annotations

import itertools
import logging
import os
import threading
import time
import weakref
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from roplay.processes.process import CONTROL, Event, clip_line

log = logging.getLogger("roplay.voice")
TAG = "[voice] process"
EVENTS_KEPT = 20  # per running process
ENDED_KEPT = 50  # receipts kept for the snapshot
_CURRENT: Optional["weakref.ref[ProcessManager]"] = None


def current() -> Optional["ProcessManager"]:
    """The newest session's manager (the console's snapshot, later), else None."""
    m = _CURRENT() if _CURRENT is not None else None
    return m if m is not None and not m.closed else None


@dataclass
class Running:
    id: int
    proc: Any
    args: Dict[str, Any]
    t0: float  # monotonic
    wall0: float
    observed: bool  # started by its own code (M0), not by manager.start
    last_status: str = ""
    status_t: float = 0.0
    events: Deque[Event] = field(default_factory=lambda: deque(maxlen=EVENTS_KEPT))
    cpu0: Optional[float] = None

    @property
    def name(self) -> str:
        return str(getattr(self.proc, "name", "?"))

    @property
    def kind(self) -> str:
        return str(getattr(self.proc, "kind", CONTROL))

    @property
    def parts(self) -> frozenset:
        return frozenset(getattr(self.proc, "parts", ()) or ())


class ProcessManager:
    def __init__(self, session: str = "", *, clock: Callable[[], float] = time.monotonic, period_s: float = 0.5,
                 status_every_s: float = 5.0, writer: bool = True, nice: Optional[int] = 10,
                 logger: logging.Logger = log):
        self.session, self.clock, self.period_s, self.status_every_s = session, clock, period_s, status_every_s
        self.log, self.nice = logger, nice
        self._q: Deque[Tuple] = deque()  # the hooks' records, in order (deque.append is atomic: no lock)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()  # the writer and snapshot only: a hook never takes it
        self.table: Dict[int, Running] = {}
        self.ended_runs: Deque[Dict[str, Any]] = deque(maxlen=ENDED_KEPT)
        self.parts: Dict[str, int] = {}  # part -> run id holding it (recorded, not enforced)
        self.overlaps: Counter = Counter()  # "head: gesture over idle" -> times (recorded, not enforced)
        self.counts: Counter = Counter()
        self.closed = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if writer:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="processes")
            self._thread.start()
        global _CURRENT
        _CURRENT = weakref.ref(self)

    # --- hooks (any thread; never wait) ---------------------------------------------------------------------------
    def began(self, proc, args: Optional[Dict[str, Any]] = None, *, observed: bool = True) -> int:
        rid = next(self._ids)
        self._q.append(("start", self.clock(), time.time(), rid, proc, args, observed))
        return rid

    def note(self, rid: int, text: str, wake: bool = False, data: Optional[Dict[str, Any]] = None) -> None:
        self._q.append(("event", self.clock(), rid, text, wake, data))

    def ended(self, rid: int, status: str, say: str = "", data: Optional[Dict[str, Any]] = None) -> None:
        self._q.append(("end", self.clock(), rid, status, say, data))

    # --- the interface for processes the manager starts itself (M3+; no live caller in M0) ------------------------
    def start(self, proc, args: Optional[Dict[str, Any]] = None):
        """Start `proc`: its own receipt; when it started, the manager runs it (its outcome ends it). M0 checks
        nothing beyond recording its parts (no allow list, no part locks, no budget admission yet)."""
        r = proc.start(dict(args or {}))
        if getattr(r, "status", "done") != "refused":
            self.began(proc, args, observed=False)
        return r

    def stop(self, name: str, reason: str):
        """Stop a process the manager started. One it only observes (M0) is refused: its own code stops it."""
        from roplay.storage.schemas import Receipt

        self.drain()
        with self._lock:
            run = next((r for r in self.table.values() if r.name == name), None)
        if run is None:
            return Receipt(tool="stop", args={"process": name}, status="refused", say=f"{name} is not running.")
        if run.observed:
            return Receipt(tool="stop", args={"process": name}, status="refused",
                           say=f"{name} is observed only (M0): its own code stops it.")
        run.proc.stop(reason)
        return Receipt(tool="stop", args={"process": name}, status="done", say=f"Stopping {name}: {reason}.")

    # --- reading ------------------------------------------------------------------------------------------------------
    def running(self) -> List[Running]:
        self.drain()
        with self._lock:
            return sorted(self.table.values(), key=lambda r: r.id)

    def lines(self) -> List[str]:
        """One line per running process, the state block's form (M1): "- nav (control, 12 s): go_to:shelf"."""
        out = []
        now = self.clock()
        for r in self.running():
            s = self._status(r) or "running"
            out.append(f"- {r.name} ({r.kind}, {_age(now - r.t0)}): {s}")
        return out

    def snapshot(self) -> Dict[str, Any]:
        now = self.clock()
        runs = self.running()
        with self._lock:
            parts = {p: self.table[i].name for p, i in self.parts.items() if i in self.table}
            ended = list(self.ended_runs)[-10:]
            counts, overlaps = dict(self.counts), dict(self.overlaps)
        return {"session": self.session, "running": [
            {"id": r.id, "name": r.name, "kind": r.kind, "parts": sorted(r.parts), "age_s": round(now - r.t0, 2),
             "status": self._status(r), "args": r.args, "observed": r.observed,
             "events": [{"t": round(e.t - r.t0, 2), "text": e.text, "wake": e.wake} for e in list(r.events)[-3:]]}
            for r in runs], "ended": ended, "parts": parts, "counts": counts, "overlaps": overlaps}

    # --- the writer -------------------------------------------------------------------------------------------------
    def _loop(self) -> None:
        if self.nice is not None:
            try:  # (Linux: this thread's own nice; the conversation and the arm come first)
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.nice))
            except (AttributeError, OSError):
                pass
        while not self._stop.wait(self.period_s):
            try:
                self.drain()
                self._poll()
            except Exception:  # noqa: BLE001 -- the manager never takes the session down
                self.log.exception("%s writer failed", TAG)

    def drain(self) -> None:
        with self._lock:
            while self._q:
                rec = self._q.popleft()
                try:
                    getattr(self, f"_on_{rec[0]}")(*rec[1:])
                except Exception:  # noqa: BLE001
                    self.log.exception("%s record %s failed", TAG, rec[0])

    def _on_start(self, t, wall, rid, proc, args, observed) -> None:
        run = Running(rid, proc, dict(args or {}), t, wall, observed, cpu0=_cpu(proc))
        self.table[rid] = run
        self.counts["started"] += 1
        for p in run.parts:
            holder = self.table.get(self.parts.get(p, -1))
            if holder is not None and holder.id != rid:
                yields = " (it yields)" if getattr(holder.proc, "yields", False) else ""
                self.overlaps[f"{p}: {run.name} over {holder.name}{yields}"] += 1
            self.parts[p] = rid
        b = getattr(proc, "budget", None)
        self.log.info("%s start %s#%d (%s%s)%s; budget %s", TAG, run.name, rid, run.kind,
                      f": {', '.join(sorted(run.parts))}" if run.parts else "",
                      f" {_args(run.args)}" if run.args else "", b.line() if b is not None else "none declared")

    def _on_event(self, t, rid, text, wake, data) -> None:
        run = self.table.get(rid)
        if run is not None:
            self._on_event_run(run, t, text, wake, data)

    def _on_event_run(self, run: Running, t, text, wake, data) -> None:
        rid = run.id
        run.events.append(Event(t, text, bool(wake), dict(data or {})))
        self.counts["events"] += 1
        self.log.info("%s event %s#%d: %s%s", TAG, run.name, rid, clip_line(text, 160), " (wake)" if wake else "")

    def _on_end(self, t, rid, status, say, data) -> None:
        from roplay.storage.schemas import Receipt

        run = self.table.pop(rid, None)
        if run is None:
            return
        try:  # (its last events, read before its end: a short process ends between two polls)
            for e in (run.proc.events() if callable(getattr(run.proc, "events", None)) else []):
                self._on_event_run(run, e.t, e.text, e.wake, e.data)
        except Exception:  # noqa: BLE001
            pass
        for p, i in list(self.parts.items()):
            if i == rid:
                del self.parts[p]
                for other in sorted(self.table.values(), key=lambda r: -r.id):  # the newest other holder keeps it
                    if p in other.parts:
                        self.parts[p] = other.id
                        break
        st = status if status in ("done", "failed", "refused", "stopped") else "failed"
        d = dict(data or {})
        cpu = _cpu(run.proc)
        if cpu is not None and run.cpu0 is not None:
            d["cpu_s"] = round(cpu - run.cpu0, 3)
        r = Receipt(tool=run.name, args={k: str(v) for k, v in run.args.items()}, status=st, say=str(say or ""),
                    data=d, t_start=run.wall0, t_end=run.wall0 + (t - run.t0))
        try:
            run.proc.outcome = r
        except Exception:  # noqa: BLE001 -- a read-only adapter
            pass
        self.counts["ended"] += 1
        self.ended_runs.append({"id": rid, "name": run.name, "status": st, "say": r.say, "s": round(t - run.t0, 3),
                                "args": run.args, **({"cpu_s": d["cpu_s"]} if "cpu_s" in d else {})})
        self.log.info("%s end %s#%d: %s after %.1f s%s%s", TAG, run.name, rid, st, t - run.t0,
                      f": {clip_line(r.say, 160)}" if r.say else "",
                      f" (cpu {d['cpu_s']:.2f} s)" if "cpu_s" in d else "")

    def _status(self, run: Running) -> str:
        try:
            return clip_line(run.proc.status())
        except Exception as e:  # noqa: BLE001 -- a status read never fails the manager
            return f"(status unread: {type(e).__name__})"

    def _poll(self) -> None:
        """Events the processes report themselves (diffs of their own logs), status lines when they change, and the
        processes the manager started that have an outcome."""
        self.drain()
        now = self.clock()
        with self._lock:
            runs = list(self.table.values())
        for run in runs:
            try:
                evs = run.proc.events() if callable(getattr(run.proc, "events", None)) else []
            except Exception:  # noqa: BLE001
                evs = []
            for e in evs:
                self.note(run.id, e.text, e.wake, e.data)
            if now - run.status_t >= self.status_every_s:
                s = self._status(run)
                run.status_t = now
                if s != run.last_status:
                    run.last_status = s
                    self.log.info("%s status %s#%d: %s", TAG, run.name, run.id, s)
            out = getattr(run.proc, "outcome", None)
            if not run.observed and out is not None:
                self.ended(run.id, getattr(out, "status", "done"), getattr(out, "say", ""))
        self.drain()

    def close(self) -> Dict[str, Any]:
        """The session's end: the writer stops; anything still running ends as "stopped" (the session ended before
        it said it did); the snapshot of the session is returned (and logged in one line)."""
        if self.closed:
            return self.snapshot()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        self._poll()
        for run in self.running():
            self.ended(run.id, "stopped", "the session ended before it reported its end")
        self.drain()
        snap = self.snapshot()
        self.closed = True
        self.log.info("%s session %s: %d started, %d ended, %d events%s", TAG, self.session or "-",
                      snap["counts"].get("started", 0), snap["counts"].get("ended", 0),
                      snap["counts"].get("events", 0),
                      f"; parts overlapped: {snap['overlaps']}" if snap["overlaps"] else "")
        return snap


def _age(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else f"{s / 60:.0f} min"


def _args(a: Dict[str, Any]) -> str:
    return clip_line(", ".join(f"{k}={v}" for k, v in a.items()), 120)


_TICK = None


def _cpu(proc) -> Optional[float]:
    """CPU seconds of the process's own threads (Linux /proc; elsewhere None): the measured side of its budget."""
    global _TICK
    ids = getattr(proc, "threads", None)
    if not callable(ids) or not os.path.isdir("/proc/self/task"):
        return None
    try:
        tids = [t for t in ids() if t]
    except Exception:  # noqa: BLE001
        return None
    if not tids:
        return None
    if _TICK is None:
        _TICK = float(os.sysconf("SC_CLK_TCK"))
    total = 0.0
    for tid in tids:
        try:
            with open(f"/proc/self/task/{tid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            total += (int(fields[11]) + int(fields[12])) / _TICK
        except (OSError, IndexError, ValueError):
            continue
    return total
