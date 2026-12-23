"""One injectable time source for the nav sim (sim2-infra, 12-22): the scaled wall clock the twin benches always used,
or a lock-step clock that makes a bench run deterministic by seed and as fast as the CPU allows.

    t = WallClock(speedup=4.0)          # today: wait(ev, s) waits s / speedup wall seconds (FakeWorld's default)
    t = Lockstep(pace=4.0).install()    # the bench: sim time moves only when every sim thread is waiting
    w = FakeWorld(..., timer=t)         # the fake vendor, the driver's waits (w.wait), the walkers, the monitor
    ...
    t.close()                           # back to wall pacing (pace x) so the threads can be stopped and joined

**The robot never sees this module.** real_nav, the watches and follow take `clock` / `wait` callables whose defaults
stay `time.monotonic` and `ev.wait`; only the twin (fake_vendor, simbench_world) hands them a timer's methods.

**Lock-step** (a discrete-event scheduler over real threads, one runs at a time -- a baton):
- every thread that waits on the clock is a *participant*; exactly one participant runs at a time. A participant runs
  until it waits again (`wait(ev, s)`, `sleep(s)`, or a patched `Event.wait` / `time.sleep` / `Thread.join`), then
  the scheduler picks the next one: first those whose event is set or that are new (in the order they parked / were
  started), else the earliest wake time (ties: park order), moving sim time to it. Nothing reads the wall clock, so a
  seed gives the same run, and no thread ever sleeps on wall time.
- `install()` puts the current thread in as the runner and patches, *only while a lock-step clock is active and only
  for participant threads*: `Thread.start` (a new thread is a participant that waits for its turn before its target
  runs; executor workers -- GL renders -- are left free: a participant blocked on their future keeps the baton),
  `Thread.join` (a participant joining another waits on sim time), `threading.Event.wait` (sim seconds),
  `time.sleep`, and `threading.Lock` / `RLock` made by our own code (roplay.*) while it runs (SimLock: a participant
  finding one held parks on the clock -- TwistLink holds its lock through a GDK call's sim CALL_S). Clock reads (`time.monotonic` / `time.time` / `perf_counter`) are not patched: on the nav path they
  only feed ms budgets and log stamps (see docs/research/nav_sim2_sim2-infra.md).
- a participant blocked on something the scheduler cannot see (a lock held by a parked thread, a raw condition) is
  detected by a watchdog (no handoff for STALL_BLOCKED_S of wall while the runner sits in a threading wait, or
  STALL_SAME_S on the same instruction; never while it waits on a future -- a GL render is work) and detached so the
  run can end; `stalls` counts them. A run with `stalls == 0` is deterministic. One with stalls is NOT valid: the
  detached thread runs beside the clock, so sim time runs ahead of it -- the scorecard drops such rows.
"""

from __future__ import annotations

import itertools
import math
import sys
import threading
import time
from typing import Callable, Dict, List, Optional

STALL_BLOCKED_S = 1.0  # wall s with no handoff while the runner sits in a threading wait -> detach it
STALL_SAME_S = 1.5  # wall s with no handoff while the runner's top frame sits on the same instruction -> detach it
WATCH_EVERY_S = 0.25  # wall s between watchdog looks
JOIN_STEP_S = 0.005  # sim s between a joining participant's looks at its target


class WallClock:
    """Today's twin time: `s` sim seconds are s / speedup wall seconds (FakeWorld's default; identical to the old
    inline `ev.wait(s / speedup)` / `time.sleep(s / speedup)`)."""

    lockstep = False

    def __init__(self, speedup: float = 1.0, src=None):
        self._speedup = float(speedup)
        self._src = src  # (an object whose .speedup is read on every call: FakeWorld, whose speedup tests may change)

    @property
    def speedup(self) -> float:
        return float(self._src.speedup) if self._src is not None else self._speedup

    def wait(self, ev: threading.Event, s: float) -> bool:
        return ev.wait(max(0.0, s) / self.speedup)

    def sleep(self, s: float) -> None:
        time.sleep(s / self.speedup)

    def stats(self) -> Dict:
        return {"clock": "wall", "speedup": self.speedup}

    def close(self) -> None:
        pass


# --- lock-step --------------------------------------------------------------------------------------------------------
_ORIG_EVENT_WAIT = threading.Event.wait
_ORIG_START = threading.Thread.start
_ORIG_JOIN = threading.Thread.join
_ORIG_SLEEP = time.sleep
_ORIG_LOCK = threading.Lock
_ORIG_RLOCK = threading.RLock
_ACTIVE: Optional["Lockstep"] = None
_TLS = threading.local()


class _Part:
    __slots__ = ("thread", "pid", "go", "state", "wake_t", "ev", "seq", "name")

    def __init__(self, thread: threading.Thread, pid: int, state: str, seq: int):
        self.thread, self.pid, self.state, self.seq = thread, pid, state, seq
        self.go = threading.Event()
        self.wake_t = math.inf
        self.ev: Optional[threading.Event] = None
        self.name = thread.name


class Lockstep:
    """A lock-step sim clock (see the module doc). `pace`: wall pacing after close() (sim s per wall s, the old
    speedup) so threads still looping until they are stopped do not spin."""

    lockstep = True

    def __init__(self, pace: float = 4.0, stall_blocked_s: float = STALL_BLOCKED_S, stall_same_s: float = STALL_SAME_S):
        self.pace = float(pace)
        self.speedup = math.inf  # (FakeWorld reads .speedup for its own logs: as fast as the CPU)
        self.stall_blocked_s, self.stall_same_s = stall_blocked_s, stall_same_s
        self._lock = threading.Lock()
        self._now = 0.0
        self._parts: Dict[threading.Thread, _Part] = {}
        self._runner: Optional[_Part] = None
        self._seq = itertools.count()
        self._pid = itertools.count()
        self.closed = False
        self.handoffs = 0
        self.stalls = 0
        self.stall_log: List[str] = []
        self.t_wall0 = time.perf_counter()
        self._watch: Optional[threading.Thread] = None

    # --- public ---------------------------------------------------------------------------------------------------
    def now(self) -> float:
        return self._now

    def install(self) -> "Lockstep":
        """The calling thread becomes the runner; the thread / event / sleep patches go in (one clock per process)."""
        global _ACTIVE
        if _ACTIVE is not None and _ACTIVE is not self and not _ACTIVE.closed:
            raise RuntimeError("another lock-step clock is active in this process")
        with self._lock:
            me = threading.current_thread()
            p = _Part(me, next(self._pid), "run", next(self._seq))
            self._parts[me] = p
            self._runner = p
        _ACTIVE = self
        _patch()
        self._watch = threading.Thread(target=self._watchdog, name="lockstep-watch", daemon=True)
        _ORIG_START(self._watch)
        return self

    def wait(self, ev: threading.Event, s: float) -> bool:
        """Wait s sim seconds or until ev is set (True: ev set)."""
        if self.closed:
            return _ORIG_EVENT_WAIT(ev, max(0.0, s) / self.pace)
        if ev.is_set():
            return True
        me = threading.current_thread()
        with self._lock:
            p = self._parts.get(me)
            if p is None:  # (a thread started before install / by a non-participant: it joins here)
                p = self._parts[me] = _Part(me, next(self._pid), "park", next(self._seq))
            p.wake_t = self._now + max(0.0, s) if s is not None and math.isfinite(s) else math.inf
            p.ev, p.state, p.seq = ev, "park", next(self._seq)
            p.go.clear()
            if self._runner is p or self._runner is None:
                self._runner = None
                self._handoff()
        self._await_turn(p)
        if not ev.is_set() and not math.isfinite(p.wake_t) and not self.closed:
            _ORIG_SLEEP(0.0005)  # (woken with nothing due: every thread waits on an event only a free thread can set)
        return ev.is_set()

    def sleep(self, s: float) -> None:
        self.wait(threading.Event(), s)

    def close(self) -> None:
        """Back to wall pacing: every parked thread is let go; later waits are s / pace wall seconds."""
        global _ACTIVE
        with self._lock:
            if self.closed:
                return
            self.closed = True
            for p in self._parts.values():
                p.go.set()
        if _ACTIVE is self:
            _ACTIVE = None
            _unpatch()

    def stats(self) -> Dict:
        return {"clock": "lockstep", "sim_s": round(self._now, 2), "handoffs": self.handoffs, "stalls": self.stalls,
                "wall_s": round(time.perf_counter() - self.t_wall0, 2), "stall_log": self.stall_log[:5]}

    def is_part(self, th: threading.Thread) -> bool:
        return th in self._parts

    # --- scheduling (under _lock) -----------------------------------------------------------------------------------
    def _handoff(self) -> None:
        best: Optional[_Part] = None
        for q in self._parts.values():  # the ready: new threads, parked ones whose event is set (in park order)
            if q.state == "ready" or (q.state == "park" and q.ev is not None and q.ev.is_set()):
                if best is None or q.seq < best.seq:
                    best = q
        if best is None:
            for q in self._parts.values():
                if q.state == "park" and (best is None or (q.wake_t, q.seq) < (best.wake_t, best.seq)):
                    best = q
            if best is None or not math.isfinite(best.wake_t):
                if best is None:
                    return
                # (everyone waits on an event nobody can set: a deadlock in the code under test; let it run)
            if math.isfinite(best.wake_t) and best.wake_t > self._now:
                self._now = best.wake_t
        best.state = "run"
        self._runner = best
        self.handoffs += 1
        best.go.set()

    def _await_turn(self, p: _Part) -> None:
        while not _ORIG_EVENT_WAIT(p.go, 1.0):
            if self.closed:
                return

    def _enter_new(self) -> None:
        """A new participant's first act: wait for its turn."""
        p = self._parts.get(threading.current_thread())
        if p is not None:
            self._await_turn(p)

    def _exit(self) -> None:
        with self._lock:
            p = self._parts.pop(threading.current_thread(), None)
            if p is not None and not self.closed and (self._runner is p or self._runner is None):
                self._runner = None
                self._handoff()

    def _register_new(self, th: threading.Thread) -> None:
        with self._lock:
            self._parts[th] = _Part(th, next(self._pid), "ready", next(self._seq))

    # --- the watchdog (a free thread) -------------------------------------------------------------------------------
    def _watchdog(self) -> None:
        last_h, last_t, last_key = -1, time.perf_counter(), None
        same_t = last_t
        while not self.closed:
            _ORIG_SLEEP(WATCH_EVERY_S)
            now = time.perf_counter()
            if self.handoffs != last_h:
                last_h, last_t, last_key = self.handoffs, now, None
                continue
            r = self._runner
            if r is None:
                continue
            frame = sys._current_frames().get(r.thread.ident)
            if frame is None:  # (the runner died without leaving: drop it)
                self._detach(r, "runner gone")
                continue
            if _on_future(frame):  # (waiting on a GL render / executor job: work, however long -- the first EGL
                last_key = None    # context on a loaded host takes seconds)
                continue
            blocked = _blocked_in_threading(frame)
            key = (id(frame.f_code), frame.f_lasti)
            if key != last_key:
                last_key, same_t = key, now
            if (blocked and now - last_t >= self.stall_blocked_s) or (now - last_t >= self.stall_same_s
                                                                      and now - same_t >= self.stall_same_s):
                self._detach(r, f"{r.name} at {_where(frame)}")
                last_t = now

    def _detach(self, r: _Part, why: str) -> None:
        with self._lock:
            if self._runner is not r or self.closed:
                return
            r.state = "detached"
            self._runner = None
            self.stalls += 1
            self.stall_log.append(f"{self._now:.2f} {why}")
            self._handoff()


def _where(frame, n: int = 5) -> str:
    """file:line of the top n frames (the stall log)."""
    out = []
    while frame is not None and len(out) < n:
        out.append(f"{frame.f_code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(out)


def _on_future(frame) -> bool:
    """The runner waits on work another thread does: a future's result (the GL render's executor) or Thread.start
    (the new thread needs the GIL, which a long C call elsewhere -- an EGL context on a loaded host -- can hold for
    seconds)."""
    f, depth = frame, 0
    while f is not None and depth < 6:
        fn = f.f_code.co_filename
        if ("concurrent" in fn and "futures" in fn) or (fn.endswith("threading.py") and f.f_code.co_name == "start"):
            return True
        f, depth = f.f_back, depth + 1
    return False


def _blocked_in_threading(frame) -> bool:
    """The runner sits in a threading / queue wait (not a future's: _on_future)."""
    top = frame.f_code.co_filename
    return top.endswith("threading.py") or top.endswith("queue.py")


# --- the patches (active only with a lock-step clock, only for participants) ----------------------------------------------
def _active_part() -> Optional[Lockstep]:
    c = _ACTIVE
    if c is None or c.closed or getattr(_TLS, "raw", False):
        return None
    return c if c.is_part(threading.current_thread()) else None


def _event_wait(self, timeout=None):
    c = _active_part()
    if c is None:
        return _ORIG_EVENT_WAIT(self, timeout)
    if timeout is not None:
        return c.wait(self, timeout)
    while not c.wait(self, math.inf):
        if c.closed:
            return _ORIG_EVENT_WAIT(self, None)
    return True


def _sleep(s):
    c = _active_part()
    if c is None:
        return _ORIG_SLEEP(s)
    c.sleep(s)


def _is_executor_worker(th: threading.Thread) -> bool:
    tgt = getattr(th, "_target", None)
    return tgt is not None and getattr(tgt, "__module__", "").startswith("concurrent.futures")


def _start(self):
    c = _active_part()
    if c is None or _is_executor_worker(self):
        _TLS.raw = True
        try:
            return _ORIG_START(self)
        finally:
            _TLS.raw = False
    run0 = self.run

    def run():
        try:
            c._enter_new()
            run0()
        finally:
            c._exit()
    self.run = run
    c._register_new(self)
    _TLS.raw = True  # (Thread.start waits on its own _started event: a real wait, not a sim one)
    try:
        return _ORIG_START(self)
    finally:
        _TLS.raw = False


def _join(self, timeout=None):
    c = _active_part()
    if c is None or not c.is_part(self):
        return _ORIG_JOIN(self, timeout)
    ev = threading.Event()
    end = c.now() + (math.inf if timeout is None else timeout)
    while c.is_part(self) and c.now() < end and not c.closed:
        c.wait(ev, JOIN_STEP_S)
    if c.is_part(self) and not c.closed:
        return None  # (timed out on sim time, as join(timeout) on the robot)
    return _ORIG_JOIN(self, None if not c.closed else timeout)


class SimLock:
    """threading.Lock for our own code while a lock-step clock runs: a participant that finds it held parks on the
    clock until it is released (a thread holding a lock across a sim wait -- TwistLink.send holds its lock through
    the GDK call's CALL_S -- would otherwise block the baton). Anyone else blocks as on a plain lock."""

    def __init__(self):
        self._l = _ORIG_LOCK()
        self._free = threading.Event()

    def _take(self, blocking: bool, timeout: float) -> bool:
        if self._l.acquire(False):
            return True
        if not blocking:
            return False
        c = _active_part()
        if c is None:
            return self._l.acquire(True, timeout)
        end = c.now() + timeout if timeout is not None and timeout >= 0 else math.inf
        while True:
            self._free.clear()
            if self._l.acquire(False):
                return True
            if c.closed:
                return self._l.acquire(True, -1 if not math.isfinite(end) else max(0.0, end - c.now()) / c.pace)
            if c.now() >= end:
                return False
            c.wait(self._free, end - c.now())

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        return self._take(blocking, timeout)

    def release(self) -> None:
        self._l.release()
        self._free.set()

    def locked(self) -> bool:
        return self._l.locked()

    __enter__ = acquire

    def __exit__(self, *a) -> None:
        self.release()


class SimRLock(SimLock):
    """threading.RLock's counterpart of SimLock (owner + count; Condition's _is_owned / _release_save hooks)."""

    def __init__(self):
        super().__init__()
        self._owner: Optional[int] = None
        self._count = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        me = threading.get_ident()
        if self._owner == me:
            self._count += 1
            return True
        if not self._take(blocking, timeout):
            return False
        self._owner, self._count = me, 1
        return True

    __enter__ = acquire

    def release(self) -> None:
        if self._owner != threading.get_ident():
            raise RuntimeError("cannot release un-acquired lock")
        self._count -= 1
        if self._count == 0:
            self._owner = None
            super().release()

    def _is_owned(self) -> bool:
        return self._owner == threading.get_ident()

    def _release_save(self):
        st = (self._owner, self._count)
        self._owner, self._count = None, 0
        SimLock.release(self)
        return st

    def _acquire_restore(self, st) -> None:
        self._take(True, -1)
        self._owner, self._count = st


def _ours(depth: int = 2) -> bool:
    """The lock is made by our own code (roplay.*), not by the standard library's threading / futures / queue."""
    try:
        return sys._getframe(depth).f_globals.get("__name__", "").startswith("roplay.")
    except ValueError:
        return False


def _lock_factory():
    return SimLock() if _ACTIVE is not None and not _ACTIVE.closed and _ours() else _ORIG_LOCK()


def _rlock_factory(*a, **k):
    return SimRLock() if _ACTIVE is not None and not _ACTIVE.closed and _ours() else _ORIG_RLOCK(*a, **k)


def _patch() -> None:
    threading.Event.wait = _event_wait  # type: ignore[method-assign]
    threading.Thread.start = _start  # type: ignore[method-assign]
    threading.Thread.join = _join  # type: ignore[method-assign]
    threading.Lock = _lock_factory  # type: ignore[assignment,misc]
    threading.RLock = _rlock_factory  # type: ignore[assignment,misc]
    time.sleep = _sleep


def _unpatch() -> None:
    threading.Event.wait = _ORIG_EVENT_WAIT  # type: ignore[method-assign]
    threading.Thread.start = _ORIG_START  # type: ignore[method-assign]
    threading.Thread.join = _ORIG_JOIN  # type: ignore[method-assign]
    threading.Lock = _ORIG_LOCK  # type: ignore[misc]
    threading.RLock = _ORIG_RLOCK  # type: ignore[misc]
    time.sleep = _ORIG_SLEEP


def make(lockstep: bool, speedup: float) -> "WallClock | Lockstep":
    """The bench's timer: Lockstep(pace=speedup) (not installed yet) or WallClock(speedup)."""
    return Lockstep(pace=speedup) if lockstep else WallClock(speedup)


Timer = Callable[[threading.Event, float], bool]

__all__ = ["Lockstep", "WallClock", "make"]
