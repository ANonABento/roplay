"""Keep the 100 Hz arm stream on time inside a busy Python process (docs/research/arm_loop_rt.md).

The robot's motor layer force-stops the arms after a 15 ms gap between servo commands. In the voice
process the stream shares one interpreter (the GIL) with STT, TTS, the brain and the eyes, so three
things can make a tick late, and this module answers each:

- **GC pauses.** A full collection of a big process (torch, the models) holds the GIL for tens of ms.
  `SegmentGuard` disables the collector and freezes the heap for the length of a servo segment (one
  g2common.Servo stream) and restores both after: the stream never waits for a collection, and an
  explicit gc.collect() in another thread only walks what was made during the segment.
- **The GIL.** A busy pure-Python thread keeps the GIL up to `sys.getswitchinterval()` (5 ms) before
  it has to hand it over. The guard lowers it to SWITCH_S (1 ms) for the segment.
- **CPU priority.** live.sh used to start the whole process at nice 5 so voice yields to motion, and the
  arm stream inherited it. Unprivileged Linux threads can raise their nice value but never lower it,
  so the stream gets its own priority from birth: `boot()` (first thing in voice/run.py) starts the
  process's motion thread (`MotionThread`) at the nice the process started with (live.sh: 0), then
  sets every other thread to the voice nice (5); threads started later by them inherit 5. Every arm
  tool of the voice session runs on the motion thread (table_live). Policy "fifo" (opt-in) also asks
  for SCHED_FIFO on the streaming thread for each segment, when the user may (RLIMIT_RTPRIO or root).

$ROPLAY_SERVO_RT: "auto" (default: the above), "fifo" (also SCHED_FIFO per segment, if allowed),
"off" (none of it: the behaviour before 12-06; live.sh then starts the whole process at nice 5).

Nothing here changes what is commanded: it only changes when the stream gets the CPU. Standard library
only (the flat g2 tools import it on the robot's system python).
"""

from __future__ import annotations

import gc
import os
import queue
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence

SWITCH_S = float(os.environ.get("ROPLAY_SERVO_SWITCH_S", "0.001"))  # GIL switch interval in a segment (CPython 0.005)
FIFO_PRIO = int(os.environ.get("ROPLAY_SERVO_RT_PRIO", "10"))  # SCHED_FIFO priority (policy "fifo" only)
GAP_LATE_S = 0.011  # a command gap over this is a late tick (the period is 10 ms)
GAP_WATCHDOG_S = 0.015  # the motor layer's watchdog (profile control.watchdog_gap_s)


def policy() -> str:
    p = os.environ.get("ROPLAY_SERVO_RT", "auto").strip().lower()
    return p if p in ("auto", "fifo", "off") else "auto"


def _linux() -> bool:
    return sys.platform.startswith("linux")


def _tid() -> int:
    return threading.get_native_id()


def thread_nice(tid: Optional[int] = None) -> Optional[int]:
    """This thread's nice (Linux: per thread). None where that can't be read."""
    try:
        return os.getpriority(os.PRIO_PROCESS, tid if tid is not None else (_tid() if _linux() else 0))
    except (OSError, AttributeError):
        return None


def fifo_allowed() -> bool:
    """May this user put a thread on SCHED_FIFO (root, or RLIMIT_RTPRIO >= FIFO_PRIO)?"""
    if not _linux() or not hasattr(os, "sched_setscheduler"):
        return False
    try:
        import resource

        if os.geteuid() == 0:
            return True
        soft, _ = resource.getrlimit(resource.RLIMIT_RTPRIO)
        return soft == resource.RLIM_INFINITY or soft >= FIFO_PRIO
    except (ImportError, AttributeError, OSError, ValueError):
        return False


# --- the motion thread ---------------------------------------------------------------------------
class MotionThread:
    """One long-lived worker that runs the arm's work (a tool call, the way home). Started before the
    process lowers its other threads (boot), so it keeps the priority the process started with.
    run(fn) from any other thread blocks until fn is done there and returns its result (or raises its
    exception); from the motion thread itself it just calls fn."""

    def __init__(self, name: str = "motion"):
        self._q: "queue.Queue" = queue.Queue()
        self.busy = False
        self.tid: Optional[int] = None
        self._ready = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name=name)
        self.thread.start()
        self._ready.wait(2.0)

    def _loop(self) -> None:
        self.tid = _tid()
        self._ready.set()
        while True:
            job = self._q.get()
            if job is None:  # close()
                return
            fn, a, k, box, done = job
            self.busy = True
            try:
                box["r"] = fn(*a, **k)
            except BaseException as e:  # noqa: BLE001 -- handed back to the caller
                box["e"] = e
            finally:
                self.busy = False
                done.set()
                demote_others()  # threads the work started (helpers) go back to the voice nice

    def close(self, timeout: float = 2.0) -> None:
        """The thread ends after the work it has (tests; the voice process keeps it for its life)."""
        self._q.put(None)
        self.thread.join(timeout)

    def run(self, fn: Callable[..., Any], *a: Any, **k: Any) -> Any:
        if threading.current_thread() is self.thread:
            return fn(*a, **k)
        box: Dict[str, Any] = {}
        done = threading.Event()
        self._q.put((fn, a, k, box, done))
        done.wait()
        if "e" in box:
            raise box["e"]
        return box.get("r")


_MOTION: Optional[MotionThread] = None
_BOOT: Dict[str, Any] = {}


def motion_thread() -> Optional[MotionThread]:
    """The process's motion thread (boot() started it), or None (the stream runs where it is called)."""
    return _MOTION


def boot(voice_nice: Optional[int] = None) -> Dict[str, Any]:
    """First thing in the voice process: start the motion thread at the process's own nice, then set
    every other thread to `voice_nice` ($ROPLAY_VOICE_NICE; None: leave them). Returns what it did
    (logged; into the run receipt). Policy "off": nothing (live.sh then nices the whole process)."""
    global _MOTION
    if voice_nice is None:
        v = os.environ.get("ROPLAY_VOICE_NICE")
        voice_nice = int(v) if v not in (None, "") else None
    _BOOT.clear()
    _BOOT.update(policy=policy(), voice_nice=voice_nice, platform=sys.platform)
    if policy() == "off":
        return dict(_BOOT)
    if _MOTION is None:
        _MOTION = MotionThread()
    _BOOT.update(motion_nice=thread_nice(_MOTION.tid), fifo_allowed=fifo_allowed())
    if voice_nice is not None:
        _BOOT["demoted"] = demote_others(voice_nice)
    _BOOT["voice_nice_now"] = thread_nice()
    return dict(_BOOT)


def boot_info() -> Dict[str, Any]:
    return dict(_BOOT)


def demote_others(voice_nice: Optional[int] = None) -> int:
    """Linux: every thread of this process but the motion thread to at least `voice_nice` (only ever
    raises a nice value, which any user may). Returns how many threads changed."""
    if voice_nice is None:
        voice_nice = _BOOT.get("voice_nice")
    if voice_nice is None or not _linux() or _MOTION is None:
        return 0
    n = 0
    try:
        tids = [int(t) for t in os.listdir("/proc/self/task")]
    except OSError:
        return 0
    for t in tids:
        if t == _MOTION.tid:
            continue
        try:
            if os.getpriority(os.PRIO_PROCESS, t) < voice_nice:
                os.setpriority(os.PRIO_PROCESS, t, voice_nice)
                n += 1
        except OSError:
            pass  # a thread that ended meanwhile
    return n


# --- one servo segment ---------------------------------------------------------------------------
# The collector, the heap freeze and the GIL switch interval belong to the whole process, so the guard keeps
# them process-wide: the first guard in saves them and turns them, the last one out restores exactly that.
# (Per guard, a second RealG2 -- or a second guard on another thread -- entered while the first held them
# saved "GC off" as the state to restore and left the collector off for good after both exited; 12-06 the
# full test suite ran with the GC off from tests/test_a1.py on.)
_PROC_LOCK = threading.Lock()
_PROC: Dict[str, Any] = {"n": 0, "saved": None, "frozen": False, "error": None}


def _proc_enter() -> Dict[str, Any]:
    with _PROC_LOCK:
        _PROC["n"] += 1
        if _PROC["n"] == 1:
            _PROC.update(saved={"gc": gc.isenabled(), "switch": sys.getswitchinterval()}, frozen=False, error=None)
            try:
                gc.disable()
                if hasattr(gc, "freeze"):
                    gc.freeze()
                    _PROC["frozen"] = True
                sys.setswitchinterval(SWITCH_S)
            except Exception as e:  # noqa: BLE001 -- a guard that half-applied still restores below
                _PROC["error"] = f"{type(e).__name__}: {e}"
        return {"gc_frozen": _PROC["frozen"], "switch_ms": SWITCH_S * 1e3, "error": _PROC["error"]}


def _proc_exit() -> None:
    with _PROC_LOCK:
        if _PROC["n"] == 0:
            return
        _PROC["n"] -= 1
        if _PROC["n"] > 0:
            return
        saved, _PROC["saved"] = _PROC["saved"] or {}, None
        try:
            if "switch" in saved:
                sys.setswitchinterval(saved["switch"])
            if hasattr(gc, "unfreeze"):
                gc.unfreeze()
            if saved.get("gc", True):
                gc.enable()
        except Exception:  # noqa: BLE001
            pass


def guards_active() -> int:
    """How many SegmentGuards hold the process's GC / switch interval now (0: as the process had them)."""
    return _PROC["n"]


def release_all() -> int:
    """Give the process its GC / switch interval back whatever guards still hold them (a stream that was
    dropped open: tests/conftest.py after each test). Returns how many were held. A guard that exits later
    restores nothing more."""
    with _PROC_LOCK:
        n = _PROC["n"]
        _PROC["n"] = 1 if n else 0
    if n:
        _proc_exit()
    return n


class SegmentGuard:
    """GC off + heap frozen + a short GIL switch interval (+ SCHED_FIFO, policy "fifo") from enter()
    to exit(). Reentrant (a count); exit() restores exactly what enter() found. Never raises. Several
    guards (two RealG2s, two threads) share the process-wide part: the last one out restores it."""

    def __init__(self):
        self.depth = 0
        self.info: Dict[str, Any] = {}
        self._saved: Dict[str, Any] = {}

    def enter(self) -> Dict[str, Any]:
        self.depth += 1
        if self.depth > 1 or policy() == "off":
            return self.info
        s = self._saved = {"proc": True, "sched": None, "tid": _tid()}
        info = {"policy": policy(), "thread": threading.current_thread().name, "nice": thread_nice(),
                "gc_frozen": False, "fifo": False}
        p = _proc_enter()
        info["gc_frozen"], info["switch_ms"] = p["gc_frozen"], p["switch_ms"]
        if p["error"]:
            info["error"] = p["error"]
        if policy() == "fifo" and fifo_allowed():
            try:
                s["sched"] = (os.sched_getscheduler(s["tid"]), os.sched_getparam(s["tid"]))
                os.sched_setscheduler(s["tid"], os.SCHED_FIFO, os.sched_param(FIFO_PRIO))
                info["fifo"] = FIFO_PRIO
            except (OSError, AttributeError) as e:
                s["sched"] = None
                info["fifo_error"] = str(e)
        self.info = info
        return info

    def exit(self) -> None:
        if self.depth == 0:
            return
        self.depth -= 1
        if self.depth > 0 or not self._saved:
            return
        s, self._saved = self._saved, {}
        try:
            if s.get("sched") is not None:
                os.sched_setscheduler(s["tid"], s["sched"][0], s["sched"][1])  # the thread that entered
        except (OSError, AttributeError):
            pass
        if s.get("proc"):
            _proc_exit()


# --- per-move tick numbers -------------------------------------------------------------------------
def _pct(xs: Sequence[float], p: float) -> float:
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else 0.0


def gap_summary(sent_t: Sequence[float], late: Sequence[float] = ()) -> Dict[str, Any]:
    """Command gaps (what the watchdog sees) of one stream: p50 / p99 / max in ms, how many over
    GAP_LATE_S (a late tick) and over GAP_WATCHDOG_S (the motor layer would have stopped the arm),
    and the Servo's own lateness (max, ms)."""
    gaps = sorted(b - a for a, b in zip(sent_t, sent_t[1:]))
    lt = sorted(late)
    return {"ticks": len(sent_t), "gap_p50_ms": round(_pct(gaps, 0.5) * 1e3, 2),
            "gap_p99_ms": round(_pct(gaps, 0.99) * 1e3, 2), "gap_max_ms": round((gaps[-1] if gaps else 0.0) * 1e3, 2),
            "gaps_over_11ms": sum(g > GAP_LATE_S for g in gaps), "gaps_over_15ms": sum(g > GAP_WATCHDOG_S for g in gaps),
            "late_max_ms": round((lt[-1] if lt else 0.0) * 1e3, 2)}


def merge_gaps(moves: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The run's worst numbers over its moves (the receipt's `servo_gaps`)."""
    if not moves:
        return {"moves": 0}
    return {"moves": len(moves), "ticks": sum(m["ticks"] for m in moves),
            "gap_p99_ms_worst": max(m["gap_p99_ms"] for m in moves), "gap_max_ms": max(m["gap_max_ms"] for m in moves),
            "gaps_over_11ms": sum(m["gaps_over_11ms"] for m in moves),
            "gaps_over_15ms": sum(m["gaps_over_15ms"] for m in moves)}
