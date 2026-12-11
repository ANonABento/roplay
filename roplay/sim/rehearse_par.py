"""A rehearsal's independent pieces, worked out ahead in forked worker processes: same answers, less waiting.

Two places in a rehearsal run pure, independent pieces one after another, the first that passes winning:

- **the planner's shortlist** (GrabPlanner._verify): each stance + grip is checked in the twin of the scene (IK
  through every waypoint, the fast reach's dry run, the lines) until one passes. Each check is a function of the
  scene and that candidate alone. `ordered(fn, items)` yields fn(item) in order, the next items already being
  checked by workers; when one passes, the rest are dropped (killed).
- **rehearse_grips' tries** (`Speculation`): when the gate refuses a try's grip, the next try runs without that grip
  family. Its inputs are known as soon as this try's planner has picked its grip, well before the try's physics
  ends: a worker starts it then. If the try fails with the grip it first planned (the usual case), the worker's
  result is the next try's; if it ends on another grip (the pick re-planned, a put-back), the next try runs here.

Decisions are the very ones of one after another: a worker's result is used only for exactly the inputs the
sequential loop gives that piece; workers are forked from this process's main thread at a point between pieces
(its state as it is: monkeypatches, the bench's settings, the env, the caches), and a worker that dies, can't
send its result, or takes far too long has its piece run here instead. tests/test_rehearsal_speed.py and
docs/research/rehearsal_speed.md: every recorded look and bench rehearsal gives the same answers with and without.

Workers: $ROPLAY_REHEARSAL_PAR worker processes at a time (default `default_workers()`: 2, fewer when this process
may only use a few cores -- the Thor's voice process is pinned to 3 cores that gdk_service shares: 1 there); 0: off,
everything one after another as before. A worker forks no workers of its own (at most 1 + N processes). Off as well
with a viewer, a split rehearsal or a planner (their books live in this process), and without os.fork. Workers never
render (OpenGL doesn't survive a fork): a piece that would goes back to the parent whole (`WorkerCannotRender`), and
the tries of a rehearsal that ends at a ready pose (its view check renders) aren't started early at all.
"""

from __future__ import annotations

import os
import pickle
import select
import signal
import struct
import sys
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

PAR_WORKERS = 2  # worker processes at a time (this one + 2 = 3 processes at most)
WAIT_MAX_S = 600.0  # a worker not back after this long: killed, its piece run here
_MISSING = object()


def default_workers() -> int:
    """PAR_WORKERS, leaving 2 of the cores this process may run on to everything else (the Thor: 3 pinned -> 1)."""
    try:
        n = len(os.sched_getaffinity(0))  # (Linux: the cores this process is pinned to)
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(0, min(PAR_WORKERS, n - 2))


def workers() -> int:
    v = (os.environ.get("ROPLAY_REHEARSAL_PAR") or "").strip().lower()
    if v in ("", "auto"):
        # the robot (Linux aarch64, the Thor): off until a robot-day check of forking the voice process (it
        # may hold CUDA); ROPLAY_REHEARSAL_PAR=on / <n> opts in there
        import platform

        if platform.system() == "Linux" and platform.machine() in ("aarch64", "arm64"):
            return 0
        return default_workers() if hasattr(os, "fork") else 0
    if v == "on":
        return default_workers() if hasattr(os, "fork") else 0
    if v in ("off", "false", "no"):
        return 0
    try:
        return max(0, int(v)) if hasattr(os, "fork") else 0
    except ValueError:
        return 0


# --- workers ---------------------------------------------------------------------------------------------------
_IS_WORKER = False  # this process is a worker: it forks none of its own
_LIVE: Dict[int, "Worker"] = {}  # pid -> this process's live workers
ERRORS: List[str] = []  # the last workers' failures (kind: why)
STATS = {"forks": 0, "used": 0, "here": 0, "dropped": 0, "lost": 0}


def _send(fd: int, obj) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    buf = memoryview(struct.pack("<Q", len(data)) + data)
    while len(buf):
        buf = buf[os.write(fd, buf):]


def _blas_single_thread() -> None:
    """In a worker, before any numpy matrix product: macOS Accelerate's BLAS runs bigger products on its own thread
    pool (libdispatch), which doesn't survive a fork -- the worker segfaulted in `W.T @ W` (mink's QP objective) on
    scenes with more items (a bigger model). Single-threaded it computes the same numbers (the recorded looks are
    bit-identical with it on from the start: docs/research/rehearsal_speed.md). Linux (OpenBLAS: fork handlers of its
    own): nothing to do."""
    if sys.platform != "darwin":
        return
    try:
        import ctypes

        acc = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        acc.BLASSetThreading.argtypes = [ctypes.c_int]
        acc.BLASSetThreading(1)  # BLAS_THREADING_SINGLE_THREADED
    except (OSError, AttributeError):
        pass  # (an older macOS: a crash there is a lost worker, its piece runs in the parent)


class WorkerCannotRender(BaseException):
    """A worker reached a render (the ready pose's view check, roplay.motion.ready): OpenGL doesn't survive a fork
    (macOS CGL segfaulted there; EGL on the Thor is no safer), so its piece runs in the parent instead. A
    BaseException: no `except Exception` on the way may turn it into an answer."""


def _no_rendering() -> None:
    """In a worker: mujoco.Renderer raises WorkerCannotRender (the piece goes back to the parent, whole)."""
    try:
        import mujoco
    except ImportError:
        return

    class _NoRenderer:
        roplay_blocked = True  # roplay.sim.gl.renderer: raised before any render check (the piece goes back whole)

        def __init__(self, *a, **kw):
            raise WorkerCannotRender("no rendering in a rehearsal worker")

    mujoco.Renderer = _NoRenderer


def _background(pid: int, on: bool) -> None:
    """macOS: process `pid` (0: this one; only a process may lift its own) to background priority (efficiency
    cores) or back. Elsewhere nothing."""
    if sys.platform != "darwin":
        return
    try:
        os.setpriority(4, pid, 0x1000 if on else 0)  # PRIO_DARWIN_PROCESS, PRIO_DARWIN_BG
    except OSError:
        pass


_THREAD = __import__("threading").local()  # .no_fork: this thread forks no workers (a background ready plan)


def no_fork_in_this_thread(on: bool = True) -> None:
    """The calling thread's rehearsals fork no workers (roplay.runtime.g2.ready_plans: the background planner runs one
    rehearsal at a time on one core, beside the live session; its workers would compete with the person's own)."""
    _THREAD.no_fork = bool(on)


def free() -> int:
    """Workers this process may fork now."""
    if _IS_WORKER or getattr(_THREAD, "no_fork", False):
        return 0
    return max(0, workers() - len(_LIVE))


class Worker:
    """A forked process working out one piece; its messages arrive on a pipe (`next_message`)."""

    def __init__(self, pid: int, fd: int, tag):
        self.pid, self.fd, self.tag = pid, fd, tag
        self.buf = b""
        self.done = False

    @classmethod
    def fork(cls, fn: Callable[[Callable], object], tag=None, background: bool = False) -> Optional["Worker"]:
        """fn(send) runs in a new worker process (send(msg): a message to this one, any number); its return value
        comes back as the last message ("done", value). None: no worker free (or fork failed). background: a
        speculative piece the parent may never need: on macOS it runs at background priority (the efficiency cores)
        until the parent waits for it (`promote`); elsewhere as any worker."""
        global _IS_WORKER
        if free() <= 0:
            return None
        try:
            r, w = os.pipe()
        except OSError:
            return None
        for f in (sys.stdout, sys.stderr):  # (nothing buffered here gets written twice by the child)
            try:
                f.flush()
            except Exception:  # noqa: BLE001
                pass
        try:
            pid = os.fork()
        except OSError:
            os.close(r)
            os.close(w)
            return None
        if pid == 0:  # the worker
            code = 0
            try:
                _IS_WORKER = True
                os.close(r)
                for wk in list(_LIVE.values()):  # (its siblings' pipes are not its own)
                    try:
                        os.close(wk.fd)
                    except OSError:
                        pass
                _LIVE.clear()
                signal.signal(signal.SIGINT, signal.SIG_DFL)
                _blas_single_thread()
                _no_rendering()
                if background and sys.platform == "darwin":
                    _background(0, True)
                    signal.signal(signal.SIGUSR1, lambda *_: _background(0, False))  # (the parent's `promote`)
                try:  # (a worker that crashes says where on stderr; its piece runs in the parent)
                    import faulthandler

                    if not faulthandler.is_enabled():
                        faulthandler.enable()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    val = fn(lambda msg: _send(w, ("msg", msg)))
                    _send(w, ("done", val))
                except BaseException as e:  # noqa: BLE001 -- the piece runs again in the parent (it raises there)
                    _send(w, ("error", repr(e)))
            except BaseException:  # noqa: BLE001
                code = 1
            finally:
                for f in (sys.stdout, sys.stderr):
                    try:
                        f.flush()
                    except Exception:  # noqa: BLE001
                        pass
                os._exit(code)
        os.close(w)
        wk = cls(pid, r, tag)
        wk.background = bool(background and sys.platform == "darwin")
        _LIVE[pid] = wk
        STATS["forks"] += 1
        return wk

    def next_message(self, timeout: Optional[float]) -> Tuple[str, object]:
        """("msg", m) / ("done", value) / ("error", why) / ("eof", None): the pipe closed with nothing more /
        ("timeout", None)."""
        t_end = None if timeout is None else time.monotonic() + timeout
        while True:
            if len(self.buf) >= 8:
                n = struct.unpack("<Q", self.buf[:8])[0]
                if len(self.buf) >= 8 + n:
                    msg = pickle.loads(self.buf[8:8 + n])
                    self.buf = self.buf[8 + n:]
                    if msg[0] in ("done", "error"):
                        self._reap()
                    return msg
            left = None if t_end is None else t_end - time.monotonic()
            if left is not None and left <= 0:
                return "timeout", None
            ready, _, _ = select.select([self.fd], [], [], left)
            if not ready:
                continue
            b = os.read(self.fd, 1 << 20)
            if not b:
                self._reap()
                return "eof", f"exit status {getattr(self, 'status', None)}"
            self.buf += b

    def result(self, timeout: float = WAIT_MAX_S, on_msg: Optional[Callable] = None):
        """The piece's value (other messages to on_msg on the way), or _MISSING (the worker failed: killed)."""
        while True:
            kind, val = self.next_message(timeout)
            if kind == "msg":
                if on_msg is not None:
                    on_msg(val)
                continue
            if kind == "done":
                return val
            ERRORS.append(f"{kind}: {val}"[:300])  # (why a worker's piece ran here after all: logging only)
            del ERRORS[:-20]
            self.kill()
            return _MISSING

    def promote(self) -> None:
        """A background worker (macOS) back to normal priority: it lifts its own on SIGUSR1."""
        if getattr(self, "background", False) and not self.done:
            try:
                os.kill(self.pid, signal.SIGUSR1)
            except OSError:
                pass

    def kill(self) -> None:
        if not self.done:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except OSError:
                pass
            self._reap()

    def _reap(self) -> None:
        if self.done:
            return
        self.done = True
        try:
            os.close(self.fd)
        except OSError:
            pass
        try:
            self.status = os.waitpid(self.pid, 0)[1]
        except ChildProcessError:
            pass
        _LIVE.pop(self.pid, None)


# --- the planner's shortlist ----------------------------------------------------------------------------------------
def on_for(kind: str) -> bool:
    """Workers for this kind of piece ("verify", "fit", "tries"): all of them unless $ROPLAY_REHEARSAL_PAR_SKIP
    names it (comma-separated; measuring each alone, docs/research/rehearsal_speed.md)."""
    return kind not in {k.strip() for k in os.environ.get("ROPLAY_REHEARSAL_PAR_SKIP", "").split(",")}


def ordered(fn: Callable, items: Sequence, kind: str = "verify") -> Iterator:
    """fn(item) for each item, in order (a generator: the caller stops when it has what it wants), the next items
    worked out ahead by workers when there are any free. fn must be a function of its item and the process's
    state at this call alone (the state the workers are forked with)."""
    items = list(items)
    if len(items) < 2 or free() <= 0 or not on_for(kind):
        for x in items:
            yield fn(x)
        return
    ahead: Dict[int, Worker] = {}
    nxt = 1  # the first item no worker has

    def top_up() -> None:
        nonlocal nxt
        while nxt < len(items) and free() > 0:
            x = items[nxt]
            wk = Worker.fork(lambda send, x=x: fn(x), tag=nxt)
            if wk is None:
                break
            ahead[nxt] = wk
            nxt += 1

    try:
        top_up()
        for i, x in enumerate(items):
            got = _MISSING
            wk = ahead.pop(i, None)
            if wk is not None:
                got = wk.result()
                STATS["used" if got is not _MISSING else "lost"] += 1
            if got is _MISSING:
                nxt = max(nxt, i + 1)
                STATS["here"] += 1
                got = fn(x)
            yield got
            top_up()
    finally:
        for wk in ahead.values():
            wk.kill()
            STATS["dropped"] += 1


# --- rehearse_grips' tries ------------------------------------------------------------------------------------------
class Speculation:
    """One rehearse_grips call's speculative tries (see the module doc). `run(k, avoid)` is try k's result."""

    def __init__(self, meas, item, joints, n: int, kw: Dict):
        from roplay.motion.grip_log import grip_key

        self.meas, self.item, self.joints, self.n, self.kw = meas, item, joints, n, kw
        self.grip_key = grip_key
        self.ahead: Dict[Tuple[int, Tuple[str, ...]], Worker] = {}
        self.stats = {"used": 0, "here": 0, "dropped": 0, "lost": 0}

    @classmethod
    def start(cls, meas, item, joints, n: int, kw: Dict) -> Optional["Speculation"]:
        from roplay.sim.split import split_mode

        if n < 2 or free() <= 0 or not on_for("tries") or kw.get("ready") or kw.get("viewer") is not None or kw.get("planner") is not None \
                or split_mode(kw.get("split")):
            return None
        return cls(meas, item, joints, n, kw)

    def _try(self, k: int, avoid: Tuple[str, ...], on_plan) -> Dict:
        from roplay.sim.rehearse import rehearse

        return rehearse(self.meas, self.item, self.joints, avoid=list(avoid), stop_early=k != self.n - 1,
                        on_plan=on_plan, **self.kw)

    def _on_plan(self, k: int, avoid: Tuple[str, ...], grip: str) -> None:
        """Try k (avoiding `avoid`) planned `grip`: should it fail with it, try k + 1 avoids that family too --
        a worker starts that one now (from this process's main thread: a point between pieces)."""
        g = self.grip_key(grip) if grip else None
        if k + 1 >= self.n or not g or g in avoid:
            return  # (the loop stops there: no next try)
        job = (k + 1, avoid + (g,))
        if job in self.ahead:
            return
        wk = Worker.fork(lambda send: self._try(job[0], job[1], lambda g2: send(("plan", g2))), tag=job,
                         background=os.environ.get("ROPLAY_REHEARSAL_TRY_BG", "1") != "0")
        if wk is not None:
            self.ahead[job] = wk

    def run(self, k: int, avoid) -> Dict:
        """Try k avoiding `avoid` (rehearse_grips' loop): a worker's result if one ran exactly this, else run here."""
        job = (k, tuple(avoid))
        wk = self.ahead.pop(job, None)
        if wk is not None:
            wk.promote()  # (needed now: full speed)
            got = wk.result(on_msg=lambda m: self._on_plan(k, job[1], m[1]) if m and m[0] == "plan" else None)
            if got is not _MISSING:
                self.stats["used"] += 1
                return got
            self.stats["lost"] += 1
        for j, w in list(self.ahead.items()):  # tries this run won't reach (not after try k on its avoid list)
            if not (j[0] > k and j[1][:len(job[1])] == job[1]):
                w.kill()
                del self.ahead[j]
                self.stats["dropped"] += 1
        self.stats["here"] += 1
        return self._try(k, job[1], lambda g: self._on_plan(k, job[1], g))

    def close(self) -> None:
        for w in self.ahead.values():
            w.kill()
            self.stats["dropped"] += 1
        self.ahead.clear()

    def report(self) -> Dict:
        return dict(self.stats)


def kill_all() -> None:
    """Every live worker of this process (tests; an interrupted rehearsal's leftovers)."""
    for wk in list(_LIVE.values()):
        wk.kill()


def live() -> List[int]:
    return list(_LIVE)
