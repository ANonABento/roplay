"""One motion gate that every motion loop checks on every tick (run ON the robot's Thor).

A convenience stop, not a safety system: the robot's physical E-stop stays the real one, and a
hung process checks nothing. The GDK has no software E-stop call, so "stop" here means the motion
loops stop moving the robot:

- arms: `g2common.Servo.send()` keeps sending the last commanded position (the arm holds still,
  it does not go limp). PAUSE holds until re-armed, then the loop carries on (each tick's step is
  still capped by the Servo's max_vel). STOP holds for one tick and raises `MotionStopped`, which
  ends the script the way any other abort does.
- base: `base_move.py` cancels its Pnc task (a relative move can't be paused, so both cancel).

The operator closes the gate (the console, this CLI); the system latches STOP on its own (lost
heartbeat, END SESSION). Voice never touches it: what a customer says can't move or hold the robot. A
console that is driving the robot also sends a heartbeat; if it goes quiet for HB_TIMEOUT_S
(laptop asleep, Wi-Fi gone, tab closed) the gate latches to STOP. Only `rearm()` opens it again.

The state is two small files on tmpfs, so any process (any language) can read or set it and a
check costs a couple of microseconds:

    python3 motion_gate.py status | stop [reason] | pause [reason] | start [reason] | rearm

Three closed kinds: "pause" (a task holds and may carry on), "stop" (the task ends; latched) and
"start" (nothing running; waiting for the operator's START). Motion loops treat "start" like
"stop". The console opens the gate as START (only from "start", and only with the arms at the
start pose) and RESUME (only from "pause"); RESET (from pause, stop or start) cancels any task,
drives the arms to the start pose (home.py) and leaves the gate at "start".

Writes to the gate (stop / pause / start / rearm, the lost-heartbeat latch) take an exclusive flock,
so a PAUSE's read-modify-write can never overwrite a STOP written meanwhile.

Two more rules every motion process follows (g2common.Servo, RealG2, base_move.py):

- **Dead-man required.** Motion starts only while a driver's heartbeat is fresh (younger than
  HB_TIMEOUT_S: a console page is open and driving). No heartbeat file means no dead-man, so
  `require_deadman()` refuses. Bench scripts run by hand without a console opt out with
  ``ROPLAY_NO_DEADMAN=1`` in the environment (the physical E-stop in reach, someone watching).
- **One mover.** `own_motion()` takes an exclusive flock on roplay_motion_owner for the process;
  a second process that tries to move the robot meanwhile is refused (`MotionOwned`). The OS drops
  the lock when the process exits; `release_motion()` drops it earlier.

`last_motion_time()` is when anything last moved (the MOVING record every motion loop writes): an
eyes look older than that no longer shows the table as it is (roplay.runtime.g2.freshlook).

Fail-closed details (audit 12-08, RT-05/06/07, self-checks S7/S8):

- **Heartbeat freshness is on the monotonic clock**, never the wall clock: the file carries the writer's
  `time.monotonic()` (system-wide: CLOCK_MONOTONIC on Linux, mach time on macOS), so an NTP step or a hand-set
  clock can't make a dead console look fresh. A heartbeat stamped in the future (by more than HB_FUTURE_TOL_S)
  is stale. A file without the monotonic stamp (an older writer) falls back to its mtime on the wall clock, and
  a negative age there is stale too.
- **One gate directory for every process** (`gate_dir()`): $ROPLAY_GATE_DIR, else /dev/shm; /tmp only off
  Linux (the Mac, tests). A named directory that doesn't exist, or a Linux host without /dev/shm, is no gate:
  every motion loop reads it as STOP ("gate dir ..."), never as open, and the dead-man refuses even with the
  bench opt-out. A mover whose directory differs from the console's sees no heartbeat there and refuses to
  start (require_deadman names the directory it looked in).
- **Who closed it** is kept with every close (the stop file's 4th field, `closed_by()`), and every close prints
  one line saying which process closed the gate and why (S8).
"""

from __future__ import annotations

import contextlib
import fcntl
import math
import os
import sys
import threading
import time
from typing import Iterator, Optional, Tuple

GATE_DIR_ENV = "ROPLAY_GATE_DIR"


def gate_dir(env=None) -> str:
    """THE gate directory, for every process that reads or writes the gate (motion loops, the console, the arm
    status): $ROPLAY_GATE_DIR, else /dev/shm (tmpfs), else -- only off Linux (the Mac, tests) -- /tmp. On Linux
    without /dev/shm it is still "/dev/shm": a missing directory reads as STOP (`dir_problem`); it never silently
    becomes another directory the console doesn't use."""
    e = os.environ if env is None else env
    if e.get(GATE_DIR_ENV):
        return e[GATE_DIR_ENV]
    if os.path.isdir("/dev/shm") or sys.platform.startswith("linux"):
        return "/dev/shm"
    return "/tmp"


DIR = gate_dir()
HB_TIMEOUT_S = 0.5  # A: dead-man -- a heartbeat older than this latches STOP (code, never config)
HB_FUTURE_TOL_S = 0.05  # A: a heartbeat stamped further than this in the future is stale (the clock moved)


def _path(name: str) -> str:
    return os.path.join(DIR, name)


def _stop_file() -> str:
    return _path("roplay_motion_stop")


def _pause_file() -> str:
    return _path("roplay_motion_last_pause")


def _hb_file() -> str:
    return _path("roplay_motion_heartbeat")


def _active_file() -> str:
    return _path("roplay_motion_active")


def _lock_file() -> str:
    return _path("roplay_motion_gate.lock")


def _owner_file() -> str:
    return _path("roplay_motion_owner")


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """Every write to the gate holds this: a read-modify-write (pause) never loses a stop."""
    fd = os.open(_lock_file(), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # closing drops the lock


def _write(path: str, text: str) -> None:
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}"  # per thread: two of one process never share it
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)  # readers never see a half-written file


def _read() -> Optional[Tuple[str, str, float]]:
    with open(_stop_file()) as f:
        kind, reason, t = (f.read().rstrip("\n").split("\t") + ["", "", "0"])[:3]
    try:
        at = float(t)
    except ValueError:
        at = 0.0
    return (kind if kind in ("pause", "start") else "stop"), (reason or kind), at


def dir_problem() -> Optional[str]:
    """Why the gate directory can't be used (None: it can). No gate directory is a STOP, never an open gate."""
    if not os.path.isdir(DIR):
        return f"gate dir {DIR} missing (every process must use the same {GATE_DIR_ENV})"
    return None


def _me() -> str:
    """Who is closing the gate: this program and its pid (S8: every stop says what stopped the arm)."""
    return f"{os.path.basename(sys.argv[0] or '') or 'python'} pid {os.getpid()}"


def closed_by() -> Optional[str]:
    """Which process closed the gate (the stop file's 4th field), or None (open, or an older writer)."""
    try:
        with open(_stop_file()) as f:
            parts = f.read().rstrip("\n").split("\t")
        return parts[3] if len(parts) > 3 and parts[3] else None
    except OSError:
        return None


def _say_closed(kind: str, reason: str) -> None:
    print(f"[gate] {kind.upper()} by {_me()}: {reason}", file=sys.stderr, flush=True)


def stop(reason: str = "stop", pause: bool = False) -> None:
    """Close the gate. A pause never downgrades a stop (or a start: nothing is running); a second
    pause adds its reason (two consoles, say; one RESUME clears them all). The time is the first
    closing's, so a motion loop can tell how long its reaction took."""
    with _locked():
        _stop_locked(reason, pause)


def _stop_locked(reason: str, pause: bool) -> None:
    said = reason
    new_pause = False
    if pause:
        try:
            kind, why, at = _read()
            if kind in ("stop", "start"):
                return
            if reason in why.split(" + "):
                return
            reason, t = f"{why} + {reason}", at
        except OSError:
            t = time.time()
            new_pause = True
    else:
        t = time.time()
    _write(_stop_file(), f"{'pause' if pause else 'stop'}\t{reason}\t{t:.3f}\t{_me()}\n")
    if new_pause:
        _write(_pause_file(), str(t))  # remember the pause after RESUME removes the gate's closing record
    _say_closed("pause" if pause else "stop", said)


def pause(reason: str = "pause") -> None:
    stop(reason, pause=True)


def start(reason: str = "press START") -> None:
    """Closed, waiting for START: what the console sets when it comes up and after RESET has put
    the arms at the start pose. Motion loops treat it like a stop."""
    with _locked():
        _write(_stop_file(), f"start\t{reason}\t{time.time():.3f}\t{_me()}\n")


def closed_at() -> Optional[float]:
    """When the gate closed (time.time()), or None when open."""
    try:
        return _read()[2] or None
    except OSError:
        return None


def rearm() -> None:
    """Open the gate. Also forgets the heartbeat (a stale one would close it again at once): a
    console that keeps driving sends one right after; without one, motion refuses to start
    (`require_deadman`) unless ROPLAY_NO_DEADMAN=1."""
    with _locked():
        try:
            kind, _, at = _read()
        except FileNotFoundError:
            pass
        else:
            if kind == "pause":
                # The pause may have latched just before its timestamp write failed. Preserve it
                # before deleting the closing record so a new run still has to look again.
                saved = _saved_pause_time()
                if saved is None or round(saved, 3) < at:
                    _write(_pause_file(), str(at))
        for p in (_stop_file(), _hb_file()):
            try:
                os.remove(p)
            except FileNotFoundError:
                pass


def heartbeat() -> None:
    """Called several times a second by whoever is driving (the console). Arms the dead-man. The file holds the
    wall time (for people) and the monotonic time (what freshness is judged on)."""
    _write(_hb_file(), f"{time.time():.3f}\t{time.monotonic():.6f}\n")


class HeartbeatStats:
    """Inter-arrival times of the driver's heartbeats (the console server keeps one; S7 / RT-05): the p99 and max
    gap over the last `keep` beats on the monotonic clock. `note()` returns a warning (once per `every_s`) when the
    p99 gap is above HB_TIMEOUT_S / 2 -- the link is close to latching STOP on its own (a throttled tab, Wi-Fi)."""

    def __init__(self, keep: int = 600, every_s: float = 10.0):
        self.keep, self.every_s = int(keep), float(every_s)
        self.gaps: list = []
        self.last: Optional[float] = None
        self.warned_t: Optional[float] = None
        self.n = 0

    def beat(self, now: Optional[float] = None) -> Optional[str]:
        now = time.monotonic() if now is None else now
        if self.last is not None:
            self.gaps.append(now - self.last)
            del self.gaps[:-self.keep]
        self.last = now
        self.n += 1
        return self.note(now)

    def p99(self) -> Optional[float]:
        if len(self.gaps) < 10:
            return None
        g = sorted(self.gaps)
        return g[min(len(g) - 1, int(0.99 * len(g)))]

    def summary(self) -> dict:
        p = self.p99()
        return {"beats": self.n, "gap_p99_ms": None if p is None else round(p * 1e3, 1),
                "gap_max_ms": round(max(self.gaps) * 1e3, 1) if self.gaps else None}

    def note(self, now: float) -> Optional[str]:
        p = self.p99()
        if p is None or p <= HB_TIMEOUT_S / 2:
            return None
        if self.warned_t is not None and now - self.warned_t < self.every_s:
            return None
        self.warned_t = now
        return (f"heartbeat gaps p99 {p * 1e3:.0f} ms, max {max(self.gaps) * 1e3:.0f} ms: over half the "
                f"{HB_TIMEOUT_S * 1e3:.0f} ms dead-man -- the link may latch STOP on its own (Wi-Fi, a throttled tab)")


def end_heartbeat() -> None:
    """A clean disconnect: stop watching the heartbeat without closing the gate."""
    try:
        os.remove(_hb_file())
    except FileNotFoundError:
        pass


def _hb_age() -> Optional[float]:
    """Seconds since the last heartbeat, or None when there is no heartbeat file. On the monotonic clock (the file's
    2nd field); a file without it (an older writer): its mtime on the wall clock. A heartbeat from the future (age
    below -HB_FUTURE_TOL_S: the clock moved, or a stamp from before a reboot) is stale: +inf."""
    try:
        with open(_hb_file()) as f:
            parts = f.read().split()
        if len(parts) >= 2:
            age = time.monotonic() - float(parts[1])
        else:
            age = time.time() - os.stat(_hb_file()).st_mtime
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return float("inf")  # unreadable / garbled: no dead-man
    return float("inf") if age < -HB_FUTURE_TOL_S else max(age, 0.0)


def state() -> Optional[Tuple[str, str]]:
    """None when motion may run, else ("stop" | "pause", reason). Called every tick."""
    try:
        kind, reason, _ = _read()
        return kind, reason
    except FileNotFoundError:
        if (bad := dir_problem()):
            return ("stop", bad)  # no gate directory: never "open"
    except OSError:
        return ("stop", "gate unreadable")
    age = _hb_age()
    if age is None or age <= HB_TIMEOUT_S:
        return None
    with _locked():  # look again under the lock: a RESUME / START may have just rearmed and beaten
        try:
            kind, reason, _ = _read()
            return kind, reason
        except FileNotFoundError:
            pass
        except OSError:
            return ("stop", "gate unreadable")
        age = _hb_age()
        if age is None or age <= HB_TIMEOUT_S:
            return None
        why = (f"heartbeat lost ({age:.1f} s)" if age != float("inf")
               else "heartbeat lost (stamped in the future: the clock moved)")
        _stop_locked(why, False)  # latch: the link coming back doesn't restart motion
        end_heartbeat()
    return ("stop", why)


DEADMAN_OPT_OUT = "ROPLAY_NO_DEADMAN"  # =1: bench scripts run by hand, no console (see the module doc)


def deadman(strict: bool = False) -> Optional[str]:
    """Why motion may not start for lack of a dead-man (None: a fresh heartbeat, or opted out). `strict`: the
    opt-out doesn't count (the stop test's speed ramp: a console must be driving)."""
    if (bad := dir_problem()):
        return f"no dead-man: {bad}"  # (no opt-out: without a gate nothing could stop the motion)
    if not strict and os.environ.get(DEADMAN_OPT_OUT) == "1":
        return None
    age = _hb_age()
    if age is None:
        return (f"no dead-man: no console heartbeat in {DIR} (open the console and press START -- it must use the "
                f"same gate dir, {GATE_DIR_ENV} -- or set {DEADMAN_OPT_OUT}=1 for a bench script)")
    if age > HB_TIMEOUT_S:
        if age == float("inf"):
            return "no dead-man: the console heartbeat is stamped in the future (the clock moved)"
        return f"no dead-man: the console heartbeat is {age:.1f} s old (> {HB_TIMEOUT_S} s)"
    return None


def require_deadman() -> None:
    """At the start of every motion: raise MotionStopped without a fresh heartbeat (or the opt-out)."""
    if (why := deadman()):
        raise MotionStopped(why)


class MotionStopped(RuntimeError):
    pass


ACTIVE_EVERY_S, ACTIVE_STALE_S = 0.5, 1.5
_active_t = 0.0


def active(name: str, force: bool = False, until: Optional[float] = None) -> None:
    """Called from a motion loop each tick; writes at most every ACTIVE_EVERY_S (unless `force`), so
    the console can show MOVING (with the script's name) vs IDLE. `until`: a one-shot command that
    keeps moving after it is sent (a gripper closing) says until when."""
    global _active_t
    if _vc is not None and (force or _vc[2] != "open"):  # (a gripper / one-shot command, or motion after the window)
        view_clear_drop()
    t = time.time()
    if force or t - _active_t >= ACTIVE_EVERY_S:
        _active_t = t
        _write(_active_file(), f"{name}\t{max(t, until or 0.0):.3f}\n")


def activity() -> Optional[str]:
    """The name of the motion running now (reported in the last ACTIVE_STALE_S), else None."""
    try:
        with open(_active_file()) as f:
            name, t = (f.read().split("\t") + ["0"])[:2]
        return name if time.time() - float(t) < ACTIVE_STALE_S else None
    except (OSError, ValueError):
        return None


def last_motion_time() -> Optional[float]:
    """When the robot last moved, as far as any motion loop said (time.time(); the last MOVING record
    plus ACTIVE_EVERY_S, since a loop writes it at most that often), or None if no record is left
    (tmpfs is cleared at boot)."""
    try:
        with open(_active_file()) as f:
            _, t = (f.read().split("\t") + ["0"])[:2]
        return float(t) + ACTIVE_EVERY_S
    except (OSError, ValueError):
        return None


# -- the "view clear" window (cycle-time cut P6, 12-21: roplay.runtime.g2.early_look; default off) ---------------------
# While a drop's retreat runs with the whole arm out of the head camera's view, its stream keeps a window here:
# (since, until, "open" | "closed"). Written only by the process that streams (RealG2's ViewWatch); any motion record
# that isn't one of its watched ticks drops it (above), as does a tick back in view. Readers (freshlook,
# RealG2.check_scene) ask `moved_since`. $ROPLAY_EARLY_LOOK unset: no window is ever kept and moved_since is
# exactly "the last motion record is at or after t".
EARLY_LOOK_ENV = "ROPLAY_EARLY_LOOK"
VC_WRITE_EVERY_S = 0.05  # the open window's end is written at most this often (a reader may see it a little early:
#                          the safe side -- a look then reads as moved after)
_vc: Optional[list] = None  # [since, until, state] in this (the streaming) process
_vc_written = 0.0


def _early_look_on() -> bool:
    return os.environ.get(EARLY_LOOK_ENV, "0").strip().lower() in ("1", "on", "true", "yes")


def _vc_file() -> str:
    return _path("roplay_view_clear")


def _vc_write(force: bool = False) -> None:
    global _vc_written
    t = time.time()
    if _vc is not None and (force or t - _vc_written >= VC_WRITE_EVERY_S):
        _vc_written = t
        _write(_vc_file(), f"{_vc[0]:.4f}\t{_vc[1]:.4f}\t{_vc[2]}\n")


def view_clear_open() -> None:
    """The arm is out of the camera's view from now on (this tick's pose included)."""
    global _vc
    if not _early_look_on():
        return
    t = time.time()
    _vc = [t, t, "open"]
    _vc_write(force=True)


def view_clear_extend() -> None:
    """Another tick of the open window's stream, still out of view."""
    if _vc is not None and _vc[2] == "open":
        _vc[1] = time.time()
        _vc_write()


def view_clear_close() -> None:
    """The watched phase is over (the stream stopped out of view): the window keeps its end; the next motion drops it."""
    if _vc is not None and _vc[2] == "open":
        _vc[1], _vc[2] = time.time(), "closed"
        _vc_write(force=True)


def view_clear_drop() -> None:
    global _vc
    _vc = None
    try:
        os.remove(_vc_file())
    except OSError:
        pass


def view_clear_state() -> Optional[str]:
    """This process's window: "open", "closed" or None."""
    return None if _vc is None else _vc[2]


def view_clear() -> Optional[Tuple[float, float, str]]:
    """The window as written (any process): (since, until, state), or None."""
    try:
        with open(_vc_file()) as f:
            a, b, st = f.read().split("\t")[:3]
        return float(a), float(b), st.strip()
    except (OSError, ValueError):
        return None


def moved_since(t: float, lm: Optional[float] = None) -> bool:
    """Did the robot move (as far as the motion records say) at or after time `t`? `lm`: last_motion_time() if not
    given. With $ROPLAY_EARLY_LOOK on, motion after `t` doesn't count when a view-clear window covers it: opened at or
    before `t`, and the last motion record no later than the window's end (+ the record's own ACTIVE_EVERY_S margin)."""
    lm = last_motion_time() if lm is None else lm
    if lm is None or lm < t:
        return False
    if not _early_look_on():
        return True
    vc = view_clear()
    return not (vc is not None and vc[0] <= t and lm <= vc[1] + ACTIVE_EVERY_S + 1e-6)


def _saved_pause_time() -> Optional[float]:
    try:
        with open(_pause_file()) as f:
            saved = float(f.read())
    except FileNotFoundError:
        return None
    if not math.isfinite(saved):
        raise ValueError("invalid pause timestamp")
    return saved


def last_pause_time() -> Optional[float]:
    """When the workspace last paused, retained across rearm for new-scene freshness checks."""
    try:
        state, _, at = _read()
    except FileNotFoundError:
        state, at = None, 0.0
    saved = _saved_pause_time()
    return max(saved or 0.0, at if state == "pause" else 0.0) or None


class MotionOwned(MotionStopped):
    """Another process is moving the robot (it holds roplay_motion_owner): nothing is sent; like a
    stop, the person in charge sorts it out."""


_OWNER_ATTR = "_roplay_motion_owner_fd"  # on `sys`: one lock per process however this module was imported


def own_motion(who: str = "") -> None:
    """Take the one-mover lock for this process (idempotent), or raise MotionOwned naming the holder."""
    if getattr(sys, _OWNER_ATTR, None) is not None:
        return
    fd = os.open(_owner_file(), os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        try:
            holder = os.pread(fd, 200, 0).decode(errors="replace").strip() or "another process"
        except OSError:
            holder = "another process"
        os.close(fd)
        raise MotionOwned(f"another process is moving the robot ({holder}): one mover at a time") from None
    os.ftruncate(fd, 0)
    os.pwrite(fd, f"{who or os.path.basename(sys.argv[0] or 'motion')} pid {os.getpid()}\n".encode(), 0)
    setattr(sys, _OWNER_ATTR, fd)


def owns_motion() -> bool:
    return getattr(sys, _OWNER_ATTR, None) is not None


def owner() -> Optional[str]:
    """Who holds the one-mover lock right now ("RealG2 loop pid 1234"), else None. For a process about to open
    the gate for a mover of its own (the console's RESET / DRIVE): while another process holds the robot,
    opening the gate would let THAT one move (a task paused between two moves hasn't read the STOP yet). A
    probe with a shared lock, let go at once: asking never takes it."""
    try:
        fd = os.open(_owner_file(), os.O_RDWR | os.O_CREAT, 0o666)
    except OSError:
        return None
    try:
        if not owns_motion():
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                pass  # held
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
                return None
        try:
            return os.pread(fd, 200, 0).decode(errors="replace").strip() or "another process"
        except OSError:
            return "another process"
    finally:
        os.close(fd)


# --- the head on its way back (12-11) -----------------------------------------------------------------------------
# An eyes look goes on at its last side shot while the head turns back (capture_view.py head_sweep / head_aim_shot);
# that process holds this record until the head is back. Nothing else moves meanwhile: a capture or another head
# move (capture_view.py) and an arm / gripper command (RealG2, g2common.Servo, character.py) wait for it first
# (`wait_head`). It adds a wait only: every gate / dead-man check stays as it is. A record whose process is gone
# (or past its own bound) is stale and ignored -- the vendor's head command runs to its end once sent.
HEAD_WAIT_S = 15.0  # s a mover waits for the head at most (0.6 rad at the 0.3 rad/s peak: ~4-5 s), then refuses
HEAD_POLL_S = 0.05


def _head_file() -> str:
    return _path("roplay_head_moving")


def head_moving(who: str, until: float) -> None:
    """This process is moving the head until about `until` (time.time()): others wait (`wait_head`)."""
    _write(_head_file(), f"{os.getpid()}\t{float(until):.3f}\t{who}\n")


def head_still() -> None:
    """This process's head move is over (the head is back): the record goes (only its own)."""
    try:
        with open(_head_file()) as f:
            pid = int((f.read().split("\t") + ["0"])[0] or 0)
        if pid == os.getpid():
            os.unlink(_head_file())
    except (OSError, ValueError):
        pass


def head_busy() -> Optional[str]:
    """Another live process moving the head now ("capture_view.py pid 123, back in ~2 s"), else None."""
    try:
        with open(_head_file()) as f:
            pid_s, until_s, who = (f.read().rstrip("\n").split("\t") + ["", "", ""])[:3]
        pid, until = int(pid_s), float(until_s)
    except (OSError, ValueError):
        return None
    if pid == os.getpid() or time.time() > until:
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass  # alive, someone else's
    return f"{who or 'a head move'} pid {pid}, back in ~{max(0.0, until - time.time()):.0f} s"


def wait_head(timeout_s: float = HEAD_WAIT_S, gate: bool = True) -> float:
    """Wait until no other process is moving the head (seconds waited). Raises MotionStopped after `timeout_s`,
    or (gate: a mover's wait) when the gate latches STOP meanwhile. A read-only capture passes gate=False."""
    t0 = time.time()
    while (why := head_busy()) is not None:
        if gate and (s := state()) and s[0] == "stop":
            raise MotionStopped(f"{s[0]}: {s[1]} (while the head was still turning back: {why})")
        if time.time() - t0 > timeout_s:
            raise MotionStopped(f"the head is still turning back after {timeout_s:.0f} s ({why})")
        time.sleep(HEAD_POLL_S)
    return time.time() - t0


def release_motion() -> None:
    fd = getattr(sys, _OWNER_ATTR, None)
    if fd is None:
        return
    setattr(sys, _OWNER_ATTR, None)
    try:
        os.ftruncate(fd, 0)
    except OSError:
        pass
    os.close(fd)


def check() -> None:
    """Before a one-shot vendor command (head, gripper, end-effector pose): those run to the end
    inside the vendor controller once sent, so the gate can only refuse to send them."""
    if (s := state()):
        raise MotionStopped(f"{s[0]}: {s[1]}")


def main(argv) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    reason = " ".join(argv[2:]) or cmd
    if cmd == "stop":
        stop(reason)
    elif cmd == "pause":
        pause(reason)
    elif cmd == "start":
        start(reason if len(argv) > 2 else "press START")
    elif cmd == "rearm":
        rearm()
    elif cmd != "status":
        print(__doc__)
        return 2
    s = state()
    print("OPEN (motion allowed)" if s is None else f"{s[0].upper()}: {s[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

if __name__ in ("motion_gate", "roplay.runtime.g2.motion_gate"):
    # The Thor tools can import this file without the roplay package on their path.
    # Share the first fully initialized module for this file without replacing an
    # import that might still be in progress under the other name.
    _module_key = f"_roplay_motion_gate:{os.path.realpath(__file__)}"
    sys.modules[__name__] = sys.modules.setdefault(_module_key, sys.modules[__name__])
