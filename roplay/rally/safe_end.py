"""Safe ends for the ping pong play stages (pp-robotpath, 12-22).

Before this, the paddle arm froze wherever it was when a play stage ended any way but cleanly: a crash mid-swing left
the last swing command as the hold target (a velocity step at swing speed), and SIGTERM / Ctrl-C / an ENDS_STAGE
refusal / an exception skipped the way back to the tuck (scripts/play_rally_robot.py tucked only on a clean end), so the
arm stayed over the table. Here:

- ``hold_on_error``: rally_play.play_rally calls it on an exception that is not the robot's own refusal: every joint
  decelerates at the acceleration limit (rally_play.smooth_stop) before the error goes on. The robot's refusals
  (SafetyViolation, MotionStopped, Interrupted, a vendor contact trip) are not braked here: the robot refuses further
  commands then and holds by itself.
- ``Terminator``: SIGTERM and SIGINT become the stop word (the rally's own smooth stop mid-point, the robot's reflex
  hold in a glide) and end the stage; a second signal leaves at once (SystemExit / KeyboardInterrupt: the arm holds).
  ``request(why)``: the same from a stop word that should end the stage (an unattended --yes run, the stop pipe).
- ``tuck_when_safe``: the way back to the tuck (Rally.route_home: every leg checked as the way in) once it is safe --
  no vendor trip, the arm holding (a short hold first), nobody in reach (waits up to wait_s for the watch to clear),
  the robot taking commands (a closed motion gate refuses: the arm then stays where it is and the result says so).
- ``StopPipe``: a named pipe the stage reads lines from beside the terminal, so `echo stop > PIPE` is the stop word
  when stdin is /dev/null (nohup, a service).

Nothing here weakens a check: the tuck goes through the same route checks, the person check of every glide tick, the
robot's own rules and the motion gate.
"""

from __future__ import annotations

import logging
import os
import signal
import stat
import threading
from typing import Callable, Optional

log = logging.getLogger(__name__)

# exception classes (by name: the robot runtime isn't imported here) that mean the robot itself refused / holds
ROBOT_REFUSED = ("SafetyViolation", "MotionStopped", "Interrupted", "ContactTrip", "VendorTrip")
# what a stop / the way back can raise (no blind catch): the robot's refusals and holds are RuntimeErrors
# (SafetyViolation, MotionStopped, Interrupted), the rest a computation's own
MOTION_ERRORS = (RuntimeError, ValueError, KeyError, IndexError, ArithmeticError, OSError)
SETTLE_S = 0.3  # the hold before the way back (the arm comes to rest on its last command)
WAIT_CLEAR_S = 30.0  # the person watch must clear within this before the arm moves back


def robot_refused(exc: BaseException) -> bool:
    """True if `exc` is the robot's own refusal / hold (no more commands go through: nothing to brake)."""
    return any(c.__name__ in ROBOT_REFUSED for c in type(exc).__mro__)


def hold_on_error(rally, lim, drive, exc: BaseException) -> Optional[float]:
    """A smooth stop (rally_play.smooth_stop) after `exc` broke the rally's loop; the stop's time, or None when the
    robot refused (its own hold) or the stop itself failed (logged: the original error still goes on)."""
    if drive is None or robot_refused(exc):
        return None
    from roplay.rally.rally_play import smooth_stop

    try:
        t = smooth_stop(rally, lim, drive)
    except MOTION_ERRORS as e:  # the stop's own failure must not hide the error that ended the rally
        log.error("[rally] smooth stop after %s failed: %s: %s", type(exc).__name__, type(e).__name__, e)
        return None
    log.warning("[rally] %s mid-point: stopped smoothly in %.0f ms and holding", type(exc).__name__, t * 1e3)
    rally.stopped_on_error = {"error": f"{type(exc).__name__}: {exc}"[:200], "stop_s": round(t, 3)}
    return t


class Terminator:
    """SIGTERM / SIGINT -> the stop word for the attached rally, and the stage ends (`requested`). A second signal
    leaves at once. install() in the main thread only (Python's rule for signal handlers)."""

    SIGNALS = (signal.SIGTERM, signal.SIGINT)

    def __init__(self):
        self.reason: Optional[str] = None
        self.count = 0
        self.rally = None
        self._prev = {}

    @property
    def requested(self) -> bool:
        return self.reason is not None

    def request(self, why: str) -> None:
        """The stage should end (a stop word in an unattended run, the stop pipe): the rally's stop word too."""
        if self.reason is None:
            self.reason = why
        r = self.rally
        if r is not None:
            r.reflex.heard("stop")

    def _on(self, signum, frame) -> None:
        self.count += 1
        name = signal.Signals(signum).name
        if self.count >= 2:
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            raise SystemExit(128 + signum)
        print(f"  {name}: stopping (the arm holds, then goes back to the tuck when safe; {name} again: leave now)",
              flush=True)
        self.request(name)

    def install(self) -> "Terminator":
        if threading.current_thread() is not threading.main_thread():
            return self
        for s in self.SIGNALS:
            self._prev[s] = signal.signal(s, self._on)
        return self

    def uninstall(self) -> None:
        for s, h in self._prev.items():
            try:
                signal.signal(s, h)
            except (ValueError, TypeError) as e:  # (not the main thread / a foreign handler object)
                log.warning("[rally] signal %s not restored: %s", s, e)
        self._prev = {}


def tuck_when_safe(rally, q_tuck, trip: Callable[[], Optional[str]] = lambda: None,
                   wait_clear: Optional[Callable[[float], bool]] = None, wait_s: float = WAIT_CLEAR_S,
                   settle_s: float = SETTLE_S) -> dict:
    """Back to the tuck by Rally.route_home once it is safe (module doc). Returns {"result": "tucked" | "held",
    "why": ...}: "held" leaves the arm where it is (holding its last command) and says why."""
    why = trip()
    if why:
        return {"result": "held", "why": f"vendor contact trip ({why}): clear it, then glide back"}
    rally.reflex(0.0)  # the stop word that ended the stage is spent: the next one stops the way back
    try:
        rally.robot.end_servo()
        rally._hold_ticks(rally._q_cmd(), settle_s)
        if not rally._person().ok:
            if wait_clear is None or not wait_clear(wait_s):
                return {"result": "held", "why": f"a person in reach for {wait_s:.0f} s"}
        path, refusal = rally.route_home(q_tuck)
        if refusal is not None:
            return {"result": "held", "why": f"no checked way back: {refusal.reason} {refusal.detail}"}
        rally.glide(path)
        rally.robot.end_servo()
    except MOTION_ERRORS as e:  # MotionStopped (gate), Interrupted (stop word / person), SafetyViolation
        return {"result": "held", "why": f"{type(e).__name__}: {e}"[:200]}
    return {"result": "tucked", "why": ""}


def default_pipe(data_dir) -> str:
    return os.environ.get("ROPLAY_PP_STOP_PIPE") or os.path.join(str(data_dir), "ping_pong", "stop.fifo")


class StopPipe:
    """Lines from a named pipe (made if missing) go to on_line, on a daemon thread: `echo stop > PIPE` from any shell.
    The pipe is re-opened after each writer closes it."""

    def __init__(self, path: str, on_line: Callable[[str], None]):
        self.path, self.on_line = path, on_line
        self.ok = False
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            if not os.path.exists(path):
                os.mkfifo(path)
            self.ok = stat.S_ISFIFO(os.stat(path).st_mode)
        except OSError as e:
            log.warning("[rally] stop pipe %s unavailable: %s", path, e)
        self._closed = False
        self._thread = None
        if self.ok:
            self._thread = threading.Thread(target=self._run, name="rally-stop-pipe", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while not self._closed:
            try:
                with open(self.path) as f:  # (blocks until a writer opens it)
                    for ln in f:
                        if not self._closed:
                            self.on_line(ln.strip())
            except OSError as e:
                log.warning("[rally] stop pipe %s: %s", self.path, e)
                return

    def close(self) -> None:
        """Stop reading (a writer's open wakes the reader, which then sees it is closed)."""
        self._closed = True
        if self._thread is None:
            return
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
        except OSError as e:  # (no reader blocked in open(): nothing to wake)
            log.debug("[rally] stop pipe close: %s", e)
        self._thread.join(timeout=1.0)


# --- which aborts end a play stage (pp-robotpath item 4) --------------------------------------------------------------
# The play stages' list was ("robot_refused", "out_of_reach", "table_clearance", "net_clearance"), but the rally's
# clearance stops are named "too_close_to_table" / "too_close_to_net" (safety_gate, rally_play._check_stop): the last
# two never matched, so a clearance stop neither ended the stage nor counted as a fault. Both names are kept here.
ENDS_STAGE = ("robot_refused", "out_of_reach", "too_close_to_table", "too_close_to_net", "table_clearance",
              "net_clearance")
CLEARANCE = ("too_close_to_table", "too_close_to_net", "table_clearance", "net_clearance")
SKIP_ENV = "ROPLAY_PP_SKIP_ABORTS"  # 1: StagePolicy(skip=True) in the play stages (default off)


class StagePolicy:
    """Does this point's abort end the stage? Default: every ENDS_STAGE reason does. skip=True (ROPLAY_PP_SKIP_ABORTS=1)
    skips the point instead, for two cases where the stop already did its job and the next point starts from a checked
    route (Rally.route to ready, every leg cleared): (a) a clearance refusal on the way back to ready after a hit that
    landed (rally mode: the arm holds after its return), (b) the stage's FIRST in-swing clearance stop (the measured
    paddle closing on its limit: the smooth stop ran); a second one ends the stage. robot_refused / out_of_reach always
    end it. Nothing is relaxed: the check that stopped the motion is the same, and a skipped abort still counts in
    `skipped` (the summary's faults line lists it)."""

    def __init__(self, skip: bool = False):
        self.skip = bool(skip)
        self.clearance_stops = 0
        self.skipped: list = []

    def ends(self, rec) -> bool:
        if rec.outcome != "aborted" or rec.abort_reason not in ENDS_STAGE:
            return False
        if not self.skip or rec.abort_reason not in CLEARANCE:
            return True
        if int(getattr(rec, "rally_hits", 0) or 0) >= 1:  # (a) after a return: the way back to ready was refused
            self.skipped.append(f"{rec.abort_reason} after {rec.rally_hits} hit(s)")
            return False
        self.clearance_stops += 1
        if self.clearance_stops == 1:  # (b) the first in-swing clearance stop
            self.skipped.append(f"{rec.abort_reason} (first clearance stop)")
            return False
        return True
