"""Keep the voice process warm between console sessions (robot day 12-05: every Start session spent ~30 s
loading Nemotron + Whisper, Smart Turn, the TTS and the brain in a fresh process).

After END SESSION (or a console STOP) the session ends as before -- the reply is cut, the table job's
arm goes home, its session record is written -- and then, instead of exiting, the process *parks*:

- muted and deaf (nothing heard reaches the STT, nothing is said), the face neutral;
- released from the robot: the table job's RealG2 gives up its stream and the one-mover lock
  (``motion_gate.release_motion``); the voice never writes the gate, which stays as the console
  left it (STOP after END SESSION); the GDK context stays initialised (GDK 4.1.5 can abort in
  gdk_release) but holds nothing;
- no session state: the next session builds a new brain (empty conversation history), a new table
  job (no labels, no looks -- the first pick takes a fresh look --, no holds, no receipts, a new
  ``a4/<start>_live_*.json``), a new SystemState (its own start time) and Ending;

for ``WARM_S`` (default 600 s; $ROPLAY_VOICE_WARM_S or run.py --warm-s; 0 = exit as before), then it
exits. A parked process is only reused when the next session asks for exactly the same process:
the same command line except the per-session options (the table scene, the turns folder, the hold
file), the same contents of the files it read at start (the voices, the persona file, the
operator's word edits, the TTS size) and the same resolved models (configs/models.yaml + env + flags,
each slot's name@version: roplay.models.provenance). Anything else -> a fresh start (live.sh start
stops it first).

The hand-over, both sides in $ROPLAY_DATA:

    voice_warm.json      the process's state: {pid, state: busy | warm | gone, until, sig, req, answer, why}
    voice_warm_req.json  a session for it:    {id, argv, sig, log, out}

``live.sh reuse <args>`` (the console's Start session, before ``live.sh start``) runs ``request()``:
it writes the request only when the parked process is alive and its signature matches, then waits
for the answer. The process takes it, switches its log to the new session's files, and runs the new
session's Starting steps itself -- the robot connection (a new RealG2: dead-man, motion lock, health),
the eyes check -- then logs ``step models ok: warm (reused) ...`` and its ready line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

log = logging.getLogger("roplay.voice")

REPO = Path(__file__).resolve().parents[4]
WARM_S = float(os.environ.get("ROPLAY_VOICE_WARM_S", "600"))
# options that may change between two sessions of one process (the rest must match)
PER_SESSION = ("--table-scene", "--save-dir", "--hold-file")
# files read once at start: a change to any of them needs a fresh process
FILE_OPTS = {"--voices": "configs/voices.yaml", "--persona-file": None, "--persona-prompt": None}
DATA_FILES = ("words.json", "tts_size")
POLL_S = 0.2


def data_dir() -> Path:
    return Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))


def status_path(data: Optional[Path] = None) -> Path:
    return Path(data or data_dir()) / "voice_warm.json"


def request_path(data: Optional[Path] = None) -> Path:
    return Path(data or data_dir()) / "voice_warm_req.json"


# -- what makes two sessions the same process ------------------------------------------------------
def _opt(argv: Sequence[str], name: str) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def session_args(argv: Sequence[str]) -> List[str]:
    """`argv` without the per-session options (and their values)."""
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
            continue
        if a in PER_SESSION:
            skip = True
            continue
        if any(a.startswith(p + "=") for p in PER_SESSION):
            continue
        out.append(a)
    return out


def _digest(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    try:
        return hashlib.sha1(p.read_bytes()).hexdigest()[:16]
    except OSError:
        return "missing"


def models_of(argv: Sequence[str]) -> List[str]:
    """The resolved models of a command line, 'slot=name@version' (configs/models.yaml + env + the flags;
    roplay.models.provenance): a changed model file, weights or config -> a fresh process."""
    from roplay.models.provenance import argv_models, short

    return [short(e) for e in argv_models(session_args(argv))]


def signature(argv: Sequence[str], data: Optional[Path] = None) -> str:
    """One string for everything a process loaded at start: equal signatures -> reusable."""
    data = Path(data or data_dir())
    files = {k: _digest(_opt(argv, k) or d) for k, d in FILE_OPTS.items()}
    files.update({f: _digest(str(data / f)) for f in DATA_FILES})
    blob = json.dumps({"args": session_args(argv), "files": files, "models": models_of(argv)}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()


def differs(a: Sequence[str], b: Sequence[str]) -> str:
    """Why two command lines aren't one process, in words (for the log)."""
    sa, sb = session_args(a), session_args(b)
    if sa != sb:
        extra = [x for x in sb if x not in sa] or [x for x in sa if x not in sb]
        return f"different settings ({' '.join(extra[:6]) or 'order'})"
    return "a settings file or a model changed (persona, voices, words, voice model, configs/models.yaml or weights)"


# -- the state file --------------------------------------------------------------------------------
def _write(path: Path, obj: Dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(obj))
        tmp.replace(path)
    except OSError as e:
        log.warning("[voice] warm    %s not written: %r", path, e)


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        x = json.loads(path.read_text())
        return x if isinstance(x, dict) else None
    except (OSError, ValueError):
        return None


def pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def parked(data: Optional[Path] = None, clock: Callable[[], float] = time.time) -> Optional[Dict[str, Any]]:
    """The parked voice process's state, if one is parked now (alive, warm, not expired), else None."""
    st = read_json(status_path(data))
    if not st or st.get("state") != "warm" or not pid_alive(st.get("pid")):
        return None
    if float(st.get("until") or 0) < clock():
        return None
    return st


def request(argv: Sequence[str], log_path: str = "", out_path: str = "", data: Optional[Path] = None,
            timeout_s: float = 15.0, check_only: bool = False) -> tuple:
    """Hand a session to the parked process: (True, pid) once it took it, else (False, why)."""
    data = Path(data or data_dir())
    st = parked(data)
    if st is None:
        return False, "no warm voice process"
    sig = signature(argv, data)
    if st.get("sig") != sig:
        return False, differs(st.get("argv") or [], argv)
    if check_only:
        return True, st["pid"]
    rid = f"{time.time():.6f}-{os.getpid()}"
    _write(request_path(data), {"id": rid, "argv": list(argv), "sig": sig, "log": log_path, "out": out_path,
                                "at": time.time()})
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        s = read_json(status_path(data)) or {}
        if s.get("req") == rid:
            return (True, s.get("pid")) if s.get("answer") == "reused" else (False, s.get("why") or "refused")
        if not pid_alive(st["pid"]):
            break
        time.sleep(0.05)
    try:  # not taken: nobody may take it later
        if (read_json(request_path(data)) or {}).get("id") == rid:
            request_path(data).unlink()
    except OSError:
        pass
    return False, "the warm voice process didn't answer"


# -- the process's side ----------------------------------------------------------------------------
class SessionFailed(RuntimeError):
    """A session's own Starting step failed (its `step ... fail` line is already logged)."""


class Sessions:
    """The voice process's sessions, one at a time, the models shared between them.

    ``build(argv) -> (respond, table)`` makes one session's brain (and table job: None for talk
    only); it logs its own Starting steps and raises SessionFailed. ``open(argv)`` builds a session
    with a new SystemState (muted by ``hold``) and Ending; after it ends, ``park()`` releases the
    robot, holds the models for ``warm_s`` and returns the next session's request (or exits)."""

    def __init__(self, argv: Sequence[str], build: Callable[[List[str]], tuple], hold_of: Callable[[List[str]], Optional[str]],
                 warm_s: float = WARM_S, data: Optional[Path] = None, exit: Callable[[int], None] = os._exit,
                 clock: Callable[[], float] = time.time, read_gate=None, deadline_s: float = 20.0):
        self.argv, self.build, self.hold_of = list(argv), build, hold_of
        self.warm_s, self.data, self._exit, self.clock = warm_s, Path(data or data_dir()), exit, clock
        self.read_gate, self.deadline_s = read_gate, deadline_s
        self.sig = signature(self.argv, self.data)
        self.respond = self.table = self.system = self.ending = None
        self.deaf = threading.Event()  # parked: what the mics hear is dropped before the STT
        self.exiting = False  # SIGTERM (live.sh stop): the session ends, then the process
        self.served = 0
        self._answered: Dict[str, Any] = {}  # the last request taken (live.sh reuse waits to read it)
        self.on_close: List[Callable[[], None]] = []  # per session, run after its Ending (tests, run.py)

    # -- one session
    def open(self, argv: Optional[Sequence[str]] = None) -> tuple:
        from roplay.voice.system_state import Ending, SystemState

        if argv is not None:
            self.argv = list(argv)
        kw = {"read": self.read_gate} if self.read_gate is not None else {}
        self.system = SystemState(hold=self.hold_of(self.argv), **kw)
        self.ending = Ending(deadline_s=self.deadline_s, exit=self._ended)
        self.respond, self.table = None, None
        self._status("busy")
        self.respond, self.table = self.build(self.argv)
        if self.table is not None:
            t, r = self.table, self.respond
            self.ending.add("arm", lambda: t.close(r, join_s=5.0))
        self.deaf.clear()
        self.served += 1
        return self.respond, self.table

    def turns(self, q, period_s: float = POLL_S):
        """This session's turns from the listener's queue; returns once the session is stopped (the
        turn loop ends without waiting for someone to speak)."""
        import queue as _q

        system = self.system
        while True:
            try:
                item = q.get(timeout=period_s)
            except _q.Empty:
                if system.stopped:
                    return
                continue
            yield item

    def drain(self, q) -> int:
        """Drop the turns heard before this session (while parked or muted for the last one)."""
        n = 0
        while True:
            try:
                q.get_nowait()
                n += 1
            except Exception:  # noqa: BLE001 -- queue.Empty
                return n

    def _ended(self, rc: int) -> None:
        """The Ending's last act: exit, unless the process parks (warm, clean, not SIGTERM)."""
        if self.exiting or self.warm_s <= 0 or not getattr(self.ending, "clean", True):
            self._status("gone")
            self._exit(rc)

    def finish(self) -> None:
        """The turn loop returned: end the session (idempotent) and wait for its finishers."""
        self.system.end("the loop returned")
        self.ending.begin(self.system.why).join()
        for fn in self.on_close:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("[voice] warm    on_close failed")

    def signal(self, sig=None, _frame=None) -> None:
        """SIGTERM: the session in flight ends as before, then the process exits; parked: exit now."""
        self.exiting = True
        if self.system is not None and not self.system.stopped and self.ending is not None:
            self.system.end("SIGTERM")
            self.ending.begin(self.system.why)
            return
        if self.ending is not None and self.ending._thread is not None and not self.ending.done.is_set():
            return  # ending already: its exit sees `exiting`
        self._status("gone")
        _flush()
        self._exit(0)

    def install_signals(self) -> None:
        import signal as _s

        _s.signal(_s.SIGTERM, self.signal)

    # -- between sessions
    def release(self) -> List[str]:
        """Nothing of the session may hold the robot while parked: the arm's stream and the one-mover
        lock go (the GDK context stays: it holds nothing)."""
        done = []
        robot = getattr(self.table, "robot", None)
        if robot is not None and hasattr(robot, "release"):
            try:
                robot.release()
                done.append("arm released")
            except Exception as e:  # noqa: BLE001
                log.warning("[voice] warm    arm release failed: %r", e)
        try:
            from roplay.runtime.g2 import motion_gate

            if motion_gate.owns_motion():
                motion_gate.release_motion()
                done.append("motion lock released")
        except Exception as e:  # noqa: BLE001
            log.warning("[voice] warm    motion lock release failed: %r", e)
        return done

    def reusable(self) -> Optional[str]:
        """Why this process must not park after the session it just ended (None: it may)."""
        if self.exiting:
            return "SIGTERM"
        if self.warm_s <= 0:
            return "warm hold off"
        if not getattr(self.ending, "clean", True):
            return "the session didn't end cleanly"
        out = getattr(self.table, "out", None) or {}
        if out.get("brain_still_running"):
            return "the brain's tool was still running"
        return None

    def park(self, sleep: Callable[[float], None] = time.sleep) -> Optional[Dict[str, Any]]:
        """After a session: release the robot and hold the models for `warm_s`. Returns the next
        session's request (its argv, log, out) once one comes for this same process; exits on expiry,
        SIGTERM or a request it can't serve (returns None only when `exit` returns, in tests)."""
        why = self.reusable()
        if why:
            log.info("[voice] warm    not parking (%s): exiting", why)
            self._status("gone")
            _flush()
            self._exit(0)
            return None
        self.deaf.set()
        done = self.release()
        self.respond = self.table = None  # nothing of the old session is reachable from here on
        until = self.clock() + self.warm_s
        log.info("[voice] warm    parked: models kept for %.0f s, muted and deaf, robot released (%s)",
                 self.warm_s, ", ".join(done) or "nothing held")
        self._status("warm", until=until)
        _flush()
        seen = None
        while True:
            if self.exiting:
                break
            req = read_json(request_path(self.data))
            if req and req.get("id") != seen:
                seen = req.get("id")
                try:
                    request_path(self.data).unlink()
                except OSError:
                    pass
                argv = [str(x) for x in (req.get("argv") or [])]
                if not argv or signature(argv, self.data) != self.sig:
                    why = differs(self.argv, argv) if argv else "an empty request"
                    log.info("[voice] warm    can't take the next session (%s): exiting", why)
                    self._status("gone", req=req.get("id"), answer="refused", why=why)
                    break
                self._answered = {"req": req.get("id"), "answer": "reused"}  # (kept in every later state write:
                self._status("busy")  # the requester polls for it)
                log.info("[voice] warm    reused for a new session after %.0f s parked", self.clock() - (until - self.warm_s))
                return req
            if self.clock() >= until:
                log.info("[voice] warm    %.0f s parked, no new session: exiting", self.warm_s)
                self._status("gone", why="expired")
                break
            sleep(POLL_S)
        _flush()
        self._exit(0)
        return None

    def _status(self, state: str, **kw) -> None:
        _write(status_path(self.data), {"pid": os.getpid(), "state": state, "since": self.clock(), "sig": self.sig,
                                         "argv": self.argv, "warm_s": self.warm_s, **self._answered, **kw})


def switch_log(log_path: Optional[str], out_path: Optional[str]) -> None:
    """The new session's log files (live.sh's new_session_log): the logging file handler moves to
    `log_path`, stdout / stderr (crash tracebacks) to `out_path`."""
    root = logging.getLogger()
    if log_path:
        from logging.handlers import RotatingFileHandler

        for h in list(root.handlers):
            if isinstance(h, logging.FileHandler):
                fmt, mb, keep = h.formatter, getattr(h, "maxBytes", 20 << 20), getattr(h, "backupCount", 3)
                root.removeHandler(h)
                h.close()
                nh = RotatingFileHandler(log_path, maxBytes=mb, backupCount=keep)
                nh.setFormatter(fmt)
                root.addHandler(nh)
    if out_path:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(fd, 1)
            os.dup2(fd, 2)
            os.close(fd)
        except OSError as e:
            log.warning("[voice] warm    stdout not switched: %r", e)


def _flush() -> None:
    for h in logging.getLogger().handlers:
        try:
            h.flush()
        except Exception:  # noqa: BLE001
            pass


def main(argv=None) -> int:
    """live.sh's side: `check -- <args>` (exit 0: a parked process can take this session),
    `request --log L --out O -- <args>` (0: it took it), `wait --timeout S` (0: the voice process is
    parked or gone)."""
    raw = list(sys.argv[1:] if argv is None else argv)
    rest: List[str] = []
    if "--" in raw:
        k = raw.index("--")
        raw, rest = raw[:k], raw[k + 1:]
    ap = argparse.ArgumentParser(prog="warm")
    ap.add_argument("cmd", choices=["check", "request", "wait", "status"])
    ap.add_argument("--log", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--pid", default=None)
    a = ap.parse_args(raw)
    if a.cmd == "status":
        print(json.dumps(read_json(status_path()) or {}))
        return 0
    if a.cmd == "wait":  # END SESSION: the process ends its session itself (it saw the gate's STOP)
        t_end = time.time() + a.timeout
        while time.time() < t_end:
            pid = a.pid or (read_json(status_path()) or {}).get("pid")
            if not pid or parked() is not None or not pid_alive(pid):
                return 0
            time.sleep(0.1)
        return 3
    ok, why = request(rest, a.log, a.out, timeout_s=a.timeout, check_only=a.cmd == "check")
    print(f"warm voice process {why}" if ok else f"no warm reuse: {why}")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
