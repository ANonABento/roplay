"""One system state the whole robot follows: the motion gate's (console PAUSE / RESUME / STOP).

The console's buttons only set the motion gate (``roplay.runtime.g2.motion_gate``, two small files on
/dev/shm); the arm and base loops check it every tick. The voice process reads the same files here (a
poll at 20 Hz: no new IPC) and follows it, so a PAUSE freezes the robot as a whole, not just its arm:

- **run**   gate open, or START (nothing running yet): the voice listens and talks as usual.
- **pause** gate PAUSE: the reply being spoken is cut at once, heard speech gets no answer (nor a
            speculative start), and the brain starts no new tool -- one already running is the arm's,
            and the arm holds itself on the same gate. A *stop* the operator didn't choose as the end
            (a lost console heartbeat, a safety check, RESET cancelling a paused task) is a pause for
            the voice too: the arm waits for RESET, and the voice waits with it.
- **stop**  gate STOP chosen by the operator (console STOP, END SESSION, ``motion_gate.py stop``) or
            SIGTERM: the session ends -- the reply is cut, the session's finishers run (the table
            job's arm home + its ``$ROPLAY_DATA/a4/*_live_*.json`` log), the process exits.

- **muted** the console's session is Ready but the operator hasn't pressed Go yet (``hold``: a file
            the console removes on Go, ``--hold-file``): models loaded, nothing heard gets an
            answer, nothing is said, no tool starts. Go removes the file: the "go" hooks run
            once (the greeting) and speech that began while muted is not answered. A STOP still
            ends the session; a PAUSE while muted reads as a pause.

A stop latched *before* this session began (END SESSION leaves STOP until RESET) is old news: the
voice runs, the arm stays stopped until RESET. Only the voice reads the gate; it never writes it
(what a customer says can't move or hold the robot through the gate).

Every change is one log line the console reads: ``[voice] system  PAUSE (console PAUSE) ...``.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from typing import Callable, List, Optional, Tuple

log = logging.getLogger("roplay.voice")

RUN, PAUSE, STOP, MUTED = "run", "pause", "stop", "muted"
MUTED_WHY = "waiting for Go on the console"
# stops that end the session (the console's END SESSION and STOP, the CLI's bare `stop`); any other
# stop is the system holding (heartbeat lost, safety, RESET cancelling a paused task)
ENDS = ("console STOP", "session ended", "stop")
POLL_S = 0.05  # 20 Hz: a PAUSE cuts the reply within ~50 ms (+ the HAL's ~100 ms already sent)

Gate = Optional[Tuple[str, str, float]]  # (kind, reason, closed at) or None when open


def read_gate() -> Gate:
    """The motion gate now, as every motion loop sees it."""
    from roplay.runtime.g2 import motion_gate

    s = motion_gate.state()
    if s is None:
        return None
    return s[0], s[1], motion_gate.closed_at() or 0.0


def classify(gate: Gate, t0: float) -> Tuple[str, str]:
    """The gate -> (mode, why) for the voice. ``t0``: when this session began."""
    if gate is None:
        return RUN, "gate open"
    kind, why, at = gate
    if kind == "start":
        return RUN, f"START: {why}"
    if kind == "pause":
        return PAUSE, why
    if at and at < t0:
        return RUN, f"stopped before this session ({why}): the arm waits for RESET"
    if why in ENDS or why.startswith("console STOP"):
        return STOP, why
    return PAUSE, f"stopped: {why}"


class SystemState:
    """The voice's view of the one system state. ``poll()`` (the watcher thread, or a test) reads the
    gate; ``end(why)`` is SIGTERM's way in. Hooks: "pause", "resume", "stop" (run once each change,
    on the thread that saw it). STOP is final."""

    def __init__(self, read: Callable[[], Gate] = read_gate, t0: Optional[float] = None,
                 clock: Callable[[], float] = time.time, hold: Optional[str] = None):
        """``hold``: a file that mutes the voice while it exists (the console's Ready, until Go);
        None: never muted (a loop started by hand)."""
        self.read, self.clock, self.hold = read, clock, hold
        self.t0 = clock() if t0 is None else t0
        self.mode, self.why = RUN, ""
        self.changed_at = self.t0
        self.resumed_at = 0.0  # the last PAUSE -> RUN: speech that began before it was heard while paused
        self.ended = threading.Event()
        self._lock = threading.Lock()
        self._hooks = {"pause": [], "resume": [], "stop": [], "mute": [], "go": []}
        self.went = False  # Go came (the hold file went away) at least once
        self._thread: Optional[threading.Thread] = None
        self._said_old = False

    # -- reading ---------------------------------------------------------------------------
    @property
    def paused(self) -> bool:
        return self.mode == PAUSE

    @property
    def stopped(self) -> bool:
        return self.mode == STOP

    @property
    def muted(self) -> bool:
        return self.mode == MUTED

    def held(self) -> bool:
        """Is the console's hold (Ready, before Go) on?"""
        if not self.hold:
            return False
        try:
            return os.path.exists(self.hold)
        except OSError:  # unreadable: stay quiet, like the arm holds on an unreadable gate
            return True

    def blocked(self) -> Optional[str]:
        """Why nothing new may start now (a reply, a tool, a prefetch), or None while running."""
        return None if self.mode == RUN else f"system {self.mode.upper()} ({self.why})"

    def skip(self, utt) -> Optional[str]:
        """Why a finished turn gets no answer: the system is paused or stopping, or the speech began
        while it was (it ends after RESUME; the person was talking to a frozen robot)."""
        if self.mode != RUN:
            return f"system {self.mode.upper()}"
        if self.resumed_at and getattr(utt, "t_begin", self.resumed_at) < self.resumed_at:
            return "heard while the system was paused"
        return None

    # -- changing --------------------------------------------------------------------------
    def on(self, what: str, fn: Callable[[], None]) -> None:
        self._hooks[what].append(fn)

    def poll(self) -> str:
        try:
            gate = self.read()
        except Exception as e:  # noqa: BLE001 -- the gate's files unreadable: hold, like the arm does
            gate = ("stop", f"gate unreadable ({type(e).__name__})", self.clock())
        mode, why = classify(gate, self.t0)
        if mode == RUN and self.held():
            mode, why = MUTED, MUTED_WHY
        if mode == RUN and gate is not None and gate[0] == "stop" and not self._said_old:
            self._said_old = True
            log.info("[voice] system  RUN: %s", why)
        self._set(mode, why)
        return self.mode

    def end(self, why: str) -> None:
        """End the session (SIGTERM, the loop returning): same as an operator STOP."""
        self._set(STOP, why)

    def _set(self, mode: str, why: str) -> None:
        with self._lock:
            prev = self.mode
            if prev == STOP or mode == prev:
                return
            now = self.clock()
            held_s, self.changed_at = now - self.changed_at, now
            self.mode, self.why = mode, why
            if prev in (PAUSE, MUTED) and mode == RUN:
                self.resumed_at = now
            went = prev == MUTED and mode == RUN and not self.went
            if went:
                self.went = True
        if mode == MUTED:
            log.info("[voice] system  MUTED (%s): listening, not answering", why)
            self._run("mute")
        elif went:
            log.info("[voice] system  GO (%s) after %.1f s muted", why, held_s)
            self._run("go")
        elif mode == PAUSE:
            log.info("[voice] system  PAUSE (%s): reply cut, not answering, no new tool", why)
            self._run("pause")
        elif mode == RUN:
            log.info("[voice] system  RESUME (%s) after %.1f s", why, held_s)
            self._run("resume")
        else:
            log.info("[voice] system  STOP (%s): ending the session", why)
            self.ended.set()
            self._run("stop")

    def _run(self, what: str) -> None:
        for fn in self._hooks[what]:
            try:
                fn()
            except Exception:  # noqa: BLE001 -- one hook failing must not keep the others from running
                log.exception("[voice] system  %s hook failed", what)

    # -- the watcher -----------------------------------------------------------------------
    def start(self, period_s: float = POLL_S) -> "SystemState":
        def watch():
            while not self.ended.is_set():
                self.poll()
                self.ended.wait(period_s)
        self.poll()  # the state now, before the first turn
        self._thread = threading.Thread(target=watch, daemon=True, name="system-state")
        self._thread.start()
        return self


class Ending:
    """Ends the voice session once, however it ends (system STOP, SIGTERM, the loop returning):
    runs each finisher (the arm home + the session log) on its own thread within ``deadline_s``
    in all, logs, flushes the log, then exits the process. Never runs inside the signal handler
    (that only starts it), so a main thread blocked anywhere can't hold it up."""

    def __init__(self, deadline_s: float = 20.0, exit: Callable[[int], None] = os._exit):
        self.deadline_s, self.exit = deadline_s, exit
        self.finishers: List[Tuple[str, Callable[[], object]]] = []
        self.done = threading.Event()
        self.clean = True  # every finisher ran to its end without an error (roplay.runtime.g2.voice.warm parks only then)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def add(self, name: str, fn: Callable[[], object]) -> None:
        self.finishers.append((name, fn))

    def begin(self, why: str = "") -> threading.Thread:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._finish, args=(why,), daemon=True, name="ending")
                self._thread.start()
            return self._thread

    def _finish(self, why: str) -> None:
        t_end = time.monotonic() + self.deadline_s
        for name, fn in self.finishers:
            t = threading.Thread(target=self._one, args=(name, fn), daemon=True, name=f"ending-{name}")
            t.start()
            t.join(max(0.0, t_end - time.monotonic()))
            if t.is_alive():
                self.clean = False
                log.error("[voice] system  %s still running after %.0f s: exiting anyway", name, self.deadline_s)
        log.info("[voice] system  session over (%s)", why or "-")
        for h in logging.getLogger().handlers:
            try:
                h.flush()
            except Exception:  # noqa: BLE001
                pass
        self.done.set()
        self.exit(0)  # (warm: the process parks instead, roplay.runtime.g2.voice.warm) os._exit: skip gdk_release (aborts after work on GDK 4.1.5) and the HAL's threads

    def _one(self, name: str, fn: Callable[[], object]) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001
            self.clean = False
            log.exception("[voice] system  %s failed while ending", name)

    def on_signals(self, system: SystemState, sigs=(signal.SIGTERM,)) -> None:
        """SIGTERM (live.sh stop, the console's END SESSION, `kill`) ends the session like STOP.
        Call from the main thread. (Not SIGHUP: live.sh starts the loop under nohup, which ignores it.)"""
        def handler(sig, _frame):
            system.end(f"{signal.Signals(sig).name}")
            self.begin(system.why)  # also when the system had already stopped
        for s in sigs:
            signal.signal(s, handler)


def follow(system: SystemState, interrupt=None, out=None, respond=None, face=None, say=None, ending=None,
           go=None) -> None:
    """Join the voice loop's parts to the system state.

    PAUSE / STOP: the brain is cancelled (no decision or tool after the one running), the reply is
    cut (``interrupt.confirm``: the speaker drops what is queued, ``answer()`` stops at its next
    check), the face shows paused (half-closed eyes). RESUME: the face comes back; ``say`` (the
    persona's ``lines.resume``, if it has one) is said. STOP also starts ``ending``. ``respond``
    gets ``blocked``: a tool brain refuses any tool asked for while not running.

    A brain with ``on_system(what)`` (the real arm's table job, roplay.voice.table_live) hears
    "pause" before the cut and "resume" after: the real arm holds on the gate itself, so the pause
    must pause its move, not cancel it as if the person had cut in.

    MUTED (the console's Ready, before Go): the reply is cut like a pause, and a pause before it is
    over for the brain (the gate is back at START: nothing is held on it any more), so the brain
    hears "resume" -- without the resume line: nothing is said while muted. GO: ``go`` (the
    greeting) runs on its own thread."""
    brain = getattr(respond, "brain", None)
    if respond is not None and hasattr(respond, "blocked"):
        respond.blocked = system.blocked

    def cut(why: str) -> None:
        if brain is not None and hasattr(brain, "cancel"):
            from roplay.voice.brain_link import set_cancel

            set_cancel(brain.cancel, f"console: {why}")  # S8: who/why
        if interrupt is not None:
            interrupt.confirm(why, source="console")
        if out is not None and hasattr(out, "cancel"):
            out.cancel()

    def tell(what: str) -> None:
        fn = getattr(brain, "on_system", None)
        if callable(fn):
            fn(what)

    def paused() -> None:
        tell("pause")  # first: the cancel the cut puts on the brain is the pause's
        cut("system PAUSE")
        if face is not None:
            face.send(state="idle", level=0.0, emotion="tired", hold=24 * 3600.0)

    def resumed() -> None:
        tell("resume")
        if face is not None:
            face.send(state="idle", level=0.0, emotion="neutral", hold=0.0)
        if say is not None:  # its own thread: the watcher keeps watching while the TTS runs
            threading.Thread(target=say, daemon=True, name="resume-line").start()

    def stopped() -> None:
        cut("system STOP")
        if face is not None:
            face.send(state="idle", level=0.0, emotion="neutral", hold=0.0)
        if ending is not None:
            ending.begin(system.why)

    def muted() -> None:
        cut("system MUTED")
        tell("resume")  # a pause before the mute is over: the gate is back at START, nothing holds on it
        if face is not None:
            face.send(state="idle", level=0.0, emotion="neutral", hold=0.0)

    def went() -> None:
        if go is not None:
            threading.Thread(target=go, daemon=True, name="go-greeting").start()

    system.on("pause", paused)
    system.on("resume", resumed)
    system.on("stop", stopped)
    system.on("mute", muted)
    system.on("go", went)


def resume_line(persona) -> Optional[str]:
    """The persona's ``character.lines.resume`` (one picked at random), or None: RESUME says nothing."""
    import random

    lines = getattr(getattr(persona, "character", None), "lines", None) or {}
    v = lines.get("resume") if hasattr(lines, "get") else None
    xs = [x for x in ([v] if isinstance(v, str) else list(v or ())) if isinstance(x, str) and x.strip()]
    return random.choice(xs) if xs else None
