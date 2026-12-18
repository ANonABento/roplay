"""The control processes a scenario starts on entry (configs/scenarios/switch/*.yaml `processes`).

    NavProcess        how: nav          one NavTools job (follow / go_to / find) as a process holding the base: its
                                        start is the tool's receipt, its stop the job's cancel, its outcome the job's end
    RallyStackProcess how: rally_stack  scripts/play_rally_robot.py's stages (setup -> stance -> returns -> rally) one
                                        after another as ONE process holding the right arm (+ head, torso):
                                        mode dry  = timed stand-ins (no robot, no twin: switch rehearsals)
                                        mode twin = each stage as its own `--twin` subprocess (the Mac rehearsal path)
                                        mode real = the robot's subprocesses: refused unless $ROPLAY_SWITCH_RALLY_REAL=1
                                                    (after the robot test; the script's own refusals, the gate and the
                                                    dead-man apply as always)

Both follow roplay.processes.process.Process: start returns at once, stop(reason) returns within ~50 ms (a subprocess
gets SIGTERM, then SIGKILL after 1 s on a thread of its own), status() is one line, outcome is the one receipt.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from roplay.processes.process import CONTROL, Budget, Event, clip_line

log = logging.getLogger("roplay.voice")
ROOT = Path(__file__).resolve().parents[2]
RALLY_SCRIPT = ROOT / "scripts" / "play_rally_robot.py"
REAL_ENV = "ROPLAY_SWITCH_RALLY_REAL"
RUN_CAP_S = 600.0  # one run's cap (user 12-16: keep the 600 s cap; a long process restarts visibly)


def _receipt(tool, status, say, **data):
    from roplay.storage.schemas import Receipt

    return Receipt(tool=tool, status=status, say=say, data=data)


class NavProcess:
    kind = CONTROL

    def __init__(self, spec, nav):
        self.spec, self.nav = spec, nav
        self.name = spec.name
        self.parts = frozenset(spec.parts or ["base"])
        self.budget = Budget(cpu_cores=0.3, note="est.")
        self.outcome = None
        self._job = None
        self._events: List[Event] = []
        self._t0 = 0.0

    def start(self, args: Dict[str, Any]):
        r = self.nav.call(self.spec.tool, {**self.spec.args, **{k: str(v) for k, v in args.items()}})
        if r.status != "done":
            self.outcome = r
            return r
        self._job, self._t0 = self.nav.current(), time.monotonic()
        threading.Thread(target=self._watch, daemon=True, name=f"proc {self.name}").start()
        return r

    def _watch(self) -> None:
        job = self._job
        job.thread.join()
        res = job.result
        st = str(getattr(res, "status", "failed"))
        st = st if st in ("done", "stopped", "failed") else ("stopped" if job.cancel.is_set() else "failed")
        why = str(getattr(res, "why", "") or "")
        self.outcome = _receipt(self.name, st, f"{self.spec.tool} {st}" + (f": {why}" if why else ""),
                                s=round(time.monotonic() - self._t0, 2))

    def stop(self, reason: str) -> None:
        if self._job is not None and self.nav.current() is self._job:
            self.nav.stop(reason)

    def status(self) -> str:
        j = self._job
        if j is None:
            return "not started"
        return clip_line(f"{j.name}, {time.monotonic() - self._t0:.0f} s" if j.thread.is_alive() else f"{j.name} ended")

    def events(self) -> List[Event]:
        e, self._events = self._events, []
        return e


class RallyStackProcess:
    kind = CONTROL

    def __init__(self, spec, mode: Optional[str] = None, python: str = sys.executable, extra_args=None,
                 speed: float = 1.0):
        self.spec = spec
        self.name = spec.name
        self.parts = frozenset(spec.parts or ["r_arm"])
        self.mode = mode or os.environ.get("ROPLAY_SWITCH_RALLY_MODE", spec.mode)
        self.budget = Budget(cpu_cores=2.5, gpu_mem_gb=0.4, note="pp6_thor_cores.md:47 (Mac numbers)")
        self.python, self.extra_args, self.speed = python, dict(extra_args or {}), speed
        self.outcome = None
        self.stage: Optional[str] = None
        self.done_stages: List[str] = []
        self._stop = threading.Event()
        self._why = ""
        self._proc: Optional[subprocess.Popen] = None
        self._events: List[Event] = []
        self._t0 = self._ts = 0.0
        self.pids: List[int] = []

    def start(self, args: Dict[str, Any]):
        if self.mode == "real" and os.environ.get(REAL_ENV, "") != "1":
            self.outcome = _receipt(self.name, "refused", f"The real rally stack starts after the robot test "
                                                          f"(${REAL_ENV}=1); use mode dry or twin.")
            return self.outcome
        if self.mode in ("twin", "real") and not RALLY_SCRIPT.exists():
            self.outcome = _receipt(self.name, "refused", f"no {RALLY_SCRIPT.name}")
            return self.outcome
        self._t0 = time.monotonic()
        threading.Thread(target=self._run, daemon=True, name=f"proc {self.name}").start()
        return _receipt(self.name, "done", f"Started the rally ({self.mode}): {' -> '.join(self.spec.stages)}.",
                        running=True)

    def _run(self) -> None:
        status, say = "done", ""
        try:
            for st in self.spec.stages:
                if self._stop.is_set():
                    break
                self.stage, self._ts = st, time.monotonic()
                self._events.append(Event(self._ts, f"stage {st} started"))
                ok, why = self._dry(st) if self.mode == "dry" else self._sub(st)
                if self._stop.is_set():
                    break
                if not ok:
                    status, say = "failed", f"stage {st} failed: {why}"
                    break
                self.done_stages.append(st)
                self._events.append(Event(time.monotonic(), f"stage {st} done in {time.monotonic() - self._ts:.1f} s"))
        except Exception as e:  # noqa: BLE001
            status, say = "failed", f"{type(e).__name__}: {e}"
        if self._stop.is_set():
            status, say = "stopped", f"stopped in {self.stage}: {self._why}"
        elif status == "done":
            say = f"played {', '.join(self.done_stages)}"
        self.outcome = _receipt(self.name, status, say, stages=list(self.done_stages), mode=self.mode,
                                s=round(time.monotonic() - self._t0, 2))

    def _dry(self, st: str):
        s = min(float(self.spec.dry_stage_s.get(st, 1.0)), RUN_CAP_S) / max(self.speed, 1e-6)
        self._stop.wait(s)
        return True, ""

    def _cmd(self, st: str) -> List[str]:
        cmd = [self.python, str(RALLY_SCRIPT), st]
        if self.mode == "twin":
            cmd.append("--twin")
        cmd.append("--yes")
        for k, v in self.extra_args.get(st, {}).items():
            cmd += [f"--{k}", str(v)]
        return cmd

    def _sub(self, st: str):
        p = subprocess.Popen(self._cmd(st), cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        self._proc = p
        self.pids.append(p.pid)
        tail: List[str] = []
        t_end = time.monotonic() + RUN_CAP_S
        for line in p.stdout:  # (its own prints: pass lines; kept for the receipt)
            tail = (tail + [line.rstrip()])[-5:]
            if time.monotonic() > t_end:
                self._kill(p)
                return False, f"over the {RUN_CAP_S:.0f} s run cap"
        rc = p.wait()
        self._proc = None
        return rc == 0, f"exit {rc}: {' | '.join(tail)[-200:]}"

    def _kill(self, p: subprocess.Popen) -> None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return

        def hard():
            try:
                p.wait(1.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        threading.Thread(target=hard, daemon=True).start()

    def stop(self, reason: str) -> None:
        if self._stop.is_set():
            return
        self._why = reason
        self._stop.set()
        p = self._proc
        if p is not None and p.poll() is None:
            self._kill(p)

    def status(self) -> str:
        if self.outcome is not None:
            return f"ended: {self.outcome.status}"
        if self.stage is None:
            return "starting"
        i = self.spec.stages.index(self.stage) + 1
        return clip_line(f"{self.stage} ({i}/{len(self.spec.stages)}, {time.monotonic() - self._ts:.0f} s, {self.mode})")

    def events(self) -> List[Event]:
        e, self._events = self._events, []
        return e


def make(spec, session=None, **kw):
    """The process for a ProcSpec in this session (nav: the session's NavTools)."""
    if spec.how == "nav":
        nav = getattr(session, "nav", None)
        if nav is None:
            raise RuntimeError(f"{spec.name}: this session has no nav lane")
        return NavProcess(spec, nav)
    if spec.how == "rally_stack":
        return RallyStackProcess(spec, **kw)
    raise ValueError(spec.how)
