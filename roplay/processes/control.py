"""The process manager with control (docs/research/processes_design_1216.md 3.2, 3.5, 3.9; scenario_switch.md 3).

M0's ProcessManager observes. ControlManager adds, for the processes it starts itself (the scenario switcher's:
follow, the rally stack):

- admission: one arm/base controller at a time (user 12-16: one arm controller; a head-only controller may run
  beside it); a part held by a running controller refuses a second one ("stop rally first");
- `holds(parts)`: why a call that needs those parts is refused now (play_point while the rally stack holds r_arm);
- `stop(name)` / `stop_controllers(reason)`: the stop path and console STOP call the second one directly (no LLM);
  each controller's stop() returns within its stop_ms, its outcome comes on the next poll;
- `on_end` listeners: (name, receipt) after a managed process ended, called outside the manager's lock (the
  switcher's queue: "finish X, then Y" runs Y after X's receipt).

Observed (M0) processes are untouched: still recorded only, never admitted, stopped or locked here.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional

from roplay.processes.manager import TAG, ProcessManager
from roplay.processes.process import CONTROL

HEAD_ONLY = frozenset({"head"})


class ControlManager(ProcessManager):
    def __init__(self, session: str = "", *, period_s: float = 0.1, **kw):
        super().__init__(session, period_s=period_s, **kw)
        self.on_end: List[Callable[[str, Any], None]] = []
        self._fire: List[tuple] = []  # (name, receipt) waiting for the listeners (outside the lock)
        self._mlock = threading.Lock()  # admission: start / stop decisions one at a time
        self.managed: Dict[str, Any] = {}  # name -> proc (started by this manager, running)

    # --- admission ----------------------------------------------------------------------------------------------
    def controllers(self) -> List[Any]:
        return [p for p in self.managed.values() if str(getattr(p, "kind", CONTROL)) == CONTROL]

    def holds(self, parts) -> Optional[str]:
        """Why something needing `parts` cannot move now (a managed controller holds one), else None."""
        want = frozenset(parts or ())
        for p in self.controllers():
            held = want & frozenset(getattr(p, "parts", ()) or ())
            if held:
                return f"{p.name} holds your {', '.join(sorted(held)).replace('_', ' ')}: stop {p.name} first"
        return None

    def admit(self, proc) -> Optional[str]:
        if proc.name in self.managed:
            return f"{proc.name} is already running"
        if str(getattr(proc, "kind", CONTROL)) != CONTROL:
            return None
        parts = frozenset(getattr(proc, "parts", ()) or ())
        why = self.holds(parts)
        if why:
            return why
        if parts != HEAD_ONLY:
            other = next((p for p in self.controllers() if frozenset(getattr(p, "parts", ()) or ()) != HEAD_ONLY), None)
            if other is not None:
                return f"{other.name} is running (one controller at a time): stop {other.name} first"
        return None

    def start(self, proc, args: Optional[Dict[str, Any]] = None):
        from roplay.storage.schemas import Receipt

        with self._mlock:
            why = self.admit(proc)
            if why:
                self.log.info("%s refused %s: %s", TAG, proc.name, why)
                return Receipt(tool="start", args={"process": proc.name}, status="refused", say=f"Refused: {why}.")
            r = proc.start(dict(args or {}))
            if getattr(r, "status", "done") != "refused":
                self.managed[proc.name] = proc
                proc._rid = self.began(proc, args, observed=False)
            return r

    def stop(self, name: str, reason: str):
        from roplay.storage.schemas import Receipt

        proc = self.managed.get(name)
        if proc is None:
            return super().stop(name, reason)
        t0 = time.perf_counter()
        proc.stop(reason)
        ms = 1e3 * (time.perf_counter() - t0)
        return Receipt(tool="stop", args={"process": name}, status="done", say=f"Stopping {name}: {reason}.",
                       data={"stop_ms": round(ms, 2)})

    def stop_controllers(self, reason: str) -> Dict[str, float]:
        """The stop path (stop word, console STOP / PAUSE): every managed controller's stop(), no LLM. Returns
        name -> ms its stop() took (the robot itself is held by the gate / reflex as before: this is the second path)."""
        out = {}
        for p in list(self.controllers()):
            t0 = time.perf_counter()
            try:
                p.stop(reason)
            except Exception:  # noqa: BLE001 -- a stop never fails the others
                self.log.exception("%s stop %s failed", TAG, p.name)
            out[p.name] = round(1e3 * (time.perf_counter() - t0), 2)
        if out:
            self.log.info("%s stop_controllers (%s): %s", TAG, reason, out)
        return out

    def stop_all(self, reason: str) -> Dict[str, float]:
        out = {}
        for p in list(self.managed.values()):
            t0 = time.perf_counter()
            try:
                p.stop(reason)
            except Exception:  # noqa: BLE001
                self.log.exception("%s stop %s failed", TAG, p.name)
            out[p.name] = round(1e3 * (time.perf_counter() - t0), 2)
        return out

    def wait_ended(self, name: str, timeout: float = 2.0) -> bool:
        t_end = time.monotonic() + timeout
        while name in self.managed and time.monotonic() < t_end:
            self._poll()
            time.sleep(0.01)
        return name not in self.managed

    # --- ends -> listeners ----------------------------------------------------------------------------------------
    def _on_end(self, t, rid, status, say, data) -> None:
        run = self.table.get(rid)
        super()._on_end(t, rid, status, say, data)
        if run is not None and not run.observed:
            proc = run.proc
            if self.managed.get(run.name) is proc:
                del self.managed[run.name]
            self._fire.append((run.name, getattr(proc, "outcome", None)))

    def drain(self) -> None:
        super().drain()
        while self._fire:
            try:
                name, r = self._fire.pop(0)
            except IndexError:  # another thread's drain took it
                break
            for fn in list(self.on_end):
                try:
                    fn(name, r)
                except Exception:  # noqa: BLE001
                    self.log.exception("%s on_end %s failed", TAG, name)

    def close(self) -> Dict[str, Any]:
        if not self.closed:
            self.stop_all("the session ended")
            for name in list(self.managed):
                self.wait_ended(name, 1.0)
        return super().close()
