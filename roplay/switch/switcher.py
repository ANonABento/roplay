"""The scenario switcher: one per voice session (docs/research/scenario_switch.md section 3).

    sw = ScenarioSwitcher(registry(), build)            # build(spec) -> (respond, session): a live session
    sw.enter("demo1_tabletop")                          # the first scenario, at session start
    sw.request("ping_pong")                             # the brain's switch_scenario: switches off the turn
    sw.request("follow", when="after")                  # "finish this, then follow me": queued until settled
    sw.on_stop_word("stop")                             # no LLM: controllers stop; on_stop back -> the stash's top

A switch, in order (each step timed, one `[voice] switch {...}` JSON line at the end):
  1. check: the target exists, is allowed from here, its models fit the budget (else refused, nothing changed)
  2. wait for the current turn to end (the brain's reply that asked for the switch is still being spoken)
  3. stop the current scenario's processes (their receipts come through the manager); push it on the stash
  4. models: the target's loaded, cold ones not needed evicted only for room (ModelPool)
  5. posture: the target's (dry: logged with its est. time; a posture hook moves it where one is given)
  6. session: the target's live session, built once and reused (follow / find / go_to / social share one)
  7. brain: allow list + context line + the switch tool on that session's brain; the voice now talks to it
  8. processes: the target's started through the ControlManager (one controller at a time, part locks)
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from roplay.processes.control import ControlManager
from roplay.switch import procs as P
from roplay.switch.models import ModelPool, rss_mb
from roplay.switch.registry import BACK, Registry, ScenarioSpec

log = logging.getLogger("roplay.voice")
TAG = "[voice] switch "
STASH_MAX = 3
TURN_WAIT_S = 15.0  # how long a switch waits for the turn that asked for it to end
QUEUE_MAX_WAIT_S = 900.0  # a queued "after" switch waiting longer is dropped (said in the log)


@dataclass
class Slot:
    key: str
    respond: Any
    session: Any
    built_s: float
    wired: bool = False
    base_system: Optional[str] = None
    full_specs: Optional[Dict[str, Any]] = None


@dataclass
class Pending:
    to: str
    after: str  # the scenario that must settle first
    t: float
    why: str = ""


@dataclass
class Report:
    frm: Optional[str]
    to: str
    why: str
    ok: bool = True
    refused: str = ""
    steps: Dict[str, float] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)
    started: List[Dict[str, Any]] = field(default_factory=list)
    rss_mb: Dict[str, float] = field(default_factory=dict)
    total_s: float = 0.0
    built: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"from": self.frm, "to": self.to, "why": self.why, "ok": self.ok, "refused": self.refused,
                "steps_s": {k: round(v, 3) for k, v in self.steps.items()}, "total_s": round(self.total_s, 3),
                "built": self.built, "models": self.models, "started": self.started, "rss_mb": self.rss_mb}


class ScenarioSwitcher:
    def __init__(self, reg: Registry, build: Callable[[ScenarioSpec], Tuple[Any, Any]], *,
                 manager: Optional[ControlManager] = None, pool: Optional[ModelPool] = None,
                 posture: Optional[Callable[[Any, ScenarioSpec], float]] = None, proc_kw: Optional[Dict] = None,
                 on_activate: Optional[Callable[["ScenarioSwitcher", Slot, ScenarioSpec], None]] = None,
                 measure_rss: bool = True, poll_s: float = 0.1):
        self.reg, self.build = reg, build
        self.manager = manager or ControlManager("switch")
        self.pool = pool or ModelPool(reg.budget, measure_rss=measure_rss)
        self.posture = posture  # (slot, spec) -> s it took; None: dry (the declared est. is reported, nothing moves)
        self.proc_kw = dict(proc_kw or {})
        self.on_activate = on_activate  # the voice side's hook (live.py: allow list, context, the switch tool)
        self.measure_rss = measure_rss
        self.slots: Dict[str, Slot] = {}
        self.active: Optional[ScenarioSpec] = None
        self.stash: List[Tuple[str, str]] = []  # (scenario id, note), newest last
        self.pending: List[Pending] = []
        self.reports: List[Report] = []
        self.started_by: Dict[str, str] = {}  # process name -> the scenario that started it
        self.switching = threading.Event()
        self.auto = True  # pinned (a human picked it): a stop word never switches
        self.closed = False
        self._jobs: "queue.Queue" = queue.Queue()
        self._lock = threading.RLock()
        self.manager.on_end.append(self._process_ended)
        self._worker = threading.Thread(target=self._work, daemon=True, name="switch")
        self._worker.start()
        self._poll_s = poll_s
        self._poller = threading.Thread(target=self._poll, daemon=True, name="switch-queue")
        self._poller.start()

    # --- reading ----------------------------------------------------------------------------------------------------
    @property
    def slot(self) -> Optional[Slot]:
        return self.slots.get(self.active.session_key) if self.active is not None else None

    def respond(self):
        s = self.slot
        return s.respond if s is not None else None

    def session(self):
        s = self.slot
        return s.session if s is not None else None

    def choices(self) -> List[str]:
        return (list(self.active.switch_to) if self.active is not None else self.reg.ids()) + [BACK]

    def state_line(self) -> str:
        """One line for logs / the console: where we are, what is stashed and queued."""
        bits = [f"now {self.active.id if self.active else '-'}"]
        if self.stash:
            bits.append("stash " + " > ".join(s for s, _ in self.stash))
        if self.pending:
            bits.append("then " + ", ".join(p.to for p in self.pending))
        return "; ".join(bits)

    # --- requests -----------------------------------------------------------------------------------------------
    def enter(self, name: str, why: str = "session start") -> Report:
        """The first scenario (synchronous: the session is not talking yet)."""
        return self._switch(self.reg.get(name), why, first=True)

    def request(self, to: str, when: str = "now", why: str = "brain"):
        """The brain's switch_scenario (and the console's): a receipt at once; the switch runs off the turn."""
        from roplay.storage.schemas import Receipt

        args = {"to": str(to), "when": str(when)}
        target = self._target(to)
        if isinstance(target, str):
            return Receipt(tool="switch_scenario", args=args, status="refused", say=target)
        if self.active is not None and target.id == self.active.id and when != "after":
            return Receipt(tool="switch_scenario", args=args, status="done", say=f"Already {target.display}.")
        why_fit = self.pool.fits([m for m in target.models])
        if why_fit:
            return Receipt(tool="switch_scenario", args=args, status="refused", say=f"Can't load it now: {why_fit}.")
        if when == "after" and self.active is not None:
            with self._lock:
                self.pending.append(Pending(target.id, self.active.id, time.monotonic(), why))
            log.info("%squeued %s after %s (%s)", TAG, target.id, self.active.id, self.state_line())
            return Receipt(tool="switch_scenario", args=args, status="done",
                           say=f"Queued: {target.display} starts once {self.active.display} is finished.",
                           data={"queued": True})
        self._jobs.put((target, why))
        return Receipt(tool="switch_scenario", args=args, status="done",
                       say=f"Switching to {target.display} now.", data={"running": True})

    def _target(self, to: str):
        """The spec for `to` from here, or why not (a string)."""
        if str(to).strip().lower() == BACK:
            sid = self.stash[-1][0] if self.stash else "social"
            return self.reg.specs.get(sid) or "Nothing to go back to."
        sid = self.reg.resolve(to)
        if sid is None:
            return f"No scenario {to!r}. Choose: {', '.join(self.choices())}."
        if self.active is not None and sid != self.active.id and sid not in self.active.switch_to:
            return f"Can't switch from {self.active.display} to {self.reg.specs[sid].display}."
        return self.reg.specs[sid]

    def on_stop_word(self, text: str = "stop", partial: bool = False) -> Dict[str, Any]:
        """A stop phrase (from the voice, partial or final): no LLM. Every managed controller stops now; queued
        switches are dropped; a scenario with on_stop: back then goes back to the stash's top (off this thread)."""
        stopped = self.manager.stop_controllers(f"stop word: {text!r}")
        with self._lock:
            dropped = [p.to for p in self.pending]
            self.pending.clear()
        back = self.auto and self.active is not None and self.active.on_stop == "back" and not self.switching.is_set()
        if back:
            self._jobs.put((self._target(BACK), f"stop word: {text!r}"))
        if stopped or dropped or back:
            log.info("%sstop word %r%s: stopped %s; dropped queued %s; %s", TAG, text, " (partial)" if partial else "",
                     stopped, dropped, "going back" if back else "staying")
        return {"stopped": stopped, "dropped": dropped, "back": back}

    def on_system(self, what: str) -> None:
        """The console's PAUSE / STOP: controllers stop (no LLM); queued switches are dropped."""
        if what in ("pause", "stop"):
            self.manager.stop_controllers(f"console: {what}")
            with self._lock:
                self.pending.clear()

    # --- the worker -------------------------------------------------------------------------------------------------
    def _work(self) -> None:
        while not self.closed:
            try:
                job = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            if job is None:
                return
            target, why = job
            if isinstance(target, str):
                log.info("%s%s", TAG, target)
                continue
            try:
                self._switch(target, why)
            except Exception:  # noqa: BLE001 -- a failed switch never takes the session down
                log.exception("%sto %s failed", TAG, target.id)

    def _poll(self) -> None:
        """Queued "after" switches: the first whose scenario has settled runs."""
        while not self.closed:
            time.sleep(self._poll_s)
            try:
                self._check_pending()
            except Exception:  # noqa: BLE001
                log.exception("%squeue check failed", TAG)

    def _check_pending(self) -> None:
        if not self.pending or self.switching.is_set() or self.active is None:
            return
        with self._lock:
            p = self.pending[0]
            if time.monotonic() - p.t > QUEUE_MAX_WAIT_S:
                self.pending.pop(0)
                log.info("%squeued %s dropped: %s never finished in %.0f s", TAG, p.to, p.after, QUEUE_MAX_WAIT_S)
                return
            if p.after != self.active.id or not self.settled():
                return
            self.pending.pop(0)
        self._jobs.put((self.reg.specs[p.to], f"after {p.after} finished ({p.why})"))
        self.switching.set()  # (until the worker takes it: no second queued switch meanwhile)

    def settled(self) -> bool:
        """The active scenario's work is over: no turn or tool running, and its done_when holds."""
        s, spec = self.slot, self.active
        if s is None or spec is None:
            return False
        r = s.respond
        worker = getattr(r, "_worker", None)
        if worker is not None and worker.is_alive():
            return False
        tr = getattr(r, "tool_running", None)
        if callable(tr) and tr():
            return False
        if spec.done_when == "todo":
            tb = getattr(getattr(s.session, "brain", None), "tb", None)
            missing = getattr(tb, "_missing", None)
            return not (missing() if callable(missing) else [])
        if spec.done_when == "processes":
            return not any(self.started_by.get(n) == spec.id for n in self.manager.managed)
        return True

    def _process_ended(self, name: str, r) -> None:
        sid = self.started_by.pop(name, None)
        log.info("%sprocess %s (%s) ended: %s%s", TAG, name, sid, getattr(r, "status", "?"),
                 f": {getattr(r, 'say', '')}" if getattr(r, "say", "") else "")

    # --- one switch ---------------------------------------------------------------------------------------------
    def _switch(self, target: ScenarioSpec, why: str, first: bool = False) -> Report:
        self.switching.set()
        t0 = time.perf_counter()
        rep = Report(self.active.id if self.active else None, target.id, why)
        rep.rss_mb["before"] = round(rss_mb(), 1) if self.measure_rss else 0.0
        try:
            with self._lock:
                prev, prev_slot = self.active, self.slot
            why_fit = self.pool.fits(target.models)
            if why_fit:
                rep.ok, rep.refused = False, why_fit
                return self._done(rep, t0)
            # 2. the turn that asked for it ends (its reply is being spoken)
            t = time.perf_counter()
            if prev_slot is not None and not first:
                w = getattr(prev_slot.respond, "_worker", None)
                if w is not None and w.is_alive() and w is not threading.current_thread():
                    w.join(TURN_WAIT_S)
            rep.steps["wait_turn"] = time.perf_counter() - t
            # 3. stop what the current scenario started; stash it
            t = time.perf_counter()
            if prev is not None:
                mine = [n for n, sid in self.started_by.items() if sid == prev.id]
                for n in mine:
                    self.manager.stop(n, f"switching to {target.id}")
                for n in mine:
                    self.manager.wait_ended(n, 2.0)
                if self.stash and self.stash[-1][0] == target.id:
                    self.stash.pop()  # going back to it: it leaves the stash
                else:
                    self.stash.append((prev.id, self._note(prev, prev_slot)))
                    del self.stash[:-STASH_MAX]
                self.pool.leave(prev.models)
            rep.steps["stop_prev"] = time.perf_counter() - t
            # 4. models
            t = time.perf_counter()
            owned = [m for m in target.models if m.owner == "process"]
            rep.models = self.pool.ensure(target.models, owned)
            if rep.models.get("refused"):  # (fits() said yes a moment ago: only a race gets here)
                rep.ok, rep.refused = False, rep.models["refused"]
                return self._done(rep, t0)
            rep.steps["models"] = time.perf_counter() - t
            rep.steps["models_est_thor"] = float(rep.models.get("est_s", 0.0))
            # 5. posture
            t = time.perf_counter()
            moved = None
            if self.posture is not None and (prev is None or prev.posture.name != target.posture.name):
                moved = self.posture(self.slots.get(target.session_key), target)
            rep.steps["posture"] = time.perf_counter() - t
            rep.steps["posture_est_thor"] = 0.0 if prev is not None and prev.posture.name == target.posture.name \
                else (moved if moved is not None else target.posture.est_s)
            # 6. the live session
            t = time.perf_counter()
            slot = self.slots.get(target.session_key)
            if slot is None:
                respond, session = self.build(target)
                slot = Slot(target.session_key, respond, session, time.perf_counter() - t)
                self.slots[target.session_key] = slot
                rep.built = True
            rep.steps["session"] = time.perf_counter() - t
            # 7. the brain: allow list, context, the switch tool; the voice talks to it from now on
            t = time.perf_counter()
            with self._lock:
                self.active = target
            if self.on_activate is not None:
                self.on_activate(self, slot, target)
            rep.steps["activate"] = time.perf_counter() - t
            # 8. its processes
            t = time.perf_counter()
            for ps in target.processes:
                try:
                    proc = P.make(ps, slot.session, **self.proc_kw.get(ps.how, {}))
                except Exception as e:  # noqa: BLE001
                    rep.started.append({"name": ps.name, "status": "refused", "say": f"{type(e).__name__}: {e}"})
                    continue
                r = self.manager.start(proc, {})
                if r.status != "refused":
                    self.started_by[proc.name] = target.id
                rep.started.append({"name": ps.name, "status": r.status, "say": r.say})
            for s in rep.started:  # a process that could not start is said (off the turn), never silent
                if s["status"] == "refused" and callable(getattr(slot.respond, "say_now", None)):
                    try:
                        slot.respond.say_now(s["say"])
                    except Exception:  # noqa: BLE001
                        log.exception("%ssay failed", TAG)
            rep.steps["processes"] = time.perf_counter() - t
            return self._done(rep, t0)
        finally:
            self.switching.clear()

    def _note(self, spec: ScenarioSpec, slot: Optional[Slot]) -> str:
        if slot is None:
            return ""
        tb = getattr(getattr(slot.session, "brain", None), "tb", None)
        missing = getattr(tb, "_missing", None)
        left = missing() if callable(missing) and spec.done_when == "todo" else []
        return f"{len(left)} left: {', '.join(left)}" if left else "nothing left"

    def _done(self, rep: Report, t0: float) -> Report:
        rep.total_s = time.perf_counter() - t0
        rep.rss_mb["after"] = round(rss_mb(), 1) if self.measure_rss else 0.0
        self.reports.append(rep)
        log.info("%s%s", TAG, json.dumps(rep.as_dict()))
        if not rep.ok:
            log.warning("%sto %s refused: %s", TAG, rep.to, rep.refused)
        return rep

    def wait_idle(self, timeout: float = 30.0) -> bool:
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            if self._jobs.empty() and not self.switching.is_set():
                return True
            time.sleep(0.02)
        return False

    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        """The voice session ended: processes stopped, every live session closed (each with its own respond), the
        pool emptied."""
        if self.closed:
            return {}
        self.closed = True
        self._jobs.put(None)
        out: Dict[str, Any] = {"switches": [r.as_dict() for r in self.reports]}
        try:
            self.manager.close()
        except Exception:  # noqa: BLE001
            log.exception("%smanager close failed", TAG)
        for key, s in list(self.slots.items()):
            try:
                out[key] = s.session.close(s.respond, join_s) if hasattr(s.session, "close") else None
            except TypeError:
                out[key] = s.session.close()
            except Exception:  # noqa: BLE001
                log.exception("%sclose %s failed", TAG, key)
        self.pool.close()
        return out
