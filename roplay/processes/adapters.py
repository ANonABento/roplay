"""M0 adapters: today's running things, reported to the process manager, with no change in what they do.

Each `observe_*` wraps one existing object from the outside (no edit in its file) and returns the manager's view of
it. The wrapped thing is started and stopped exactly as before; the wrapper only adds a deque append (the manager's
hook) around the thing's own start and end, and the manager reads its state lazily from its writer thread.

| thing              | process  | kind    | parts                   | start / end seen at                                 |
|--------------------|----------|---------|-------------------------|-----------------------------------------------------|
| glance (sight lane)| glance   | watch   | -                       | attach / SightLive.stop (after it stopped)           |
| gesture runner     | gesture  | control | torso, head, l/r arm    | around each GestureRunner.play (on its own thread)   |
| idle breath        | idle     | control | torso, head (yields)    | attach / IdleLayer.close (after it closed)           |
| nav job            | nav      | control | base                    | around each job's run, on the job's own thread       |
| rally point        | rally    | control | r_arm                   | around play_point / play_rally (the brain's call)    |
| pose watcher       | senses   | watch   | -                       | attach / SenseLane.close (after it closed)           |

Nothing here is called on a 100 Hz path: the glance tick, the idle poll, a gesture's or a point's stream are never
wrapped; their progress is read from their own logs and counters by the writer thread. No stop path is wrapped
(GestureRunner.stop, NavTools.stop, the reflexes, the gate): a stop reaches the thing exactly as before.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional

from roplay.processes.process import CONTROL, WATCH, Budget, Event, clip_line

log = logging.getLogger("roplay.voice")
BODY = frozenset(("torso", "head", "l_arm", "r_arm"))  # roplay.orchestrator.next.body_lane.ALL_PARTS
OBSERVED = "observed only (M0): started by its own code"


class _Observed:
    """What every M0 adapter shares: the manager never starts one (its own code does)."""
    name = "?"
    kind = CONTROL
    parts: frozenset = frozenset()
    budget = Budget()
    yields = False  # gives its parts up to anyone who asks (the idle breath)

    def __init__(self) -> None:
        self.outcome = None

    def start(self, args: Dict[str, Any]):
        from roplay.storage.schemas import Receipt

        return Receipt(tool=self.name, args={k: str(v) for k, v in (args or {}).items()}, status="refused",
                       say=OBSERVED)

    def events(self) -> List[Event]:
        return []

    def threads(self) -> List[int]:
        return []


def _tid(th: Optional[threading.Thread]) -> List[int]:
    n = getattr(th, "native_id", None) if th is not None else None
    return [n] if n else []


# --- the glance (roplay.voice.sight_live.SightLive) ---------------------------------------------------------------
class SightProc(_Observed):
    name, kind = "glance", WATCH

    def __init__(self, live) -> None:
        super().__init__()
        self.live = live
        lane = live.lane
        self.budget = Budget(gpu_share=0.36, rate_hz=float(getattr(lane, "rate", 0.0) or 0.0),
                             note="GPU share estimated: glance_policy.yaml")
        self._seen = len(getattr(lane, "results", []) or [])

    def stop(self, reason: str) -> None:
        self.live.stop()

    def status(self) -> str:
        res = list(getattr(self.live.lane, "results", []) or [])
        if not res:
            return "no glance yet"
        r = res[-1]
        said = f" said {r.said!r}" if r.said else ""
        calls = f" {', '.join(r.calls)}" if r.calls else ""
        return clip_line(f"{len(res)} glances; last: {r.kind}{said}{calls}")

    def events(self) -> List[Event]:
        res = getattr(self.live.lane, "results", None) or []
        new, self._seen = list(res[self._seen:]), len(res)
        return [Event(float(r.t), f"glance {r.kind}" + (f": said {r.said!r}" if r.said else "")
                      + (f"; {', '.join(r.calls)}" if r.calls else ""), False,
                      {"latency_s": round(float(r.latency_s), 3)}) for r in new]

    def threads(self) -> List[int]:
        return _tid(getattr(self.live, "_thread", None))


def observe_sight(m, live) -> Optional[SightProc]:
    p = SightProc(live)
    rid = m.began(p)
    stop = live.stop

    def stopped(*a, **k):
        out = stop(*a, **k)
        m.ended(rid, "done", f"{len(getattr(live.lane, 'results', []) or [])} glances")
        return out
    live.stop = stopped
    return p


# --- gestures (roplay.social.gesture_runner.GestureRunner) --------------------------------------------------------
class GestureProc(_Observed):
    name, parts = "gesture", BODY
    budget = Budget(note="twin rehearsal + its 100 Hz stream on the runner's thread")

    def __init__(self, runner, clip: str) -> None:
        super().__init__()
        self.runner, self.clip = runner, clip

    def stop(self, reason: str) -> None:
        self.runner.stop(reason)

    def status(self) -> str:
        r = self.runner
        q = len(getattr(r, "_queue", ()) or ())  # (len of a deque: no lock needed for a read)
        halt = getattr(r, "_halt", None)
        return clip_line(f"playing {self.clip}" + (f", held: {halt}" if halt else "") + (f", {q} waiting" if q else ""))

    def threads(self) -> List[int]:
        return _tid(getattr(self.runner, "_thread", None))


def observe_gestures(m, runner) -> None:
    """Each gesture the runner plays is one run, seen on the runner's own thread around its play."""
    play = runner.play

    def played(clip):
        rid = m.began(GestureProc(runner, clip), {"clip": clip})
        try:
            r = play(clip)
        except BaseException as e:
            m.ended(rid, "failed", f"{type(e).__name__}: {e}")
            raise
        halted = getattr(runner, "_halt", None)  # (still set here: the runner clears it after its end hook)
        m.ended(rid, getattr(r, "status", "done"), getattr(r, "say", ""), {"halted": halted} if halted else None)
        return r
    runner.play = played


# --- the idle breath (roplay.social.idle_layer.IdleLayer) ---------------------------------------------------------
class IdleProc(_Observed):
    name, parts, yields = "idle", frozenset(("torso", "head")), True

    def __init__(self, idle) -> None:
        super().__init__()
        self.idle = idle
        spec = getattr(idle, "spec", None)
        poll = float(getattr(spec, "poll_s", 0.0) or 0.0)
        self.budget = Budget(rate_hz=round(1.0 / poll, 2) if poll else 0.0,
                             note=f"poll; twin rehearsal per new home; nice {getattr(idle, 'nice', None)}")
        self._last_t = max((e.get("t", 0.0) for e in list(getattr(idle, "log", []) or [])), default=-1e18)

    def stop(self, reason: str) -> None:
        self.idle.close(2.0)

    def status(self) -> str:
        i = self.idle
        s = f"{i.breaths} breaths" + ("; breathing now" if i.playing else "")
        return clip_line(s + (f"; no idle here: {i.refused}" if i.refused else ""))

    def events(self) -> List[Event]:
        out = []
        for e in list(getattr(self.idle, "log", []) or []):
            t = float(e.get("t", 0.0))
            if t > self._last_t:
                self._last_t = t
                why = e.get("why")
                out.append(Event(t, f"idle {e.get('what')}" + (f": {why}" if why else ""), False))
        return out

    def threads(self) -> List[int]:
        return _tid(getattr(self.idle, "thread", None))


def observe_idle(m, idle) -> IdleProc:
    p = IdleProc(idle)
    rid = m.began(p)
    close = idle.close

    def closed(*a, **k):
        out = close(*a, **k)
        m.ended(rid, "done", f"{idle.breaths} breaths")
        return out
    idle.close = closed
    return p


# --- nav jobs (roplay.runtime.navigation.nav_tools.NavTools) ------------------------------------------------------
class NavProc(_Observed):
    name, parts = "nav", frozenset(("base",))
    budget = Budget(rate_hz=20.0, note="the driver's loop; find: SAM 3 on the GPU")

    def __init__(self, nav, job: str, cancel, tid: int) -> None:
        super().__init__()
        self.nav, self.job, self.cancel, self.tid = nav, job, cancel, tid

    def stop(self, reason: str) -> None:
        self.nav.stop(reason)

    def status(self) -> str:
        return clip_line(f"{self.job}" + (": stopping" if self.cancel.is_set() else ": under way"))

    def threads(self) -> List[int]:
        return [self.tid] if self.tid else []


def observe_nav(m, nav) -> None:
    """Every job (go_to, follow, find, come_back, pass_me, go_around; from the brain or the console link) is one run,
    seen on the job's own thread around its run: NavTools._start is wrapped on this instance only."""
    start = nav._start

    def started(name, run, *a, **k):
        def runs(cancel):
            rid = m.began(NavProc(nav, name, cancel, threading.get_native_id()), {"job": name})
            try:
                res = run(cancel)
            except BaseException as e:
                m.ended(rid, "failed", f"{type(e).__name__}: {e}")
                raise
            st = str(getattr(res, "status", "done"))
            m.ended(rid, "stopped" if cancel.is_set() else ("done" if st == "done" else
                                                           st if st in ("failed", "refused", "stopped") else "failed"),
                    str(getattr(res, "why", "") or getattr(res, "say", "") or ""), {"status": st})
            return res
        return start(name, runs, *a, **k)
    nav._start = started


# --- the rally (roplay.rally.live.RallyLive) ----------------------------------------------------------------------
RALLY_CALLS = ("play_point", "play_rally")


class RallyProc(_Observed):
    name, parts = "rally", frozenset(("r_arm",))
    budget = Budget(cpu_cores=0.3, rate_hz=100.0, note="control loop; Mac numbers, pp6_thor_cores.md")

    def __init__(self, rally, call: str) -> None:
        super().__init__()
        self.rally, self.call = rally, call

    def stop(self, reason: str) -> None:
        self.rally.reflex.heard("stop")  # the rally's own stop-word reflex, read every tick

    def status(self) -> str:
        s = getattr(self.rally, "score", {}) or {}
        return clip_line(f"{self.call}: point {getattr(self.rally, 'points', '?')}, "
                         f"you {s.get('robot', 0)}-{s.get('human', 0)}")


def observe_rally(m, live) -> None:
    """A point (play_point) or a rally (play_rally) is one run: the 100 Hz loop runs inside the brain's call, so the
    run starts and ends around that call (its receipt is the outcome)."""
    tb = live.brain.tb
    call = tb.call
    rally = live.rally

    def called(name, args=None, *a, **k):
        if name not in RALLY_CALLS:
            return call(name, args, *a, **k)
        rid = m.began(RallyProc(rally, name), {"call": name, **{k2: v for k2, v in dict(args or {}).items()}})
        try:
            r = call(name, args, *a, **k)
        except BaseException as e:
            m.ended(rid, "failed", f"{type(e).__name__}: {e}")
            raise
        m.ended(rid, getattr(r, "status", "done"), getattr(r, "say", ""))
        return r
    tb.call = called


# --- the pose watcher behind the senses door (roplay.social.senses.SenseLane) -------------------------------------
class SenseProc(_Observed):
    name, kind = "senses", WATCH
    budget = Budget(note="pose model per frame: Mac 29 ms CPU; Thor not measured")

    def __init__(self, lane) -> None:
        super().__init__()
        self.lane = lane
        self._seen = len(getattr(lane, "log", []) or [])

    def stop(self, reason: str) -> None:
        self.lane.close()

    def status(self) -> str:
        names = "+".join(getattr(s, "name", "?") for s in getattr(self.lane, "senses", []))
        people = next((getattr(s, "last_people", None) for s in getattr(self.lane, "senses", [])
                       if hasattr(s, "last_people")), None)
        n = len(getattr(self.lane, "log", []) or [])
        return clip_line(f"{names}: {n} reactions" + (f"; {people} people in view" if people is not None else ""))

    def events(self) -> List[Event]:
        lg = getattr(self.lane, "log", None) or []
        new, self._seen = list(lg[self._seen:]), len(lg)
        return [Event(float(r.t), f"{r.source} {r.what}" + (f" -> {r.gesture}" if r.gesture else "")
                      + (f" ({r.detail})" if r.detail else ""), False) for r in new]


def observe_senses(m, lane) -> SenseProc:
    p = SenseProc(lane)
    rid = m.began(p)
    close = lane.close

    def closed(*a, **k):
        out = close(*a, **k)
        m.ended(rid, "done", f"{len(getattr(lane, 'log', []) or [])} reactions")
        return out
    lane.close = closed
    return p
