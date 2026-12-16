"""The voice tools for the base: go_to(place), follow(), remember_place(name), find(object, where) (navigation 3), stop (docs/research/navigation_plan_1212.md
§6). They run **off the turn**, like a gesture (charctl M0: the next turn never waits for a body job): the tool returns
at once with a short receipt ("On my way to the drink shelf."), the drive runs on its own thread, and its end is said
off the turn (`on_done`). While it runs, `job()` names it for the barge-in judge (BrainVoice.tool_running /
`gesture_job`), so a stop word, a "no" or a correction stops it (`stop`), and any other speech is answered while the
base keeps going. A new go_to or follow replaces the running one (stop, then start).

The driver is anything with `pose()`, `go_to(goal, cancel) -> GoResult-like (status, why)` and
`follow(cancel) -> (status, why)`: the twin's (`TwinDriver`, tests) or the robot's (`real_nav.RealNavDriver`, on the
vendor GDK or its fake; `takes_place`: go_to also gets the Place, for the dock at a table). The specs are ToolSpecs in tools.py's own form (imported, not edited) for the session to offer.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from roplay.orchestrator.tools import Arg, ToolSpec
from roplay.runtime.navigation.places import PlaceMap, tidy
from roplay.storage.schemas import Receipt

NAV_TOOLS = ("go_to", "follow", "remember_place")
FIND_TOOL = "find"  # navigation 3: offered only with a Finder ($ROPLAY_NAV_FIND=1), so the default catalog is unchanged
NO_FIND_LINE = "I can't search for things here: I have no eyes for it in this session."
NO_FOLLOW_LINE = "I can't follow anyone yet: I have no way to keep track of you here."
KNOWN_LIST_MAX = 8  # places named back in a refusal: a spoken list longer than this is not heard (ours)


def nav_specs(places: PlaceMap, find: bool = False) -> Dict[str, ToolSpec]:
    """The specs to offer, the known places in go_to's description (an enum the model picks from, never coordinates).
    `find`: the find tool too (navigation 3: a Finder on this driver)."""
    known = ", ".join(places.names()) or "none yet"
    out = {
        "go_to": ToolSpec("go_to", f"Drive to a named place (known: {known}). It runs while you keep talking.",
                          (Arg("place", "place", "one of the known places, as said"),)),
        "follow": ToolSpec("follow", "Follow the person who asked, keeping a polite distance, until they say stop.", ()),
        "remember_place": ToolSpec("remember_place", "Remember where you stand now as a named place.",
                                   (Arg("name", "text", "the place's name, e.g. drink shelf"),)),
    }
    if find:
        out["find"] = ToolSpec(
            "find", "Find an object: from what you remember, by looking here and around, then at the places it was "
                    "last seen or usually is. It runs while you keep talking. If the person says where it is, call it "
                    "again with that place (it is remembered).",
            (Arg("object", "text", "what to find, e.g. soda can"),
             Arg("where", "text", f"a known place to look first if the person said one ({known}), else empty")))
    return out


@dataclass
class NavJob:
    name: str  # "go_to:drink shelf" / "follow"
    cancel: threading.Event
    thread: threading.Thread
    result: Optional[object] = None


class NavTools:
    """go_to / follow / remember_place as off-turn jobs on one driver; `stop(why)` from the barge-in."""

    def __init__(self, places: PlaceMap, driver, on_done: Callable[[str], None] = lambda line: None, finder=None):
        self.places, self.driver, self.on_done, self.finder = places, driver, on_done, finder
        self._job: Optional[NavJob] = None
        self._lock = threading.Lock()
        self.log: List[str] = []
        self.on_end: List[Callable[[str, object], None]] = []  # (name, result) after every job, still inside it
        #   (nav4: drive_posture crouches back here once the base arrived)

    # --- for the barge-in judge and the brain ------------------------------------------------------------------
    def job(self) -> Optional[str]:
        j = self._job
        return j.name if j is not None and j.thread.is_alive() else None

    def current(self) -> Optional[NavJob]:
        """The newest job, running or ended (its `result` once ended): the console link reads how it ended."""
        return self._job

    def stop(self, why: str) -> bool:
        """Stop the running base job now (the base brakes). True: there was one."""
        with self._lock:
            j = self._job
        if j is None or not j.thread.is_alive():
            return False
        self.log.append(f"stop {j.name}: {why}")
        j.cancel.set()
        return True

    def wait(self, timeout: Optional[float] = None) -> Optional[object]:
        j = self._job
        if j is not None:
            j.thread.join(timeout)
            return j.result
        return None

    # --- the tools ---------------------------------------------------------------------------------------------
    def call(self, name: str, args: Optional[Dict[str, str]] = None) -> Receipt:
        args = dict(args or {})
        if name == "go_to":
            return self.go_to(args.get("place", ""))
        if name == "follow":
            return self.follow()
        if name == "remember_place":
            return self.remember_place(args.get("name", ""))
        if name == FIND_TOOL:
            return self.find(args.get("object", ""), args.get("where", ""))
        return Receipt(tool=name, args=args, status="refused", say=f"I have no {name} tool.")

    def go_to(self, place: str) -> Receipt:
        p = self.places.resolve(place)
        if p is None:
            known = self.places.names()
            listed = ", ".join(known[:KNOWN_LIST_MAX]) + (" and more" if len(known) > KNOWN_LIST_MAX else "")
            return Receipt(tool="go_to", args={"place": place}, status="refused",
                           say=f"I don't know a place called {tidy(place) or place!r}. "
                               + (f"I know: {listed}." if known else "I don't know any places yet."))
        place_kw = {"place": p} if getattr(self.driver, "takes_place", False) else {}  # (real_nav: the dock's anchor)
        self._start(f"go_to:{p.name}", lambda cancel: self.driver.go_to(p.pose, cancel, **place_kw),
                    lambda r: f"I'm at the {p.name}." if r.status == "done" else f"I stopped on the way to the {p.name}: {r.why}.")
        return Receipt(tool="go_to", args={"place": place}, status="done", say=f"On my way to the {p.name}.",
                       data={"running": True, "pose": list(p.pose)})

    def follow(self) -> Receipt:
        can = getattr(self.driver, "can_follow", None)
        if callable(can) and not can():  # no person source on this driver: refused, never a fault said aloud
            return Receipt(tool="follow", status="refused", say=NO_FOLLOW_LINE)
        self._start("follow", lambda cancel: self.driver.follow(cancel),
                    lambda r: "" if r.status == "stopped" else r.why)
        return Receipt(tool="follow", status="done", say="Following you.", data={"running": True})

    def find(self, obj: str, where: str = "") -> Receipt:
        """find(object, where?): the Finder's escalation off the turn (navigation 3); its end is said ("The soda can is
        at the counter." / "I couldn't find it ... Where is it?")."""
        args = {"object": obj, "where": where}
        if self.finder is None:
            return Receipt(tool="find", args=args, status="refused", say=NO_FIND_LINE)
        word = tidy(obj)
        if not word:
            return Receipt(tool="find", args=args, status="refused", say="What should I look for?")
        place = (where or "").strip() or None
        if place and self.places.resolve(place) is None:
            place = None  # a place it doesn't know: searched without it (the end line names what it tried)
        self._start(f"find:{word}", lambda cancel: self.finder.find(word, place, cancel), lambda r: r.say)
        return Receipt(tool="find", args=args, status="done", say=f"Let me look for the {word}.",
                       data={"running": True})

    def remember_place(self, name: str) -> Receipt:
        if self.job():
            return Receipt(tool="remember_place", args={"name": name}, status="refused",
                           say="I'm still moving; ask me again once I've stopped.")
        try:
            p = self.places.teach(name, self.driver.pose())
        except ValueError as e:
            said = str(e)  # (capitalised by its first letter only: .capitalize() would say "where i am")
            return Receipt(tool="remember_place", args={"name": name}, status="refused",
                           say=said[:1].upper() + said[1:].rstrip(".") + ".")
        return Receipt(tool="remember_place", args={"name": name}, status="done",
                       say=f"Got it: this is the {p.name}.", data={"pose": list(p.pose)})

    def _start(self, name: str, run: Callable[[threading.Event], object], line: Callable[[object], str]) -> None:
        self.stop(f"replaced by {name}")
        self.wait()
        cancel = threading.Event()
        job = NavJob(name, cancel, threading.Thread(target=lambda: None))  # placeholder until the thread below

        def body():
            try:
                job.result = run(cancel)
            except Exception as e:  # noqa: BLE001 -- the job's end is said, never raised into the voice loop
                job.result = _Failed("failed", f"a fault: {e}")
            self.log.append(f"{name}: {getattr(job.result, 'status', '?')} {getattr(job.result, 'why', '')}")
            said = line(job.result) if not cancel.is_set() else ""
            if said:
                self.on_done(said)
            for f in self.on_end:
                try:
                    f(name, job.result)
                except Exception as e:  # noqa: BLE001 -- said in the log, never raised into the voice loop
                    self.log.append(f"{name}: end hook: {type(e).__name__}: {e}")

        job.thread = threading.Thread(target=body, name=f"nav {name}", daemon=True)
        with self._lock:
            self._job = job
        job.thread.start()


@dataclass
class _Failed:
    status: str
    why: str


class TwinDriver:
    """The twin's driver for NavTools: the kinematic base on a venue, in real time scaled by `speedup` (tests run it
    fast) so a stop word lands mid-drive. Follow runs against a scripted walker."""

    def __init__(self, base, venue, walker=None, speedup: float = 1.0):
        self.base, self.venue, self.walker, self.speedup = base, venue, walker, speedup
        # each cancel the drive loop took: {"seen": monotonic s when its tick read it, "v": m/s then,
        # "brake_s": twin s to a standstill from there} (the stop-latency bench reads these)
        self.stops: List[Dict[str, float]] = []

    def pose(self):
        return self.base.pose

    def can_follow(self) -> bool:
        """Follow needs a person to follow: the twin's scripted walker."""
        return self.walker is not None

    def _seen(self) -> None:
        v = abs(self.base.v)
        self.stops.append({"seen": time.monotonic(), "v": v, "brake_s": v / self.base.lim.brake})

    def _cancel(self, ev: threading.Event):
        def check():
            # one drive tick of wall time, woken at once by a stop (the robot: cancel_task / a zero twist sent from the
            # stop itself, not at the next poll)
            if ev.wait(0.05 / self.speedup):
                self._seen()
                return True
            return False
        return check

    def go_to(self, goal, ev: threading.Event):
        from roplay.runtime.navigation.twin_drive import go_to

        return go_to(self.base, self.venue, goal, cancel=self._cancel(ev))

    def follow(self, ev: threading.Event):
        from roplay.runtime.navigation.follow import LOST, LOST_LINE, STOPPED, FollowController
        from roplay.runtime.navigation.twin_drive import DT, sees

        ctl, t, head = FollowController(self.base.lim), 0.0, 0.0
        ctl.start(0.0, self.walker.at(0.0))
        while True:
            ev.wait(DT / self.speedup)  # one tick, woken at once by a stop
            if ev.is_set() and ctl.state != STOPPED:
                self._seen()
                ctl.stop("cancelled")
            p = self.walker.at(t)
            cmd = ctl.step(t, DT, self.base.pose, p if self.walker.visible(t) and sees(self.base.pose, head, p) else None)
            head = cmd.head_yaw
            self.base.step(DT, cmd.v, cmd.w)
            t += DT
            if cmd.state == LOST and abs(self.base.v) < 1e-6:
                return _Failed("failed", LOST_LINE)
            if ev.is_set() and abs(self.base.v) < 1e-6:
                return _Failed("stopped", "cancelled")
