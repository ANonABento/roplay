"""The voice tools for the base: go_to(place), follow(), remember_place(name), come_back(), find(object, where)
(navigation 3), pass_me(object) (nav4: find + the pick), stop (docs/research/navigation_plan_1212.md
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
from roplay.runtime.navigation.spoken import PLAIN, known_reason, plain
from roplay.storage.schemas import Receipt

NAV_TOOLS = ("go_to", "follow", "remember_place", "come_back")  # (come_back: nav4, "come back")
FIND_TOOL = "find"  # navigation 3: offered only with a Finder ($ROPLAY_NAV_FIND=1), so the default catalog is unchanged
PASS_TOOL = "pass_me"  # nav4: find + the pick's fetch / hand_over (find.pass_me); offered only with a Finder and a pick
NO_BACK_LINE = "I don't know where to come back to yet."
NO_FIND_LINE = "I can't search for things here: I have no eyes for it in this session."
NO_FOLLOW_LINE = "I can't follow anyone yet: I have no way to keep track of you here."
# a drive our watch (LiDAR / floor) or the vendor's guard held until it gave up: say what, then ask (user 12-15: "should
# I wait or go around?" -- the answer comes back as a normal turn: go_to again, or nothing)
BLOCKED_ASK = "Should I wait, or go around?"
# nav5: "go around" (the answer): the replanning core drives round what blocked the last trip, in our velocity mode, the
# blocker marked in its costmap. Offered only with $ROPLAY_NAV_REPLAN=1 and a driver that has go_around (real_nav)
AROUND_TOOL = "go_around"
NO_AROUND_LINE = "I'm not stuck on anything right now."
KNOWN_LIST_MAX = 8  # places named back in a refusal: a spoken list longer than this is not heard (ours)
# nav-goto2: go_to's words through place_words.resolve (synonyms, STT slips, "the table by the shelf", the landmark
# memory; asks "Which table: ...?" when two match) instead of PlaceMap.resolve. Off by default (the lane as before)
PLACE_WORDS_ENV = "ROPLAY_PLACE_WORDS"


def place_words_on(env=None) -> bool:
    import os

    return (os.environ if env is None else env).get(PLACE_WORDS_ENV, "1") != "0"  # 12-18 user: on by default; =0 for the old behaviour


def _landmarks_of(places: PlaceMap) -> List[dict]:
    """The landmark memory beside a saved PlaceMap (landmarks.json in the same map folder), else none."""
    path = getattr(places, "path", None)
    if path is None:
        return []
    try:
        from roplay.runtime.navigation.landmarks import LandmarkStore

        return list(LandmarkStore(places.map_id, path.parent.parent).items)
    except Exception:  # noqa: BLE001 -- no memory: the words and the places alone
        return []


def stopped_line(where: str, r, to: str = "to ") -> str:
    """A drive's end short of its goal, said: why; and when it was blocked, what's in the way and a question. A drive
    refused before the wheels turned is said as that (review nav4 dogfood: "I stopped on the way" after a refusal
    sounded as if it had driven). The reason is said in plain words (nav5: `spoken.plain`; the driver's technical why
    stays in the job log), except a block's, which names what was in the way before it asks (user 12-15)."""
    if getattr(r, "status", "") == "blocked":
        return f"I stopped on the way {to}{where}: {r.why}. {BLOCKED_ASK}"
    said = plain(r)
    if getattr(r, "status", "") == "refused":
        return f"I couldn't set off {to}{where}" + (f": {said}." if said else ".")
    return f"I stopped on the way {to}{where}" + (f": {said}." if said else ".")


def follow_line(r) -> str:
    """Follow's end, said (nothing for the person's own stop): its own plain lines as they are ("I lost you, so I'll
    wait here."), any other reason in plain words (nav5: a refused follow said real_nav's preflight why aloud)."""
    status, why = getattr(r, "status", ""), str(getattr(r, "why", "") or "")
    if status == "stopped" or (status == "done" and not why):
        return ""
    if why in PLAIN:
        return why
    said = plain(r)
    lead = "I can't follow you" if status == "refused" else "I stopped following"
    return f"{lead}: {said}." if said else f"{lead}."


def nav_specs(places: PlaceMap, find: bool = False, pick: bool = False, around: bool = False) -> Dict[str, ToolSpec]:
    """The specs to offer, the known places in go_to's description (an enum the model picks from, never coordinates).
    `find`: the find tool too (navigation 3: a Finder on this driver); `pick` (with find): pass_me too; `around`: go_around
    (nav5)."""
    known = ", ".join(places.names()) or "none yet"
    out = {
        "go_to": ToolSpec("go_to", f"Drive to a named place (known: {known}). It runs while you keep talking.",
                          (Arg("place", "place", "one of the known places, as said"),)),
        "follow": ToolSpec("follow", "Follow the person who asked, keeping a polite distance, until they say stop.", ()),
        "remember_place": ToolSpec("remember_place", "Remember where you stand now as a named place.",
                                   (Arg("name", "text", "the place's name, e.g. drink shelf"),)),
    }
    out["come_back"] = ToolSpec("come_back", "Drive back to where you set off from on your last trip (else home), e.g. "
                                             "when the person says come back.", ())
    if find:
        out["find"] = ToolSpec(
            "find", "Find an object: from what you remember, by looking here and around, then at the places it was "
                    "last seen or usually is. It runs while you keep talking. If the person says where it is, call it "
                    "again with that place (it is remembered).",
            (Arg("object", "text", "what to find, e.g. soda can"),
             Arg("where", "text", f"a known place to look first if the person said one ({known}), else anywhere")))
    #  (nav4: "anywhere", not empty: every arg is required, and a call written into the text with an empty one is
    #  dropped by the speech rule -- dialects.valid_args; "anywhere" is no known place, so the search goes everywhere)
    if around:
        out[AROUND_TOOL] = ToolSpec(
            AROUND_TOOL, "Drive around whatever blocked your last trip and carry on to where you were going (when you "
                         "asked 'Should I wait, or go around?' and the person said go around).", ())
    if find and pick:
        out[PASS_TOOL] = ToolSpec(
            PASS_TOOL, "Bring the person an object: find it, drive there, pick it up and hand it over. It runs while "
                       "you keep talking.", (Arg("object", "text", "what to bring, e.g. soda can"),))
    return out


def specs_for(tools) -> Dict[str, ToolSpec]:
    """nav_specs for a NavTools (find with its Finder, pass_me with a Finder and a pick)."""
    can = getattr(tools, "can_go_around", None)
    return nav_specs(tools.places, getattr(tools, "finder", None) is not None, getattr(tools, "pick", None) is not None,
                     bool(callable(can) and can()))


@dataclass
class NavJob:
    name: str  # "go_to:drink shelf" / "follow"
    cancel: threading.Event
    thread: threading.Thread
    result: Optional[object] = None


class NavTools:
    """go_to / follow / remember_place as off-turn jobs on one driver; `stop(why)` from the barge-in."""

    def __init__(self, places: PlaceMap, driver, on_done: Callable[[str], None] = lambda line: None, finder=None,
                 pick: Optional[Callable[[str, Dict[str, str]], Receipt]] = None):
        self.places, self.driver, self.on_done, self.finder = places, driver, on_done, finder
        self.pick = pick  # nav4: the pick's toolbox call (fetch / hand_over) for pass_me; None: pass_me not offered
        self.came_from: Optional[tuple] = None  # nav4: where the last trip set off from (come_back)
        self._job: Optional[NavJob] = None
        self._lock = threading.Lock()
        self.log: List[str] = []
        self.on_end: List[Callable[[str, object], None]] = []  # (name, result) after every job, still inside it
        #   (nav4: drive_posture crouches back here once the base arrived)
        self.blocked: Optional[Dict[str, object]] = None  # nav5: the last trip that ended blocked (go_around's goal)
        self._trip: Optional[Dict[str, object]] = None  # the running trip's goal (label, pose, place)
        # nav-goto2 ($ROPLAY_PLACE_WORDS=1): () -> the landmark memory's items for place_words (default: landmarks.json
        # beside the PlaceMap's file)
        self.landmarks: Callable[[], List[dict]] = lambda: _landmarks_of(self.places)
        if hasattr(driver, "on_say"):  # nav5: the replanning core's mid-drive lines (the ask) are said like an end line
            driver.on_say = lambda line: self.on_done(line)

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
        if name == "come_back":
            return self.come_back()
        if name == PASS_TOOL:
            return self.pass_me(args.get("object", ""))
        if name == AROUND_TOOL:
            return self.go_around()
        return Receipt(tool=name, args=args, status="refused", say=f"I have no {name} tool.")

    def _resolve_words(self, place: str):
        """place_words.resolve on what was said (ROPLAY_PLACE_WORDS=1): the Resolution (its place, or its ask)."""
        from roplay.runtime.navigation import place_words

        xy = None
        try:
            q = self.driver.pose()
            xy = (q[0], q[1]) if q is not None else None
        except Exception:  # noqa: BLE001 -- not localised: no "nearest"
            xy = None
        try:
            lms = self.landmarks() or []
        except Exception:  # noqa: BLE001
            lms = []
        return place_words.resolve(place, self.places, lms, xy)

    def go_to(self, place: str) -> Receipt:
        if place_words_on():
            r = self._resolve_words(place)
            if r.how == "ask" and r.ask:  # two places match: ask, never guess (the answer comes back as a go_to)
                return Receipt(tool="go_to", args={"place": place}, status="refused", say=r.ask,
                               data={"ask": True, "alternatives": list(r.alternatives)})
            p = r.place
        else:
            p = self.places.resolve(place)
        if p is None:
            known = self.places.names()
            listed = ", ".join(known[:KNOWN_LIST_MAX]) + (" and more" if len(known) > KNOWN_LIST_MAX else "")
            return Receipt(tool="go_to", args={"place": place}, status="refused",
                           say=f"I don't know a place called {tidy(place) or place!r}. "
                               + (f"I know: {listed}." if known else "I don't know any places yet."))
        place_kw = {"place": p} if getattr(self.driver, "takes_place", False) else {}  # (real_nav: the dock's anchor)
        self._trip = {"label": f"the {p.name}", "pose": tuple(p.pose), "place": p}
        self._start(f"go_to:{p.name}", lambda cancel: self.driver.go_to(p.pose, cancel, **place_kw),
                    lambda r: f"I'm at the {p.name}." if r.status == "done" else stopped_line(f"the {p.name}", r))
        return Receipt(tool="go_to", args={"place": place}, status="done", say=f"On my way to the {p.name}.",
                       data={"running": True, "pose": list(p.pose)})

    def follow(self) -> Receipt:
        can = getattr(self.driver, "can_follow", None)
        if callable(can) and not can():  # no person source on this driver: refused, never a fault said aloud
            return Receipt(tool="follow", status="refused", say=NO_FOLLOW_LINE)
        self._start("follow", lambda cancel: self.driver.follow(cancel), follow_line)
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
        # nav5: the word resolved and the memory read now (~0.1 ms): the receipt answers at once ("I saw a mug at the
        # counter; let me check there."), a word no look asks for is refused, a sighting seconds old is the answer
        plan = self.finder.plan(word, place) if hasattr(self.finder, "plan") else None
        if plan is not None and plan.refused:
            return Receipt(tool="find", args=args, status="refused", say=plan.say)
        if plan is not None and plan.trusted:
            return Receipt(tool="find", args=args, status="done", say=plan.say)
        self._start(f"find:{word}", lambda cancel: self.finder.find(word, place, cancel), lambda r: r.say)
        return Receipt(tool="find", args=args, status="done",
                       say=plan.say if plan is not None else f"Let me look for the {word}.", data={"running": True})

    def come_back(self) -> Receipt:
        """Back to where the last trip (go_to / follow / find / pass_me) set off from, else the place called home."""
        home = self.places.resolve("home")
        goal = self.came_from or (tuple(home.pose) if home is not None else None)
        if goal is None:
            return Receipt(tool="come_back", status="refused", say=NO_BACK_LINE)
        self._trip = {"label": "back", "pose": tuple(goal), "place": None}
        self._start("come_back", lambda cancel: self.driver.go_to(goal, cancel),
                    lambda r: "I'm back." if r.status == "done" else stopped_line("back", r, to=""), trip=False)
        return Receipt(tool="come_back", status="done", say="Coming back.", data={"running": True, "pose": list(goal)})

    def pass_me(self, obj: str) -> Receipt:
        """'Pass me the X': find it, go_to its place, then the pick's fetch and hand_over (find.pass_me); the end said
        plainly whichever step stopped it."""
        from roplay.runtime.navigation.find import pass_me

        args = {"object": obj}
        if self.finder is None or self.pick is None:
            return Receipt(tool=PASS_TOOL, args=args, status="refused",
                           say=NO_FIND_LINE if self.finder is None else "I can't pick things up in this session.")
        word = tidy(obj)
        if not word:
            return Receipt(tool=PASS_TOOL, args=args, status="refused", say="What should I bring you?")
        plan = self.finder.plan(word) if hasattr(self.finder, "plan") else None
        if plan is not None and plan.refused:  # nav5: a thing no look asks for: said now, no search
            return Receipt(tool=PASS_TOOL, args=args, status="refused", say=plan.say)

        def run(cancel: threading.Event):
            def call(name: str, a: Dict[str, str]):
                if name != "go_to":
                    return self.pick(name, a)
                p = self.places.resolve(a.get("place", ""))
                if p is None:
                    return _Failed("refused", f"no place {a.get('place')!r}", f"I don't know the {a.get('place')}")
                kw = {"place": p} if getattr(self.driver, "takes_place", False) else {}
                r = self.driver.go_to(p.pose, cancel, **kw)
                return _Failed("done" if r.status == "done" else r.status, r.why)
            return _PassResult(pass_me(self.finder, call, word, cancel))

        self._start(f"{PASS_TOOL}:{word}", run, lambda r: r.line(word))
        return Receipt(tool=PASS_TOOL, args=args, status="done", say=f"Let me get the {word}.", data={"running": True})

    def can_go_around(self) -> bool:
        """go_around is offered: $ROPLAY_NAV_REPLAN=1 and the driver can (real_nav)."""
        from roplay.runtime.navigation import replan

        return replan.enabled() and callable(getattr(self.driver, "go_around", None))

    def go_around(self) -> Receipt:
        """'Go around' (the answer to BLOCKED_ASK): the last blocked trip's goal again, by the replanning core with the
        blocker marked (nav5)."""
        if not self.can_go_around():
            return Receipt(tool=AROUND_TOOL, status="refused", say="I can't plan my own way around things here.")
        b = self.blocked
        if b is None:
            return Receipt(tool=AROUND_TOOL, status="refused", say=NO_AROUND_LINE)
        label, pose = str(b["label"]), tuple(b["pose"])  # type: ignore[arg-type]
        to = "" if label == "back" else "to "
        self._trip = dict(b)
        self._start(f"{AROUND_TOOL}:{label}",
                    lambda cancel: self.driver.go_around(pose, cancel, b.get("blocker"), b.get("place")),
                    lambda r: (f"I'm at {label}." if label != "back" else "I'm back.") if r.status == "done" else
                    (f"I couldn't get round it {to}{label}: {r.why}." if r.status == "blocked" else
                     stopped_line(label, r, to=to)), trip=False)
        return Receipt(tool=AROUND_TOOL, status="done", say="Going around.", data={"running": True, "pose": list(pose)})

    def remember_place(self, name: str) -> Receipt:
        if self.job():
            return Receipt(tool="remember_place", args={"name": name}, status="refused",
                           say="I'm still moving; ask me again once I've stopped.")
        try:
            p = self.places.teach(name, self.driver.pose())
        except ValueError as e:
            said = str(e)  # (capitalised by its first letter only: .capitalize() would say "where i am")
            if (got := known_reason(said)) is not None:  # a driver's reason (not localised): plain, detail logged
                self.log.append(f"remember_place refused: {said}")
                said = got
            return Receipt(tool="remember_place", args={"name": name}, status="refused",
                           say=said[:1].upper() + said[1:].rstrip(".") + ".")
        return Receipt(tool="remember_place", args={"name": name}, status="done",
                       say=f"Got it: this is the {p.name}.", data={"pose": list(p.pose)})

    def _start(self, name: str, run: Callable[[threading.Event], object], line: Callable[[object], str],
               trip: bool = True) -> None:
        goal_trip, self._trip = self._trip, None  # (this job's goal, kept with it: a replacing job sets its own)
        if trip and not self.job():  # a trip from standing still: where come_back returns to (not a replaced job's)
            try:
                self.came_from = tuple(self.driver.pose())
            except Exception:  # noqa: BLE001 -- not localised: come_back falls back to home
                self.came_from = None
        self.stop(f"replaced by {name}")
        self.wait()
        cancel = threading.Event()
        job = NavJob(name, cancel, threading.Thread(target=lambda: None))  # placeholder until the thread below

        def body():
            try:
                job.result = run(cancel)
            except Exception as e:  # noqa: BLE001 -- the job's end is said, never raised into the voice loop
                job.result = _Failed("failed", f"a fault: {type(e).__name__}: {e}")
            self.log.append(f"{name}: {getattr(job.result, 'status', '?')} {getattr(job.result, 'why', '')}")
            trip = goal_trip if name.split(":")[0] in ("go_to", "come_back", AROUND_TOOL) else None
            if trip is not None and getattr(job.result, "status", "") == "blocked":
                self.blocked = dict(trip, blocker=getattr(job.result, "blocker", None))  # (go_around's goal)
            elif trip is not None and getattr(job.result, "status", "") == "done":
                self.blocked = None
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
    said: str = ""  # the reason in plain words when it is ours, not a driver's (else spoken.plain)


@dataclass
class _PassResult:
    """pass_me's receipts (find's result first) as one job result, said plainly at the step that stopped it."""
    steps: List[object]

    @property
    def status(self) -> str:
        last = getattr(self.steps[-1], "status", "failed")
        if len(self.steps) == 1:
            return "failed" if last == "found" else last  # (found, but no place to drive to)
        return "done" if len(self.steps) == 4 and last == "done" else last

    @property
    def why(self) -> str:
        return getattr(self.steps[-1], "why", "") or getattr(self.steps[-1], "say", "")

    def line(self, word: str) -> str:
        f = self.steps[0]
        if getattr(f, "status", "") == "stopped":
            return ""
        if getattr(f, "status", "") != "found":
            return getattr(f, "say", "") or f"I couldn't find the {word}."
        if not getattr(f, "exact", True):  # only something like it (nav5): said and asked, never fetched unasked
            return f"{f.say} Should I bring that?"
        if len(self.steps) == 1:  # found, but nowhere it can drive to
            return f"{f.say} I can't get there from here."
        last, names = self.steps[-1], ["go_to", "fetch", "hand_over"]
        step = names[len(self.steps) - 2]
        if getattr(last, "status", "") == "done" and len(self.steps) == 4:
            return f"Here's the {word}."
        if getattr(last, "status", "") == "stopped":
            return ""
        # (a drive's end: its plain reason; the pick's receipts already say theirs in words)
        why = ((last.said or plain(last)) if isinstance(last, _Failed) else
               getattr(last, "say", "") or getattr(last, "status", "")).rstrip(".")
        doing = {"go_to": f"on the way to the {f.place}", "fetch": f"picking up the {word}",
                 "hand_over": f"handing you the {word}"}[step]
        return f"I found the {word} at the {f.place}, but I stopped {doing}: {why}."


class TwinDriver:
    """The twin's driver for NavTools: the kinematic base on a venue, in real time scaled by `speedup` (tests run it
    fast) so a stop word lands mid-drive. Follow runs against a scripted walker."""

    def __init__(self, base, venue, walker=None, speedup: float = 1.0, people=None):
        self.base, self.venue, self.walker, self.speedup = base, venue, walker, speedup
        self.people = people  # t -> [(x, y)] standing in the twin (go_to's pedestrian guard), None: nobody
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

        kw = {"people": self.people} if self.people is not None else {}
        return go_to(self.base, self.venue, goal, cancel=self._cancel(ev), **kw)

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
