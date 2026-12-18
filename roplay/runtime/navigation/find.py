"""find(object, where?) for the brain: one tool, the escalation inside (user 12-15: "if I said pass me the soda can it'll
know where it was last seen and go there to scan").

    finder = Finder(memory, places, goto, look, pose, ask=..., clock=...)
    r = finder.find("soda can")            # FindResult: found / not_found / stopped, where, how, the time it took

The steps, cheapest first; each ends the search the moment the thing is seen (a sighting in this search, lifted to the
map: `look()` returns the item sightings and they also go into the object memory):
1. **fresh memory**: seen recently (ObjectMemory.recall fresh): if it's near, one look toward it; if not, go to the
   place by it and look. A memory that turns out wrong decays (the look's miss) and the search goes on.
2. **look here**: one look ahead, the head pitched to table height (HERE_PITCH).
3. **look around**: the head to each side (SWEEP_YAWS); then the base turns round (TURN_ROUND) and looks again.
4. **the places it might be**: `where` first if given, then where memory last saw it (older sightings), then where it
   usually is (ObjectMemory.usually_at), then every other known place nearest first, up to MAX_PLACES: go to each
   (its stand pose) and look across it (PLACE_YAWS at PLACE_PITCH). Looks taken while driving (the landmark rig's)
   count too: a fresh sighting since the search began is gone to first.
5. **ask the person** (`ask(question) -> words or None`): the answer is remembered (`ObjectMemory.told`) and the place
   it names is gone to and looked at.
Nothing is ever said as found without a sighting in this search, except a memory younger than TRUST_S.

**The person's word** (nav5): before any of that, `find_words.ItemWords` turns it into the word the looks ask the
detector for ("coke" -> soda can, "the red mug" -> mug, "cup" -> something like it: a mug). A word no look asks for is
refused at once, said as such ("I don't know what a kettle looks like ..."): never a blind search. `plan()` is the same
resolution plus the memory, for the tool's immediate answer ("I saw a mug at the counter; let me check there.").

`goto(pose, cancel) -> status` drives (the grid route by velocity in the twin and exploration: explore.GridNav; the
vendor's go_to on the robot); `look(head_yaw, pitch) -> [Sighting]` is one head look (landmarks.LandmarkRig.look_now);
`turn(yaw, cancel)` turns the base on the spot. The tool runs off the turn like go_to (nav_tools).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from roplay.runtime.navigation.find_words import UNKNOWN, ItemWords, Match, a_or_an, say_list
from roplay.runtime.navigation.object_memory import ObjectMemory
from roplay.runtime.navigation.places import PlaceMap, Pose, normalise, tidy, wrap

NEAR_M = 2.5  # m: a remembered thing this near is looked at from here (the twin detector finds items to ~2.2-3.5 m)
TRUST_S = 30.0  # s: a sighting this young is trusted without looking again (a "where's my mug?" right after)
HERE_PITCH = 0.05  # head pitch for looks from where it stands (camera ~29 deg down: table tops 1-3 m away)
PLACE_PITCH = 0.28  # head pitch at a place's stand spot (~40 deg down: a table top from its edge 0.46 m away to 2 m)
SWEEP_YAWS = (0.6, -0.6)  # rad: look around (eyes/sweep.SIDE_YAWS)
PLACE_YAWS = (0.0, 0.5, -0.5)  # rad: across a place (a 2.7 m ping pong table from its long side)
TURN_ROUND = math.pi  # rad: the base's turn to look behind
LOOK_BACK_M = 0.30  # m further back than a place's stand spot to look from: a table's spot (places.STANDOFF 0.46 m from
#                    its face) is the dock's, closer than the vendor's own collision check lets the base drive to
#                    (fake_vendor.VENDOR_STOP); 0.76 m from the face the camera still sees the whole top (40 deg down)
SEARCH_LABELS = ("ping pong table", "table", "counter", "shelf", "conveyor belt")  # landmarks things sit on (not a bin,
#                                                                                   not a door)
NEAR_PLACE_M = 1.5  # m: a place's stand spot this near a remembered spot is "the place by it"
MAX_PLACES = 6  # places gone to before asking
SEEN_SAME_M = 0.4  # m: a found sighting this near a memory entry confirms it
SAY_ITEMS_MAX = 6  # detector item words named back when a word is unknown (a longer spoken list isn't heard: ours)


@dataclass
class FindResult:
    status: str  # found / not_found / stopped / refused
    label: str
    pose: Optional[Tuple[float, float, float]] = None  # map x, y, z of the thing
    place: Optional[str] = None  # the known place it is at / by
    how: str = ""  # memory / here / around / place:<name> / asked:<name> / trusted memory
    say: str = ""
    t: float = 0.0
    looks: int = 0
    steps: List[str] = field(default_factory=list)
    target: str = ""  # the detector word looked for (find_words: "mug" for "cup")
    exact: bool = True  # the target is the person's thing (False: only something like it, find_words.LIKE)


@dataclass
class FindPlan:
    """What find will look for and what it remembers, before it moves (`Finder.plan`: microseconds, on the turn)."""
    match: Match
    say: str  # the tool's immediate answer
    refused: bool = False  # nothing to look for (UNKNOWN): said, no search
    trusted: bool = False  # a sighting younger than TRUST_S: `say` is already the answer


class Finder:
    def __init__(self, memory: ObjectMemory, places: PlaceMap, goto: Callable[[Pose, threading.Event], str],
                 look: Callable[[float, float], Sequence], pose: Callable[[], Pose],
                 ask: Optional[Callable[[str], Optional[str]]] = None,
                 turn: Optional[Callable[[float, threading.Event], str]] = None,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = lambda s: None,
                 place_of: Optional[Callable[[float, float], Optional[str]]] = None,
                 can_stand: Optional[Callable[[Pose], bool]] = None,
                 label_of: Optional[Callable[[str], Optional[str]]] = None,
                 words: Optional[ItemWords] = None):
        self.memory, self.places, self.goto, self._look, self.pose = memory, places, goto, look, pose
        self.ask, self.turn, self.clock, self.log, self.place_of = ask, turn, clock, log, place_of
        self.can_stand = can_stand or (lambda p: True)  # a table's spot against a wall is never gone to
        self.label_of = label_of or (lambda name: None)  # place name -> its landmark's label (None: taught by a person)
        if words is None:  # the looks' default words (landmarks.LandmarkRig's)
            from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS

            words = ItemWords(lambda: LANDMARKS + ITEM_WORDS)
        self.words = words

    # --- the person's word -> what to look for (nav5) ------------------------------------------------------------------
    def plan(self, label: str, where: Optional[str] = None) -> FindPlan:
        """The word resolved and the memory read: the tool's immediate answer (no motion, no look; ~0.1 ms)."""
        word = tidy(label)
        m = self.words.resolve(word)
        self.log(f"[find] {word!r} -> {m.target!r} ({m.how}: {m.why})")
        if m.how == UNKNOWN:
            from roplay.runtime.navigation.detect import kind_of

            items = [w for w in self.words.known().values() if kind_of(w) == "item"][:SAY_ITEMS_MAX]
            return FindPlan(m, f"I don't know what the {word} looks like, so I can't search for it."
                               + (f" I can spot {say_list(items)}." if items else ""), refused=True)
        place = self.places.resolve(where) if where else None
        recs = [r for r in self.memory.recall(m.target, self.clock())
                if place is None or self._near_place(r.pose, place)]
        thing = f"the {word}" if m.exact else a_or_an(m.target)
        lead = "" if m.exact else f"I haven't seen {a_or_an(word)}, but "
        if recs:
            r = recs[0]
            at = r.place or self._place_near(r.pose)
            where_s = f"at the {at}" if at else "nearby"
            if r.fresh and r.age_s <= TRUST_S and m.exact:
                return FindPlan(m, f"The {word} is {where_s}.", trusted=True)
            if r.fresh:
                said = f"I saw {thing} {where_s}; let me check there."
                return FindPlan(m, (lead + said) if lead else said[:1].upper() + said[1:])
            if m.exact:
                return FindPlan(m, f"Let me look for the {word}; I last saw it {where_s}.")
            return FindPlan(m, f"{lead}I saw {thing} {where_s} a while ago; let me look.")
        if m.exact:
            return FindPlan(m, f"Let me look for the {word}.")
        return FindPlan(m, f"I don't know {a_or_an(word)} by sight; I'll look for {a_or_an(m.target)}.")

    # --- one search ----------------------------------------------------------------------------------------------------
    def find(self, label: str, where: Optional[str] = None, cancel: Optional[threading.Event] = None) -> FindResult:
        cancel = cancel or threading.Event()
        word = tidy(label)
        res = FindResult("not_found", word)
        t0 = self.clock()
        if not word:
            res.status, res.say = "refused", "What should I look for?"
            return res
        m = self.words.resolve(word)
        res.target, res.exact = m.target or "", m.exact
        if m.how == UNKNOWN:
            res.status, res.say = "refused", self.plan(word).say
            self.log(f"[find] {word}: refused, no look asks the detector for it ({m.why})")
            return res
        try:
            got = self._search(m.target, where, cancel, res, t0)
        except _Stopped:
            got = None
            res.status, res.say = "stopped", ""
        except ValueError as e:  # the driver has no pose ("I'm not sure where I am ..."): said plainly, never raised
            from roplay.runtime.navigation.spoken import reason

            got = None
            res.status, res.say = "refused", reason(str(e)) + "."
            self.log(f"[find] {word}: refused: {e}")
        res.t = self.clock() - t0
        if got is not None:
            res.status, res.pose = "found", got
            res.place = res.place or (self.place_of(got[0], got[1]) if self.place_of else None) or self._place_near(got)
            at = 'at the ' + res.place if res.place else 'here'
            res.say = (f"The {word} is {at}." if m.exact else
                       f"I didn't see {a_or_an(word)}, but there's {a_or_an(m.target)} {at}.")
        elif res.status == "not_found":
            # (nav5 dogfood: "I looked at the ... counter" when the drive there had found no route: only the places it
            # reached are said as looked at; the ones it couldn't get to are said as such)
            tried = [s.split(":", 1)[1] for s in res.steps if s.startswith("place:")]
            missed = [n for n in tried if any(s.startswith(f"({n}: ") for s in res.steps)]
            looked = [n for n in tried if n not in missed]
            what = f"the {word}" if m.exact else f"{a_or_an(word)} or {a_or_an(m.target)}"
            res.say = (f"I couldn't find {what}" + (f"; I looked at the {_and(looked)}" if looked else "")
                       + ((", and couldn't" if looked else "; I couldn't") + f" get to the {_and(missed)}" if missed else "")
                       + ".")
        self.log(f"[find] {word}: {res.status} {res.how} in {res.t:.0f} s, {res.looks} looks; {', '.join(res.steps)}")
        return res

    def _search(self, word: str, where: Optional[str], cancel: threading.Event, res: FindResult, t0: float):
        here = self.pose()
        place = self.places.resolve(where) if where else None
        # 1. fresh memory
        recs = self.memory.recall(word, self.clock())
        fresh = [r for r in recs if r.fresh and (place is None or self._near_place(r.pose, place))]
        for r in fresh[:1]:
            if r.age_s <= TRUST_S:
                res.how, res.place = "trusted memory", r.place
                res.steps.append("memory (trusted)")
                return r.pose
            res.steps.append("memory")
            if math.dist(here[:2], r.pose[:2]) <= NEAR_M:
                if (got := self._look_toward(word, r.pose, res, cancel)) is not None:
                    res.how = "memory"
                    return got
            else:
                spot = self._spot_near(r.pose)
                if spot is not None:
                    if (got := self._at(word, spot, f"memory:{spot[1]}", res, cancel)) is not None:
                        res.how = f"memory:{spot[1]}"
                        return got
        if place is None:
            # 2. look here
            res.steps.append("here")
            if (got := self._look_for(word, 0.0, HERE_PITCH, res, cancel)) is not None:
                res.how = "here"
                return got
            # 3. look around
            res.steps.append("around")
            for y in SWEEP_YAWS:
                if (got := self._look_for(word, y, HERE_PITCH, res, cancel)) is not None:
                    res.how = "around"
                    return got
            if self.turn is not None:
                p = self.pose()
                self._check(self.turn(wrap(p[2] + TURN_ROUND), cancel), cancel)
                for y in (0.0,) + tuple(SWEEP_YAWS):
                    if (got := self._look_for(word, y, HERE_PITCH, res, cancel)) is not None:
                        res.how = "around"
                        return got
        # 4. the places it might be
        tried: List[str] = []
        for name in self._candidates(word, place, t0):
            if len(tried) >= MAX_PLACES:
                break
            if (got := self._seen_since(word, t0)) is not None:  # seen on the way (the rig's looks while driving)
                res.how = "seen on the way"
                return got
            p = self.places.places.get(name)
            if p is None or name in tried:
                continue
            tried.append(name)
            if (got := self._at(word, (p.pose, name), f"place:{name}", res, cancel)) is not None:
                # (named by the place nearest what was seen, not the one looked from: nav4 twin, the booth's places
                # stand ~1 m apart and a look from one sees the next one's table)
                res.how, res.place = f"place:{name}", self._place_near(got) or name
                return got
        # 5. ask
        if self.ask is not None:
            res.steps.append("asked")
            said = self.ask(f"I can't find the {word}. Where is it?")
            p = self.places.resolve(said) if said else None
            if p is not None:
                self.memory.told(word, p.name, self.clock())
                # (gone to even if tried: the person may know a spot of it the look missed)
                if (got := self._at(word, (p.pose, p.name), f"asked:{p.name}", res, cancel)) is not None:
                    res.how, res.place = f"asked:{p.name}", p.name
                    return got
        return None

    # --- pieces --------------------------------------------------------------------------------------------------------
    def _check(self, status: str, cancel: threading.Event) -> None:
        if cancel.is_set() or status == "stopped":
            raise _Stopped()

    def _look_for(self, word: str, yaw: float, pitch: float, res: FindResult, cancel: threading.Event):
        if cancel.is_set():
            raise _Stopped()
        res.looks += 1
        hits = [s for s in self._look(yaw, pitch) if getattr(s, "label", None) == word]
        if not hits:
            return None
        best = max(hits, key=lambda s: s.score)
        return best.centre

    def _look_toward(self, word: str, xyz, res: FindResult, cancel: threading.Event):
        p = self.pose()
        yaw = wrap(math.atan2(xyz[1] - p[1], xyz[0] - p[0]) - p[2])
        if abs(yaw) > max(abs(y) for y in SWEEP_YAWS) and self.turn is not None:  # beyond the head: turn the base
            self._check(self.turn(wrap(p[2] + yaw), cancel), cancel)
            yaw = 0.0
        yaw = max(min(yaw, max(SWEEP_YAWS)), min(SWEEP_YAWS))
        return self._look_for(word, yaw, HERE_PITCH, res, cancel)

    def _at(self, word: str, spot: Tuple[Pose, str], step: str, res: FindResult, cancel: threading.Event):
        """Go to a stand pose and look across what is in front of it."""
        res.steps.append(step)
        x, y, th = spot[0]
        look_from = (x - LOOK_BACK_M * math.cos(th), y - LOOK_BACK_M * math.sin(th), th)
        if not self.can_stand(look_from):
            look_from = spot[0]
        try:
            st = self.goto(look_from, cancel)
        except Exception as e:  # noqa: BLE001 -- a drive that faults is a place not reached, never a crashed search
            st = f"failed ({type(e).__name__}: {e})"
        self._check(st, cancel)
        if st not in ("done", "replan"):
            res.steps.append(f"({spot[1]}: {st})")
            return None  # not there: looking from wherever it stopped would look at the wrong thing
        for y in PLACE_YAWS:
            if (got := self._look_for(word, y, PLACE_PITCH, res, cancel)) is not None:
                return got
        return None

    def _candidates(self, word: str, place, t0: float) -> List[str]:
        out: List[str] = []
        if place is not None:
            out.append(place.name)
        for r in self.memory.recall(word, self.clock()):
            sp = self._spot_near(r.pose)
            if sp is not None:
                out.append(sp[1])
        out += [p for p, _ in self.memory.usually_at(word) if p in self.places.places]
        here = self.pose()
        rest = sorted((p for p in self.places.places.values() if p.kind in ("table", "landmark", "taught", "station")
                       and (p.anchor is None or p.anchor.get("spot", "edge") == "edge")),
                      key=lambda p: math.dist(p.pose[:2], here[:2]))
        out += [p.name for p in rest]
        seen, uniq = set(), []
        for n in out:
            lab = self.label_of(n)
            if lab is not None and lab not in SEARCH_LABELS and n != (place.name if place is not None else None):
                continue  # a bin, a door: nothing is looked for on them (unless the person named it)
            if n not in seen:
                seen.add(n)
                uniq.append(n)
        return uniq

    def _seen_since(self, word: str, t0: float):
        for r in self.memory.recall(word, self.clock()):
            if self.clock() - r.age_s >= t0 and r.fresh:
                return r.pose
        return None

    def _spot_near(self, xyz) -> Optional[Tuple[Pose, str]]:
        """The stand spot of the known place nearest a map point (within NEAR_PLACE_M of its table or its pose)."""
        def key(p):  # (distance to its table / its pose, then its stand spot's distance)
            t = p.table()
            return (_dist_to_box(xyz[:2], t) if t is not None else math.dist(p.pose[:2], xyz[:2]),
                    math.dist(p.pose[:2], xyz[:2]))
        near = [p for p in self.places.places.values() if key(p)[0] <= NEAR_PLACE_M]
        if not near:
            return None
        p = min(near, key=key)
        if p.table() is not None:  # of that table's spots, the one nearest the thing
            sibs = [q for q in self.places.places.values() if q.anchor and q.table() and
                    math.dist((q.anchor["x"], q.anchor["y"]), (p.anchor["x"], p.anchor["y"])) < 1e-6]
            sibs = [q for q in sibs if self.can_stand(q.pose)] or sibs
            q = min(sibs, key=lambda q: math.dist(q.pose[:2], xyz[:2]))
            return q.pose, q.name
        return p.pose, p.name

    def _place_near(self, xyz) -> Optional[str]:
        sp = self._spot_near(xyz)
        if sp is None:
            return None
        p = self.places.places[sp[1]]
        if p.anchor and p.anchor.get("spot") not in (None, "edge"):
            base = next((q.name for q in self.places.places.values() if q.anchor and q.anchor.get("spot") == "edge"
                         and math.dist((q.anchor["x"], q.anchor["y"]), (p.anchor["x"], p.anchor["y"])) < 1e-6), None)
            return base or p.name
        return p.name

    def _near_place(self, xyz, place) -> bool:
        t = place.table()
        return (_dist_to_box(xyz[:2], t) if t is not None else math.dist(place.pose[:2], xyz[:2])) <= NEAR_PLACE_M


def driver_finder(driver, places: PlaceMap, rig, memory: ObjectMemory, clock: Callable[[], float] = time.time,
                  log: Callable[[str], None] = lambda s: None) -> Finder:
    """The robot's Finder on a real_nav driver (one wiring for the session's nav lane, nav_robot's `find` stage and the
    room-1 twin): drives by the driver's go_to (the stand-off arrival), turns by go_to to its own spot, looks through
    `rig.look_now` (landmarks.LandmarkRig on the head feed / the twin's camera), the rig's words."""
    def goto(pose, cancel):
        return driver.go_to(tuple(pose), cancel).status

    def turn(yaw, cancel):
        p = driver.pose()
        return driver.go_to((p[0], p[1], yaw), cancel).status
    return Finder(memory, places, goto, rig.look_now, driver.pose, ask=None, turn=turn, clock=clock, log=log,
                  words=ItemWords(lambda: rig.words))


def pass_me(finder: Finder, call: Callable[[str, Dict[str, str]], object], item: str,
            cancel: Optional[threading.Event] = None) -> List[object]:
    """'Pass me the X' in demo 2's flow: find it, then the table session's own tools -- go_to the place it is at (the
    toolbox resolves the place words to its station: n9_twin.place_words), fetch it (the pick already built), hand it
    over. `call(name, args)` -> Receipt (the toolbox's). Stops at the first step that isn't done; returns the receipts
    (the find's result first)."""
    r = finder.find(item, cancel=cancel)
    out: List[object] = [r]
    if r.status != "found" or not r.place or not r.exact:  # (only something like it: said, never fetched unasked)
        return out
    for name, args in (("go_to", {"place": r.place}), ("fetch", {"item": item}), ("hand_over", {})):
        rc = call(name, args)
        out.append(rc)
        if getattr(rc, "status", "done") != "done":
            break
    return out


class _Stopped(Exception):
    pass


def _dist_to_box(xy, t) -> float:
    c, s = math.cos(t.yaw), math.sin(t.yaw)
    dx, dy = xy[0] - t.x, xy[1] - t.y
    u, v = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(u) - t.depth / 2, 0.0), max(abs(v) - t.length / 2, 0.0))


def _and(names: Sequence[str]) -> str:
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


__all__ = ["FindPlan", "FindResult", "Finder", "pass_me"]
