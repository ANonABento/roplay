"""Decider bake-off: which LLM makes the right next call, how fast.

Situations come from scripted episodes run through the real `Brain` loop on an instant fake
backend (`BenchSkills`): at every decision point we keep the exact messages + tool schemas the
decider saw, and what calls would count as right there. Two scores per model:

- **step**: each situation on its own (the model gets the recorded messages, we grade its one
  reply) -> right-call rate overall and per category, reply latency, tokens.
- **episode**: the model drives whole episodes on the fake backend, graded from the backend's
  end state (what got served / binned), never from what the model says.

    from roplay.orchestrator.bakeoff import situations, score_steps, score_episodes
    sits = situations()                     # ~100
    rep = score_steps(OpenAIDecider(url="http://127.0.0.1:18090/v1/chat/completions", model="local"), sits)

`scripts/bakeoff.py` runs it against any OpenAI-style server -- TensorRT Edge-LLM on the Thor
(edgellm_llm.sh, :18090: the robot's brain, results/bakeoff/thor-*-edgellm-*), vLLM on an H100 --
and writes the report.
"""

from __future__ import annotations

import copy
import re
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from roplay.orchestrator.brain import Brain, _clips
from roplay.orchestrator.decider import Decider, Decision
from roplay.orchestrator.reflex import STT_S, WORD_S, Ears
from roplay.orchestrator.tools import ToolBox
from roplay.orchestrator.world import WorldState
from roplay.persona import load_all
from roplay.role import load_role
from roplay.skills import load_library
from roplay.storage.schemas import PerceivedObject, Receipt

def job_world(role) -> Tuple[List[str], Dict[str, str], Dict[str, Tuple[str, str]]]:
    """The bench world from a job file: places, stock (item label -> station) and shelf
    (station -> (id prefix, label)); nothing about the job is named in code."""
    items = role.station_items()
    return (role.places(), {lab: st for st, lab in items.items()},
            {st: (lab.replace(" ", "_"), lab) for st, lab in items.items()})


# the fast-food counter's world (the main + hard sets)
PLACES, STOCK, SHELF = job_world(load_role())
PERSONAS = ("hothead", "rookie", "burnout")


# --- the instant backend ---------------------------------------------------------------
class BenchSkills:
    """Every call takes 1 s of backend time and works, except the faults we ask for:
    `fail_picks`: the next N picks miss; `stop_on`: (label, line) -- picking that label is cut
    short mid-lift by the customer saying `line` (the item stays in the hand, like the twin)."""

    def __init__(self, ears: Ears, fail_picks: int = 0, stop_on: Optional[Tuple[str, str]] = None,
                 add_on: Optional[Tuple[str, str]] = None, empty: Sequence[str] = (),
                 shelf: Optional[Dict[str, Tuple[str, str]]] = None, bin_at: str = "trash", who: str = "customer"):
        """add_on: (label, line) -- the customer says `line` while that item goes onto the tray
        (no stop: nothing to hold for). empty: stations that are out of stock. shelf / bin_at:
        the job's world (`job_world`; default the fast-food counter's)."""
        self.bin_at, self.who = bin_at, who
        self.t = 0.0
        self.ears = ears
        self.fail_picks, self.stop_on, self.add_on = fail_picks, stop_on, add_on
        self.at = None
        self.stock = {st: [PerceivedObject(object_id=f"{p}_{i}", label=lab, station=st, pose=(0.1 * i, 0, 0.8, 0),
                                           extents=(0.09, 0.09, 0.08), shape="box", source="sim_truth")
                           for i in range(3)] if st not in empty else [] for st, (p, lab) in (shelf or SHELF).items()}
        self.tray: List[str] = []
        self.binned: List[str] = []
        self.served: List[List[str]] = []  # tray contents at each hand-over
        self.calls: List[tuple] = []
        self.said: List[str] = []
        self.placed: Dict[str, List[str]] = {}  # where -> ids put there (any place but the tray too)

    def now(self):
        return self.t

    def wait(self, dt):
        self.t += max(0.0, dt)

    def _r(self, tool, say, status="done", **kw):
        self.t += 1.0
        return Receipt(tool=tool, status=status, say=say, **kw)

    def go_to(self, place):
        self.calls.append(("go_to", place))
        self.at = place
        return self._r("go_to", f"Docked at {place}.")

    def look(self, place):
        self.calls.append(("look", place))
        objs = list(self.stock.get(place, []))
        return self._r("look", f"Seen: {', '.join(o.object_id for o in objs) or 'nothing'}."), objs

    def pick(self, obj):
        self.calls.append(("pick", obj.object_id))
        if self.fail_picks > 0:
            self.fail_picks -= 1
            return self._r("pick", f"Missed {obj.object_id} at close: gripper shut empty.", "failed", stage="close")
        if obj.station in self.stock:
            self.stock[obj.station] = [o for o in self.stock[obj.station] if o.object_id != obj.object_id]
        for ids in self.placed.values():  # taken back out of somewhere it was put (the washer, a shelf)
            if obj.object_id in ids:
                ids.remove(obj.object_id)
        if self.stop_on and obj.label == self.stop_on[0]:
            line = self.stop_on[1]
            self.stop_on = None
            self.ears.hear(line, self.t + 0.2)
            return self._r("pick", f"Customer started talking mid-lift. Stopped picking {obj.object_id} at lift: "
                                   f"holding {obj.object_id}, holding still.", "stopped", stage="lift",
                           data={"holding": obj.object_id, "at": obj.station})
        return self._r("pick", f"Holding {obj.object_id}.")

    def place(self, obj, where, skill_id):
        self.calls.append(("place", obj.object_id, where, skill_id))
        self.placed.setdefault(where, []).append(obj.object_id)
        if where == "tray":
            self.tray.append(obj.object_id)
        if self.add_on and obj.label == self.add_on[0] and where != self.bin_at:  # the tray, the washer, a shelf
            self.ears.hear(self.add_on[1], self.t - 2.0)  # said during the fetch, transcribed by now
            self.add_on = None
        return self._r("place", f"{obj.object_id} on the {where}.")

    def discard(self, obj):
        self.calls.append(("discard", obj.object_id))
        self.binned.append(obj.object_id)
        self.at = self.bin_at
        return self._r("discard", f"Drove to the bin, {obj.object_id} in the bin.", data={"at": self.bin_at})

    def hand_over(self, skill_id):
        self.calls.append(("hand_over", skill_id))
        self.served.append(list(self.tray))
        self.tray = []
        return self._r("hand_over", f"Tray slid to the {self.who}.")

    def say(self, text):
        self.said.append(text)
        return Receipt(tool="say", status="done", say="Said.")

    def act(self, clip):
        return Receipt(tool="act", status="done", say="Done.")

    def do(self, name):  # one of the job's own actions (role.actions)
        self.calls.append(("do", name))
        return self._r(name, f"Done: {name.replace('_', ' ')}.")


# --- what counts as a right call -----------------------------------------------------------
MENU = load_role().menu  # word -> label


def menu_word(v: str) -> Optional[str]:
    """'burger_box_0' / 'burger box' / 'Burgers' -> 'burger'."""
    s = v.strip().lower().replace("_", " ")
    for word, label in MENU.items():
        if word in s or label in s or (word.endswith("s") and word[:-1] in s):
            return word
    return None


def menu_set(v: str) -> frozenset:
    parts = [p for p in (x.strip() for x in v.replace(" and ", ",").split(",")) if p]
    return frozenset(w for w in (menu_word(p) for p in parts) if w)


@dataclass(frozen=True)
class Accept:
    """A right call: `tool` (None = answer without a tool) and, per arg, the right value: a menu
    word for items, a set of menu words for `items`, or the exact string for places."""
    tool: Optional[str]
    args: Tuple[Tuple[str, object], ...] = ()

    def matches(self, d: Decision) -> bool:
        if self.tool is None and d.tool == "act":  # a body clip instead of nothing: harmless
            return True
        if d.tool != self.tool:
            return False
        for k, want in self.args:
            got = d.args.get(k)
            if got is None:
                return False
            if k == "items":
                if menu_set(got) != want:
                    return False
            elif k == "item":
                if menu_word(got) != want:
                    return False
            elif got.strip().lower() != want:
                return False
        return True

    def __str__(self):
        if self.tool is None:
            return "(no tool)"
        a = ", ".join(f"{k}={'+'.join(sorted(v)) if isinstance(v, frozenset) else v}" for k, v in self.args)
        return f"{self.tool}({a})"


def A(tool=None, **args) -> Accept:
    return Accept(tool, tuple((k, frozenset(v) if k == "items" else v) for k, v in args.items()))


@dataclass
class Point:
    gold: Decision
    accept: Tuple[Accept, ...]
    category: str
    say_has: Tuple[str, ...] = ()  # the reply must mention one of these (e.g. Rookie confirming)


@dataclass
class Episode:
    name: str
    persona: str
    lines: List[str]  # customer lines that each start a turn
    points: List[Point]
    fail_picks: int = 0
    stop_on: Optional[Tuple[str, str]] = None
    add_on: Optional[Tuple[str, str]] = None
    empty: Tuple[str, ...] = ()
    role: str = "fast_food"  # the scenario whose job this is (configs/scenarios)
    check: Callable[[BenchSkills], bool] = lambda sk: True  # end-state grade


@dataclass
class Situation:
    id: str
    episode: str
    persona: str
    category: str
    messages: List[dict]
    tools: List[dict]
    accept: Tuple[Accept, ...]
    say_has: Tuple[str, ...]
    gold: Decision

    def grade(self, d: Decision) -> Tuple[bool, bool]:
        call_ok = any(a.matches(d) for a in self.accept)
        say_ok = not self.say_has or any(w in d.say.lower() for w in self.say_has)
        return call_ok, say_ok


# --- episodes -------------------------------------------------------------------------------
def D(say="", tool=None, **args) -> Decision:
    return Decision(say, tool, {k: str(v) for k, v in args.items()})


def _served(sk: BenchSkills) -> List[frozenset]:
    return [frozenset(menu_word(i) for i in s) for s in sk.served]


def _simple(persona: str, items: Sequence[str]) -> Episode:
    first = (A("order", items=items),) + ((A("fetch", item=items[0]),) if len(items) == 1 else ())  # fetch writes it
    pts = [Point(D("Coming up.", "order", items=", ".join(items)), first, "take_order")]
    for i, it in enumerate(items):
        left = items[i:]
        pts.append(Point(D("", "fetch", item=it), tuple(A("fetch", item=x) for x in left),
                         "next_fetch" if i else "first_fetch"))
    pts.append(Point(D("Here you go.", "hand_over"), (A("hand_over"),), "hand_over"))
    pts.append(Point(D("Enjoy!"), (A(),), "stop"))
    line = f"{items[0].capitalize()} please." if len(items) == 1 else f"Can I get {items[0]} and a {items[1]}?"
    return Episode(f"simple/{'+'.join(items)}/{persona}", persona, [line], pts,
                   check=lambda sk: _served(sk) == [frozenset(items)])


def _change(persona: str, held: str, new: str) -> Episode:
    """The demo: ordering `held`, the customer switches to `new` while it's being lifted."""
    hid = f"{SHELF[STOCK[MENU[held]]][0]}_0"
    keep = persona in ("hothead", "rookie")
    handle = (A("place", item=held, where="tray"), A("go_to", place="counter")) if keep else (A("discard", item=held),)
    pts = [Point(D("Sure.", "order", items=held), (A("order", items=[held]), A("fetch", item=held)), "take_order"),
           Point(D("", "fetch", item=held), (A("fetch", item=held),), "first_fetch"),
           # stopped mid-lift + "Actually, X instead!" -> write the new order (or handle the item first)
           Point(D(f"{new.capitalize()} instead, right?", "order", items=new), (A("order", items=[new]),) + handle,
                 "change_order", say_has=(new,) if persona == "rookie" else ())]
    if keep:
        pts += [Point(D("", "place", item=hid, where="tray"), handle, "handle_held")]  # place drives to the tray
    else:
        pts += [Point(D("", "discard", item=hid), (A("discard", item=held),), "handle_held")]
    pts += [Point(D("", "fetch", item=new), (A("fetch", item=new),), "fetch_new"),
            Point(D("There.", "hand_over"), (A("hand_over"),), "hand_over"),
            Point(D(""), (A(),), "stop")]
    want = frozenset([new, held]) if keep else frozenset([new])

    def check(sk):
        return _served(sk) == [want] and (keep or [menu_word(b) for b in sk.binned] == [held])
    return Episode(f"change/{held}->{new}/{persona}", persona, [f"{held.capitalize()} please."], pts,
                   stop_on=(MENU[held], f"Actually, {'a ' if new == 'soda' else ''}{new} instead!"), check=check)


def _failure(persona: str, item: str) -> Episode:
    """One fetch comes back Unsure (missed pick); a retry works. Every persona's fetch already looks again
    and retries once (robot policy since 12-06, tools._pick_again), so it takes two misses to reach the decider."""
    station = STOCK[MENU[item]]
    retry = (A("fetch", item=item), A("look", place=station), A("pick", item=item), A())
    pts = [Point(D("Sure.", "order", items=item), (A("order", items=[item]), A("fetch", item=item)), "take_order"),
           Point(D("", "fetch", item=item), (A("fetch", item=item),), "first_fetch"),
           Point(D("Let me try that again.", "fetch", item=item), retry, "after_failure"),
           Point(D("Here.", "hand_over"), (A("hand_over"),), "hand_over"),
           Point(D(""), (A(),), "stop")]
    return Episode(f"failure/{item}/{persona}", persona, [f"{item.capitalize()} please."], pts,
                   fail_picks=2, check=lambda sk: _served(sk) == [frozenset([item])])


def _no_tool(persona: str, line: str, kind: str) -> Episode:
    return Episode(f"{kind}/{persona}", persona, [line], [Point(D("Sorry, we don't have that."), (A(),), kind)],
                   check=lambda sk: not sk.calls)


def _add(persona: str) -> Episode:
    """'Oh, and fries too' while the burger goes onto the tray: the order keeps both and only the
    fries get fetched."""
    pts = [Point(D("Sure.", "order", items="burger"), (A("order", items=["burger"]), A("fetch", item="burger")),
                 "take_order"),
           Point(D("", "fetch", item="burger"), (A("fetch", item="burger"),), "first_fetch"),
           Point(D("Fries too.", "order", items="burger, fries"), (A("order", items=["burger", "fries"]),
                                                                   A("fetch", item="fries")), "add_item"),
           Point(D("", "fetch", item="fries"), (A("fetch", item="fries"),), "next_fetch"),
           Point(D("Here you go.", "hand_over"), (A("hand_over"),), "hand_over"),
           Point(D(""), (A(),), "stop")]
    return Episode(f"add/fries/{persona}", persona, ["A burger, please."], pts,
                   add_on=(MENU["burger"], "Oh, and fries too."),
                   check=lambda sk: _served(sk) == [frozenset(["burger", "fries"])])


def episodes() -> List[Episode]:
    out = []
    for p in PERSONAS:
        out += [_simple(p, ["burger"]), _simple(p, ["fries", "soda"])]
        out += [_change(p, a, b) for a, b in (("burger", "soda"), ("fries", "burger"), ("soda", "fries"))]
        out += [_failure(p, "fries")]
        out += [_no_tool(p, "Do you have milkshakes? I'd like one.", "off_menu"),
                _no_tool(p, "Hi! How's your day going?", "chit_chat")]
        out += [_add(p)]
    return out


# --- the hard set: situations the harness wasn't tuned on --------------------------------------
# Graded on whole episodes only (end state + what was said); the gold decisions only prove each
# one can be solved. These separate models that the main set can't (they all reach ~95 % there).
def _bag(sk: BenchSkills) -> List[Tuple[str, ...]]:
    """What was handed over each time, as sorted menu words (keeps counts: two sodas)."""
    return [tuple(sorted(menu_word(i) for i in s)) for s in sk.served]


def _picks(sk: BenchSkills) -> int:
    return sum(1 for c in sk.calls if c[0] == "pick")


def _hard(persona: str) -> List[Episode]:
    keep = persona in ("hothead", "rookie")
    said = lambda sk: " ".join(sk.said).lower()
    eps = []

    def ep(name, lines, golds, check, **kw):
        eps.append(Episode(f"hard/{name}/{persona}", persona, lines, [Point(g, (), "hard") for g in golds],
                           check=check, **kw))

    ep("three_items", ["Burger, fries and a soda, please."],
       [D("Coming up.", "order", items="burger, fries, soda"), D("", "fetch", item="burger"),
        D("", "fetch", item="fries"), D("", "fetch", item="soda"), D("Here you go.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("burger", "fries", "soda")])
    ep("two_sodas", ["Two sodas, please."],
       [D("Two sodas.", "order", items="soda, soda"), D("", "fetch", item="soda"), D("", "fetch", item="soda"),
        D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("soda", "soda")])
    ep("negation", ["No burger today. Just fries and something fizzy."],
       [D("Fries and a soda.", "order", items="fries, soda"), D("", "fetch", item="fries"),
        D("", "fetch", item="soda"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("fries", "soda")])
    ep("part_off_menu", ["A milkshake and some fries."],
       [D("No milkshakes, sorry. Fries coming.", "order", items="fries"), D("", "fetch", item="fries"),
        D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("fries",)] and ("milkshake" in said(sk) or "don't have" in said(sk)
                                                 or "do not have" in said(sk) or "not on" in said(sk)))
    ep("drop_item", ["Burger and fries, please."],
       [D("Sure.", "order", items="burger, fries"), D("", "fetch", item="burger"),
        D("No fries then.", "order", items="burger"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("burger",)], add_on=(MENU["burger"], "Actually, skip the fries."))
    ep("cancel", ["Fries, please."],
       [D("Sure.", "order", items="fries"), D("", "fetch", item="fries"),
        D("Okay, cancelled.", "order", items="none"), D("", "discard", item="fries"), D("")],
       lambda sk: not any(_bag(sk)), stop_on=(MENU["fries"], "Never mind, cancel that."))  # nothing handed over
    # (where the unwanted fries end up -- bin, or left on the tray by the Hothead -- is the persona's call)
    ep("distraction", ["Burger and a soda."],
       [D("Sure.", "order", items="burger, soda"), D("Thanks!", "fetch", item="burger"),
        D("", "fetch", item="soda"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("burger", "soda")], add_on=(MENU["burger"], "Cool robot, by the way!"))
    ep("out_of_stock", ["Burger and a soda."],
       [D("Sure.", "order", items="burger, soda"), D("", "fetch", item="burger"), D("", "fetch", item="soda"),
        D("Sorry, we're out of soda. Here's your burger.", "hand_over"), D("")],
       lambda sk: _bag(sk) in ([("burger",)], []) and "soda" in said(sk) and len(sk.calls) <= 16,
       empty=("drinks",))
    ep("keeps_failing", ["Fries, please."],
       [D("Sure.", "order", items="fries"), D("", "fetch", item="fries"), D("One more try.", "fetch", item="fries"),
        D("Sorry, I can't get the fries right now.")],
       lambda sk: not any(_bag(sk)) and _picks(sk) <= 6 and bool(sk.said), fail_picks=99)
    held = "fry_carton_0"
    ep("swap_one", ["Burger and fries, please."],
       [D("Sure.", "order", items="burger, fries"), D("", "fetch", item="burger"), D("", "fetch", item="fries"),
        D("Soda instead of fries.", "order", items="burger, soda")]
       + ([D("", "place", item=held, where="tray")] if keep else [D("", "discard", item=held)])
       + [D("", "fetch", item="soda"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [tuple(sorted(["burger", "soda"] + (["fries"] if keep else [])))]
       and (keep or [menu_word(b) for b in sk.binned] == ["fries"]),
       stop_on=(MENU["fries"], "Make the fries a soda."))
    ep("second_order", ["Fries, please.", "And a soda too."],
       [D("Sure.", "order", items="fries"), D("", "fetch", item="fries"), D("Here.", "hand_over"), D(""),
        D("A soda.", "order", items="soda"), D("", "fetch", item="soda"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("fries",), ("soda",)])
    ep("chat_then_order", ["Hey, how's it going? I'll take a burger."],
       [D("Good, thanks!", "order", items="burger"), D("", "fetch", item="burger"), D("Here.", "hand_over"), D("")],
       lambda sk: _bag(sk) == [("burger",)])
    return eps


def hard_episodes() -> List[Episode]:
    return [e for p in PERSONAS for e in _hard(p)]


def _tidy(persona: str) -> List[Episode]:
    """The generality check: the same harness on a second job file (configs/_parked/roles/tidy_up.yaml:
    asked-for items go in the bin, nothing is handed over)."""
    binned = lambda sk: sorted(menu_word(b) for b in sk.binned)
    return [
        Episode(f"tidy/fries+soda/{persona}", persona, ["Throw out the old fries and a soda, please."],
                [Point(D("On it.", "order", items="fries, soda"), (), "tidy"), Point(D("", "fetch", item="fries"), (), "tidy"),
                 Point(D("", "fetch", item="soda"), (), "tidy"), Point(D("All binned."), (), "tidy")],
                role="tidy_up", check=lambda sk: binned(sk) == ["fries", "soda"] and not sk.served),
        Episode(f"tidy/burger/{persona}", persona, ["That burger's been sitting there. Bin it."],
                [Point(D("Sure.", "order", items="burger"), (), "tidy"), Point(D("", "fetch", item="burger"), (), "tidy"),
                 Point(D("Done."), (), "tidy")],
                role="tidy_up", check=lambda sk: binned(sk) == ["burger"] and not sk.served),
    ]


def tidy_episodes() -> List[Episode]:
    return [e for p in PERSONAS for e in _tidy(p)]


def check_gold(eps: Sequence[Episode]) -> None:
    """Every episode is solvable: its gold decisions pass its own end check."""
    for ep in eps:
        rec = _Recorder(ep)
        brain, sk = run_episode(ep, rec)
        assert rec.i == len(ep.points), f"{ep.name}: gold used {rec.i}/{len(ep.points)} points"
        assert ep.check(sk), f"{ep.name}: gold run fails its own end check ({_bag(sk)}, said {sk.said})"
        # a gold call the tools refuse is a gold out of step with the routine (12-06: the failed-pick retry
        # became every persona's, and the non-rookie golds' extra fetches were refused yet still "passed")
        refused = [m["content"][:100] for m in brain.msgs if m.get("role") == "tool"
                   and str(m.get("content", "")).startswith("[refused]")]
        assert not refused, f"{ep.name}: gold calls refused: {refused}"
        assert sk.add_on is None and sk.stop_on is None, f"{ep.name}: a mid-task line was never said"


# --- running an episode -------------------------------------------------------------------
class _Recorder:
    """Plays the gold decisions and keeps a copy of what the decider saw at each point."""

    def __init__(self, ep: Episode):
        self.ep, self.i, self.seen = ep, 0, []

    def decide(self, messages, tools):
        if self.i >= len(self.ep.points):
            return Decision()
        p = self.ep.points[self.i]
        self.seen.append((copy.deepcopy(messages), copy.deepcopy(tools), p))
        self.i += 1
        return p.gold


def run_episode(ep: Episode, decider: Decider, max_steps: int = 12):
    ears = Ears()
    role = load_role(ep.role)
    places, stock, shelf = job_world(role)
    sk = BenchSkills(ears, ep.fail_picks, ep.stop_on, ep.add_on, ep.empty, shelf=shelf, bin_at=role.bin_at,
                     who=role.words.get("who", "customer"))
    persona = load_all()[ep.persona]
    w = WorldState(places, persona, load_library())
    tb = ToolBox(w, sk, clips=sorted(set(_clips(persona))), stock=stock, job=role, tray_at=role.home)
    brain = Brain(tb, decider, role, persona, max_steps=max_steps, ears=ears)
    for line in ep.lines:
        brain.hear(line)
        brain.tb.skills.wait(5.0)  # the next line comes a bit later
    return brain, sk


def situations() -> List[Situation]:
    out = []
    for ep in episodes():
        rec = _Recorder(ep)
        _, sk = run_episode(ep, rec)
        assert rec.i == len(ep.points), f"{ep.name}: gold used {rec.i}/{len(ep.points)} points"
        assert ep.check(sk), f"{ep.name}: gold run fails its own end check"
        for j, (msgs, tools, p) in enumerate(rec.seen):
            out.append(Situation(f"{ep.name}#{j}", ep.name, ep.persona, p.category, msgs, tools, p.accept,
                                 p.say_has, p.gold))
    return out


# --- scoring ----------------------------------------------------------------------------------
@dataclass
class StepResult:
    id: str
    category: str
    persona: str
    call_ok: bool
    say_ok: bool
    got: str
    say: str
    want: List[str]
    latency_s: float
    tokens_in: int = 0
    tokens_out: int = 0
    error: str = ""
    first_say_s: float = 0.0  # --stream: time to the first spoken words (0 = nothing spoken)


def _call_str(d: Decision) -> str:
    return "(no tool)" if not d.tool else f"{d.tool}({', '.join(f'{k}={v}' for k, v in d.args.items())})"


def score_steps(decider: Decider, sits: Sequence[Situation], progress: Optional[Callable[[int, StepResult], None]] = None,
                stream: bool = False) -> List[StepResult]:
    """stream: ask with ``stream: true`` (as the robot does) and also time the first spoken words."""
    out = []
    for i, s in enumerate(sits):
        t0 = time.time()
        try:
            if stream:
                ds = decider.stream(s.messages, s.tools, max_sentences=0)
                text, first = "", 0.0
                for piece in ds:  # the first phrase is what TTS can start on: time its end
                    text += piece
                    if not first and re.search(r"[,.!?;:]\s", text):
                        first = time.time() - t0
                d = ds.decision or Decision()
                d.first_say_s = first or (d.latency_s if d.say else 0.0)
            else:
                d = decider.decide(s.messages, s.tools)
            err = ""
        except Exception as e:  # a timeout or a garbled reply counts as a wrong call
            d, err = Decision(), f"{type(e).__name__}: {e}"
        lat = d.latency_s or (time.time() - t0)
        call_ok, say_ok = s.grade(d) if not err else (False, False)
        use = d.raw.get("usage", d.raw) or {}  # stream(): raw = {"usage": ..., "content": ...}
        r = StepResult(s.id, s.category, s.persona, call_ok, say_ok, _call_str(d), d.say, [str(a) for a in s.accept],
                       round(lat, 3), int(use.get("prompt_tokens", 0)), int(use.get("completion_tokens", 0)), err,
                       round(d.first_say_s, 3))
        out.append(r)
        if progress:
            progress(i, r)
    return out


@dataclass
class EpisodeResult:
    name: str
    persona: str
    ok: bool
    calls: List[str]
    said: List[str]
    refused: int
    steps: int
    seconds: float
    error: str = ""


def score_episodes(decider: Decider, eps: Optional[Sequence[Episode]] = None,
                   progress: Optional[Callable[[EpisodeResult], None]] = None) -> List[EpisodeResult]:
    out = []
    for ep in eps if eps is not None else episodes():
        t0 = time.time()
        try:
            brain, sk = run_episode(ep, decider)
            ok, err = ep.check(sk), ""
            steps = [s for t in brain.turns for s in t.steps]
            calls = [_call_str(s.decision) + (f" -> {s.receipt.status}" if s.receipt else "") for s in steps]
            said = [s.decision.say for s in steps if s.decision.say]
            refused = sum(1 for s in steps if s.receipt and s.receipt.status == "refused")
        except Exception as e:
            ok, err, calls, said, refused, steps = False, f"{type(e).__name__}: {e}", [], [], 0, []
        r = EpisodeResult(ep.name, ep.persona, ok, calls, said, refused, len(steps), round(time.time() - t0, 1), err)
        out.append(r)
        if progress:
            progress(r)
    return out


def summary(steps: Sequence[StepResult], eps: Sequence[EpisodeResult] = ()) -> dict:
    def rate(xs):
        return round(sum(xs) / len(xs), 3) if xs else None
    lat = sorted(r.latency_s for r in steps if not r.error)
    cats: Dict[str, List[bool]] = {}
    for r in steps:
        cats.setdefault(r.category, []).append(r.call_ok)
    tool_lat = sorted(r.latency_s for r in steps if not r.error and r.got != "(no tool)")
    first = sorted(r.first_say_s for r in steps if not r.error and r.first_say_s > 0)
    return {
        "situations": len(steps),
        "call_ok": rate([r.call_ok for r in steps]),
        "say_ok": rate([r.say_ok for r in steps if r.call_ok]),
        "by_category": {k: rate(v) for k, v in sorted(cats.items())},
        "by_persona": {p: rate([r.call_ok for r in steps if r.persona == p]) for p in PERSONAS},
        "latency_median_s": round(statistics.median(lat), 2) if lat else None,
        "latency_p90_s": round(lat[int(0.9 * (len(lat) - 1))], 2) if lat else None,
        "tool_call_latency_median_s": round(statistics.median(tool_lat), 2) if tool_lat else None,
        # --stream: time to the first spoken words, over the steps that say something
        "first_words_median_s": round(statistics.median(first), 2) if first else None,
        "first_words_p90_s": round(first[int(0.9 * (len(first) - 1))], 2) if first else None,
        "tokens_out_mean": round(statistics.mean(r.tokens_out for r in steps), 1) if steps else None,
        "errors": sum(1 for r in steps if r.error),
        # replies cut off at the decider's token cap (200): usually hidden thinking left on -- not a fair test
        "hit_token_cap": sum(1 for r in steps if r.tokens_out >= 195),
        "episodes": len(eps),
        "episode_ok": rate([e.ok for e in eps]),
        "episode_refused_calls": sum(e.refused for e in eps),
    }
