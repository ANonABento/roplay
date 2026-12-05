"""Task structure from glasses video: steps, takes, variants (Ray-Ban option 1).

The colour video gives the task's structure only: which items, which steps in which order, where things
go, timing, and which hand did what. It does not give the grasp (that comes from the twin search /
proposer and robot data). Several takes of one task are merged here:

- steps are matched across takes by (action, item, target), never by time;
- what holds in **every** take becomes an invariant (the items, "A before B" orders, where each item
  ends up, an item put on a target is placed there, not dropped, if every take did so);
- takes done the same *way* form one **variant** (same step order, same hand pattern, same place vs
  drop); the numbers that vary inside a variant (durations, pauses) become ranges;
- variants are never averaged; at run time `choose` orders the ones that fit the scene and skips ones
  that already failed, so the robot can switch way after a failure.

Two-handed mapping (`map_arms`): a person's hands onto the G2's two arms. Steps that overlap in time
with different hands must stay on different arms; an item stays on the arm that picked it until it is
put down; otherwise the arm on the item's side of the robot takes it (reach), mirroring the person if
that keeps concurrent steps apart.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

ACTIONS = ("pick", "place", "drop", "open", "close", "scoop", "pour", "press", "hold", "hand_over", "other")
PUTS = ("place", "drop")          # the two ways an item is put down
HANDS = ("left", "right", "both")


@dataclass
class Step:
    action: str
    item: str
    target: str = ""              # where it goes / what it acts on ("bin", "box", "shelf deck 2")
    hand: str = "right"
    start_s: float = 0.0
    end_s: float = 0.0

    @property
    def key(self) -> Tuple[str, str, str]:
        """The step's identity across takes; a put is one step whether placed or dropped."""
        return ("put" if self.action in PUTS else self.action, self.item, self.target)


@dataclass
class Take:
    steps: List[Step]
    name: str = ""
    success: bool = True
    persona: str = ""

    @classmethod
    def from_json(cls, d: Dict) -> "Take":
        return cls([Step(**{k: s[k] for k in ("action", "item", "target", "hand", "start_s", "end_s") if k in s})
                    for s in d["steps"]], d.get("name", ""), d.get("success", True), d.get("persona", ""))


def _norm(name: str) -> str:
    return " ".join(name.lower().replace("-", " ").split())


def _keys(take: Take) -> List[Tuple[str, str, str]]:
    return [s.key for s in take.steps]


def signature(take: Take) -> Tuple:
    """How the take was done: step order, the hand pattern, place vs drop. Hands are relative (which
    steps share a hand, which use both), so a mirrored take is the same way."""
    first: Dict[str, str] = {}
    pattern = []
    for s in take.steps:
        if s.hand == "both":
            pattern.append("both")
        else:
            first.setdefault(s.hand, "A" if not first else "B")
            pattern.append(first[s.hand])
    puts = tuple(s.action for s in take.steps if s.action in PUTS)
    return tuple(_keys(take)), tuple(pattern), puts


@dataclass
class Variant:
    signature: Tuple
    takes: List[str]
    steps: List[Step]                                    # the first take's steps (a template)
    ranges: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    personas: List[str] = field(default_factory=list)
    successes: int = 0

    @property
    def order(self) -> List[Tuple[str, str, str]]:
        return list(self.signature[0])

    def describe(self) -> str:
        hands = "".join(self.signature[1])
        return " -> ".join(f"{s.action} {s.item}" + (f" {s.target}" if s.target else "") for s in self.steps) + f"  [{hands}]"


@dataclass
class TaskModel:
    items: List[str]
    invariants: Dict[str, list]
    variants: List[Variant]
    n_takes: int
    skipped: List[str]                                   # failed takes (not merged)


def merge(takes: Sequence[Take], min_takes: int = 1) -> TaskModel:
    """Merge takes of one task: invariants from what holds in every successful take, one variant per
    distinct way, ranges from what varies inside a variant."""
    good = [t for t in takes if t.success and t.steps]
    for t in good:
        for s in t.steps:
            s.item, s.target = _norm(s.item), _norm(s.target)
    skipped = [t.name for t in takes if t not in good]
    if not good:
        return TaskModel([], {}, [], len(takes), skipped)
    items = sorted(set.intersection(*[{s.item for s in t.steps} for t in good]))
    # precedence: A before B in every take (first occurrence), for steps present in every take
    common = set.intersection(*[set(_keys(t)) for t in good])
    before = []
    for a in sorted(common):
        for b in sorted(common):
            if a != b and all(_keys(t).index(a) < _keys(t).index(b) for t in good):
                before.append([list(a), list(b)])
    # where each item ends up: target of its last put, if the same in every take
    ends = {}
    for it in items:
        last = {next((s.target for s in reversed(t.steps) if s.item == it and s.action in PUTS), None) for t in good}
        if len(last) == 1 and None not in last:
            ends[it] = last.pop()
    # place, not drop, wherever every take placed
    placed = sorted({k for k in common if k[0] == "put"
                     and all(s.action == "place" for t in good for s in t.steps if s.key == k)})
    inv = {"before": before, "ends_on": ends, "must_place": [list(k) for k in placed],
           "steps_in_every_take": [list(k) for k in sorted(common)]}
    groups: Dict[Tuple, List[Take]] = defaultdict(list)
    for t in good:
        groups[signature(t)].append(t)
    variants = []
    for sig, ts in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(ts) < min_takes:
            continue
        rng = {}
        for i, s in enumerate(ts[0].steps):
            d = [t.steps[i].end_s - t.steps[i].start_s for t in ts]
            rng[f"{i}:{s.action} {s.item}:duration_s"] = (round(min(d), 2), round(max(d), 2))
        tot = [t.steps[-1].end_s - t.steps[0].start_s for t in ts]
        rng["total_s"] = (round(min(tot), 2), round(max(tot), 2))
        variants.append(Variant(sig, [t.name for t in ts], ts[0].steps, rng,
                                sorted(Counter(t.persona for t in ts if t.persona)), len(ts)))
    return TaskModel(items, inv, variants, len(takes), skipped)


def satisfies(take: Take, inv: Dict[str, list]) -> List[str]:
    """Which invariants a (planned or executed) step sequence breaks; [] = all hold."""
    keys = [list(k) for k in _keys(take)]
    bad = []
    for k in inv.get("steps_in_every_take", []):
        if k not in keys:
            bad.append(f"missing step {k}")
    for a, b in inv.get("before", []):
        if a in keys and b in keys and keys.index(a) > keys.index(b):
            bad.append(f"{a} must come before {b}")
    for it, tgt in inv.get("ends_on", {}).items():
        last = next((s.target for s in reversed(take.steps) if _norm(s.item) == it and s.action in PUTS), None)
        if last != tgt:
            bad.append(f"{it} must end on {tgt}, ends on {last}")
    for k in inv.get("must_place", []):
        if any(list(s.key) == k and s.action == "drop" for s in take.steps):
            bad.append(f"{k} must be placed, not dropped")
    return bad


def _overlaps(steps: Sequence[Step]) -> List[Tuple[int, int]]:
    return [(i, j) for i in range(len(steps)) for j in range(i + 1, len(steps))
            if steps[i].hand != steps[j].hand and "both" not in (steps[i].hand, steps[j].hand)
            and steps[i].start_s < steps[j].end_s and steps[j].start_s < steps[i].end_s]


def map_arms(steps: Sequence[Step], item_side: Dict[str, str]) -> List[str]:
    """Robot arm per step ("left", "right", "both"). item_side: the side of the robot each item (or
    target) is on now. Person's 'both' stays both. An item keeps the arm that picked it until it is put
    down. Steps the person did at the same time with different hands keep different arms: the person's
    pattern is kept as is or mirrored, whichever puts more of those steps on their item's side."""
    side = {_norm(k): v for k, v in item_side.items()}
    conc = _overlaps(steps)
    tied = {i for p in conc for i in p}
    as_is = sum(side.get(_norm(steps[i].item)) == steps[i].hand for i in tied)
    mirror = {"left": "right", "right": "left", "both": "both"}
    flip = sum(side.get(_norm(steps[i].item)) == mirror[steps[i].hand] for i in tied) > as_is
    arms: List[str] = []
    holding: Dict[str, str] = {}
    for i, s in enumerate(steps):
        it = _norm(s.item)
        if s.hand == "both":
            arm = "both"
        elif i in tied:
            arm = mirror[s.hand] if flip else s.hand
        elif it in holding:
            arm = holding[it]
        else:
            arm = side.get(it) or side.get(_norm(s.target)) or (mirror[s.hand] if flip else s.hand)
        if s.action == "pick":
            holding[it] = arm
        elif s.action in PUTS or s.action == "hand_over":
            holding.pop(it, None)
        arms.append(arm)
    # an arm can't pick a second item while holding another one: move the pick to the free arm
    held: Dict[str, str] = {}
    for i, s in enumerate(steps):
        it = _norm(s.item)
        if s.action == "pick" and arms[i] in ("left", "right") and arms[i] in held.values():
            other = mirror[arms[i]]
            if other not in held.values():
                arms[i] = other
                for j in range(i + 1, len(steps)):
                    if _norm(steps[j].item) == it and arms[j] != "both":
                        arms[j] = other
                        if steps[j].action in PUTS:
                            break
        if s.action == "pick":
            held[it] = arms[i]
        elif s.action in PUTS or s.action == "hand_over":
            held.pop(it, None)
    return arms


def choose(model: TaskModel, fits: Optional[Callable[[Variant], bool]] = None,
           failed: Iterable[Tuple] = ()) -> List[Variant]:
    """The variants to try in this scene, best first: drop ones that failed here already and ones the
    scene check (reach, rehearsal) rules out; then most takes first."""
    bad: Set[Tuple] = set(failed)
    out = [v for v in model.variants if v.signature not in bad and (fits is None or fits(v))]
    return sorted(out, key=lambda v: -v.successes)


def take_from_vlm(label: Dict, name: str = "") -> Take:
    """A take from the video model's task-structure label (scripts/vid2sim/vlm_label.py --task); unknown
    actions become "other", a missing hand "right" (the twin's default arm)."""
    steps = []
    for s in label.get("steps", []):
        a = str(s.get("action", "other")).lower()
        h = str(s.get("hand", "right")).lower()
        steps.append(Step(a if a in ACTIONS else "other", str(s.get("item", "")), str(s.get("target", "") or ""),
                          h if h in HANDS else "right", float(s.get("start_s", 0.0)), float(s.get("end_s", 0.0))))
    return Take(steps, name or ",".join(label.get("clips", [])), bool(label.get("success", True)))
