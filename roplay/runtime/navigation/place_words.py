"""Language -> place (nav-simbench step 5): what the person said ("take me over to the assembly line", "the shelves",
"the table by the conveyor") -> one of the robot's places, through what it has seen and where (its landmark memory).

    r = resolve("go to the conveyor", places, landmarks, robot_xy)
    r.place      # the Place to drive to (None: ask / don't know)
    r.how        # name / synonym / fuzzy / memory / ...
    r.check      # True: drive there but look again before trusting it (a sighting not yet a place, or a guess)
    r.ask        # what to ask back when it can't choose ("Which table: the one by the shelf or the far one?")

Not wired into the nav lane (that stays `PlaceMap.resolve`): the bench (scripts/nav_simbench.py --lang) scores both on
the same paraphrases so the swap is the user's call.

**The steps** (each one only when the one before found nothing; never a guess between two):
1. the words tidied: the request around it dropped ("could you please go to", "take me to", "head over to"), articles;
2. a place's own name or alias (PlaceMap.resolve: "conveyor" -> "conveyor belt" already works there);
3. the landmark word through SYNONYMS (people's words for robot 1's things: "assembly line", "rack", "workbench");
4. FUZZY: a word close in spelling to a landmark word or synonym (an STT slip: "convair belt", "shelve");
5. several places of that kind: a qualifier picks one -- "near / next to / by the X" (nearest to landmark X),
   "nearest / closest" (to the robot), "far / other" (farthest), "left / right end", else ASK;
6. a kind seen but not accepted as a place (a landmark suggestion): its stand spot, `check` = True (the robot "roughly
   knows what one is": it goes, and looks again before saying it's there).
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from roplay.runtime.navigation.places import normalise

# people's words for the landmark kinds (robot 1's room + the house twin's): each maps to the detector's own word
SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "conveyor belt": ("conveyor", "conveyer", "conveyor line", "belt", "the belt", "assembly line", "production line",
                      "packing line", "line", "moving belt", "belt line", "transport belt", "conveyor table"),
    "shelf": ("shelves", "shelving", "shelving unit", "shelf unit", "rack", "racks", "wire rack", "wire shelf",
              "storage rack", "bookshelf", "bookcase", "storage shelf", "metal shelf", "stand"),
    "table": ("desk", "work table", "worktable", "workbench", "work bench", "bench", "dining table", "kitchen table",
              "worktop", "work surface", "tabletop"),
    "counter": ("countertop", "kitchen counter", "bar", "kitchen bench"),
    "bin": ("trash", "trash can", "garbage", "garbage can", "rubbish bin", "waste bin", "wastebasket", "dustbin",
            "recycling"),
    "door": ("doorway", "exit", "entrance", "way out"),
    "ping pong table": ("table tennis table", "ping-pong table", "pingpong table", "table tennis"),
}
FUZZY_MIN = 0.80  # difflib ratio for an STT slip (the voice stack's hear_items uses ~0.8 too)
_REQUEST = re.compile(
    r"^(?:(?:hey|ok|okay|robot|please|now|so|and|then)[, ]+)*"
    r"(?:(?:can|could|would|will) you(?: please)? |please |i want you to |i need you to |let'?s |you should )?"
    r"(?:go|drive|head|move|walk|roll|navigate|get|come|take me|bring me|lead me|guide me|park|go and stand|stand)"
    r"(?: (?:over|back|across|up|down|on over|yourself|right))*"
    r"(?: (?:to|towards?|toward|by|at|next to|in front of|beside|near|up to|over to|into))? ")
_TAIL = re.compile(r"(?: please| now| thanks| thank you| for me| again| over there| there| real quick)+$")
_QUAL_NEAR = re.compile(r"\b(?:near|next to|by|beside|close to|nearest to|closest to|at)\b (?:the )?(.+)$")
_ORD = {"nearest": "near", "closest": "near", "near": "near", "far": "far", "farthest": "far", "furthest": "far",
        "other": "far", "second": "far"}


@dataclass
class Resolution:
    place: object = None  # places.Place (or a suggestion's stand as a Place-like) / None
    label: Optional[str] = None  # the landmark kind understood
    how: str = "unknown"  # name / synonym / fuzzy / memory / unknown / ask
    check: bool = False
    ask: str = ""
    said: str = ""
    alternatives: List[str] = field(default_factory=list)


def strip_request(text: str) -> str:
    """'Could you please head over to the assembly line, thanks' -> 'assembly line'."""
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9' -]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(2):
        t = _REQUEST.sub("", t + " ").strip()
    t = _TAIL.sub("", t).strip()
    words = [w for w in t.split() if w not in ("the", "a", "an", "that", "this", "my", "our", "your")]
    return " ".join(words)


def _vocab() -> List[Tuple[str, str]]:
    out = []
    for lab, syns in SYNONYMS.items():
        out.append((lab, lab))
        out += [(normalise(s), lab) for s in syns]
    return out


VOCAB = _vocab()


def kind_of(words: str) -> Tuple[Optional[str], str]:
    """The landmark kind these words name: (label, how) -- exact word / synonym (the longest that fits, as a phrase
    inside the words), else fuzzy, else (None, 'unknown')."""
    w = normalise(words)
    if not w:
        return None, "unknown"
    toks = w.split()
    best = None
    for phrase, lab in VOCAB:
        p = phrase.split()
        for i in range(len(toks) - len(p) + 1):
            if toks[i:i + len(p)] == p and (best is None or len(p) > best[0]):
                best = (len(p), lab, "name" if phrase == lab else "synonym")
    if best:
        return best[1], best[2]
    # fuzzy: each window of 1-3 words against every phrase
    cand = None
    for n in (3, 2, 1):
        for i in range(len(toks) - n + 1):
            win = " ".join(toks[i:i + n])
            for phrase, lab in VOCAB:
                r = difflib.SequenceMatcher(None, win, phrase).ratio()
                if r >= FUZZY_MIN and (cand is None or r > cand[0]):
                    cand = (r, lab)
    if cand:
        return cand[1], "fuzzy"
    return None, "unknown"


def _label_of_place(p) -> str:
    """The landmark kind a place is of: its anchor's label, else its name less a spot / number ('table 2 left end')."""
    an = getattr(p, "anchor", None) or {}
    lab = an.get("label") if isinstance(an, dict) else None
    if lab:
        return lab
    nm = normalise(p.name)
    nm = re.sub(r"\b(left end|right end|far side|edge)\b", "", nm)
    nm = re.sub(r"\b\d+\b", "", nm)
    return " ".join(nm.split())


def _is_spot(p) -> bool:
    return bool(re.search(r"\b(left end|right end|far side)\b", normalise(p.name)))


EVIDENCE_RATIO = 2.0  # one place of a kind chosen over the others when its looks' evidence is at least this many times


def _evidence(place, landmarks: Sequence[Dict]) -> float:
    """hits x hit ratio of the landmark the place was accepted from (matched by name, else by stand pose)."""
    for o in landmarks:
        same = normalise(o.get("name") or "") == normalise(place.name)
        if not same and o.get("stand") is not None:
            same = math.dist(tuple(o["stand"])[:2], place.pose[:2]) < 0.05
        if same:
            h, m = float(o.get("hits", 0)), float(o.get("misses", 0))
            return h * h / max(h + m, 1.0)
    return 0.0


def resolve(text: str, places, landmarks: Sequence[Dict] = (), robot_xy: Optional[Tuple[float, float]] = None
            ) -> Resolution:
    """The place `text` names (module doc). `places`: a PlaceMap; `landmarks`: LandmarkStore items (dicts with label,
    x, y, status, stand) -- the memory of what was seen where; `robot_xy`: where the robot is (map frame)."""
    said = strip_request(text)
    res = Resolution(said=said)
    if not said:
        return res
    # 2. a place's own name / alias, the whole phrase (PlaceMap's own rule) -- unless other places are of the same kind
    #    ("table" and "table 2": the first accepted may be a consistent mislabel, a sofa called a table): then the
    #    qualifiers / the evidence below choose
    p = places.resolve(said)
    if p is not None:
        lab0 = _label_of_place(p)
        sib = [q for q in places.places.values() if _label_of_place(q) == lab0 and not _is_spot(q)]
        if len(sib) <= 1 or _is_spot(p) or normalise(said) != lab0:
            res.place, res.label, res.how = p, lab0, "name"
            return res
    head, qual_ref = said, None
    m = _QUAL_NEAR.search(said)
    if m and m.start() > 0:  # "table by the conveyor": the head before, the reference after
        head, qual_ref = said[:m.start()].strip(), m.group(1).strip()
    order = next((_ORD[t] for t in head.split() if t in _ORD), None)
    end = "left end" if "left" in head.split() else "right end" if "right" in head.split() else None
    lab, how = kind_of(head)
    if lab is None:
        res.how = "unknown"
        return res
    res.label, res.how = lab, how
    cands = [q for q in places.places.values() if _label_of_place(q) == lab and not _is_spot(q)]
    if end:
        spots = [q for q in places.places.values() if _label_of_place(q) == lab and normalise(q.name).endswith(end)]
        if len(spots) == 1:
            res.place = spots[0]
            return res
    if len(cands) == 1:
        res.place = cands[0]
        return res
    if len(cands) > 1:
        ref_xy = None
        if qual_ref:
            rl, _ = kind_of(qual_ref)
            refs = [q for q in places.places.values() if rl and _label_of_place(q) == rl and not _is_spot(q)]
            refs += [{"x": o["x"], "y": o["y"]} for o in landmarks if rl and o.get("label") == rl] if not refs else []
            if refs:
                r0 = refs[0]
                ref_xy = (r0.pose[0], r0.pose[1]) if hasattr(r0, "pose") else (r0["x"], r0["y"])
        if ref_xy is None and order and robot_xy is not None:
            ref_xy = robot_xy
        if ref_xy is not None:
            ds = sorted(cands, key=lambda q: math.dist(q.pose[:2], ref_xy))
            res.place = ds[-1] if (order == "far" and not qual_ref) else ds[0]
            return res
        # the evidence (the landmark memory): the one the looks saw far more consistently (hits, hit ratio) -- a
        # detector's consistent mislabel is seen in few of the looks that should have seen it
        ev = sorted(((_evidence(q, landmarks), q) for q in cands), key=lambda e: -e[0])
        if ev and ev[0][0] > 0 and ev[0][0] >= EVIDENCE_RATIO * max(ev[1][0], 1e-9):
            res.place, res.how, res.check = ev[0][1], "evidence", True
            return res
        res.how, res.alternatives = "ask", sorted(q.name for q in cands)
        res.ask = f"Which {lab}: " + " or ".join(f"the {n}" for n in res.alternatives) + "?"
        return res
    # 6. seen, not a place yet: its suggestion's stand spot, to be checked on arrival
    seen = [o for o in landmarks if o.get("label") == lab and o.get("status") != "rejected" and o.get("stand")]
    if seen:
        if robot_xy is not None:
            seen.sort(key=lambda o: math.dist((o["x"], o["y"]), robot_xy))
        o = seen[0]
        from roplay.runtime.navigation.places import Place

        res.place = Place(o.get("name") or lab, tuple(o["stand"]), "suggested")
        res.how, res.check = "memory", True
        return res
    res.how = "unseen"
    return res


__all__ = ["Resolution", "SYNONYMS", "kind_of", "resolve", "strip_request"]
