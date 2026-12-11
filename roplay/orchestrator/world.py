"""What the brain believes about the world: seen objects (with fading confidence), what's in the
hand, what's on the tray, the order, where the robot is. Updated only from receipts and
perception -- never from what the LLM says it did.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from roplay.skills.adapt import retrieve
from roplay.storage.schemas import MemoryState, PerceivedObject, PersonaProfile, SkillPackage


@dataclass
class Order:
    items: List[str] = field(default_factory=list)  # labels the customer asked for ("fries")
    changes: List[str] = field(default_factory=list)  # "burger -> soda"
    served: bool = False  # handed over since it was last written down


_FILLER = {"the", "a", "an", "of", "please", "some", "one"}


def named(oid: str, label: Optional[str]) -> str:
    """An item as the brain is shown it: its id, with its label when the id doesn't already say it.
    The eyes' ids say nothing ("obj_3"): shown bare, a re-look that found "the white cube" read to the
    brain as "obj_3" and it told the person it couldn't see a white cube (robot day 12-05)."""
    def norm(s: str) -> str:
        return " ".join("".join(c if c.isalnum() else " " for c in (s or "").lower()).split())

    lab = norm(label or "")
    return oid if not lab or f" {lab} " in f" {norm(oid)} " else f"{oid} ({label})"


def _words(text: str) -> set:
    return {w for w in text.replace("_", " ").lower().split() if w not in _FILLER}


def _name_score(words: set, label: str):
    """How well a spoken name matches a label: (exact, share of the name's words in the label,
    -words the label has beyond them), or None when they share no word."""
    lab = _words(label)
    common = words & lab
    if not common:
        return None
    return (lab == words, len(common) / max(1, len(words)), -len(lab - words))


class WorldState:
    def __init__(self, places: Sequence[str], persona: PersonaProfile, library: Mapping[str, SkillPackage]):
        self.places = list(places)
        self.persona = persona
        self.library = library
        self.memory = MemoryState()
        self.objects: Dict[str, PerceivedObject] = {}
        self.holding: Optional[str] = None
        self.on_tray: List[str] = []
        self.put_away: List[str] = []  # ids delivered where the job puts things (not the tray): done with
        self.at: Optional[str] = None
        self.order = Order()

    # --- perception -------------------------------------------------------------
    def see(self, objs: Sequence[PerceivedObject], now: float, place: Optional[str] = None) -> None:
        """A look at `place`: objects seen are refreshed; ones remembered there but not seen now
        are gone (taken, moved) and forgotten -- unless in the hand or on the tray."""
        seen = {o.object_id for o in objs}
        if place is not None:
            for oid, o in list(self.objects.items()):
                if o.station == place and oid not in seen and oid != self.holding and oid not in self.on_tray:
                    self.forget(oid)
        for o in objs:
            self.objects[o.object_id] = o
            self.memory.record_object(o.object_id, o.label, o.pose[:3], now, o.confidence)

    def forget(self, oid: str) -> None:
        self.objects.pop(oid, None)
        self.memory.forget_object(oid)

    def confidence(self, oid: str, now: float) -> float:
        e = self.memory.objects.get(oid)
        return 0.0 if e is None else e.current_confidence(now, self.persona.memory.half_life_s)

    def known(self, now: float) -> List[Tuple[str, PerceivedObject, float]]:
        """(id, object, confidence) for everything not in the hand / on the tray / put away where
        the job delivers (a towel in the washer is not where towels are kept), surest first."""
        out = [(oid, o, self.confidence(oid, now)) for oid, o in self.objects.items()
               if oid != self.holding and oid not in self.on_tray and oid not in self.put_away]
        return sorted(out, key=lambda t: -t[2])

    # --- names -> objects ----------------------------------------------------------
    def resolve(self, name: str, now: float) -> Tuple[Optional[PerceivedObject], str]:
        """An item id ("fry_carton_0") or a word for it ("fries"). Returns (object, "") or (None,
        why). Below the persona's forget threshold the robot isn't sure where it is anymore.

        A name is matched to labels by its words: the exact label first, then the label holding
        the most of the name's words, then the one with the fewest words beyond them ("coke" is
        the coke, not the diet coke; "sparkling water" is never the tonic water). Only when no
        label shares a word does the same pick skill count ("fries" -> "fry carton"). When the
        best two differ in label but match equally well ("water": sparkling or tonic?), it's
        ambiguous: (None, "ambiguous: ...") -- ask, don't guess."""
        if name in self.objects:
            cands = [self.objects[name]]
        else:
            words = _words(name)
            scored = []
            for _, o, _ in self.known(now):
                sc = _name_score(words, o.label)
                if sc is not None:
                    scored.append((sc, o))
            if scored:
                best = max(sc for sc, _ in scored)
                cands = [o for sc, o in scored if sc == best]
                labels = sorted({o.label for o in cands})
                if len(labels) > 1:
                    return None, (f"ambiguous: {name} could be the {' or the '.join(labels)}; "
                                  f"ask which one")
            else:  # no shared word: the same pick skill ("fries" and "fry carton" both retrieve pick_fry_carton)
                want = retrieve(self.library, name)
                cands = [o for _, o, _ in self.known(now)
                         if want and (theirs := retrieve(self.library, o.label)) and want.skill_id == theirs.skill_id]
        if not cands:
            return None, f"no {name} known"
        thr = self.persona.memory.forget_threshold
        sure = [o for o in cands if self.confidence(o.object_id, now) >= thr]
        if not sure:
            o = cands[0]
            return None, f"{o.object_id} last seen at {o.station}, not sure it's still there ({self.confidence(o.object_id, now):.1f}); look first"
        return max(sure, key=lambda o: self.confidence(o.object_id, now)), ""

    # --- the state block the decider reads each turn ---------------------------------
    def render(self, now: float) -> str:
        lines = []
        o = self.order
        lines.append("Order: " + (", ".join(o.items) if o.items else "none yet")
                     + (f" (changed: {'; '.join(o.changes)}, change #{len(o.changes)})" if o.changes else ""))
        held = named(self.holding, self.objects[self.holding].label) if self.holding in self.objects else self.holding
        lines.append(f"In hand: {held or 'nothing'}   On tray: {', '.join(self.on_tray) or 'nothing'}"
                     f"   At: {self.at or 'home'}")
        known = []
        for oid, ob, c in self.known(now):
            where = ob.station or "?"
            known.append(f"{named(oid, ob.label)} @ {where} ({c:.1f}{', not sure' if c < self.persona.memory.forget_threshold else ''})")
        lines.append("Known: " + (" · ".join(known) if known else "nothing seen yet"))
        return "\n".join(lines)
