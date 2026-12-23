"""Grip ranking from the real robot's own grip outcomes (roplay.motion.grip_log, source 'robot').

    prior = RealGripPrior.load()                    # /data/roplay/a3/grips.jsonl; None if there is none yet
    prior.weight("r:side25@f1^12~", "cube", shape="box")   # x score: > 1 held here before, < 1 slipped / missed

Robot day 12-05: at one spot the cube was held from the top (r:topa) and an hour later, a few cm away,
the planner ranked a 25-deg side grip first; the twin passed it, the real fingers stalled 3 mm into the
71 mm cube and it slipped out at the lift. The reach maps rate reach comfort only; this is what the real
fingers did.

- Families are compared by their geometry, not their per-look names: a box's face label (`@f1`) and
  the top grip's letter (`topa`) depend on which way the eyes happened to read the box's yaw, so
  `side25@f1^12~` and `side25@f3^14` are the same family `side25^10` (tilt, height band); `topa`/`topb~` are `top`.
  The 180-deg roll (`~`) is the same grip (symmetric fingers).
- Outcomes pool by the item's shape (box / cylinder): the grip's physics is about the shape, while the
  eyes' label for the same cube varies; with no shape given, by kind.
- Only attempts where the fingers closed count (held / missed / slipped; grip_log.GripLog._mine).
- Small-data guard: each family's held rate is shrunk toward the shape's overall rate with
  PSEUDO_TRIES pseudo-tries, and the multiplier is kept within [W_MIN, W_MAX]. One slip turns a family
  down (x0.6 to x0.8) but never off: reach, clearance and the rehearsal still decide, and a grip that
  is the only one that reaches is still tried. A family with no data is x1.0.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

PSEUDO_TRIES = 2.0  # prior strength: this many tries at the shape's overall held rate
W_MIN, W_MAX = 0.5, 1.5  # the multiplier on a grip's reach score stays in this band


def geo_family(name: str) -> str:
    """A grip's family by geometry: no arm prefix, no roll (~), no box face label (@f<k>), no top-grip
    letter; a raised side grip (^<mm> above the item's middle) keeps its 10 mm band: 'r:side25@f1^12~' -> 'side25^10',
    'r:side25@f1^7' -> 'side25', 'l:topb~' -> 'top',
    'r:side0@+35' -> 'side0@+35' (a round item's approach turn off the shoulder bearing is geometry)."""
    n = re.sub(r"^[a-z]:", "", name or "").replace("~", "")
    n = re.sub(r"@f\d", "", n)
    n = re.sub(r"^top[a-d]", "top", n)
    # the grasp height above the item's middle (^mm) in HEIGHT_BAND_MM bands (12-15: on cans and bottles side grips
    # 23-35 mm above the middle held 10/10 on the real robot, 0-17 mm 1/6: the height is part of what holds);
    # below one band: no tag (as a grip at the middle)
    n = re.sub(r"\^(\d+)", lambda m: _band(int(m.group(1))), n)
    # the grasp search's sampled grips ('side10@+50^23') to the planner's families, as the search asks by them
    # (grasp_search._legacy: tilts 0/25/50, turns 0/+-35/+-65). 12-15: the trials logged sampled names, the search
    # asked for rounded ones, so a side grip's real holds never counted (only the top grip's slips did)
    # the depth past the item's middle (dNN, grasp_search.SIDE_DEPTHS) is kept: 12-15 a d15 grip on the can closed on
    # a chord and slipped, and a name with it matched nothing here, so its outcomes never reached the search's asks
    m = re.fullmatch(r"side(\d+)(@[+-]\d+)?(\^\d+)?(d\d+)?", n)
    if m:
        tilt = min((0, 25, 50), key=lambda v: abs(v - int(m.group(1))))
        turn = ""
        if m.group(2):
            v = float(m.group(2)[1:])
            u = min((0, 35, -35, 65, -65), key=lambda w: abs(w - v))
            turn = "" if u == 0 else f"@{u:+d}"
        n = f"side{tilt}{turn}{m.group(3) or ''}{m.group(4) or ''}"
    return n


HEIGHT_BAND_MM = 10  # grasp heights pool in bands this wide (from the middle up)
HEIGHT_BANDS = 4  # the top band takes every height above (HEIGHT_BANDS x HEIGHT_BAND_MM)


def _band(mm: int) -> str:
    b = min(mm // HEIGHT_BAND_MM, HEIGHT_BANDS)
    return f"^{b * HEIGHT_BAND_MM}" if b else ""


class RealGripPrior:
    def __init__(self, records: Iterable[Dict]):
        self.records = [r for r in records if r.get("result") in ("held", "missed", "slipped") and r.get("grip")]
        self._cache: Dict[Tuple[str, str], Tuple[Dict[str, Tuple[int, int]], float]] = {}

    @classmethod
    def load(cls, path: Optional[Path] = None, source: str = "robot") -> Optional["RealGripPrior"]:
        """From the robot's grip log (default grip_log.robot_log_path()); None when there's no outcome in it."""
        from roplay.motion.grip_log import GripLog, robot_log_path

        p = Path(path) if path else robot_log_path()
        try:
            if not p.exists():
                return None
            log = GripLog(p, source=source)
        except OSError:
            return None
        prior = cls(log._mine())
        return prior if prior.records else None

    def stats(self, kind: Optional[str] = None, shape: Optional[str] = None) -> Tuple[Dict[str, Tuple[int, int]], float]:
        """(family -> (held, tries), the pool's smoothed overall held rate) for this shape (else kind)."""
        key = ("shape", shape) if shape else ("kind", kind or "")
        if key not in self._cache:
            pool = [r for r in self.records if (r.get("shape") == shape if shape else r.get("kind") == kind)]
            fam: Dict[str, list] = {}
            for r in pool:
                s = fam.setdefault(geo_family(r["grip"]), [0, 0])
                s[0] += r["result"] == "held"
                s[1] += 1
            held = sum(r["result"] == "held" for r in pool)
            self._cache[key] = ({k: (v[0], v[1]) for k, v in fam.items()}, (held + 1.0) / (len(pool) + 2.0))
        return self._cache[key]

    def weight(self, option_name: str, kind: str = "", shape: Optional[str] = None) -> float:
        """Multiplier on the grip's reach score: its family's smoothed held rate over the pool's (1.0 = no data)."""
        fam, p0 = self.stats(kind, shape)
        h, n = fam.get(geo_family(option_name), (0, 0))
        if n == 0:
            return 1.0
        rate = (h + PSEUDO_TRIES * p0) / (n + PSEUDO_TRIES)
        return float(min(W_MAX, max(W_MIN, rate / p0)))

    def table(self, kind: Optional[str] = None, shape: Optional[str] = None) -> str:
        fam, p0 = self.stats(kind, shape)
        rows = [f"{g:16s} {h}/{n}  x{self.weight(g, kind or '', shape):.2f}" for g, (h, n) in sorted(fam.items())]
        return "\n".join(rows + [f"(pool held rate {p0:.2f})"])


class ItemGripPrior:
    """This very item's own grasp outcomes (roplay.storage.item_memory, keyed by the item's memory id): what
    held it and what slipped, from every real pick of it. Same family geometry and small-data guard as
    RealGripPrior (shrunk toward the item's own overall rate with PSEUDO_TRIES, kept in [W_MIN, W_MAX]), so
    one slip of a family on this item turns that family down on the retry and next time, never off. It only
    speaks about its item: any other item (or none) gets x1.0."""

    def __init__(self, outcomes: Dict[str, Tuple[int, int]], item_kind: str = "", item_shape: Optional[str] = None,
                 memory_id: str = ""):
        fam: Dict[str, list] = {}
        for f, (h, n) in outcomes.items():
            s = fam.setdefault(geo_family(f), [0, 0])
            s[0] += int(h)
            s[1] += int(n)
        self.fam = {k: (v[0], v[1]) for k, v in fam.items() if v[1] > 0}
        held = sum(h for h, _ in self.fam.values())
        tries = sum(n for _, n in self.fam.values())
        self.p0 = (held + 1.0) / (tries + 2.0)
        self.kind, self.shape, self.memory_id = item_kind, item_shape, memory_id

    @classmethod
    def for_item(cls, memory, memory_id: Optional[str], kind: str = "", shape: Optional[str] = None
                 ) -> Optional["ItemGripPrior"]:
        """From an ItemMemory for one item; None when it has no grasp outcome yet."""
        if memory is None or not memory_id:
            return None
        out = memory.grip_outcomes(memory_id)
        return cls(out, kind, shape, memory_id) if any(n for _, n in out.values()) else None

    def _mine(self, kind: str, shape: Optional[str]) -> bool:
        return (not self.kind or kind == self.kind) and (self.shape is None or shape is None or shape == self.shape)

    def weight(self, option_name: str, kind: str = "", shape: Optional[str] = None) -> float:
        if not self._mine(kind, shape):
            return 1.0
        h, n = self.fam.get(geo_family(option_name), (0, 0))
        if n == 0:
            return 1.0
        rate = (h + PSEUDO_TRIES * self.p0) / (n + PSEUDO_TRIES)
        return float(min(W_MAX, max(W_MIN, rate / self.p0)))

    def table(self) -> str:
        rows = [f"{g:16s} {h}/{n}  x{self.weight(g, self.kind, self.shape):.2f}" for g, (h, n) in sorted(self.fam.items())]
        return "\n".join(rows + [f"(item {self.memory_id} held rate {self.p0:.2f})"])


class Priors:
    """Several priors at once (the AgiBot teleop tilt prior, the real robot's outcomes): the product."""

    def __init__(self, *priors):
        self.priors = [p for p in priors if p is not None]

    def weight(self, option_name: str, kind: str = "", shape: Optional[str] = None) -> float:
        w = 1.0
        for p in self.priors:
            w *= prior_weight(p, option_name, kind, shape)
        return w


def prior_weight(prior, option_name: str, kind: str, shape: Optional[str] = None) -> float:
    """prior.weight with the item's shape when it takes one (RealGripPrior, Priors), else without (GripPrior)."""
    if isinstance(prior, (RealGripPrior, Priors, ItemGripPrior)):
        return prior.weight(option_name, kind, shape=shape)
    return prior.weight(option_name, kind)


__all__ = ["RealGripPrior", "ItemGripPrior", "Priors", "geo_family", "prior_weight"]
