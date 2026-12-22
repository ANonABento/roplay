"""What the grasp search hands back: the rehearsed grip as geometry, stage 1's report for a pick record, the
'move closer' answer and the proposal (moved from roplay/motion/grasp_search.py, which still offers every name).
This module never imports grasp_search.py."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from roplay.motion.grasp_search_common import CLOSER_STEPS


@dataclass
class RehearsedGrip:
    """The grip a rehearsal passed with, as geometry (base_link frame, relative to the item's centre): its three
    waypoints as fitted (pre-grasp, grasp, lift), approach and finger axes, and the finger fit's numbers. A real run
    asks for this instead of the grip's name (`only`): re-planning by name re-derives the grip from the real run's
    look, where a box's faces and top letters follow the eyes' yaw reading, so the "same" name could be another hand
    rotation (optimistic demo_table 4, 12-08: 'r:topb' rehearsed, re-planned 53 mm off the pre-grasp)."""

    name: str
    arm: str
    rel: List[List[float]]
    approach: List[float]
    finger: List[float]
    width: Optional[float] = None
    open_m: Optional[float] = None
    stall_m: Optional[float] = None
    back_m: float = 0.0
    side_m: Optional[float] = None
    width_std: Optional[float] = None
    # the arm joints the rehearsal's plan reached the pre-grasp with (its stance's seed): the real run solves from these,
    # so it lands on the rehearsed arm shape (robot 12-14: the ball's rehearsed grip, solved again from the parked arm,
    # came out another elbow 22 mm from something and the real run refused it, 3 tries in a row)
    seed: Optional[Dict[str, float]] = None

    def __str__(self) -> str:  # (said and logged as the grip's name)
        return self.name

    @classmethod
    def of(cls, opt, centre_base, seed: Optional[Mapping[str, float]] = None) -> Optional["RehearsedGrip"]:
        """From a planned GripOption (base_link waypoints) and the item's centre (base_link); None without axes."""
        a = opt.waypoints[1].approach if len(opt.waypoints) > 1 else None
        if a is None or opt.finger is None or opt.arm is None or len(opt.waypoints) != 3:
            return None
        c = np.asarray(centre_base, float)
        r6 = lambda v: [round(float(x), 6) for x in v]  # noqa: E731
        return cls(name=opt.name, arm=opt.arm, rel=[r6(np.asarray(w.pos, float) - c) for w in opt.waypoints],
                   approach=r6(a), finger=r6(opt.finger), width=opt.width, open_m=opt.open_m, stall_m=opt.stall_m,
                   back_m=float(opt.back_m or 0.0), side_m=opt.side_m, width_std=opt.width_std,
                   seed=None if not seed else {j: round(float(v), 6) for j, v in seed.items()})

    @classmethod
    def from_dict(cls, d: Mapping) -> Optional["RehearsedGrip"]:
        try:
            return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        except (TypeError, KeyError):
            return None

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def option(self, centre_base, cone_deg: float = 15.0):
        """The GripOption at the item's centre now (base_link): the rehearsed waypoints, fit and all."""
        from roplay.motion.stance import GripOption, Waypoint

        c = np.asarray(centre_base, float)
        a = np.asarray(self.approach, float)
        return GripOption(waypoints=[Waypoint(c + np.asarray(p, float), a.copy(), cone_deg) for p in self.rel],
                          name=self.name, arm=self.arm, finger=np.asarray(self.finger, float), width=self.width,
                          open_m=self.open_m, stall_m=self.stall_m, back_m=self.back_m, width_std=self.width_std,
                          side_m=self.side_m)


def only_name(only) -> Optional[str]:
    """The grip name `only` asks for (a name, or a RehearsedGrip's)."""
    return None if only is None else getattr(only, "name", only)


REPORT_LIST_MAX = 12  # entries of a list (kept grips) a pick record keeps of stage 1's report


def report_brief(rep: Mapping) -> Dict:
    """Stage 1's report for a pick record (SimSkills.pick `search`): JSON-plain, lists cut to REPORT_LIST_MAX."""
    def plain(v):
        if isinstance(v, Mapping):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in list(v)[:REPORT_LIST_MAX]]
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        return str(v)

    return plain(rep)


# =========================================================================================================
# Results
# =========================================================================================================
@dataclass
class MoveCloser:
    """What to move, and how far (m), when nothing reaches from here."""

    what: str  # "item" or "bin"
    by_m: Optional[float]  # None: further than the search looked (CLOSER_STEPS[-1])
    arm: Optional[str] = None
    toward: Optional[Tuple[float, float]] = None  # base_link xy direction the item / bin should come
    sole: Optional[str] = None  # (the bin) the only arm that takes the item cleanly: the bin is out of ITS reach

    def say(self) -> str:
        if self.what == "bin" and self.sole:
            # (not "with the item held": 12-11 mat, an item only the left arm takes on the left of the table -- that
            # arm's empty hand misses the bin's drop spots by 7-17 cm too; the other arm doesn't reach the item)
            core = f"the bin is out of reach for the {self.sole} arm, the only one that takes it"
        elif self.what == "bin":
            core = "the bin is out of reach with the item held"
        else:
            core = "out of reach for every grip"
        if self.by_m is None:
            return f"too far: {core} (more than {CLOSER_STEPS[-1] * 100:.0f} cm off)"
        cm = int(math.ceil(self.by_m * 100))
        thing = "the bin" if self.what == "bin" else "it"
        return f"too far: {core}; move the robot ~{cm} cm closer (or {thing} ~{cm} cm toward the robot)"


@dataclass
class Proposal:
    options: list  # GripOption, best first (arm set, names with the arm prefix)
    seeds: List[Dict[str, float]]  # arm joints at the pre-grasp per option (stage 2's IK seed)
    leans: List[Dict[str, float]]  # torso per option
    scores: List[float]
    report: Dict
    move_closer: Optional[MoveCloser] = None
