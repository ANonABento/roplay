"""Grip prior from real G2 teleop grips (AgiBot World): how people grip each kind of item.

    prior = GripPrior.load()                       # roplay/learn/data/grip_prior_g2.json
    prior.weight("r:side25@+35~", "can")           # 0..1: how typical that approach is for a can
    prior.extra_options(pb, h, yaw, fp, w, "box")  # edge pinches for items wider than the jaws

The planner asks two things (the hook agreed with the A3 arm agent, see
docs/research/learned_models.md):
- `weight(option_name, kind)`: a density over the gripper's tilt from vertical, from the data for
  that kind (kernel 7.5 deg), scaled so the most typical tilt is 1.0 and floored at FLOOR (no
  family is ever ruled out by the prior: reach, clearance and the grip log still decide).
  Our planner's names: `sideT...` tilts T deg below horizontal (= 90 - T from vertical),
  `top...` comes straight down (0), `edgeT...` as side.
- `extra_options(...)`: "edge pinch" grips for items wider than the jaws (lunch boxes, bowls,
  open boxes, cups held by the wall): the fingers straddle a side wall near its top, coming in
  along the shoulder bearing at the data's typical tilt. People do this for every wide item in the
  data (lunch boxes: stall 11 mm, 65 mm off centre; paper cups: 5 mm). It only works on hollow
  items (a wall to straddle); the twin's items are solid primitives today, so it is offered
  and planned but not physically tested there.

Which data kinds stand in for ours (`KIND_MAP`) is written down, not hidden: AgiBot World has no
cans or cubes on tables, so a can borrows the bottles' grips and a cube the boxes'.
`bottle_upright` = task_96812 (mini-bar: bottles standing in a crate and on fridge shelves, 120
grips, all 80-94 deg from vertical: horizontal); `bottle` = task_87262 (table trash: empty bottles,
many lying, tilts spread 29-83 deg); `cup_upright` = task_87264 (dining table: standing cups pinched at
the rim, 21 grips, tilt ~45 deg); `cup` = crushed paper cups in the trash task.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "grip_prior_g2.json"
FLOOR = 0.05
BANDWIDTH_DEG = 7.5
# our item kinds -> AgiBot World kinds whose grips stand in for them
KIND_MAP: Dict[str, Sequence[str]] = {
    "can": ("bottle_upright", "bottle"), "bottle": ("bottle_upright", "bottle"), "paper cup": ("cup_upright", "cup"),
    "cup": ("cup_upright", "cup"),
    "cube": ("box",), "box": ("box",), "sock roll": ("bag", "ball"), "bag": ("bag",), "ball": ("ball",),
}
EDGE_TILT_DEG = 33.0  # below horizontal: the data's median for wide items (boxes 57 deg from vertical)
EDGE_BELOW_TOP = 0.02  # m: where the pads hold a wall (the data's grasp point sits ~1-2 cm above wide items' tops)


def tilt_from_vertical(option_name: str) -> Optional[float]:
    """The approach's angle from straight down for a planner grip name; None if unknown."""
    n = re.sub(r"^[a-z]:", "", option_name or "")
    if n.startswith("top"):
        return 0.0
    # shape grips `side25...`, skill grips `<grasp name><tilt>` (skill_grips: side grasps carry their
    # downward tilt), edge pinches `edge33...`
    m = re.match(r"[a-z_]+?(\d+)", n)
    return 90.0 - float(m.group(1)) if m else None


@dataclass
class GripPrior:
    tilts: Dict[str, List[float]] = field(default_factory=dict)  # data kind -> tilt from vertical (deg) per grip
    meta: Dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Optional[Path] = None):
        """A GripPrior, or, for a grip-scorer file (roplay.learn.grip_scorer), a GripScorer: both
        answer `weight(option_name, kind)`, so grasp_bench --prior takes either."""
        d = json.loads(Path(path or DATA).read_text())
        if "w" in d and "names" in d:
            from roplay.learn.grip_scorer import GripScorer

            return GripScorer.load(path)
        return cls(tilts={k: list(v["tilt_deg"]) for k, v in d["kinds"].items()}, meta=d.get("meta", {}))

    @classmethod
    def from_records(cls, records: Iterable[Dict], meta: Optional[Dict] = None) -> "GripPrior":
        """From roplay.learn.grip_stats records (one per AgiBot pick step)."""
        t: Dict[str, List[float]] = {}
        for r in records:
            if r.get("ok") and r.get("tilt_deg") is not None:
                t.setdefault(r["kind"], []).append(round(float(r["tilt_deg"]), 1))
        return cls(tilts=t, meta=meta or {})

    def save(self, path: Optional[Path] = None) -> Path:
        p = Path(path or DATA)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"meta": self.meta, "kinds": {k: {"n": len(v), "tilt_deg": v} for k, v in sorted(self.tilts.items())}},
                                indent=0))
        return p

    def samples(self, kind: str) -> np.ndarray:
        src = KIND_MAP.get(kind, ())
        v = [x for k in src for x in self.tilts.get(k, [])]
        if not v:  # unknown kind: every grip in the data
            v = [x for xs in self.tilts.values() for x in xs]
        return np.asarray(v, float)

    def curve(self, kind: str) -> np.ndarray:
        """The kind's density on a 1-deg grid 0..90, peak 1 (cached: the planner asks per candidate)."""
        cache = self.__dict__.setdefault("_curves", {})
        if kind not in cache:
            s = self.samples(kind)
            grid = np.arange(0.0, 91.0, 1.0)
            k = np.exp(-0.5 * ((grid[:, None] - s[None, :]) / BANDWIDTH_DEG) ** 2).sum(1) if len(s) else np.ones(len(grid))
            cache[kind] = k / k.max()
        return cache[kind]

    def density(self, tilt: float, kind: str) -> float:
        return max(FLOOR, float(np.interp(tilt, np.arange(0.0, 91.0, 1.0), self.curve(kind))))

    def weight(self, option_name: str, kind: str) -> float:
        t = tilt_from_vertical(option_name)
        return 1.0 if t is None else self.density(t, kind)

    def extra_options(self, center_base, height: Optional[float], item_yaw: Optional[float],
                      footprint: Optional[Sequence[float]], width: float, kind: str = "",
                      max_width: float = 0.12, pre: float = 0.09, lift: float = 0.12, cone_deg: float = 15.0,
                      mount_base=(0.09, 0.0)) -> List:
        """Edge pinches for an item wider than the jaws (`width` > max_width - 1 cm): pads straddle
        the left or right wall (as seen from the shoulder) near its top. [] for items that fit."""
        from roplay.motion.stance import GripOption, Waypoint

        if width <= max_width - 0.01 or height is None:
            return []
        c = np.asarray(center_base, float)
        b = c[:2] - np.asarray(mount_base)
        h = math.atan2(b[1], b[0])
        r = math.radians(EDGE_TILT_DEG)
        a = np.array([math.cos(h) * math.cos(r), math.sin(h) * math.cos(r), -math.sin(r)])
        up = np.array([0.0, 0.0, 1.0])
        f = np.cross(up, a)
        f /= np.linalg.norm(f)
        # half the item's size across the approach (a box: its footprint turned into the bearing)
        if footprint is not None and item_yaw is not None:
            d = h - item_yaw
            half = 0.5 * (abs(footprint[0] * math.sin(d)) + abs(footprint[1] * math.cos(d)))
        else:
            half = width / 2
        out = []
        for side, tag in ((1.0, "L"), (-1.0, "R")):
            g = c + side * (half - 0.005) * f
            g[2] = c[2] + height / 2 - EDGE_BELOW_TOP
            for sign, roll in ((1.0, ""), (-1.0, "~")):
                out.append(GripOption(name=f"edge{EDGE_TILT_DEG:.0f}@{tag}{roll}", finger=sign * f, width=0.01,
                                      waypoints=[Waypoint(g - pre * a, a, cone_deg), Waypoint(g, a, cone_deg),
                                                 Waypoint(g + lift * up, a, cone_deg)]))
        return out


def build(paths: Sequence[Path], out: Optional[Path] = None) -> Path:
    recs = [json.loads(ln) for p in paths for ln in Path(p).read_text().splitlines() if ln.strip()]
    prior = GripPrior.from_records(recs, meta={"source": "AgiBot World 2026 G2 teleop, roplay.learn.grip_stats",
                                               "files": [Path(p).name for p in paths], "grips": len(recs)})
    return prior.save(out)


if __name__ == "__main__":
    import sys

    print(build([Path(p) for p in sys.argv[1:]]))
