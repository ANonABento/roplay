"""Named places for "go to X": a small semantic layer over a map frame (docs/research/navigation_plan_1212.md §1).

A place is a stand pose (x, y, yaw in the map frame: where base_link parks, facing the way it will work) with a
name, optional aliases and, when it came from a table the eyes saw, that table's box (its `anchor`) so an arrival
can re-anchor on it (LiDAR edge fit, `dock.py`). Three ways a place is made:

- **taught**: "remember this spot as the drink shelf" -> the robot's pose now (`PlaceMap.teach`);
- **from a seen table**: the eyes' table rectangle (`perception/eyes/obstacles.table_rect`, robot frame) turned into
  a map-frame `TableBox` (`table_from_eyes`), then its working spots (`table_spots`): the near edge ("the edge of the
  table"), the left and right ends, the far side, each STANDOFF back from that face and facing it;
- **deictic**: "that end of the ping pong table" -> the end nearest a floor point (where the person points, or the
  speaker stands: `nearest_end`).

Stored per map (`<root>/<map_id>/places.json`) so places survive reboots as long as the map does (the vendor map
frame; in the twin the venue frame). Names are matched loosely (case, articles, "the", plurals) but never guessed:
an unknown name returns None with the list of known places, for the brain to ask.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

Pose = Tuple[float, float, float]

# m, base_link -> the table face when working at it: the demo booths' `standoff` (configs/venues/demo_booth_shelf.yaml,
# robot front at 0.40 m + 6 cm), the pose every twin pick and place was graded from.
STANDOFF = 0.46
# The spots of a table, as said. "edge" is the near face (the side the robot saw it from); left / right as seen from
# that near side; "far side" the opposite face.
EDGE, LEFT_END, RIGHT_END, FAR_SIDE = "edge", "left end", "right end", "far side"
SPOTS = (EDGE, LEFT_END, RIGHT_END, FAR_SIDE)
_ARTICLES = {"the", "a", "an", "that", "this", "my", "our"}
_SLUG = re.compile(r"[^a-z0-9 ]+")


def tidy(name: str) -> str:
    """'The Fries!' -> 'fries': a place's name as stored and said back (lower case, punctuation and articles out)."""
    return " ".join(w for w in _SLUG.sub(" ", (name or "").lower().replace("-", " ")).split() if w not in _ARTICLES)


def normalise(name: str) -> str:
    """'The Drink-Shelf!' -> 'drink shelf': `tidy`, then a simple plural off -- the form names are matched in (never
    said back: 'fries' would read 'frie')."""
    words = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in tidy(name).split()]
    return " ".join(words)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class TableBox:
    """A table on the map: centre (x, y), `yaw` = the direction from its near face into it (the way the robot faces
    when working at the near face), `depth` along yaw, `length` across it."""
    x: float
    y: float
    yaw: float
    depth: float
    length: float

    def to_map(self, u: float, v: float) -> Tuple[float, float]:
        """Table frame (u along yaw from the centre, v to the left) -> map."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + c * u - s * v, self.y + s * u + c * v


@dataclass
class Place:
    name: str
    pose: Pose
    kind: str = "taught"  # taught / table / station
    aliases: List[str] = field(default_factory=list)
    anchor: Optional[Dict] = None  # TableBox fields + "spot", when the place is a spot of a seen table
    made: float = 0.0  # unix time
    # nav4: where the vendor's normal_navi is sent when the place is too near furniture for its planner (arrive.py);
    # None: not known yet (worked out on the way), or the pose itself
    standoff: Optional[Pose] = None

    def table(self) -> Optional[TableBox]:
        if not self.anchor:
            return None
        return TableBox(**{k: self.anchor[k] for k in ("x", "y", "yaw", "depth", "length")})


def table_from_eyes(rect: Dict, robot_pose: Pose) -> TableBox:
    """The eyes' table rectangle (robot frame, `obstacles.table_rect` keys near_x, far_x, y0, y1, yaw) -> a map-frame
    TableBox, given where the robot stood when it looked."""
    from roplay.perception.eyes.obstacles import rect_centre

    cx, cy = rect_centre(rect)
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    return TableBox(x + c * cx - s * cy, y + s * cx + c * cy, wrap(th + float(rect.get("yaw", 0.0) or 0.0)),
                    float(rect["far_x"] - rect["near_x"]), float(rect["y1"] - rect["y0"]))


def table_spots(t: TableBox, standoff: float = STANDOFF) -> Dict[str, Pose]:
    """Where base_link stands to work at each face of the table, facing that face."""
    hd, hl = t.depth / 2, t.length / 2
    out = {}
    for spot, (u, v, face) in {EDGE: (-hd - standoff, 0.0, 0.0), FAR_SIDE: (hd + standoff, 0.0, math.pi),
                               LEFT_END: (0.0, hl + standoff, -math.pi / 2),
                               RIGHT_END: (0.0, -hl - standoff, math.pi / 2)}.items():
        x, y = t.to_map(u, v)
        out[spot] = (x, y, wrap(t.yaw + face))
    return out


def nearest_end(t: TableBox, point: Tuple[float, float]) -> str:
    """'That end': the end (left or right) nearest a floor point (pointed at, or where the speaker stands)."""
    ends = table_spots(t, 0.0)
    return min((LEFT_END, RIGHT_END), key=lambda e: math.dist(ends[e][:2], point))


class PlaceMap:
    """The named places of one map. `root` None keeps them in memory only (tests, twin runs)."""

    def __init__(self, map_id: str, root: Optional[Path | str] = None):
        self.map_id = str(map_id)
        self.path = Path(root) / self.map_id / "places.json" if root is not None else None
        self.places: Dict[str, Place] = {}
        if self.path is not None and self.path.exists():
            for d in json.loads(self.path.read_text()).get("places", []):
                d["pose"] = tuple(d["pose"])
                if d.get("standoff") is not None:
                    d["standoff"] = tuple(d["standoff"])
                self.places[d["name"]] = Place(**d)

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"map_id": self.map_id, "places": [asdict(p) for p in self.places.values()]},
                                  indent=1))
        tmp.replace(self.path)

    # --- making places ---------------------------------------------------------------------------------------
    def teach(self, name: str, pose: Pose, kind: str = "taught", aliases: Sequence[str] = (),
              anchor: Optional[Dict] = None, standoff: Optional[Pose] = None) -> Place:
        """'Remember this spot as <name>': a new place, or the old one of that name moved here."""
        key = tidy(name)
        if not key:
            raise ValueError("a place needs a name")
        for old in [k for k in self.places if normalise(k) == normalise(key)]:  # "the drinks shelf" = "drink shelf"
            del self.places[old]
        p = Place(key, (float(pose[0]), float(pose[1]), wrap(float(pose[2]))), kind,
                  sorted({tidy(a) for a in aliases} - {key, ""}), anchor, time.time(),
                  None if standoff is None else (float(standoff[0]), float(standoff[1]), wrap(float(standoff[2]))))
        self.places[key] = p
        self.save()
        return p

    def add_table(self, name: str, t: TableBox, standoff: float = STANDOFF, aliases: Sequence[str] = ()) -> List[Place]:
        """A seen table's spots as places: '<name>' and '<name> edge' (the near face), '<name> left end', ...
        Each keeps the table as its anchor for re-anchoring on arrival, and the stand-off the vendor plans to
        (arrive.standoff_pose from the table's outline: back from the face until its margin is clear)."""
        from roplay.runtime.navigation.arrive import box_outline, standoff_pose

        key = tidy(name)
        out = []
        outline = box_outline(t)
        for spot, pose in table_spots(t, standoff).items():
            anchor = dict(asdict(t), spot=spot)
            names = [f"{key} {spot}", f"{spot} of {key}", f"{key} {spot.split()[0]}"]
            so = standoff_pose(pose, outline)
            if spot == EDGE:
                out.append(self.teach(key, pose, "table", list(aliases) + names, anchor, so))
            else:
                out.append(self.teach(names[0], pose, "table", names[1:], anchor, so))
        return out

    def forget(self, name: str) -> bool:
        p = self.resolve(name)
        if p is None:
            return False
        del self.places[p.name]
        self.save()
        return True

    # --- finding places --------------------------------------------------------------------------------------
    def names(self) -> List[str]:
        return sorted(self.places)

    def resolve(self, words: str) -> Optional[Place]:
        """The place these words name: its name or an alias (normalised), else the one place whose name contains
        all the words, else None (never a guess between two)."""
        key = normalise(words)
        if not key:
            return None
        for p in self.places.values():
            if normalise(p.name) == key:
                return p
        for p in self.places.values():
            if key in {normalise(a) for a in p.aliases}:
                return p
        want = set(key.split())
        hits = [p for p in self.places.values() if want <= set(normalise(p.name).split())]
        if len(hits) > 1:  # several: prefer the plainest name ('table' -> 'table', not 'table left end'; 'conveyor' ->
            # 'conveyor belt', not 'conveyor belt left end': nav-find-rehearse, the room-1 twin's "go to the conveyor"
            # resolved to nothing when the plain name had more words than were said)
            fewest = min(len(p.name.split()) for p in hits)
            plain = [p for p in hits if len(p.name.split()) == fewest]
            hits = plain if len(plain) == 1 else hits
        return hits[0] if len(hits) == 1 else None

    def resolve_end(self, table_words: str, point: Tuple[float, float]) -> Optional[Place]:
        """'That end of <table>': the end place nearest `point`, or None (no such table, or it has no anchor)."""
        p = self.resolve(table_words)
        t = p.table() if p else None
        if t is None:
            return None
        spot = p.anchor.get("spot", EDGE)
        base = p.name[:-len(spot) - 1] if spot != EDGE and p.name.endswith(" " + spot) else p.name
        return self.places.get(f"{base} {nearest_end(t, point)}")
