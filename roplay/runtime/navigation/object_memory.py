"""Object memory for navigation: where each thing was last seen on the map, how sure that still is, and where it
usually is (user 12-15: "if I said pass me the soda can it'll know where it was last seen and go there to scan").

    mem = ObjectMemory(map_id, root)       # persisted per map: <root>/<map_id>/objects.json
    mem.add_look(sightings, view, pose, t, place_of)     # every look (landmarks.LandmarkRig calls it)
    mem.recall("soda can", now)            # [Recall] best first: pose, confidence now, where (place), age
    mem.usually_at("soda can")             # [(place, count)]
    mem.told("soda can", "counter", now)   # a person said where it is (find's last step)
    mem.to_memory_state(ms, now)           # the brain's MemoryState (storage/schemas.py) gets the same entries

**Sightings** (label, map x / y / z, time, the detector's score) of the same label within SAME_M merge into one
entry (its pose the newest, its confidence the larger of the decayed old one and the new score); further apart they
are two things (two mugs) until one of them stops being seen.
**Decay**: confidence halves every HALF_LIFE_S (things get moved); and a look that should have seen an entry (its
spot in frame, in range, not hidden behind something nearer) and didn't multiplies it by MISS_FACTOR: "it isn't
there any more" is evidence too.
**Usually at**: each time an entry is made or moves to a different place (`place_of(x, y)`: the accepted place or
landmark it stands on / by), its (label, place) count goes up; a person's answer counts TOLD_WEIGHT.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose

SAME_M = 0.30  # m: sightings of one label nearer than this are one thing (a can moved by less is still "there")
HALF_LIFE_S = 1800.0  # s: confidence halves in 30 min (things move; the persona's 300 s is for the arm's table work)
MISS_FACTOR = 0.35  # confidence x this per look that should have seen it and didn't
DROP_CONF = 0.05  # an entry under this is forgotten
FRESH_CONF = 0.5  # recall: an entry at least this sure is "fresh" (find trusts it enough to go and confirm first)
ITEM_RANGE = 3.0  # m: an item's spot nearer than this, in frame and not hidden, should be seen (detect.FAR_M item)
HIDDEN_TOL = 0.15  # m: depth at its pixel shorter than its distance by more = hidden (items are small: a tight test)
FRAME_MARGIN_PX = 15
TOLD_WEIGHT = 2  # usually-at counts per person's answer (worth two sightings: they know their house)
MAX_PER_LABEL = 4  # entries kept per label (the most confident)


@dataclass
class Entry:
    label: str
    x: float
    y: float
    z: float
    t: float  # last seen
    conf: float  # at t
    place: Optional[str] = None
    seen: int = 1

    def conf_at(self, now: float) -> float:
        return self.conf * 2.0 ** (-max(0.0, now - self.t) / HALF_LIFE_S)


@dataclass
class Recall:
    label: str
    pose: Tuple[float, float, float]
    conf: float
    age_s: float
    place: Optional[str]
    fresh: bool


class ObjectMemory:
    def __init__(self, map_id: str = "session", root: Optional[Path | str] = None):
        self.map_id = str(map_id)
        self.path = Path(root) / self.map_id / "objects.json" if root is not None else None
        self.entries: List[Entry] = []
        self.usual: Dict[str, Dict[str, int]] = {}
        self.lock = threading.RLock()
        if self.path is not None and self.path.exists():
            d = json.loads(self.path.read_text())
            self.entries = [Entry(**e) for e in d.get("entries", [])]
            self.usual = {k: dict(v) for k, v in d.get("usually_at", {}).items()}

    def save(self) -> None:
        if self.path is None:
            return
        with self.lock:
            d = {"map_id": self.map_id, "entries": [asdict(e) for e in self.entries], "usually_at": self.usual}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(self.path)

    # --- writing ---------------------------------------------------------------------------------------------------------
    def record(self, label: str, xyz: Tuple[float, float, float], t: float, conf: float,
               place: Optional[str] = None) -> Entry:
        with self.lock:
            same = [e for e in self.entries if e.label == label and math.dist((e.x, e.y), xyz[:2]) < SAME_M]
            if same:
                e = max(same, key=lambda e: e.conf_at(t))
                e.x, e.y, e.z = xyz
                e.conf = max(e.conf_at(t), conf)
                e.t, e.seen = t, e.seen + 1
                if place is not None and place != e.place:
                    self._count(label, place, 1)
                e.place = place or e.place
                return e
            e = Entry(label, float(xyz[0]), float(xyz[1]), float(xyz[2]), t, float(conf), place)
            self.entries.append(e)
            if place is not None:
                self._count(label, place, 1)
            mine = sorted((x for x in self.entries if x.label == label), key=lambda x: -x.conf_at(t))
            for old in mine[MAX_PER_LABEL:]:
                self.entries.remove(old)
            return e

    def _count(self, label: str, place: str, n: int) -> None:
        d = self.usual.setdefault(label, {})
        d[place] = d.get(place, 0) + n

    def add_look(self, sightings: Sequence, view, pose: Pose, t: float,
                 place_of: Optional[Callable[[float, float], Optional[str]]] = None) -> None:
        """One look's item sightings (landmarks.Sighting, kind "item"), and its misses: entries it should have seen."""
        got = [s for s in sightings if s.kind == "item"]
        changed = bool(got)
        with self.lock:
            hit_ids = set()
            for s in got:
                x, y, z = s.centre
                e = self.record(s.label, (x, y, z), t, s.score, place_of(x, y) if place_of else None)
                hit_ids.add(id(e))
            if view is not None:
                for e in list(self.entries):
                    if id(e) in hit_ids or not in_view(view, pose, (e.x, e.y, e.z), ITEM_RANGE, HIDDEN_TOL,
                                                       FRAME_MARGIN_PX):
                        continue
                    e.conf = e.conf_at(t) * MISS_FACTOR
                    e.t = t
                    changed = True
                    if e.conf < DROP_CONF:
                        self.entries.remove(e)
        if changed:  # nav-find-rehearse: looks never wrote objects.json (only `told` did), so a can the look stage saw
            self.save()  # was gone in the session that asked for it (room-1 T2); a few kB, only when something changed

    def told(self, label: str, place: str, t: float) -> None:
        """A person said where it is: counts toward 'usually at' (find goes and looks there)."""
        with self.lock:
            self._count(label, place, TOLD_WEIGHT)
        self.save()

    def forget(self, label: str, near: Optional[Tuple[float, float]] = None) -> None:
        with self.lock:
            self.entries = [e for e in self.entries
                            if not (e.label == label and (near is None or math.dist((e.x, e.y), near) < SAME_M))]

    # --- reading ---------------------------------------------------------------------------------------------------------
    def recall(self, label: str, now: float, where: Optional[str] = None) -> List[Recall]:
        with self.lock:
            out = [Recall(e.label, (e.x, e.y, e.z), e.conf_at(now), now - e.t, e.place, e.conf_at(now) >= FRESH_CONF)
                   for e in self.entries if e.label == label and (where is None or e.place == where)]
        return sorted(out, key=lambda r: -r.conf)

    def usually_at(self, label: str) -> List[Tuple[str, int]]:
        with self.lock:
            return sorted(self.usual.get(label, {}).items(), key=lambda kv: -kv[1])

    def layer(self, now: float) -> List[Dict]:
        """The console's last-seen items layer: every entry with its confidence now."""
        with self.lock:
            return [{"label": e.label, "x": round(e.x, 3), "y": round(e.y, 3), "z": round(e.z, 3),
                     "age_s": round(now - e.t, 1), "conf": round(e.conf_at(now), 3), "place": e.place}
                    for e in self.entries]

    def to_memory_state(self, ms, now: float) -> None:
        """Feed the brain's MemoryState (storage/schemas.MemoryState.record_object): one object per entry, its
        confidence as of `now` with the entry's own seen time (the state's own half-life decays it from there)."""
        with self.lock:
            for i, e in enumerate(sorted(self.entries, key=lambda e: (e.label, -e.conf))):
                ms.record_object(f"{e.label.replace(' ', '_')}#{i}", e.label, (e.x, e.y, e.z), e.t,
                                 confidence=float(min(1.0, max(0.0, e.conf))))


def in_view(view, pose: Pose, xyz: Tuple[float, float, float], max_range: float, hidden_tol: float,
            margin_px: int) -> bool:
    """Is a map point in this look's frame, nearer than max_range, and not behind something nearer in the depth?"""
    pos, R = view.cam_in_base()
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = xyz[0] - pose[0], xyz[1] - pose[1]
    pc = (np.array([c * dx + s * dy, -s * dx + c * dy, xyz[2]]) - pos) @ R
    if pc[2] <= 0.2 or float(np.linalg.norm(pc)) > max_range:
        return False
    fx, fy, cx, cy = view.K
    u, v = fx * pc[0] / pc[2] + cx, fy * pc[1] / pc[2] + cy
    H, W = view.depth.shape
    if not (margin_px <= u < W - margin_px and margin_px <= v < H - margin_px):
        return False
    d = float(view.depth[int(v), int(u)])
    return not (0 < d < pc[2] - hidden_tol)


__all__ = ["FRESH_CONF", "ObjectMemory", "Recall", "in_view"]
