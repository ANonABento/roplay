"""Generated rooms for the navigation sim benchmark (nav-simbench, 12-18): ProcTHOR-10k house layouts imported into our
MuJoCo twin (house_twin.House), plus our own procedural rooms, each with the three stations of robot 1's room
(a conveyor belt, a wire shelf, a table), random clutter (low boxes under 0.30 m: the floor-watch case; taller boxes),
doorways 0.75-0.90 m wide and people standing about. Every room comes from one integer seed: the same seed, the same
room, on any machine.

    sc = scenario("proc", 7)                          # our procedural room(s), seed 7
    sc = scenario("procthor", 12, houses=load_procthor(dir))   # ProcTHOR-10k val house 12 (+ seed 12's clutter)
    sc.house                                          # house_twin.House (walls, furniture, stations, clutter, people)
    sc.stations["conveyor belt"].stand                # where the base should park to work at it (world frame)

**Why ProcTHOR-10k** (docs/research/nav_simbench.md): 10k procedurally made multi-room houses with every object
labelled and placed by its own rules (Apache-2.0, a public GitHub LFS file, no login); the house JSON gives room
polygons, walls, door holes and objects with asset ids, and ProcTHOR's asset database (same licence) gives each asset's
bounding box. That is exactly what our box-and-legs twin is made of, so a house imports in milliseconds with no engine
switch. HSSD (CC BY-NC, gated on Hugging Face), Structured3D (non-commercial, form to request) and iGibson/BEHAVIOR
(licence form / big meshes) need logins or meshes; Habitat would be an engine switch.

**What an import keeps / changes.** Rooms: rectilinear floor polygons cut into rectangles. Walls: each wall line once,
WALL_T thick, door holes cut out, a lintel over each door. Doors: ProcTHOR's are 1-2 m; each is narrowed to a uniform
0.75-0.90 m (the user's ask: normal interior doors) about its own centre. Objects: the floor-standing ones (bottom under
0.3 m, a real footprint) as boxes from the asset's bounding box and yaw; tables / desks / chairs / stools as a top on
four legs (the LiDAR sees under them); shelving as decks on posts; wall decor, small things on surfaces and anything
hung up are dropped. Labels: a dining table or desk becomes THE table station (one; other tables are unlabelled
furniture), a counter top `counter`, a garbage can `bin`, dressers / TV stands `cabinet*`, sofas `sofa*`, armchairs
`armchair*` (the twin detector's mislabel distractors), the rest unlabelled. The conveyor belt (none in a house) and, if
the house has no shelving, the wire shelf are put against free walls; a table is added if the house has none.

**Not modelled**: furniture meshes (boxes only), soft things, glass, open doors' leaves, rugs, steps.
"""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import WALL_H, WALL_RGBA, WALL_T, House, Landmark, Solid, _legs, _rect_dist

Pose = Tuple[float, float, float]

# --- the stations (robot 1's room: room1_twin.TABLE / CONVEYOR / SHELF) ------------------------------------------------
TABLE = dict(depth=0.8, length=1.2, top=0.75)
CONVEYOR = dict(length=3.0, width=0.6, top=0.85, frame=0.15)
SHELF = dict(depth=0.45, width=1.0, decks=(0.30, 0.75, 1.20))
WALL_GAP = 0.05  # m between a station and the wall behind it
STANDOFF = 0.46  # m base_link -> the station's face (places.STANDOFF: the pick stance)
STATION_FRONT_FREE = 1.3  # m of free floor wanted in front of a station's face (stand spot + room to turn)
STATIONS = ("conveyor belt", "shelf", "table")

# --- doors, clutter, people ----------------------------------------------------------------------------------------------
DOOR_W = (0.75, 0.90)  # m clear width (the user's ask)
DOOR_H = 2.05
LOW_BOX_H = (0.06, 0.30)  # m: under the LiDAR watch's reliable band (robot 12-15: a 21 cm box gave 7 points)
LOW_BOX_HALF = (0.08, 0.22)
TALL_BOX_H = (0.40, 0.90)
TALL_BOX_HALF = (0.15, 0.30)
PERSON_R = 0.18  # m: a standing person's footprint half size (two legs + torso over them)
PASS_CLEAR = 0.36  # m: the base's centre needs this to the nearest footprint to pass (0.33 half width + the squeeze's
#                    3 cm: a 0.75 m door leaves 0.375)
HOME_CLEAR = 0.75  # m round home free (the base turns there: real_nav.TURN_SWEEP_R + margin)
GRID_RES = 0.05
WALKER = "walker"  # the person group the tasks walk (follow, give way)

# --- ProcTHOR import ------------------------------------------------------------------------------------------------------
LEGGED = {"DiningTable": 0.04, "Desk": 0.04, "CoffeeTable": 0.04, "SideTable": 0.04, "Chair": 0.05, "Stool": 0.04}
SKIP_TYPES = {"Painting", "Window", "Blinds", "Curtains", "LightSwitch", "Poster", "Mirror", "ShowerCurtain",
              "ShowerDoor", "ShowerHead", "TowelHolder", "ToiletPaperHanger", "HousePlant_hanging", "Doorway", "Doorframe"}
SHELVING = {"ShelvingUnit", "Shelf"}
TABLE_TYPES = ("DiningTable", "Desk")
LABEL_OF = {"CounterTop": "counter", "GarbageCan": "bin"}
DISTRACTOR_OF = {"Dresser": "cabinet", "TVStand": "cabinet", "Sofa": "sofa", "ArmChair": "armchair"}
MAX_ROOMS = 4
MAX_AREA = 90.0  # m^2: bigger houses are skipped (sim time)


@dataclass
class Station:
    """A work station: its label (the landmark word), footprint rectangle (axis-aligned: x, y, half x, half y), the
    face the robot works at (outward normal, world) and the pick stance in front of it."""
    label: str
    rect: Tuple[float, float, float, float]
    normal: Tuple[float, float]  # outward unit normal of the working face (from the station into the room)
    room: int = 0

    @property
    def face_mid(self) -> Tuple[float, float]:
        x, y, hx, hy = self.rect
        return (x + self.normal[0] * hx, y + self.normal[1] * hy)

    @property
    def stand(self) -> Pose:
        fx, fy = self.face_mid
        return (fx + self.normal[0] * STANDOFF, fy + self.normal[1] * STANDOFF,
                math.atan2(-self.normal[1], -self.normal[0]))


@dataclass
class PersonSpec:
    """A person: where they start; `walk` (world xy waypoints) and speed for a walker, empty for one standing."""
    name: str
    x: float
    y: float
    walk: List[Tuple[float, float]] = field(default_factory=list)
    speed: float = 0.0


@dataclass
class Door:
    x: float
    y: float
    width: float
    along: str  # "x": the wall runs along x (pass through along y), "y": the wall runs along y
    rooms: Tuple[int, int] = (0, 0)


@dataclass
class Scenario:
    source: str  # "proc" / "procthor"
    seed: int
    house: House
    stations: Dict[str, Station]
    doors: List[Door]
    people: List[PersonSpec]
    low_boxes: List[str]  # solid names of the low clutter (run-over check)
    tall_boxes: List[str]
    rooms_of: List[Tuple[float, float, float, float]]  # the rooms (one rectangle each, procedural; the bounding box of
    #                                                    each room's cells for an import)
    procthor_index: Optional[int] = None
    notes: List[str] = field(default_factory=list)
    world: Optional[object] = None  # sim2-world: a simbench_worlds.World (materials, floors, knobs) or None (plain)

    @property
    def name(self) -> str:
        return f"{self.source}:{self.procthor_index if self.source == 'procthor' else self.seed}"

    def summary(self) -> Dict:
        extra = {} if self.world is None else {"world": self.world.to_dict()}  # type: ignore[attr-defined]
        return {**extra, "name": self.name, "seed": self.seed, "rooms": len(self.rooms_of), "solids": len(self.house.solids),
                "doors": [round(d.width, 3) for d in self.doors], "low_boxes": len(self.low_boxes),
                "tall_boxes": len(self.tall_boxes), "people": len(self.people),
                "stations": {k: [round(v, 2) for v in s.rect] for k, s in self.stations.items()},
                "home": [round(v, 2) for v in self.house.home], "notes": self.notes}


# --- geometry helpers ---------------------------------------------------------------------------------------------------
class Occ:
    """A truth clearance grid over the house's footprints (static: walls, furniture, clutter; people optional)."""

    CAP = 1.5  # m: clearances are computed out to this (farther reads CAP: nothing here needs more)

    def __init__(self, house: House, res: float = GRID_RES, skip=lambda s: False):
        bx0, bx1, by0, by1 = house.bounds
        self.res, self.x0, self.y0 = res, bx0, by0
        self.xs = np.arange(bx0 + res / 2, bx1, res)
        self.ys = np.arange(by0 + res / 2, by1, res)
        gx, gy = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.gx, self.gy = gx, gy
        best = np.full(gx.shape, self.CAP)
        for s in house.footprints():
            if not skip(s):
                self._min_into(best, s)
        inside = np.zeros(gx.shape, bool)
        for r in house.rooms:
            inside |= (gx >= r[0]) & (gx <= r[1]) & (gy >= r[2]) & (gy <= r[3])
        self.inside = inside
        self.clear = np.where(inside | (best > 0), best, 0.0)  # (a door gap between rooms is outside every room)

    def _min_into(self, arr: np.ndarray, s: Solid) -> None:
        """arr = min(arr, distance to s) over the window round s that can be nearer than CAP."""
        r = math.hypot(s.hx, s.hy) + self.CAP
        i0 = max(0, int((s.x - r - self.x0) / self.res))
        i1 = min(len(self.xs), int((s.x + r - self.x0) / self.res) + 2)
        j0 = max(0, int((s.y - r - self.y0) / self.res))
        j1 = min(len(self.ys), int((s.y + r - self.y0) / self.res) + 2)
        if i0 >= i1 or j0 >= j1:
            return
        sub = arr[i0:i1, j0:j1]
        np.minimum(sub, _rect_dist(self.gx[i0:i1, j0:j1], self.gy[i0:i1, j0:j1], s), out=sub)

    def add(self, s: Solid) -> "Occ":
        """A copy with one more footprint (clutter placement: no full rebuild)."""
        import copy

        o = copy.copy(self)
        o.clear = self.clear.copy()
        self._min_into(o.clear, s)
        np.maximum(o.clear, 0.0, out=o.clear)
        return o

    def ij(self, x: float, y: float) -> Tuple[int, int]:
        i = int(np.clip((x - self.x0) / self.res, 0, len(self.xs) - 1))
        j = int(np.clip((y - self.y0) / self.res, 0, len(self.ys) - 1))
        return i, j

    def at(self, x: float, y: float) -> float:
        return float(self.clear[self.ij(x, y)])

    def dist_from(self, x: float, y: float, need: float = PASS_CLEAR) -> np.ndarray:
        """Geodesic distance (m) from (x, y) over cells with clearance >= need (inf: unreachable). 8-connected."""
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        ok = self.clear >= need
        nx, ny = ok.shape
        idx = -np.ones(ok.shape, np.int64)
        idx[ok] = np.arange(int(ok.sum()))
        rows, cols, w = [], [], []
        for di, dj, c in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2))):
            a = ok[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)]
            b = ok[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)]
            ia = idx[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)]
            ib = idx[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)]
            m = a & b
            rows.append(ia[m])
            cols.append(ib[m])
            w.append(np.full(int(m.sum()), c * self.res))
        n = int(ok.sum())
        out = np.full(ok.shape, np.inf)
        i, j = self.ij(x, y)
        if not ok[i, j]:  # start in a tight spot: from the nearest passable cell
            d2 = np.where(ok, (self.gx - x) ** 2 + (self.gy - y) ** 2, np.inf)
            k = int(np.argmin(d2))
            if not np.isfinite(d2.flat[k]) or d2.flat[k] > 0.5 ** 2:
                return out
            i, j = np.unravel_index(k, ok.shape)
        if n == 0:
            return out
        r, c, ww = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
        g = csr_matrix((np.r_[ww, ww], (np.r_[r, c], np.r_[c, r])), shape=(n, n))
        dd = dijkstra(g, indices=int(idx[i, j]))
        out[ok] = dd
        return out


def shortest_path_m(house: House, a: Sequence[float], b: Sequence[float], need: float = PASS_CLEAR,
                    occ: Optional[Occ] = None) -> float:
    """The geodesic length (m) from a to b for the base's centre keeping `need` from every footprint (people left out:
    they move); b may sit in a tighter spot (a stand pose): the nearest passable cell within 0.6 m of it, plus the
    straight bit. inf: unreachable."""
    occ = occ or Occ(house, skip=lambda s: s.kind == "person")
    d = occ.dist_from(a[0], a[1], need)
    near = (occ.gx - b[0]) ** 2 + (occ.gy - b[1]) ** 2 <= 0.6 ** 2
    cand = np.where(near & np.isfinite(d), d + np.hypot(occ.gx - b[0], occ.gy - b[1]), np.inf)
    return float(cand.min())


# --- building blocks -------------------------------------------------------------------------------------------------
def _wall(S: List[Solid], name: str, x0: float, y0: float, x1: float, y1: float, z0: float = 0.0, z1: float = WALL_H):
    """A wall along a segment (axis-aligned), WALL_T thick, centred on the line."""
    if abs(y1 - y0) < 1e-6:
        a, b = sorted((x0, x1))
        if b - a < 0.02:
            return
        S.append(Solid(name, (a + b) / 2, y0, (b - a) / 2 + WALL_T / 2, WALL_T / 2, z0, z1, kind="wall", rgba=WALL_RGBA))
    else:
        a, b = sorted((y0, y1))
        if b - a < 0.02:
            return
        S.append(Solid(name, x0, (a + b) / 2, WALL_T / 2, (b - a) / 2 + WALL_T / 2, z0, z1, kind="wall", rgba=WALL_RGBA))


def _wall_with_doors(S: List[Solid], name: str, x0, y0, x1, y1, holes: Sequence[Tuple[float, float]]):
    """A wall from (x0, y0) to (x1, y1) with door holes (centre offset along the wall from (x0, y0), width): the
    wall pieces between them and a lintel over each."""
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / max(L, 1e-9), (y1 - y0) / max(L, 1e-9)
    cuts = sorted((max(0.0, c - w / 2 - WALL_T / 2), min(L, c + w / 2 + WALL_T / 2), w, c) for c, w in holes)
    s, k = 0.0, 0
    for a, b, w, c in cuts:
        if a > s:
            _wall(S, f"{name}_{k}", x0 + ux * s, y0 + uy * s, x0 + ux * a, y0 + uy * a)
            k += 1
        # the clear opening is w: the wall pieces end WALL_T/2 short of it (their own half thickness pads the ends)
        _wall(S, f"{name}_lintel{k}", x0 + ux * (c - w / 2), y0 + uy * (c - w / 2), x0 + ux * (c + w / 2),
              y0 + uy * (c + w / 2), DOOR_H, WALL_H)
        S[-1].hx, S[-1].hy = ((w / 2, WALL_T / 2) if abs(uy) < 1e-6 else (WALL_T / 2, w / 2))
        s = b
    if s < L:
        _wall(S, f"{name}_{k}", x0 + ux * s, y0 + uy * s, x1, y1)


def table_solids(S: List[Solid], x: float, y: float, hx: float, hy: float, top: float = TABLE["top"],
                 label: Optional[str] = "table", name: str = "table", rgba=(0.60, 0.42, 0.25, 1.0)):
    S.append(Solid(f"{name}_top", x, y, hx, hy, top - 0.03, top, label=label, rgba=rgba, group=label or name,
                   kind="furniture"))
    _legs(S, name, (x, y, hx, hy), top - 0.03, label, (0.40, 0.28, 0.18, 1.0))
    if label is None:  # (unlabelled: the legs' group is the piece's own name)
        for s in S[-4:]:
            s.group = name


def conveyor_solids(S: List[Solid], x: float, y: float, hx: float, hy: float):
    S.append(Solid("conveyor_belt", x, y, hx, hy, CONVEYOR["top"] - CONVEYOR["frame"], CONVEYOR["top"],
                   label="conveyor belt", rgba=(0.15, 0.15, 0.17, 1.0), group="conveyor belt"))
    _legs(S, "conveyor", (x, y, hx, hy), CONVEYOR["top"] - CONVEYOR["frame"], "conveyor belt", (0.55, 0.55, 0.58, 1.0),
          r=0.025)


def shelf_solids(S: List[Solid], x: float, y: float, hx: float, hy: float, decks=SHELF["decks"], label="shelf",
                 name="shelf"):
    for i, z in enumerate(decks):
        S.append(Solid(f"{name}_deck{i}", x, y, hx, hy, z - 0.02, z, label=label, rgba=(0.70, 0.70, 0.72, 1.0),
                       group=label))
    _legs(S, name, (x, y, hx, hy), decks[-1], label, (0.55, 0.55, 0.58, 1.0), r=0.015)


def person_solids(name: str, x: float, y: float) -> List[Solid]:
    """A standing person as boxes: two legs (0.0-0.85 m, 0.2 m apart) and a torso (0.85-1.70 m). Moved as one by the
    bench (simbench_world.People)."""
    skin = (0.80, 0.62, 0.50, 1.0)
    return [Solid(f"{name}_legL", x, y + 0.09, 0.06, 0.06, 0.0, 0.85, kind="person", rgba=(0.2, 0.2, 0.35, 1.0),
                  group=name),
            Solid(f"{name}_legR", x, y - 0.09, 0.06, 0.06, 0.0, 0.85, kind="person", rgba=(0.2, 0.2, 0.35, 1.0),
                  group=name),
            Solid(f"{name}_torso", x, y, 0.12, PERSON_R, 0.85, 1.70, kind="person", rgba=skin, group=name)]


def _station_rect_against(wall_side: str, room, along: float, length: float, depth: float) -> Tuple[Tuple, Tuple]:
    """A station's rect against a room wall (room = x0, x1, y0, y1), its long side `length` along the wall, centred
    at `along` (a coordinate along that wall), and its outward normal."""
    x0, x1, y0, y1 = room
    if wall_side == "n":
        return (along, y1 - WALL_T / 2 - WALL_GAP - depth / 2, length / 2, depth / 2), (0.0, -1.0)
    if wall_side == "s":
        return (along, y0 + WALL_T / 2 + WALL_GAP + depth / 2, length / 2, depth / 2), (0.0, 1.0)
    if wall_side == "e":
        return (x1 - WALL_T / 2 - WALL_GAP - depth / 2, along, depth / 2, length / 2), (-1.0, 0.0)
    return (x0 + WALL_T / 2 + WALL_GAP + depth / 2, along, depth / 2, length / 2), (1.0, 0.0)


MOVABLE = ("furniture", "distractor")  # kinds an import may move out of the way (not walls, not stations)


def _movable(s: Solid) -> bool:
    return s.kind in MOVABLE and s.label not in STATIONS


def _evict(S: List[Solid], rect, pad: float = 0.05) -> int:
    """Take every movable piece (its whole group: a table's legs too) overlapping rect out of the house (the room
    rearranged so a station / a way fits). Returns how many groups went."""
    x, y, hx, hy = rect
    probe = Solid("probe", x, y, hx + pad, hy + pad, 0.0, 1.0)
    gone = {s.group or s.name for s in S if _movable(s) and s.z0 < 1.75 and _boxes_overlap(probe, s)}
    S[:] = [s for s in S if (s.group or s.name) not in gone or not _movable(s)]
    return len(gone)


def _rect_clear(house_solids: Sequence[Solid], rect, pad: float, walls: bool = False, movable: bool = True) -> bool:
    """The rect (x, y, hx, hy), grown by pad, overlaps no footprint solid (walls only if `walls`: a station hugs one;
    movable furniture only if `movable`)."""
    x, y, hx, hy = rect
    probe = Solid("probe", x, y, hx + pad, hy + pad, 0.0, 1.0)
    for s in house_solids:
        if (s.kind == "wall" and not walls) or s.z0 >= 1.75 or (not movable and _movable(s)):
            continue
        # two boxes overlap if either's corners / centre lie inside the other (axis-aligned enough for our use)
        if _boxes_overlap(probe, s):
            return False
    return True


def _boxes_overlap(a: Solid, b: Solid) -> bool:
    """Separating-axis test for two yawed rectangles."""
    def corners(s):
        c, sn = math.cos(s.yaw), math.sin(s.yaw)
        return [(s.x + c * u - sn * v, s.y + sn * u + c * v) for u, v in ((s.hx, s.hy), (s.hx, -s.hy), (-s.hx, s.hy),
                                                                           (-s.hx, -s.hy))]
    ca, cb = corners(a), corners(b)
    for s in (a, b):
        for ang in (s.yaw, s.yaw + math.pi / 2):
            ax = (math.cos(ang), math.sin(ang))
            pa = [p[0] * ax[0] + p[1] * ax[1] for p in ca]
            pb = [p[0] * ax[0] + p[1] * ax[1] for p in cb]
            if max(pa) < min(pb) or max(pb) < min(pa):
                return False
    return True


def _front_strip(st_rect, normal, depth: float = STATION_FRONT_FREE, half_extra: float = 0.1):
    """The floor strip in front of a station's face (x, y, hx, hy): its face's middle 1.2 m + extra, `depth` deep."""
    x, y, hx, hy = st_rect
    nx, ny = normal
    if abs(nx) > 0.5:
        return (x + nx * (hx + depth / 2 + 0.01), y, depth / 2, min(hy, 0.6) + half_extra)
    return (x, y + ny * (hy + depth / 2 + 0.01), min(hx, 0.6) + half_extra, depth / 2)


def _front_free(house_solids, st_rect, normal, depth: float = STATION_FRONT_FREE, half_extra: float = 0.1,
                movable: bool = True) -> bool:
    """The floor strip in front of a station's face is free of furniture and walls."""
    return _rect_clear(house_solids, _front_strip(st_rect, normal, depth, half_extra), 0.0, walls=True, movable=movable)


def _is_chair(s: Solid) -> bool:
    return s.group is not None and ("_Chair" in s.group or "_Stool" in s.group)


def _no_chairs(S: Sequence[Solid]) -> List[Solid]:
    return [s for s in S if not _is_chair(s)]


def _place_station(rng, S: List[Solid], rooms: Sequence[Tuple], label: str, prefer_room: Optional[int] = None,
                   tries: int = 200) -> Optional[Station]:
    """Put a station against a free stretch of some room's wall (conveyor, shelf) or free-standing near a wall (the
    table: 0.6-1.2 m out, its long side parallel), with free floor in front of its working face."""
    order = list(range(len(rooms)))
    rng.shuffle(order)
    if prefer_room is not None and prefer_room in order:
        order.remove(prefer_room)
        order.insert(0, prefer_room)
    for t in range(tries):
        ri = order[t % len(order)] if t < tries // 2 else int(rng.integers(len(rooms)))
        room = rooms[ri]
        x0, x1, y0, y1 = room
        side = str(rng.choice(["n", "s", "e", "w"]))
        span = (x0, x1) if side in "ns" else (y0, y1)
        if label == "conveyor belt":
            length, depth = CONVEYOR["length"], CONVEYOR["width"]
            if span[1] - span[0] < length + 0.6:
                length = min(length, span[1] - span[0] - 0.8)
            if length < 1.8:
                continue
        elif label == "shelf":
            length, depth = SHELF["width"], SHELF["depth"]
        else:
            length, depth = TABLE["length"], TABLE["depth"]
        lo, hi = span[0] + length / 2 + 0.15, span[1] - length / 2 - 0.15
        if hi <= lo:
            continue
        along = float(rng.uniform(lo, hi))
        rect, normal = _station_rect_against(side, room, along, length, depth)
        if label == "table":  # free-standing: pulled out from the wall
            out = float(rng.uniform(0.7, 1.4))
            rect = (rect[0] + normal[0] * out, rect[1] + normal[1] * out, rect[2], rect[3])
            normal = (-normal[0], -normal[1]) if rng.random() < 0.3 else normal  # worked from the wall side sometimes
        evict = t >= tries // 2  # (the second half: a crowded house's furniture may be moved out of the way)
        if not _rect_clear(S, rect, 0.05, movable=not evict):
            continue
        if not _front_free(S, rect, normal, movable=not evict):
            continue
        if evict:
            _evict(S, rect)
            _evict(S, _front_strip(rect, normal), 0.0)
        x, y, hx, hy = rect
        if label == "conveyor belt":
            conveyor_solids(S, x, y, hx, hy)
        elif label == "shelf":
            shelf_solids(S, x, y, hx, hy)
        else:
            table_solids(S, x, y, hx, hy)
        return Station(label, rect, normal, ri)
    return None


def _free_spot(rng, house: House, occ: Occ, need: float, avoid: Sequence[Tuple[float, float, float]] = (),
               reach: Optional[np.ndarray] = None, tries: int = 400) -> Optional[Tuple[float, float]]:
    """A random floor point with truth clearance >= need, `avoid` circles (x, y, r) kept out, reachable if given."""
    ok = occ.inside & (occ.clear >= need)
    if reach is not None:
        ok &= np.isfinite(reach)
    cand = np.argwhere(ok)
    if not len(cand):
        return None
    for _ in range(tries):
        i, j = cand[int(rng.integers(len(cand)))]
        x, y = float(occ.xs[i]), float(occ.ys[j])
        if all(math.hypot(x - ax, y - ay) >= ar for ax, ay, ar in avoid):
            return x, y
    return None


DOOR_KEEP = 1.0  # m each side of a doorway kept free of stations and clutter (the way through stays a way)


def door_keepouts(doors: Sequence["Door"]) -> List[Solid]:
    """Placement-only boxes over each doorway and DOOR_KEEP into both rooms (kind keepout: never part of the house)."""
    out = []
    for k, d in enumerate(doors):
        hx, hy = (DOOR_KEEP, d.width / 2 + 0.15) if d.along == "y" else (d.width / 2 + 0.15, DOOR_KEEP)
        out.append(Solid(f"keepout{k}", d.x, d.y, hx, hy, 0.0, 1.0, kind="keepout"))
    return out


def _reachable(occ: "Occ", home: Sequence[float], stands: Sequence[Sequence[float]]) -> bool:
    """Every stand pose within reach of home (one geodesic sweep from home; a stand within 0.6 m of a reached cell)."""
    d = occ.dist_from(home[0], home[1], PASS_CLEAR)
    for b in stands:
        near = (occ.gx - b[0]) ** 2 + (occ.gy - b[1]) ** 2 <= 0.6 ** 2
        if not np.any(near & np.isfinite(d)):
            return False
    return True


def _add_clutter(rng, sc_solids: List[Solid], house_fn, stations: Dict[str, Station], home: Pose, n_low: int,
                 n_tall: int, avoid: Sequence[Tuple[float, float, float]] = ()) -> Tuple[List[str], List[str]]:
    """Low boxes (half of them near the straight line from home to a station: in the way) and tall boxes, on free
    floor, never on a stand spot or round home; the house must stay passable to every station."""
    low, tall = [], []
    keep_out = [(home[0], home[1], HOME_CLEAR + 0.2)] + [(s.stand[0], s.stand[1], 0.75) for s in stations.values()]
    keep_out += list(avoid)
    house = house_fn()
    occ = Occ(house)
    stands = [st.stand for st in stations.values()]
    for kind, n in (("low", n_low), ("tall", n_tall)):
        k = 0
        for _ in range(n * 30):
            if k >= n:
                break
            h = rng.uniform(*(LOW_BOX_H if kind == "low" else TALL_BOX_H))
            hx, hy = rng.uniform(*(LOW_BOX_HALF if kind == "low" else TALL_BOX_HALF), size=2)
            if kind == "low" and k % 2 == 0 and stations:
                st = list(stations.values())[int(rng.integers(len(stations)))]
                f = rng.uniform(0.35, 0.75)
                px = home[0] + f * (st.stand[0] - home[0]) + rng.normal(0, 0.25)
                py = home[1] + f * (st.stand[1] - home[1]) + rng.normal(0, 0.25)
                if occ.at(px, py) < max(hx, hy) + 0.05 or not any(
                        r[0] < px < r[1] and r[2] < py < r[3] for r in house.rooms):
                    continue
                xy = (px, py)
            else:
                xy = _free_spot(rng, house, occ, max(hx, hy) + 0.25)
                if xy is None:
                    continue
            if any(math.hypot(xy[0] - a, xy[1] - b) < r + max(hx, hy) for a, b, r in keep_out):
                continue
            name = f"{kind}box{k}"
            yaw = float(rng.uniform(-math.pi, math.pi)) if rng.random() < 0.5 else 0.0
            s = Solid(name, xy[0], xy[1], hx, hy, 0.0, h, yaw=yaw, kind="clutter_low" if kind == "low" else "clutter",
                      rgba=(0.62, 0.48, 0.30, 1.0) if kind == "low" else (0.45, 0.40, 0.35, 1.0))
            o2 = occ.add(s)
            if not _reachable(o2, home, stands):
                continue
            sc_solids.append(s)
            occ = o2
            (low if kind == "low" else tall).append(name)
            k += 1
    return low, tall


def _clear_ways(S: List[Solid], rooms, home, stands) -> int:
    """Move the movable furniture off the way from home to each stand it can't reach (the way over walls and stations
    alone, every movable piece within PASS_CLEAR + 0.1 of it goes)."""
    fixed = Occ(House(list(rooms), S, [], (0, 0, 0), {}), skip=_movable)
    d = fixed.dist_from(home[0], home[1], PASS_CLEAR)
    moved = 0
    for b in stands:
        near = ((fixed.gx - b[0]) ** 2 + (fixed.gy - b[1]) ** 2 <= 0.6 ** 2) & np.isfinite(d)
        if not near.any():
            continue
        i, j = np.unravel_index(int(np.argmin(np.where(near, d, np.inf))), d.shape)
        path = []
        for _ in range(4000):  # down the distance field to home
            path.append((float(fixed.xs[i]), float(fixed.ys[j])))
            best = (d[i, j], i, j)
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, c = i + di, j + dj
                    if 0 <= a < d.shape[0] and 0 <= c < d.shape[1] and d[a, c] < best[0]:
                        best = (d[a, c], a, c)
            if best[1:] == (i, j):
                break
            i, j = best[1], best[2]
        r = PASS_CLEAR + 0.1
        for x, y in path[::3]:
            moved += _evict(S, (x, y, r, r), 0.0)
    return moved


def _add_people(rng, house_fn, solids: List[Solid], stations, home, n: int, avoid_more=()) -> List[PersonSpec]:
    """Standing people on free floor, off home and the stand spots and not on the straight lines to the stations (the
    fake vendor's planner doesn't replan round people: one standing on a route would be its artefact, not ours)."""
    out = []
    for k in range(n):
        house = house_fn()
        occ = Occ(house)
        avoid = [(home[0], home[1], 1.5)] + [(s.stand[0], s.stand[1], 1.2) for s in stations.values()] + list(avoid_more)
        for _ in range(60):
            xy = _free_spot(rng, house, occ, 0.6, avoid)
            if xy is None:
                break
            near_line = False
            for st in stations.values():
                ax, ay, bx, by = home[0], home[1], st.stand[0], st.stand[1]
                L2 = (bx - ax) ** 2 + (by - ay) ** 2
                f = max(0.0, min(1.0, ((xy[0] - ax) * (bx - ax) + (xy[1] - ay) * (by - ay)) / max(L2, 1e-9)))
                if math.hypot(ax + f * (bx - ax) - xy[0], ay + f * (by - ay) - xy[1]) < 0.9:
                    near_line = True
            if near_line:
                continue
            name = f"person{k}"
            solids.extend(person_solids(name, xy[0], xy[1]))
            out.append(PersonSpec(name, xy[0], xy[1]))
            break
    return out


def _clutter_people(rng, S, house_fn, stations, home, door_avoid, counts=None):
    """_finish's clutter then people (the draws in the original order: n_low, n_tall, the clutter, n_people)."""
    n_low = int(rng.integers(2, 5)) if counts is None else counts[0]
    n_tall = int(rng.integers(0, 3)) if counts is None else counts[1]
    low, tall = _add_clutter(rng, S, house_fn, stations, home, n_low, n_tall, door_avoid)
    n_people = int(rng.integers(1, 3)) if counts is None else counts[2]
    return low, tall, _add_people(rng, house_fn, S, stations, home, n_people, door_avoid)


def _finish(source: str, seed: int, rooms: List[Tuple], room_rects: List[Tuple], S: List[Solid],
            stations: Dict[str, Station], doors: List[Door], rng, procthor_index=None, notes=None,
            home: Optional[Pose] = None, counts: Optional[Tuple[int, int, int]] = None) -> Optional[Scenario]:
    """Home, clutter, people; the truth landmarks; the checks (every stand spot reachable from home). `counts`: (low
    boxes, tall boxes, people) instead of the drawn ones (sim2-world archetypes)."""
    S[:] = [s for s in S if s.kind != "keepout"]
    door_avoid = [(d.x, d.y, d.width / 2 + DOOR_KEEP) for d in doors]

    def house_fn(home=(0.0, 0.0, 0.0)):
        return House(list(rooms), S, [], home, {})
    for st in stations.values():  # (an import: a chair or a plant on the stand spot is moved off it)
        if source == "procthor":
            _evict(S, (st.stand[0], st.stand[1], 0.45, 0.45), 0.0)
    occ = Occ(house_fn())
    avoid = [(s.stand[0], s.stand[1], 1.0) for s in stations.values()]
    stands = [st.stand for st in stations.values()]
    # one sweep from the first stand: every other stand and home must be in its reach (a crowded import: the
    # furniture on the ways moved out once)
    d0 = None
    for k in range(2):
        d0 = occ.dist_from(stands[0][0], stands[0][1], PASS_CLEAR)
        if all(np.any(((occ.gx - b[0]) ** 2 + (occ.gy - b[1]) ** 2 <= 0.6 ** 2) & np.isfinite(d0)) for b in stands[1:]):
            break
        if source != "procthor" or k:
            return None
        moved = _clear_ways(S, rooms, stands[0], stands[1:])
        if notes is not None and moved:
            notes.append(f"{moved} pieces moved out of the way")
        occ = Occ(house_fn())
    if home is None:
        xy = _free_spot(rng, house_fn(), occ, HOME_CLEAR, avoid, reach=d0)
        if xy is None:
            return None
        home = (xy[0], xy[1], float(rng.uniform(-math.pi, math.pi)))
    elif not np.isfinite(d0[occ.ij(home[0], home[1])]):  # (a fixed home: the real room's taped start)
        return None
    for st in stations.values():  # the stand pose must hold the footprint clear (it parks there)
        if house_fn().footprint_clearance(st.stand) < 0.02:
            return None
    low, tall, people = _clutter_people(rng, S, lambda: house_fn(home), stations, home, door_avoid, counts)
    bx1, by1 = max(r[1] for r in rooms), max(r[3] for r in rooms)
    # the tasks' walker, parked 1 m outside the house until a task uses it (not far: the model's extent sets the depth
    # render's near / far planes -- parked 1 km out, every depth pixel came back garbage)
    S.extend(person_solids(WALKER, bx1 + 1.0, by1 + 1.0))
    lms = []
    surfaces = {}
    for k, st in stations.items():
        x, y, hx, hy = st.rect
        lms.append(Landmark(k, x, y, 0.0, 2 * hx, 2 * hy))
        top = {"table": TABLE["top"], "conveyor belt": CONVEYOR["top"], "shelf": SHELF["decks"][1]}[k]
        surfaces[k] = (x, y, hx, hy, top)
    house = House(list(rooms), S, lms, home, surfaces)
    return Scenario(source, seed, house, stations, doors, people, low, tall, room_rects, procthor_index, notes or [])


# --- procedural rooms ---------------------------------------------------------------------------------------------------
def procedural(seed: int) -> Scenario:
    """One room 5-8 x 4-7 m, or two side by side joined by a 0.75-0.90 m door; the stations spread over them; 1-3
    distractor pieces (a sofa, a cabinet, an armchair); clutter and people (_finish)."""
    for attempt in range(50):
        rng = np.random.default_rng([seed, attempt])
        two = rng.random() < 0.6
        W, H = rng.uniform(5.0, 8.0), rng.uniform(4.0, 7.0)
        rooms = [(0.0, W, 0.0, H)]
        S: List[Solid] = []
        doors: List[Door] = []
        if two:
            W2 = rng.uniform(4.0, 6.5)
            rooms.append((W + WALL_T, W + WALL_T + W2, 0.0, H))
        x_end = rooms[-1][1]
        _wall(S, "wall_s", 0.0 - WALL_T / 2, -WALL_T / 2, x_end + WALL_T / 2, -WALL_T / 2)
        _wall(S, "wall_n", 0.0 - WALL_T / 2, H + WALL_T / 2, x_end + WALL_T / 2, H + WALL_T / 2)
        _wall(S, "wall_w", -WALL_T / 2, 0.0, -WALL_T / 2, H)
        _wall(S, "wall_e", x_end + WALL_T / 2, 0.0, x_end + WALL_T / 2, H)
        if two:
            dw = float(rng.uniform(*DOOR_W))
            dc = float(rng.uniform(dw / 2 + 0.4, H - dw / 2 - 0.4))
            xm = W + WALL_T / 2
            _wall_with_doors(S, "wall_mid", xm, 0.0, xm, H, [(dc, dw)])
            doors.append(Door(xm, dc, dw, "y", (0, 1)))
        S.extend(door_keepouts(doors))
        stations: Dict[str, Station] = {}
        ok = True
        for lab in STATIONS:
            st = _place_station(rng, S, rooms, lab, prefer_room=(1 if two and lab == "shelf" and rng.random() < 0.5
                                                                 else None))
            if st is None:
                ok = False
                break
            stations[lab] = st
        if not ok:
            continue
        for k, (name, hx, hy, h, rgba) in enumerate((("sofa", 0.9, 0.42, 0.8, (0.45, 0.30, 0.55, 1.0)),
                                                     ("cabinet", 0.4, 0.25, 0.9, (0.82, 0.80, 0.74, 1.0)),
                                                     ("armchair", 0.4, 0.4, 0.9, (0.55, 0.35, 0.30, 1.0)))):
            if rng.random() < 0.55:
                room = rooms[int(rng.integers(len(rooms)))]
                for _ in range(40):
                    side = str(rng.choice(["n", "s", "e", "w"]))
                    span = (room[0], room[1]) if side in "ns" else (room[2], room[3])
                    L, D = (2 * hx, 2 * hy)
                    if span[1] - span[0] < L + 0.5:
                        continue
                    rect, _n = _station_rect_against(side, room, float(rng.uniform(span[0] + L / 2 + 0.2,
                                                                                    span[1] - L / 2 - 0.2)), L, D)
                    if _rect_clear(S, rect, 0.10) and all(not _boxes_overlap(
                            Solid("p", *rect, 0, 1), Solid("q", st.rect[0] + st.normal[0] * (abs(st.normal[0]) *
                                                                                              (st.rect[2] + 0.7)),
                                                           st.rect[1] + st.normal[1] * (abs(st.normal[1]) *
                                                                                        (st.rect[3] + 0.7)),
                                                           st.rect[2] + 0.3, st.rect[3] + 0.3, 0, 1))
                            for st in stations.values()):
                        S.append(Solid(name, rect[0], rect[1], rect[2], rect[3], 0.0, h, kind="distractor", rgba=rgba))
                        break
        sc = _finish("proc", seed, rooms, rooms, S, stations, doors, rng)
        if sc is not None:
            return sc
    raise RuntimeError(f"procedural({seed}): no valid room in 50 attempts")


# --- ProcTHOR import -------------------------------------------------------------------------------------------------------
def load_procthor(data_dir: str | Path) -> Tuple[List[dict], Dict[str, dict]]:
    """(houses, assets by id) from the downloaded files (data/procthor10k: val.jsonl.gz, asset-database.json)."""
    d = Path(data_dir)
    with gzip.open(d / "val.jsonl.gz", "rt") as f:
        houses = [json.loads(line) for line in f]
    db = json.loads((d / "asset-database.json").read_text())
    assets = {a["assetId"]: dict(a, type=t) for t, lst in db.items() for a in lst}
    return houses, assets


def small_houses(houses: Sequence[dict], max_rooms: int = MAX_ROOMS, max_area: float = MAX_AREA) -> List[int]:
    """Indices of houses small enough for the bench (rooms, floor area)."""
    out = []
    for i, h in enumerate(houses):
        if len(h["rooms"]) > max_rooms:
            continue
        area = sum(_poly_area([(p["x"], p["z"]) for p in r["floorPolygon"]]) for r in h["rooms"])
        if area <= max_area:
            out.append(i)
    return out


def _poly_area(pts) -> float:
    a = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        a += x0 * y1 - x1 * y0
    return abs(a) / 2


def _in_poly(x, y, pts) -> bool:
    inside = False
    for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def _poly_rects(pts) -> List[Tuple[float, float, float, float]]:
    """A rectilinear polygon cut into rectangles (the grid of its vertex coordinates, merged along x)."""
    xs = sorted({round(p[0], 4) for p in pts})
    ys = sorted({round(p[1], 4) for p in pts})
    out = []
    for a, b in zip(ys, ys[1:]):
        row = [(x0, x1) for x0, x1 in zip(xs, xs[1:]) if _in_poly((x0 + x1) / 2, (a + b) / 2, pts)]
        merged: List[List[float]] = []
        for x0, x1 in row:
            if merged and abs(merged[-1][1] - x0) < 1e-6:
                merged[-1][1] = x1
            else:
                merged.append([x0, x1])
        out += [(m[0], m[1], a, b) for m in merged]
    return out


def from_procthor(index: int, houses: Sequence[dict], assets: Dict[str, dict], seed: Optional[int] = None) -> Scenario:
    """ProcTHOR-10k val house `index` as a bench scenario (module doc). `seed` (default: the index) draws the door
    widths, the stations' placement where needed, the clutter and the people."""
    h = houses[index]
    seed = index if seed is None else seed
    for attempt in range(30):
        rng = np.random.default_rng([seed, 1000 + attempt])
        sc = _import(h, assets, rng, seed, index)
        if sc is not None:
            return sc
    raise RuntimeError(f"procthor house {index}: no valid layout in 30 attempts")


def _import(h: dict, assets: Dict[str, dict], rng, seed: int, index: int) -> Optional[Scenario]:
    notes: List[str] = []
    rooms: List[Tuple] = []
    room_rects: List[Tuple] = []
    room_of: Dict[str, int] = {}
    for k, r in enumerate(h["rooms"]):
        pts = [(p["x"], p["z"]) for p in r["floorPolygon"]]
        rects = _poly_rects(pts)
        rooms += rects
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        room_rects.append((min(xs), max(xs), min(ys), max(ys)))
        room_of[r["id"]] = k
    S: List[Solid] = []
    # walls: each line once, door holes cut
    walls: Dict[Tuple, dict] = {}
    by_id: Dict[str, Tuple] = {}
    for w in h["walls"]:
        base = [(p["x"], p["z"]) for p in w["polygon"] if abs(p["y"]) < 1e-6]
        if len(base) < 2:
            continue
        (ax, ay), (bx, by) = base[0], base[1]
        key = tuple(sorted(((round(ax, 3), round(ay, 3)), (round(bx, 3), round(by, 3)))))
        by_id[w["id"]] = key
        walls.setdefault(key, {"a": (ax, ay), "b": (bx, by), "holes": []})
    doors: List[Door] = []
    for dr in h.get("doors", []):
        key = by_id.get(dr["wall0"])
        if key is None or dr.get("room0") == dr.get("room1"):  # (room0 == room1: the house's front door to outside)
            continue
        wall = walls[key]
        hp = dr["holePolygon"]
        # the hole's x offsets run along wall0 from its first base point
        wid = next(w for w in h["walls"] if w["id"] == dr["wall0"])
        base = [(p["x"], p["z"]) for p in wid["polygon"] if abs(p["y"]) < 1e-6]
        (ax, ay), (bx, by) = base[0], base[1]
        L = math.hypot(bx - ax, by - ay)
        c = (hp[0]["x"] + hp[1]["x"]) / 2
        width = float(rng.uniform(*DOOR_W))
        c = min(max(c, width / 2 + 0.1), L - width / 2 - 0.1)
        # into the stored wall's own direction
        if math.dist(wall["a"], (ax, ay)) > 1e-3:
            c = L - c
        wall["holes"].append((c, width))
        ux, uy = (wall["b"][0] - wall["a"][0]) / L, (wall["b"][1] - wall["a"][1]) / L
        doors.append(Door(wall["a"][0] + ux * c, wall["a"][1] + uy * c, width, "x" if abs(uy) < 1e-6 else "y",
                          (room_of.get(dr.get("room0"), 0), room_of.get(dr.get("room1"), 0))))
    for k, (key, wall) in enumerate(walls.items()):
        (ax, ay), (bx, by) = wall["a"], wall["b"]
        if abs(ax - bx) > 1e-3 and abs(ay - by) > 1e-3:
            notes.append("a slanted wall skipped")
            continue
        _wall_with_doors(S, f"wall{k}", ax, ay, bx, by, wall["holes"])
    S.extend(door_keepouts(doors))
    # objects
    tables, shelving = [], []
    n_dist: Dict[str, int] = {}
    for o in h["objects"]:
        a = assets.get(o["assetId"])
        if a is None:
            continue
        t = a["type"]
        if t in SKIP_TYPES:
            continue
        bb = a["boundingBox"]
        cy = o["position"]["y"]
        z0, z1 = cy - bb["y"] / 2, cy + bb["y"] / 2
        if z0 > 0.30 or bb["x"] * bb["z"] < 0.02 or z1 < 0.05:
            continue
        rot = float(o["rotation"]["y"]) % 360.0
        hx, hy, yaw = bb["x"] / 2, bb["z"] / 2, 0.0
        q = round(rot / 90.0)
        if abs(rot - 90.0 * q) < 2.0:
            if q % 2:
                hx, hy = hy, hx
        else:
            yaw = -math.radians(rot)
        x, y = o["position"]["x"], o["position"]["z"]
        name = f"o{len(S)}_{t}"
        z0 = 0.0
        if t in TABLE_TYPES and yaw == 0.0:
            tables.append((x, y, hx, hy, z1, name))
            continue
        if t in SHELVING and yaw == 0.0:
            shelving.append((x, y, hx, hy, z1, name))
            continue
        if t in LEGGED and yaw == 0.0 and min(hx, hy) > 0.12:
            table_solids(S, x, y, hx, hy, top=z1, label=None, name=name, rgba=(0.55, 0.45, 0.35, 1.0))
            for s in S[-5:]:
                s.kind = "furniture"
            continue
        label = LABEL_OF.get(t)
        kind = "furniture"
        if t in DISTRACTOR_OF:
            base_nm = DISTRACTOR_OF[t]
            n = n_dist.get(base_nm, 0)
            n_dist[base_nm] = n + 1
            name = base_nm if n == 0 else f"{base_nm}{n}"
            kind = "distractor"
        S.append(Solid(name, x, y, hx, hy, z0, z1, yaw=yaw, label=label, kind=kind, rgba=(0.62, 0.60, 0.56, 1.0),
                       group=label or name))
    stations: Dict[str, Station] = {}
    if any(r[1] - r[0] < 2.2 or r[3] - r[2] < 2.2 for r in room_rects):
        pass  # (small rooms are fine: a bathroom; stations go where they fit)
    # the table: the house's largest dining table / desk whose face has room in front; the others unlabelled
    tables.sort(key=lambda t: -t[2] * t[3])
    for x, y, hx, hy, top, name in tables:
        rect = (x, y, hx, hy)
        if "table" not in stations and 0.6 <= top <= 0.95 and _rect_clear(_no_chairs(S), rect, 0.02):
            for normal in _normals_by_room(rect, rng):
                if _front_free(_no_chairs(S), rect, normal):
                    # the chairs at that side pushed away (someone works there): every chair group touching the strip
                    strip = _front_strip(rect, normal)
                    gone = {c.group for c in S if _is_chair(c) and _boxes_overlap(Solid("s", *strip, 0, 1), c)}
                    gone |= {c.group for c in S if _is_chair(c) and _boxes_overlap(Solid("t", *rect, 0, 1), c)}
                    S[:] = [c for c in S if c.group not in gone]
                    if not _front_free(S, rect, normal):
                        continue
                    table_solids(S, x, y, hx, hy, top=top)
                    stations["table"] = Station("table", rect, normal, _room_index(room_rects, x, y))
                    break
            if "table" in stations:
                continue
        table_solids(S, x, y, hx, hy, top=top, label=None, name=name, rgba=(0.55, 0.45, 0.35, 1.0))
    for x, y, hx, hy, top, name in shelving:
        rect = (x, y, hx, hy)
        if "shelf" not in stations and _rect_clear(S, rect, 0.02):
            for normal in _normals_by_room(rect, rng):
                if _front_free(S, rect, normal):
                    shelf_solids(S, x, y, hx, hy, decks=tuple(z for z in SHELF["decks"] if z < top + 0.05) or (top,))
                    stations["shelf"] = Station("shelf", rect, normal, _room_index(room_rects, x, y))
                    break
            if "shelf" in stations:
                continue
        S.append(Solid(name, x, y, hx, hy, 0.0, top, kind="furniture", rgba=(0.6, 0.6, 0.6, 1.0)))
    for lab in STATIONS:
        if lab in stations:
            continue
        st = _place_station(rng, S, room_rects, lab)
        if st is None:
            return None
        notes.append(f"{lab} added")
        stations[lab] = st
    return _finish("procthor", seed, rooms, room_rects, S, stations, doors, rng, index, notes)


def _room_index(room_rects, x, y) -> int:
    for k, r in enumerate(room_rects):
        if r[0] <= x <= r[1] and r[2] <= y <= r[3]:
            return k
    return 0


def _normals_by_room(rect, rng) -> List[Tuple[float, float]]:
    """A table's faces, long faces first (a person works at a table's long side), in random order within that."""
    x, y, hx, hy = rect
    long_ = [(0.0, 1.0), (0.0, -1.0)] if hx >= hy else [(1.0, 0.0), (-1.0, 0.0)]
    short = [(1.0, 0.0), (-1.0, 0.0)] if hx >= hy else [(0.0, 1.0), (0.0, -1.0)]
    rng.shuffle(long_)
    rng.shuffle(short)
    return long_ + short


# --- the one entry point ---------------------------------------------------------------------------------------------------
_PROCTHOR_CACHE: Dict[str, Tuple] = {}


def _code_hash() -> str:
    import hashlib

    h = hashlib.sha1()
    for f in (Path(__file__), Path(__file__).with_name("house_twin.py"), Path(__file__).with_name("simbench_room1.py"),
              *(Path(__file__).with_name(f"simbench_{k}.py") for k in ("worlds", "archetypes", "materials"))):
        h.update(f.read_bytes())
    return h.hexdigest()[:10]


def scenario(source: str, seed: int, data_dir: str | Path = "data/procthor10k",
             cache_dir: Optional[str | Path] = None) -> Scenario:
    """`proc`: procedural(seed). `procthor`: the seed-th small house of ProcTHOR-10k val (small_houses order), its
    clutter drawn from the seed. `cache_dir`: a pickle per (source, seed, this generator's code) is kept there (the
    bench's tasks share a room; an import can take seconds)."""
    import pickle

    path = None
    if cache_dir is not None:
        path = Path(cache_dir) / f"{source}_{seed}_{_code_hash()}.pkl"
        if path.exists():
            try:
                return pickle.loads(path.read_bytes())
            except Exception:  # noqa: BLE001 -- a torn write: build it again
                pass
    sc = _scenario(source, seed, data_dir)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".tmp{id(sc)}")
        tmp.write_bytes(pickle.dumps(sc))
        tmp.replace(path)
    return sc


WORLD_SOURCES = ("office", "cafe", "corridor", "lobby", "warehouse", "proc2", "procthor2")  # simbench_worlds.SOURCES


def _scenario(source: str, seed: int, data_dir) -> Scenario:
    if source in WORLD_SOURCES:  # sim2-world: an archetype / our rooms made imperfect (simbench_worlds)
        from roplay.runtime.navigation.simbench_worlds import make

        return make(source, seed, data_dir)
    if source == "room1real":  # robot 1's real room from map 4 (simbench_room1)
        from roplay.runtime.navigation.simbench_room1 import room1_real

        return room1_real(seed)
    if source == "proc":
        return procedural(seed)
    key = str(data_dir)
    if key not in _PROCTHOR_CACHE:
        houses, assets = load_procthor(data_dir)
        _PROCTHOR_CACHE[key] = (houses, assets, small_houses(houses))
    houses, assets, small = _PROCTHOR_CACHE[key]
    err = None
    for k in range(6):  # (a house no layout fits -- ~20 %: too crowded for the conveyor -- gives way to another)
        idx = small[(seed + 7919 * k) % len(small)]
        try:
            return from_procthor(idx, houses, assets, seed)
        except RuntimeError as e:
            err = e
    raise RuntimeError(f"procthor seed {seed}: {err}")


__all__ = ["Door", "Occ", "PersonSpec", "STATIONS", "Scenario", "Station", "from_procthor", "load_procthor",
           "person_solids", "procedural", "scenario", "shortest_path_m", "small_houses"]
