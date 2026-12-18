"""Venues: the room, its tables and the stations the robot drives to.

    python -m roplay.sim.venue demo_booth --png plan.png      # floor plan of a venue file
    python -m roplay.sim.venue --random 0-8 --png plans.png   # made-up booths, one per seed

A venue file (configs/venues/*.yaml) is the single description of a place, shared by the sim (it
builds the world from it) and, later, the real robot (station names become places to drive to).
`random_booth(rng)` invents booths from the same station roles for robustness testing. Both go
through `check()`: the robot fits at every station and can drive from home to each of them.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel

from roplay.embodiment.profile import REPO_ROOT

VENUE_DIR = REPO_ROOT / "configs" / "venues"
ROBOT_RADIUS = 0.40  # base footprint: 0.40 m to the front, 0.39 back, 0.33 to the sides
ROBOT_FRONT_X = 0.40
GRID_RES = 0.05
# Before tucking its arms the robot backs straight away from the table this far, so the grippers
# (0.81 m ahead of the base at the ready pose, table edge at `standoff`) clear the table first.
TUCK_BACKOFF = 0.42
# A stand spot with no table (the trash spot) is reached by driving in along the last leg and
# turning there: the footprint's corners sweep a circle this big (0.40 front, 0.33 sides).
TURN_RADIUS = 0.52
Role = Literal["counter", "drinks", "fries", "burgers", "trash", "table", "shelf"]  # table: demo 1's work table
# shelf: a free-standing wire shelf (several wire decks one above the other, posts at the corners)
FOOD_ROLES = ("drinks", "fries", "burgers")


class Pose2D(BaseModel):
    x: float
    y: float
    yaw: float  # rad


class Table(BaseModel):
    name: str
    pose: Pose2D  # centre of the top; yaw = the direction the robot faces when working at it
    size: tuple[float, float]  # depth (along yaw), length
    height: float  # its top: for a shelf, the top of the highest deck
    rgba: list[float] = [0.75, 0.75, 0.78, 1.0]
    # a wire shelf: the top of each wire deck above the floor, low to high (empty: a solid table).
    # The twin builds and grades with these; the robot finds the decks by depth (an answer key).
    levels: list[float] = []
    # A tilted top (the eyes' fitted plane, 12-15: the real table reads 1.4-2.1 deg): `height` is the top at the
    # centre (pose x, y), the top plane's upward normal is (tan pitch, tan roll, 1) normalised, world frame (tilt_normal).
    # 0, 0: level, as every table was before (a solid table only; a shelf is always level).
    pitch: float = 0.0
    roll: float = 0.0

    @property
    def is_shelf(self) -> bool:
        return bool(self.levels)

    def top_at(self, x, y):
        """The top's height over world (x, y) (its tilted plane; `height` when level)."""
        return self.height - math.tan(self.pitch) * (np.asarray(x, float) - self.pose.x) \
            - math.tan(self.roll) * (np.asarray(y, float) - self.pose.y)

    def surfaces(self) -> list[float]:
        """Heights things can stand on: every deck of a shelf, else the table top."""
        return list(self.levels) if self.levels else [self.height]

    def surface_under(self, z: float, tol: float = 0.02) -> float | None:
        """The surface a point at height z rests on or hangs above (the highest one at or below it)."""
        below = [h for h in self.surfaces() if h <= z + tol]
        return max(below) if below else None

    def headroom(self, surface: float) -> float:
        """Free height above a surface, up to the next deck (a table or the top deck: 0.4 m)."""
        above = [h for h in self.surfaces() if h > surface + 1e-6]
        return min(above) - surface if above else 0.4

    def holds(self, p, margin: float = 0.02) -> bool:
        """Is a body centre at world point p resting on this table / one of its decks?"""
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        dx, dy = p[0] - self.pose.x, p[1] - self.pose.y
        u, v = c * dx + s * dy, -s * dx + c * dy
        if abs(u) > self.size[0] / 2 + margin or abs(v) > self.size[1] / 2 + margin:
            return False
        h = self.surface_under(float(p[2]), tol=-0.01)
        return h is not None and p[2] < h + self.headroom(h)

    def to_world(self, u: float, v: float) -> tuple[float, float]:
        """Table frame (u: from the front edge into the table, v: along it, left +) -> world xy."""
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        lx, ly = u - self.size[0] / 2, v
        return self.pose.x + c * lx - s * ly, self.pose.y + s * lx + c * ly


def tilt_normal(pitch: float, roll: float) -> np.ndarray:
    """A tilted top's upward unit normal from its pitch / roll (rad): pitch = atan2(nx, nz) (+: the top falls
    away from the robot, +x), roll = atan2(ny, nz) (+: it falls to the left, +y)."""
    n = np.array([math.tan(pitch), math.tan(roll), 1.0])
    return n / np.linalg.norm(n)


def tilt_from_normal(n) -> tuple[float, float]:
    """(pitch, roll) rad of an upward plane normal (the inverse of tilt_normal)."""
    n = np.asarray(n, float)
    if n[2] < 0:
        n = -n
    return float(math.atan2(n[0], n[2])), float(math.atan2(n[1], n[2]))


def quat_z_to(n) -> list[float]:
    """The shortest rotation taking +z to the unit vector n, as a MuJoCo quaternion [w, x, y, z]."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    ax = np.array([-n[1], n[0], 0.0])  # z x n
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    a = math.atan2(s, float(n[2]))
    ax /= s
    return [math.cos(a / 2), *(ax * math.sin(a / 2)).tolist()]


BIN_WALL = 0.008  # m: the twin bin's wall and floor thickness (a box bin's always were 8 mm)


def bin_half_at(size, bottom, zrel):
    """Outer half extents (x, y) of a bin at height(s) `zrel` above its bottom: the rim (`size`'s x, y: the
    outer top rectangle) at the top, `bottom` (outer bottom footprint x, y; None: a box, walls straight
    down) at its foot, straight walls between (a tub). zrel is clipped to the bin's height."""
    hx, hy, h = float(size[0]) / 2, float(size[1]) / 2, float(size[2])
    if bottom is None:
        return np.full(np.shape(zrel), hx), np.full(np.shape(zrel), hy)
    f = np.clip(np.asarray(zrel, float) / max(h, 1e-6), 0.0, 1.0)
    bx, by = float(bottom[0]) / 2, float(bottom[1]) / 2
    return bx + (hx - bx) * f, by + (hy - by) * f


class Bin(BaseModel):
    pose: Pose2D
    size: tuple[float, float, float]  # x, y, height (x, y: the outer top rectangle, its rim)
    z: float = 0.0  # its bottom: 0 on the floor, the table height when it stands on a table
    # a tub: its outer bottom footprint (x, y), walls straight from there up to the rim (sloping outward);
    # None: a box (walls straight down from the rim)
    bottom: tuple[float, float] | None = None
    wall: float = BIN_WALL  # wall and floor thickness
    # why this bin isn't a real one (a tabletop scene whose eyes saw no bin: BinMeas.fit.absent, a placeholder
    # the format needs), else None. Never a drop target: SimSkills.discard / rehearse refuse with a spoken reason.
    absent: str | None = None

    def half_at(self, zrel):
        """Outer half extents (x, y) at height(s) zrel above its bottom (bin_half_at)."""
        return bin_half_at(self.size, self.bottom, zrel)


class Station(BaseModel):
    name: str
    role: Role
    stand: Pose2D  # where base_link parks to work here
    table: str | None = None


class Venue(BaseModel):
    venue_id: str
    size: tuple[float, float]
    wall_height: float
    standoff: float
    home: Pose2D
    tables: dict[str, Table]
    bin: Bin
    stations: dict[str, Station]

    # ------------------------------------------------------------------ geometry --
    def obstacles(self) -> list[tuple[str, Pose2D, tuple[float, float]]]:
        """Everything the base can't drive into, as rectangles (name, centre pose, x/y size).

        The front (+x) side is the customer's: a no-go line even where there's no counter."""
        X, Y = self.size
        t = 0.05
        out = [(n, tb.pose, tb.size) for n, tb in self.tables.items()]
        out.append(("bin", self.bin.pose, self.bin.size[:2]))
        out += [("wall_left", Pose2D(x=0, y=Y / 2 + t / 2, yaw=0), (X + 2 * t, t)),
                ("wall_right", Pose2D(x=0, y=-Y / 2 - t / 2, yaw=0), (X + 2 * t, t)),
                ("wall_back", Pose2D(x=-X / 2 - t / 2, y=0, yaw=0), (t, Y + 2 * t)),
                ("customer_side", Pose2D(x=X / 2 + t / 2, y=0, yaw=0), (t, Y + 2 * t))]
        return out

    def clearance(self, x, y, skip: tuple[str, ...] = ()) -> np.ndarray:
        """Distance from points to the nearest obstacle (vectorized over x, y)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        best = np.full(np.broadcast(x, y).shape, np.inf)
        for name, pose, size in self.obstacles():
            if name in skip:
                continue
            best = np.minimum(best, _dist_to_rect(x, y, pose, size))
        return best

    def free_grid(self, radius: float = ROBOT_RADIUS, res: float = GRID_RES):
        """Cells where the robot's centre can be: (mask, xs, ys)."""
        X, Y = self.size
        xs = np.arange(-X / 2 + res / 2, X / 2, res)
        ys = np.arange(-Y / 2 + res / 2, Y / 2, res)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        return self.clearance(gx, gy) > radius, xs, ys

    def room_behind(self, pose: Pose2D, want: float = TUCK_BACKOFF, step: float = 0.02) -> float:
        """How far (up to `want`) the robot can reverse straight back from pose and still fit."""
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        t = np.append(np.arange(0.0, want, step), want)
        ok = self.clearance(pose.x - t * c, pose.y - t * s) >= ROBOT_RADIUS - 1e-6
        bad = np.nonzero(~ok)[0]
        return float(want if not len(bad) else t[max(bad[0] - 1, 0)] if bad[0] else 0.0)

    def check(self) -> list[str]:
        """Problems that make the venue unusable (empty = fine)."""
        problems = []
        obs = self.obstacles()
        for i, (n1, p1, s1) in enumerate(obs):  # furniture must not overlap
            for n2, p2, s2 in obs[i + 1:]:
                if n1.startswith(("wall", "customer")) and n2.startswith(("wall", "customer")):
                    continue
                if _rects_overlap(p1, s1, p2, s2, margin=-0.002):  # touching is fine
                    problems.append(f"{n1} overlaps {n2}")
        mask, xs, ys = self.free_grid()
        cell = lambda p: (int(np.argmin(np.abs(xs - p.x))), int(np.argmin(np.abs(ys - p.y))))  # noqa: E731
        if not mask[cell(self.home)]:
            problems.append("home is not free")
            return problems
        reach = _flood(mask, cell(self.home))
        for st in self.stations.values():
            if float(self.clearance(st.stand.x, st.stand.y)) < ROBOT_RADIUS:
                problems.append(f"robot doesn't fit at station {st.name}")
            elif not reach[cell(st.stand)]:
                problems.append(f"station {st.name} can't be reached from home")
            elif st.table and self.room_behind(st.stand) < TUCK_BACKOFF - 1e-6:
                problems.append(f"no room to back away from station {st.name}")
            elif not st.table and float(self.clearance(st.stand.x, st.stand.y)) < TURN_RADIUS - 1e-6:
                problems.append(f"no room to turn at station {st.name} "
                                f"({float(self.clearance(st.stand.x, st.stand.y)) * 100:.0f} cm, need {TURN_RADIUS * 100:.0f})")
        roles = {st.role for st in self.stations.values()}
        missing = {"counter", "trash", *FOOD_ROLES} - roles
        if missing:
            problems.append(f"missing stations: {sorted(missing)}")
        return problems


def _dist_to_rect(x, y, pose: Pose2D, size) -> np.ndarray:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    dx, dy = np.asarray(x) - pose.x, np.asarray(y) - pose.y
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    ex = np.maximum(np.abs(lx) - size[0] / 2, 0)
    ey = np.maximum(np.abs(ly) - size[1] / 2, 0)
    return np.hypot(ex, ey)


def _corners(pose: Pose2D, size) -> np.ndarray:
    c, s = math.cos(pose.yaw), math.sin(pose.yaw)
    hx, hy = size[0] / 2, size[1] / 2
    local = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return local @ np.array([[c, s], [-s, c]]) + [pose.x, pose.y]


def _rects_overlap(p1, s1, p2, s2, margin: float = 0.0) -> bool:
    """Separating-axis test for two rotated rectangles."""
    a, b = _corners(p1, s1), _corners(p2, s2)
    for poly in (a, b):
        for i in range(4):
            e = poly[(i + 1) % 4] - poly[i]
            n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
            pa, pb = a @ n, b @ n
            if pa.max() + margin <= pb.min() or pb.max() + margin <= pa.min():
                return False
    return True


def _flood(mask: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    seen = np.zeros_like(mask)
    seen[start] = True
    q = deque([start])
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and not seen[a, b]:
                seen[a, b] = True
                q.append((a, b))
    return seen


def stand_in_front(table: Table, standoff: float) -> Pose2D:
    c, s = math.cos(table.pose.yaw), math.sin(table.pose.yaw)
    fx, fy = table.to_world(0.0, 0.0)
    return Pose2D(x=fx - c * standoff, y=fy - s * standoff, yaw=table.pose.yaw)


# --------------------------------------------------------------------------- loading --

def load_venue(name_or_path: str | Path) -> Venue:
    p = Path(name_or_path)
    if not p.suffix:
        p = VENUE_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(p.read_text())
    tables = {}
    for name, t in raw["tables"].items():
        levels = sorted(float(h) for h in t.get("levels") or [])
        tables[name] = Table(name=name, pose=Pose2D(x=t["centre"][0], y=t["centre"][1], yaw=math.radians(t["facing"])),
                             size=(t["depth"], t["length"]), height=float(t.get("height") or max(levels)),
                             levels=levels)
    b = raw["bin"]
    bin_ = Bin(pose=Pose2D(x=b["centre"][0], y=b["centre"][1], yaw=math.radians(b.get("facing", 0))),
               size=tuple(b["size"]))
    stations = {}
    for name, st in raw["stations"].items():
        if "stand" in st:
            x, y, deg = st["stand"]
            stand = Pose2D(x=x, y=y, yaw=math.radians(deg))
        else:
            stand = stand_in_front(tables[st["table"]], raw["standoff"])
        stations[name] = Station(name=name, role=st["role"], stand=stand, table=st.get("table"))
    hx, hy, hdeg = raw["home"]
    return Venue(venue_id=raw["venue_id"], size=tuple(raw["size"]), wall_height=raw["wall_height"],
                 standoff=raw["standoff"], home=Pose2D(x=hx, y=hy, yaw=math.radians(hdeg)),
                 tables=tables, bin=bin_, stations=stations)


def load_roles(path: Path = VENUE_DIR / "roles.yaml") -> dict:
    return yaml.safe_load(path.read_text())


def jitter(venue: Venue, rng, pos: float = 0.03, yaw_deg: float = 2.0, height: float = 0.01) -> Venue:
    """The real place, a little off: furniture moved a few cm since it was measured.

    Stand spots stay where the file says (that's where the robot will drive), so the robot ends up
    slightly closer / further / skewed relative to each table, like on a real day."""
    v = venue.model_copy(deep=True)
    for t in v.tables.values():
        if t.is_shelf:  # jitter_shelves: its own draws, so adding a shelf leaves every other draw as it was
            continue
        t.pose.x += float(rng.uniform(-pos, pos))
        t.pose.y += float(rng.uniform(-pos, pos))
        t.pose.yaw += math.radians(float(rng.uniform(-yaw_deg, yaw_deg)))
        t.height += float(rng.uniform(-height, height))
    v.bin.pose.x += float(rng.uniform(-pos, pos))
    v.bin.pose.y += float(rng.uniform(-pos, pos))
    _unwall(v)
    return v


def jitter_shelves(venue: Venue, rng, pos: float = 0.03, yaw_deg: float = 2.0, level: float = 0.01) -> Venue:
    """jitter() for the shelves (from their own random stream): moved a few cm, decks a cm off."""
    v = venue.model_copy(deep=True)
    for t in v.tables.values():
        if not t.is_shelf:
            continue
        t.pose.x += float(rng.uniform(-pos, pos))
        t.pose.y += float(rng.uniform(-pos, pos))
        t.pose.yaw += math.radians(float(rng.uniform(-yaw_deg, yaw_deg)))
        t.levels = [round(h + float(rng.uniform(-level, level)), 4) for h in t.levels]
        t.height = max(t.levels)
    _unwall(v)
    return v


def _unwall(v: Venue) -> None:
    """Furniture can't go through walls: slide anything that pokes into one back out of it."""
    walls = [(p, s) for n, p, s in v.obstacles() if n.startswith(("wall", "customer"))]
    for obj in [*v.tables.values(), v.bin]:
        size = obj.size[:2]
        for _ in range(40):
            hit = [(p, s) for p, s in walls if _rects_overlap(obj.pose, size, p, s, margin=-0.002)]
            if not hit:
                break
            for p, _s in hit:  # step away from the wall's centre line
                dx, dy = obj.pose.x - p.x, obj.pose.y - p.y
                if abs(p.x) > abs(p.y):  # back / customer wall: move in x
                    obj.pose.x += 0.005 * math.copysign(1, dx)
                else:
                    obj.pose.y += 0.005 * math.copysign(1, dy)


# ------------------------------------------------------------------- random booths --

def _u(rng, lo, hi) -> float:
    return float(rng.uniform(lo, hi))


def random_booth(rng, max_tries: int = 200, table_height=(0.72, 0.80)) -> Venue:
    """A made-up booth: counter on the open front, drinks/fries/burgers on the other walls in a
    random order, the bin beside the counter or beside another table. Retries until `check()` passes."""
    for _ in range(max_tries):
        v = _random_booth_once(rng, table_height)
        if v is not None and not v.check():
            return v
    raise RuntimeError("couldn't make a valid booth")


class _Layout:
    """Furniture placed so far + their stand spots; each new piece is checked as it's added."""

    def __init__(self, X, Y):
        t = 0.05
        self.rects = [(Pose2D(x=0, y=Y / 2 + t / 2, yaw=0), (X + 2 * t, t)),
                      (Pose2D(x=0, y=-Y / 2 - t / 2, yaw=0), (X + 2 * t, t)),
                      (Pose2D(x=-X / 2 - t / 2, y=0, yaw=0), (t, Y + 2 * t)),
                      (Pose2D(x=X / 2 + t / 2, y=0, yaw=0), (t, Y + 2 * t))]
        self.stands: list[tuple[Pose2D, float]] = []

    def fits(self, pose: Pose2D, size, stand: Pose2D | None, stand_r: float = ROBOT_RADIUS + 0.01) -> bool:
        """stand_r: room the stand spot needs (TURN_RADIUS for one with no table)."""
        if any(_rects_overlap(pose, size, p, s, margin=-0.002) for p, s in self.rects):
            return False
        if any(float(_dist_to_rect(st.x, st.y, pose, size)) < r for st, r in self.stands):
            return False
        if stand is not None:
            rects = [*self.rects, (pose, size)]
            if any(float(_dist_to_rect(stand.x, stand.y, p, s)) < stand_r for p, s in rects):
                return False
        return True

    def add(self, pose, size, stand, stand_r: float = ROBOT_RADIUS + 0.01):
        self.rects.append((pose, size))
        if stand is not None:
            self.stands.append((stand, stand_r))



def _random_booth_once(rng, table_height, tries: int = 60) -> Venue | None:
    X, Y = _u(rng, 2.6, 3.6), _u(rng, 2.6, 3.6)
    standoff = _u(rng, ROBOT_FRONT_X + 0.04, ROBOT_FRONT_X + 0.10)
    h = lambda: _u(rng, *table_height)  # noqa: E731
    lay = _Layout(X, Y)
    tables: dict[str, Table] = {}
    stands: dict[str, Pose2D] = {}

    cd, cl = _u(rng, 0.55, 0.7), _u(rng, 1.1, min(1.7, Y - 1.0))
    cy = _u(rng, -(Y - cl) / 2 + 0.45, (Y - cl) / 2 - 0.45) if Y - cl > 0.9 else 0.0
    tables["counter"] = Table(name="counter", pose=Pose2D(x=X / 2 - cd / 2, y=cy, yaw=0.0), size=(cd, cl), height=h())
    stands["counter"] = stand_in_front(tables["counter"], standoff)
    lay.add(tables["counter"].pose, tables["counter"].size, stands["counter"])

    slots = ["left", "right", "back"]
    rng.shuffle(slots)
    for role, slot in zip(FOOD_ROLES, slots, strict=True):
        for _ in range(tries):
            d, ln = _u(rng, 0.45, 0.6), _u(rng, 0.8, 1.2)
            if slot == "back":
                along = _u(rng, -(Y - ln) / 2 + 0.05, (Y - ln) / 2 - 0.05)
                pose = Pose2D(x=-X / 2 + d / 2, y=along, yaw=math.pi)
            else:
                sgn = 1 if slot == "left" else -1
                lo, hi = -X / 2 + ln / 2 + 0.05, X / 2 - cd - ln / 2 - 0.05
                if hi <= lo:
                    continue
                pose = Pose2D(x=_u(rng, lo, hi), y=sgn * (Y / 2 - d / 2), yaw=sgn * math.pi / 2)
            t = Table(name=role, pose=pose, size=(d, ln), height=h())
            st = stand_in_front(t, standoff)
            if lay.fits(t.pose, t.size, st):
                tables[role], stands[role] = t, st
                lay.add(t.pose, t.size, st)
                break
        else:
            return None

    for _ in range(tries):
        bs = (_u(rng, 0.3, 0.4), _u(rng, 0.3, 0.4), _u(rng, 0.45, 0.6))
        if rng.random() < 0.7:  # front corner next to the counter's end
            sgn = 1 if rng.random() < 0.5 else -1
            by = cy + sgn * (cl / 2 + bs[1] / 2 + _u(rng, 0.03, 0.15))
            bin_pose = Pose2D(x=X / 2 - bs[0] / 2 - _u(rng, 0.03, 0.15), y=by, yaw=0.0)
        else:  # beside the end of a food table, on the floor
            t = tables[FOOD_ROLES[rng.integers(3)]]
            sgn = 1 if rng.random() < 0.5 else -1
            bx, by = t.to_world(t.size[0] / 2, sgn * (t.size[1] / 2 + bs[1] / 2 + _u(rng, 0.03, 0.15)))
            bin_pose = Pose2D(x=bx, y=by, yaw=t.pose.yaw)
        # trash stand: face the bin from the booth's inside
        to_c = np.array([-bin_pose.x, -bin_pose.y])
        to_c /= np.linalg.norm(to_c)
        reach = TURN_RADIUS + max(bs[:2]) / 2 + 0.03  # bin edge just outside the turning circle
        trash = Pose2D(x=bin_pose.x + to_c[0] * reach, y=bin_pose.y + to_c[1] * reach,
                       yaw=math.atan2(-to_c[1], -to_c[0]))
        if lay.fits(bin_pose, bs[:2], trash, stand_r=TURN_RADIUS + 0.01):
            break
    else:
        return None
    stations = {n: Station(name=n, role=n, stand=stands[n], table=n) for n in tables}
    stations["trash"] = Station(name="trash", role="trash", stand=trash)
    home = Pose2D(x=_u(rng, -0.2, 0.2), y=_u(rng, -0.2, 0.2), yaw=0.0)
    return Venue(venue_id="random_booth", size=(X, Y), wall_height=1.0, standoff=standoff, home=home,
                 tables=tables, bin=Bin(pose=bin_pose, size=bs), stations=stations)


# ----------------------------------------------------------------------- floor plan --

def plot(venue: Venue, ax, items=None, title: str | None = None) -> None:
    """Top-down floor plan: walls, tables, bin, free space, stand spots (robot outline + arrow)."""
    from matplotlib.patches import Circle, Polygon, Rectangle

    X, Y = venue.size
    mask, xs, ys = venue.free_grid()
    ax.imshow(mask.T, origin="lower", extent=(-X / 2, X / 2, -Y / 2, Y / 2), cmap="Greens", alpha=0.18,
              vmin=0, vmax=1)
    ax.add_patch(Rectangle((X / 2, -Y / 2 - 0.3), 0.6, Y + 0.6, color="#f3d9c0", zorder=0))
    ax.text(X / 2 + 0.3, 0, "customer", rotation=90, ha="center", va="center", fontsize=8, color="#8a5a2b")
    for xs_, ys_ in (([-X / 2, X / 2], [Y / 2, Y / 2]), ([-X / 2, X / 2], [-Y / 2, -Y / 2]),
                     ([-X / 2, -X / 2], [-Y / 2, Y / 2])):
        ax.plot(xs_, ys_, color="#444", lw=3)
    colors = {"counter": "#c9a27a", "drinks": "#7aa6c9", "fries": "#e0b84a", "burgers": "#c97a7a", "shelf": "#9aa3ad"}
    for name, t in venue.tables.items():
        ax.add_patch(Polygon(_corners(t.pose, t.size), closed=True, fc=colors.get(name, "#aaa"), ec="#333"))
        hs = "/".join(f"{h * 100:.0f}" for h in t.surfaces()) + " cm" if t.is_shelf else f"{t.height:.2f} m"
        ax.text(t.pose.x, t.pose.y, f"{name}\n{hs}", ha="center", va="center", fontsize=7)
    ax.add_patch(Polygon(_corners(venue.bin.pose, venue.bin.size[:2]), closed=True, fc="#555", ec="#222"))
    ax.text(venue.bin.pose.x, venue.bin.pose.y, "bin", ha="center", va="center", fontsize=7, color="w")
    for st in venue.stations.values():
        p = st.stand
        ax.add_patch(Circle((p.x, p.y), ROBOT_RADIUS, fill=False, ls="--", ec="#2a7", lw=1))
        ax.arrow(p.x, p.y, 0.25 * math.cos(p.yaw), 0.25 * math.sin(p.yaw), head_width=0.07, color="#2a7")
        ax.text(p.x, p.y - 0.12, st.name, ha="center", fontsize=6, color="#155")
    h = venue.home
    ax.plot(h.x, h.y, marker="*", color="k", ms=8)
    for it in items or []:
        ax.plot(it.pos[0], it.pos[1], "o", ms=3, color=it.rgba[:3], mec="k", mew=0.3)
    ax.set_xlim(-X / 2 - 0.2, X / 2 + 0.7)
    ax.set_ylim(-Y / 2 - 0.2, Y / 2 + 0.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    problems = venue.check()
    ax.set_title(title or venue.venue_id, fontsize=9, color="red" if problems else "k")
    if problems:
        ax.text(0, -Y / 2 + 0.1, "\n".join(problems), color="red", fontsize=6, ha="center")


def _seed_range(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(t) for t in text.split(",")]


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser()
    ap.add_argument("venue", nargs="?", default="demo_booth")
    ap.add_argument("--random", type=str, default=None, help="seeds, e.g. 0-8: made-up booths")
    ap.add_argument("--png", type=str, required=True)
    args = ap.parse_args()
    if args.random:
        seeds = _seed_range(args.random)
        cols = min(3, len(seeds))
        rows = math.ceil(len(seeds) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4 * rows), squeeze=False)
        for ax, seed in zip(axes.flat, seeds, strict=False):
            plot(random_booth(np.random.default_rng(seed)), ax, title=f"random booth, seed {seed}")
        for ax in list(axes.flat)[len(seeds):]:
            ax.axis("off")
    else:
        v = load_venue(args.venue)
        fig, ax = plt.subplots(figsize=(6, 5.6))
        plot(v, ax)
        print("problems:", v.check() or "none")
    fig.tight_layout()
    fig.savefig(args.png, dpi=130)
    print(args.png)


if __name__ == "__main__":
    main()
