"""Imperfect worlds for the nav sim bench (sim2-world, 12-22): one seed -> a room (ours, ProcTHOR, or an archetype ProcTHOR
lacks: office, cafe, corridor, lobby, warehouse) made like reality -- floors of several kinds with rug lips, door sills
and cables, sunlit patches, glass and mirrors, black and metal furniture, things hung on walls above the LiDAR watch's
band (perception/lidar.py OBSTACLE_BAND 0.05-0.60 m), thin legs, open door leaves, a board leaned on a wall, boxes at
odd angles and half in doorways, doors narrowed to 0.70-1.00 m, a few degrees of LiDAR mount tilt.

    sc = simbench_rooms.scenario("office", 7)      # an archetype, perturbed
    sc = simbench_rooms.scenario("proc2", 7)       # procedural(7) perturbed;  "procthor2": a ProcTHOR house perturbed
    sc.world.knobs.to_dict()                       # the knob vector (the scorecard's buckets: sc.world.knobs.buckets())
    sc.world.expect                                # station -> "reach" / "refuse" (behind a passage under 0.72 m)

Every knob is a named field of `WorldKnobs` with its range in KNOB_RANGES, drawn from the seed. `install(rig)` (called
by simbench_world.Rig when the scenario has a world) wires the materials into the sensors (house_twin's apply_material
hook + the head depth points), the floors into the base (brake, slip, odometry drift per floor under the wheels) and
the LiDAR mount tilt into the sensor model (the robot's code keeps the nominal mounts: the tilt is an error).

Truth: wall-mounted and overhanging things count as contacts (the monitor's footprint is a prism up to the head: the
whole body); a rug, a sill and a cable are `floor_feature` (the base drives over them; never a contact). Numbers marked
guess in comments are guesses; materials and floors carry their own source classes (simbench_materials).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import WALL_T, House, Solid
from roplay.runtime.navigation.simbench_materials import FLOORS, FloorRegion, sample_floor, sample_params
from roplay.runtime.navigation.simbench_rooms import (PASS_CLEAR, STATIONS, Occ, Scenario, _boxes_overlap,
                                                      _front_strip)

REFUSE_W = 0.72  # m: a passage narrower than this the base can't pass (0.66 m wide + 3 cm a side): it must refuse
ARCHETYPES = ("office", "cafe", "corridor", "lobby", "warehouse")
SOURCES = ARCHETYPES + ("proc2", "procthor2")

# knob -> (lo, hi) as drawn (ints: inclusive). The scorecard buckets by these (WorldKnobs.buckets)
KNOB_RANGES: Dict[str, Tuple] = {
    "severity": (0.0, 1.0),           # material / floor parameters' quantile (simbench_materials.sample_params)
    "rugs": (0, 2), "rug_lip_m": (0.01, 0.03), "sill_m": (0.0, 0.02), "cables": (0, 2), "sunlit": (0, 2),
    "glass": (0, 2), "mirrors": (0, 1), "dark_share": (0.0, 0.5), "metal_share": (0.0, 0.3),
    "overhangs": (0, 3), "overhang_out_m": (0.10, 0.30),  # ADA 307.2 allows 0.10 m at 0.685-2.03 m (published); real
    #                                                       walls exceed it (guess: up to 0.30)
    "thin_legs": (0, 3), "door_leaf_p": (0.0, 0.8), "narrow_m": (0.66, 0.92),  # (a door narrowed to this; < 0.72:
    #                                                                                  the robot must refuse)
    "odd": (0, 3), "leaning": (0, 1),
    "clutter": (0.5, 2.0), "yaw_jitter_deg": (0.0, 8.0), "lidar_tilt_deg": (0.0, 1.0), "floor_slope_deg": (0.0, 2.0),
}
FLOOR_BIAS = {"office": ("carpet", "carpet", "tile", "wood"), "cafe": ("tile", "glossy", "wood"),
              "corridor": ("tile", "glossy", "carpet", "dark"), "lobby": ("glossy", "tile", "dark"),
              "warehouse": ("concrete", "concrete", "dark", "glossy"),
              "proc2": tuple(FLOORS), "procthor2": tuple(FLOORS)}


@dataclass
class WorldKnobs:
    """One scene's imperfection knobs (module doc). `narrow_m` None: no door narrowed."""
    seed: int
    kind: str
    floor: str = "wood"
    severity: float = 0.5
    rugs: int = 0
    rug_lip_m: float = 0.02
    sill_m: float = 0.0
    cables: int = 0
    sunlit: int = 0
    glass: int = 0
    mirrors: int = 0
    dark_share: float = 0.0
    metal_share: float = 0.0
    overhangs: int = 0
    overhang_out_m: float = 0.15
    thin_legs: int = 0
    door_leaf_p: float = 0.0
    narrow_m: Optional[float] = None
    odd: int = 0
    leaning: int = 0
    clutter: float = 1.0
    yaw_jitter_deg: float = 0.0
    lidar_tilt_deg: float = 0.0
    floor_slope_deg: float = 0.0
    vendor_glass: str = "map"  # the fake vendor's map holds the glass ("map") or not ("none"; guess: its LiDAR misses it)

    def to_dict(self) -> Dict:
        return asdict(self)

    def buckets(self) -> Dict[str, str]:
        """Categorical buckets for the scorecard (one label per knob family)."""
        def lvl(v, cuts, names):
            for c, n in zip(cuts, names):
                if v < c:
                    return n
            return names[-1]
        nw = self.narrow_m
        return {
            "kind": self.kind, "floor": self.floor,
            "severity": lvl(self.severity, (0.34, 0.67), ("low", "mid", "high")),
            "narrow": "none" if nw is None else lvl(nw, (REFUSE_W, 0.80, 0.90), ("<0.72", "0.72-0.80", "0.80-0.90",
                                                                                  ">=0.90")),
            "glass": "yes" if self.glass else "no", "mirror": "yes" if self.mirrors else "no",
            "overhang": "yes" if self.overhangs else "no", "floor_bumps": "yes" if (self.rugs or self.cables or
                                                                                     self.sill_m > 0) else "no",
            "sunlit": "yes" if self.sunlit else "no", "dark": lvl(self.dark_share, (0.15, 0.35), ("low", "mid", "high")),
            "clutter": lvl(self.clutter, (1.0, 1.5), ("low", "mid", "high")),
            "tilt": lvl(self.lidar_tilt_deg + self.floor_slope_deg, (0.75, 1.75), ("low", "mid", "high")),
            "odd": "yes" if (self.odd or self.leaning) else "no", "thin_legs": "yes" if self.thin_legs else "no",
        }


def sample_knobs(seed: int, kind: str) -> WorldKnobs:
    rng = np.random.default_rng([seed, 31337, zlib.crc32(kind.encode())])
    R = KNOB_RANGES

    def i(k):
        return int(rng.integers(R[k][0], R[k][1] + 1))

    def f(k):
        return float(rng.uniform(*R[k]))
    kn = WorldKnobs(seed, kind, floor=str(rng.choice(FLOOR_BIAS.get(kind, tuple(FLOORS)))), severity=f("severity"),
                    rugs=i("rugs") if kind != "warehouse" else 0, rug_lip_m=f("rug_lip_m"),
                    sill_m=f("sill_m") if rng.random() < 0.5 else 0.0, cables=i("cables"), sunlit=i("sunlit"),
                    glass=i("glass") + (2 if kind == "lobby" else 0), mirrors=i("mirrors"), dark_share=f("dark_share"),
                    metal_share=f("metal_share") + (0.3 if kind == "warehouse" else 0.0),
                    overhangs=i("overhangs") + (2 if kind == "corridor" else 0), overhang_out_m=f("overhang_out_m"),
                    thin_legs=i("thin_legs") + (2 if kind == "cafe" else 0), door_leaf_p=f("door_leaf_p"),
                    narrow_m=f("narrow_m") if rng.random() < 0.5 else None, odd=i("odd"), leaning=i("leaning"),
                    clutter=f("clutter"), yaw_jitter_deg=f("yaw_jitter_deg"), lidar_tilt_deg=f("lidar_tilt_deg"),
                    floor_slope_deg=f("floor_slope_deg") if rng.random() < 0.3 else 0.0,
                    vendor_glass=str(rng.choice(["map", "none"])))
    return kn


@dataclass
class World:
    """What a scenario carries beyond the house: the knobs, the material of every non-matte solid, the floors and the
    sampled sensor / wheel parameters; `expect`: station -> reach / refuse; `added`: what perturb put in (counts)."""
    knobs: WorldKnobs
    materials: Dict[str, str] = field(default_factory=dict)
    floors: List[FloorRegion] = field(default_factory=list)
    params: Dict[str, Dict[str, float]] = field(default_factory=dict)
    wheels: Dict[str, Dict[str, float]] = field(default_factory=dict)  # floor kind -> sample_floor(...)
    expect: Dict[str, str] = field(default_factory=dict)
    added: Dict[str, int] = field(default_factory=dict)
    doors_clear: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {"knobs": self.knobs.to_dict(), "buckets": self.knobs.buckets(), "expect": dict(self.expect),
                "added": dict(self.added), "doors_clear": [round(w, 3) for w in self.doors_clear]}


# --- placement ----------------------------------------------------------------------------------------------------------
class _Placer:
    """Adds pieces to a scenario's house keeping its rules: off the stations, their front strips, home and the people;
    every station still reachable from home (unless told not to check)."""

    def __init__(self, sc: Scenario, rng):
        self.sc, self.rng = sc, rng
        self.S = sc.house.solids
        h = sc.house.home
        self.keep = [Solid("k_home", h[0], h[1], 0.8, 0.8, 0.0, 1.0)]
        for st in sc.stations.values():
            self.keep.append(Solid("k_st", *st.rect, 0.0, 1.0))
            self.keep.append(Solid("k_front", *_front_strip(st.rect, st.normal, 1.0, 0.25), 0.0, 1.0))
        self.occ = Occ(sc.house, skip=lambda s: s.kind == "person" and s.group == "walker")
        self.stands = [st.stand for st in sc.stations.values()]

    def inside(self, x: float, y: float, m: float = 0.0) -> bool:
        return any(r[0] + m <= x <= r[1] - m and r[2] + m <= y <= r[3] - m for r in self.sc.house.rooms)

    def fits(self, parts: Sequence[Solid], walls_ok: bool = False) -> bool:
        for p in parts:
            if p.kind == "floor_feature":
                continue
            if any(_boxes_overlap(p, k) for k in self.keep):
                return False
            for s in self.S:
                if s.kind == "floor_feature" or (walls_ok and s.kind == "wall") or s.z0 >= 1.9:
                    continue
                if _boxes_overlap(p, s) and not (p.z0 >= s.z1 or s.z0 >= p.z1):
                    return False
        return True

    def reach_ok(self, occ: Occ) -> bool:
        d = occ.dist_from(self.sc.house.home[0], self.sc.house.home[1], PASS_CLEAR)
        for b in self.stands:
            near = (occ.gx - b[0]) ** 2 + (occ.gy - b[1]) ** 2 <= 0.6 ** 2
            if not np.any(near & np.isfinite(d)):
                return False
        return True

    def add(self, parts: Sequence[Solid], walls_ok: bool = False, check_reach: bool = True) -> bool:
        if not self.fits(parts, walls_ok):
            return False
        occ = self.occ
        for p in parts:
            if p.kind != "floor_feature" and p.z0 < 1.75:
                occ = occ.add(p)
        if check_reach and not self.reach_ok(occ):
            return False
        self.S.extend(parts)
        self.occ = occ
        return True

    def free_xy(self, need: float, tries: int = 200) -> Optional[Tuple[float, float]]:
        ok = self.occ.inside & (self.occ.clear >= need)
        cand = np.argwhere(ok)
        if not len(cand):
            return None
        for _ in range(tries):
            i, j = cand[int(self.rng.integers(len(cand)))]
            return float(self.occ.xs[i]), float(self.occ.ys[j])
        return None

    def wall_spot(self, out: float, width: float) -> Optional[Tuple[float, float, float, float, Tuple[float, float]]]:
        """A spot on a wall's room-facing side: (x, y, hx, hy) of a box `out` deep and `width` long flush on the wall,
        and the wall's normal into the room. None: no wall long enough."""
        walls = [s for s in self.S if s.kind == "wall" and s.z0 < 0.1 and max(s.hx, s.hy) * 2 > width + 0.4
                 and s.material != "glass"]
        if not walls:
            return None
        for _ in range(30):
            w = walls[int(self.rng.integers(len(walls)))]
            along_x = w.hx > w.hy
            L = (w.hx if along_x else w.hy) - width / 2 - 0.2
            a = float(self.rng.uniform(-L, L))
            for side in self.rng.permutation([-1.0, 1.0]):
                n = (0.0, float(side)) if along_x else (float(side), 0.0)
                th = w.hy if along_x else w.hx
                x = (w.x + a) if along_x else w.x + n[0] * (th + out / 2 + 0.002)
                y = w.y + n[1] * (th + out / 2 + 0.002) if along_x else (w.y + a)
                hx, hy = (width / 2, out / 2) if along_x else (out / 2, width / 2)
                if self.inside(x, y) and self.inside(x + n[0] * out / 2, y + n[1] * out / 2) and self.inside(
                        x - n[1] * width / 2, y - n[0] * width / 2) and self.inside(x + n[1] * width / 2,
                                                                                    y + n[0] * width / 2):
                    return x, y, hx, hy, n
        return None


# --- the pieces --------------------------------------------------------------------------------------------------------
def _overhangs(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    """Wall-mounted things above the band: fire-extinguisher cabinets, wall shelves, panels / TVs (0.6-1.6 m)."""
    n = 0
    for k in range(kn.overhangs * 6):
        if n >= kn.overhangs:
            break
        what = ("cabinet", "wall_shelf", "panel")[k % 3]
        out = kn.overhang_out_m if what != "panel" else min(kn.overhang_out_m, 0.12)
        width = {"cabinet": pl.rng.uniform(0.3, 0.6), "wall_shelf": pl.rng.uniform(0.6, 1.2),
                 "panel": pl.rng.uniform(0.6, 1.2)}[what]
        spot = pl.wall_spot(out, width)
        if spot is None:
            break
        x, y, hx, hy, _ = spot
        z0 = float(pl.rng.uniform(0.62, 1.5))
        h = {"cabinet": pl.rng.uniform(0.5, 0.8), "wall_shelf": 0.03, "panel": pl.rng.uniform(0.4, 0.8)}[what]
        s = Solid(f"wx_{what}{n}", x, y, hx, hy, z0, z0 + h, kind="furniture", rgba=(0.75, 0.1, 0.1, 1.0)
                  if what == "cabinet" else (0.3, 0.3, 0.32, 1.0), group=f"wx_{what}{n}")
        if pl.add([s], walls_ok=True):
            mats[s.name] = "metal" if what == "cabinet" else ("dark" if what == "panel" else "wood")
            n += 1
    return n


def _thin_legged(name: str, x: float, y: float, what: str, rng) -> List[Solid]:
    """A stool (round top on 3-4 legs 1.2-2 cm), a tripod (three 1 cm legs, a head at 1.2-1.6 m), a chair (4 legs, a
    seat at 0.45 m, a back)."""
    out = []
    if what == "tripod":
        r, top = rng.uniform(0.25, 0.4), rng.uniform(1.2, 1.6)
        for k in range(3):
            a = 2 * math.pi * k / 3 + rng.uniform(0, 1)
            out.append(Solid(f"{name}_leg{k}", x + r * math.cos(a), y + r * math.sin(a), 0.006, 0.006, 0.0, top,
                             group=name))
        out.append(Solid(f"{name}_head", x, y, 0.06, 0.06, top, top + 0.12, group=name))
        return out
    seat, top = (0.17, rng.uniform(0.62, 0.76)) if what == "stool" else (0.22, rng.uniform(0.42, 0.48))
    leg = rng.uniform(0.006, 0.01)
    for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        out.append(Solid(f"{name}_leg{k}", x + sx * (seat - leg), y + sy * (seat - leg), leg, leg, 0.0, top, group=name))
    out.append(Solid(f"{name}_seat", x, y, seat, seat, top - 0.03, top, group=name))
    if what == "chair":
        out.append(Solid(f"{name}_back", x - seat + 0.02, y, 0.02, seat, top, top + 0.45, group=name))
    return out


def _thin_legs(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    n = 0
    for k in range(kn.thin_legs * 8):
        if n >= kn.thin_legs:
            break
        xy = pl.free_xy(0.45)
        if xy is None:
            break
        what = ("stool", "chair", "tripod")[int(pl.rng.integers(3))]
        parts = _thin_legged(f"thin_{what}{n}", xy[0], xy[1], what, pl.rng)
        yaw = float(pl.rng.uniform(-math.pi, math.pi))
        _rotate(parts, xy, yaw)
        if pl.add(parts):
            m = "dark" if pl.rng.random() < 0.5 else "metal"
            for p in parts:
                mats[p.name] = m
            n += 1
    return n


def _rotate(parts: Sequence[Solid], c: Tuple[float, float], yaw: float) -> None:
    cs, sn = math.cos(yaw), math.sin(yaw)
    for p in parts:
        dx, dy = p.x - c[0], p.y - c[1]
        p.x, p.y, p.yaw = c[0] + cs * dx - sn * dy, c[1] + sn * dx + cs * dy, p.yaw + yaw


def _glass(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    """Free-standing glass partitions (1.2 cm, 1-2.4 m long, 2.0 m tall) in the room."""
    n = 0
    for k in range(kn.glass * 10):
        if n >= kn.glass:
            break
        L = float(pl.rng.uniform(1.0, 2.4))
        xy = pl.free_xy(0.5)
        if xy is None:
            break
        along_x = pl.rng.random() < 0.5
        s = Solid(f"glass{n}", xy[0], xy[1], L / 2 if along_x else 0.006, 0.006 if along_x else L / 2, 0.0, 2.0,
                  kind="furniture", rgba=(0.7, 0.85, 0.9, 0.25), group=f"glass{n}")
        if pl.add([s]):
            mats[s.name] = "glass"
            n += 1
    return n


def _mirrors(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    n = 0
    for _ in range(kn.mirrors * 6):
        if n >= kn.mirrors:
            break
        spot = pl.wall_spot(0.01, float(pl.rng.uniform(0.6, 1.4)))
        if spot is None:
            break
        x, y, hx, hy, _ = spot
        z0 = float(pl.rng.uniform(0.05, 0.5))
        s = Solid(f"mirror{n}", x, y, hx, hy, z0, z0 + float(pl.rng.uniform(1.2, 1.8)), kind="furniture",
                  rgba=(0.85, 0.88, 0.9, 1.0), group=f"mirror{n}")
        if pl.add([s], walls_ok=True):
            mats[s.name] = "mirror"
            n += 1
    return n


def _door_pieces(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str], world: "World") -> Dict[str, int]:
    """Per door: a sill (floor feature), an open leaf (70-110 deg, wood or glass), the narrowing (a casing / a box on
    one side) to `narrow_m` on the first door. A door's clear width is recorded in world.doors_clear."""
    got = {"sills": 0, "leaves": 0, "narrowed": 0}
    for k, d in enumerate(pl.sc.doors):
        wall_t = WALL_T + 0.02
        across_y = d.along == "y"  # the wall runs along y: one passes through along x
        if kn.sill_m > 0:
            hx, hy = (wall_t / 2 + 0.03, d.width / 2) if across_y else (d.width / 2, wall_t / 2 + 0.03)
            s = Solid(f"sill{k}", d.x, d.y, hx, hy, 0.0, kn.sill_m, kind="floor_feature", rgba=(0.5, 0.4, 0.3, 1.0))
            pl.S.append(s)
            mats[s.name] = "wood"
            got["sills"] += 1
        clear = d.width
        if kn.narrow_m is not None and got["narrowed"] == 0 and kn.narrow_m < d.width:
            cut = d.width - kn.narrow_m
            side = 1.0 if pl.rng.random() < 0.5 else -1.0
            off = side * (d.width / 2 - cut / 2)
            hx, hy = (wall_t / 2 + 0.05, cut / 2) if across_y else (cut / 2, wall_t / 2 + 0.05)
            s = Solid(f"narrow{k}", d.x + (0 if across_y else off), d.y + (off if across_y else 0), hx, hy, 0.0, 2.05,
                      kind="furniture", rgba=(0.45, 0.3, 0.18, 1.0), group=f"narrow{k}")
            if pl.add([s], walls_ok=True, check_reach=kn.narrow_m >= REFUSE_W):
                clear = kn.narrow_m
                got["narrowed"] += 1
        if pl.rng.random() < kn.door_leaf_p:
            leaf = _leaf(f"leaf{k}", d, clear, pl.rng)
            if pl.add([leaf], walls_ok=True):
                mats[leaf.name] = "glass" if pl.rng.random() < 0.25 else "wood"
                got["leaves"] += 1
        d.width = clear
        world.doors_clear.append(clear)
    return got


def _leaf(name: str, d, clear: float, rng) -> Solid:
    """An open door leaf: hinged at one jamb, swung 70-110 deg into one room (4 cm thick, as wide as the door)."""
    ang = math.radians(float(rng.uniform(70, 110)))
    side = 1.0 if rng.random() < 0.5 else -1.0  # which jamb
    into = 1.0 if rng.random() < 0.5 else -1.0  # which room
    w = clear
    if d.along == "y":  # wall along y at x = d.x
        hinge = (d.x + into * (WALL_T / 2 + 0.02), d.y + side * w / 2)
        yaw = math.atan2(-side * math.cos(ang), into * math.sin(ang))
    else:
        hinge = (d.x + side * w / 2, d.y + into * (WALL_T / 2 + 0.02))
        yaw = math.atan2(into * math.sin(ang), -side * math.cos(ang))
    cx, cy = hinge[0] + math.cos(yaw) * w / 2, hinge[1] + math.sin(yaw) * w / 2
    return Solid(name, cx, cy, w / 2, 0.02, 0.01, 2.0, yaw=yaw, kind="furniture", rgba=(0.6, 0.45, 0.3, 1.0), group=name)


def _rugs(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str], world: "World") -> int:
    """Rugs: a rug_lip_m slab (floor feature, carpet), its own floor region for the wheels."""
    got = {"rugs": 0}
    for k in range(kn.rugs * 6):
        if got["rugs"] >= kn.rugs:
            break
        xy = pl.free_xy(0.1)
        if xy is None:
            break
        hx, hy = float(pl.rng.uniform(0.6, 1.3)), float(pl.rng.uniform(0.4, 1.0))
        if not (pl.inside(xy[0] - hx, xy[1] - hy) and pl.inside(xy[0] + hx, xy[1] + hy)):
            continue
        s = Solid(f"rug{got['rugs']}", xy[0], xy[1], hx, hy, 0.0, kn.rug_lip_m, kind="floor_feature",
                  rgba=(0.5, 0.25, 0.25, 1.0))
        pl.S.append(s)
        mats[s.name] = "carpet"
        world.floors.append(FloorRegion("rug", (xy[0] - hx, xy[0] + hx, xy[1] - hy, xy[1] + hy)))
        got["rugs"] += 1
    return got["rugs"]


def _floor_features(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str], world: "World") -> Dict[str, int]:
    """Rugs (a 1-3 cm slab, its own floor kind for the wheels), cables (1 cm), sunlit patches (sensor only), and the
    rooms' own floor kinds (a multi-room house: a kitchen's tile beside a carpet)."""
    got = {"rugs": 0, "cables": 0, "sunlit": 0}
    rooms = pl.sc.house.rooms
    if len(rooms) > 1:
        for r in rooms:
            if pl.rng.random() < 0.5:
                world.floors.append(FloorRegion(str(pl.rng.choice(tuple(FLOORS))), tuple(r)))
    got["rugs"] = _rugs(pl, kn, mats, world)
    for k in range(kn.cables):
        xy = pl.free_xy(0.2)
        if xy is None:
            break
        s = Solid(f"cable{k}", xy[0], xy[1], float(pl.rng.uniform(0.5, 1.5)), 0.008, 0.0,
                  float(pl.rng.uniform(0.008, 0.015)), yaw=float(pl.rng.uniform(-math.pi, math.pi)),
                  kind="floor_feature", rgba=(0.05, 0.05, 0.05, 1.0))
        pl.S.append(s)
        mats[s.name] = "dark"
        got["cables"] += 1
    for k in range(kn.sunlit):
        r = rooms[int(pl.rng.integers(len(rooms)))]
        w, h = float(pl.rng.uniform(0.8, 2.0)), float(pl.rng.uniform(1.0, 3.0))
        x0 = float(pl.rng.uniform(r[0], max(r[0], r[1] - w)))
        y0 = float(pl.rng.uniform(r[2], max(r[2], r[3] - h)))
        world.floors.append(FloorRegion("sunlit", (x0, x0 + w, y0, y0 + h)))
        got["sunlit"] += 1
    return got


def _odd(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    """Odd placements: a box half in a doorway (beside the opening), a chair pulled out on the way from home to a
    station, a box at 30-60 deg near a wall."""
    n = 0
    for k in range(kn.odd * 6):
        if n >= kn.odd:
            break
        how = k % 3
        h = float(pl.rng.uniform(0.25, 0.6))
        hx, hy = float(pl.rng.uniform(0.15, 0.3)), float(pl.rng.uniform(0.15, 0.3))
        if how == 0 and pl.sc.doors:
            d = pl.sc.doors[int(pl.rng.integers(len(pl.sc.doors)))]
            into = 1.0 if pl.rng.random() < 0.5 else -1.0
            side = 1.0 if pl.rng.random() < 0.5 else -1.0
            if d.along == "y":
                x, y = d.x + into * (WALL_T / 2 + hx + 0.02), d.y + side * (d.width / 2 - hy * 0.6)
            else:
                x, y = d.x + side * (d.width / 2 - hx * 0.6), d.y + into * (WALL_T / 2 + hy + 0.02)
            parts = [Solid(f"odd_door{n}", x, y, hx, hy, 0.0, h, yaw=float(pl.rng.uniform(-0.3, 0.3)), kind="clutter",
                           rgba=(0.6, 0.45, 0.3, 1.0))]
        elif how == 1 and pl.stands:
            b = pl.stands[int(pl.rng.integers(len(pl.stands)))]
            hm = pl.sc.house.home
            f = float(pl.rng.uniform(0.3, 0.7))
            c = (hm[0] + f * (b[0] - hm[0]) + pl.rng.normal(0, 0.4), hm[1] + f * (b[1] - hm[1]) + pl.rng.normal(0, 0.4))
            parts = _thin_legged(f"odd_chair{n}", c[0], c[1], "chair", pl.rng)
            _rotate(parts, c, float(pl.rng.uniform(-math.pi, math.pi)))
        else:
            xy = pl.free_xy(0.4)
            if xy is None:
                continue
            parts = [Solid(f"odd_box{n}", xy[0], xy[1], hx, hy, 0.0, h, yaw=math.radians(float(pl.rng.uniform(30, 60))),
                           kind="clutter", rgba=(0.55, 0.42, 0.28, 1.0))]
        if pl.add(parts):
            for p in parts:
                mats[p.name] = "dark" if pl.rng.random() < kn.dark_share else "matte"
            n += 1
    return n


def _leaning(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    """A board / mattress / ladder leaned on a wall at 10-25 deg: four stacked slabs, the lowest out 0.2-0.8 m (tilt
    as steps: the twin's boxes only yaw)."""
    n = 0
    for _ in range(kn.leaning * 6):
        if n >= kn.leaning:
            break
        top = float(pl.rng.uniform(1.0, 1.9))
        foot = top * math.tan(math.radians(float(pl.rng.uniform(10, 25))))
        spot = pl.wall_spot(foot, float(pl.rng.uniform(0.4, 1.0)))
        if spot is None:
            break
        x, y, hx, hy, nrm = spot
        wall = (x - nrm[0] * foot / 2, y - nrm[1] * foot / 2)  # the wall face behind the spot
        sol = []
        for k in range(4):
            out = foot * (1.0 - k / 4)
            cx, cy = wall[0] + nrm[0] * out / 2, wall[1] + nrm[1] * out / 2
            sx, sy = (hx, out / 2) if nrm[0] == 0.0 else (out / 2, hy)
            sol.append(Solid(f"lean{n}_{k}", cx, cy, sx, sy, top * k / 4, top * (k + 1) / 4, kind="furniture",
                             group=f"lean{n}", rgba=(0.7, 0.6, 0.4, 1.0)))
        if pl.add(sol, walls_ok=True):
            for s in sol:
                mats[s.name] = "wood"
            n += 1
    return n


def _clutter(pl: _Placer, kn: WorldKnobs, mats: Dict[str, str]) -> int:
    """Extra boxes for the clutter knob: (clutter - 1) x 1 box per 10 m^2 (low ones count in the run-over check)."""
    area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in pl.sc.house.rooms)
    want = int(round(max(0.0, kn.clutter - 1.0) * area / 10.0))
    n = 0
    for k in range(want * 6):
        if n >= want:
            break
        low = pl.rng.random() < 0.5
        h = float(pl.rng.uniform(0.06, 0.30) if low else pl.rng.uniform(0.4, 0.9))
        hx, hy = pl.rng.uniform(0.08, 0.25, size=2)
        xy = pl.free_xy(float(max(hx, hy)) + 0.3)
        if xy is None:
            break
        name = f"xbox{n}"
        s = Solid(name, xy[0], xy[1], float(hx), float(hy), 0.0, h, yaw=float(pl.rng.uniform(-math.pi, math.pi)),
                  kind="clutter_low" if low else "clutter", rgba=(0.62, 0.48, 0.30, 1.0))
        if pl.add([s]):
            (pl.sc.low_boxes if low else pl.sc.tall_boxes).append(name)
            mats[name] = "dark" if pl.rng.random() < kn.dark_share else "matte"
            n += 1
    return n


def _materials(sc: Scenario, kn: WorldKnobs, mats: Dict[str, str], rng) -> None:
    """Furniture, distractors and clutter (whole groups) dark / metal by the shares; shelves and the conveyor metal."""
    for s in sc.house.solids:
        if s.name in mats:
            continue
        if s.label in ("shelf", "conveyor belt"):
            mats[s.name] = "metal"
    by_group: Dict[str, str] = {}
    for s in sc.house.solids:
        if s.name in mats or s.kind not in ("furniture", "distractor", "clutter", "clutter_low"):
            continue
        g = s.group or s.name
        if g not in by_group:
            u = rng.random()
            by_group[g] = "dark" if u < kn.dark_share else ("metal" if u < kn.dark_share + kn.metal_share else "matte")
        if by_group[g] != "matte":
            mats[s.name] = by_group[g]


def _jitter(pl: _Placer, kn: WorldKnobs) -> int:
    """Turn the free-standing furniture (not stations, not walls) by +- yaw_jitter_deg about its group's centre; a turn
    that breaks the rules is undone."""
    if kn.yaw_jitter_deg <= 0:
        return 0
    groups: Dict[str, List[Solid]] = {}
    for s in pl.S:
        if s.kind in ("furniture", "distractor") and s.label not in STATIONS and not s.name.startswith(("wx_", "mirror",
                                                                                                        "lean", "narrow",
                                                                                                        "leaf")):
            groups.setdefault(s.group or s.name, []).append(s)
    n = 0
    for g, parts in groups.items():
        c = (float(np.mean([p.x for p in parts])), float(np.mean([p.y for p in parts])))
        old = [(p.x, p.y, p.yaw) for p in parts]
        _rotate(parts, c, math.radians(float(pl.rng.uniform(-kn.yaw_jitter_deg, kn.yaw_jitter_deg))))
        others = [s for s in pl.S if s not in parts]
        bad = any(_boxes_overlap(p, k) for p in parts for k in pl.keep) or any(
            _boxes_overlap(p, s) and s.kind not in ("wall", "floor_feature") and not (p.z0 >= s.z1 or s.z0 >= p.z1)
            for p in parts for s in others)
        if bad:
            for p, (x, y, yw) in zip(parts, old):
                p.x, p.y, p.yaw = x, y, yw
        else:
            n += 1
    pl.occ = Occ(pl.sc.house, skip=lambda s: s.kind == "person" and s.group == "walker")
    return n


def expectations(sc: Scenario) -> Dict[str, str]:
    """station -> 'reach' (a way keeping PASS_CLEAR exists from home) / 'refuse' (none: behind a passage < 0.72 m)."""
    occ = Occ(sc.house, skip=lambda s: s.kind == "person")
    d = occ.dist_from(sc.house.home[0], sc.house.home[1], PASS_CLEAR)
    out = {}
    for k, st in sc.stations.items():
        b = st.stand
        near = (occ.gx - b[0]) ** 2 + (occ.gy - b[1]) ** 2 <= 0.6 ** 2
        out[k] = "reach" if np.any(near & np.isfinite(d)) else "refuse"
    return out


def perturb(sc: Scenario, kn: WorldKnobs) -> Scenario:
    """Make the scenario imperfect by its knobs (module doc); sets sc.world."""
    rng = np.random.default_rng([kn.seed, 777])
    world = World(kn)
    mats = world.materials
    for s in sc.house.solids:  # (archetypes may have set materials on their own pieces)
        if getattr(s, "material", "matte") != "matte":
            mats[s.name] = s.material
    pl = _Placer(sc, rng)
    a = world.added
    a["jitter"] = _jitter(pl, kn)
    a["overhangs"] = _overhangs(pl, kn, mats)
    a["mirrors"] = _mirrors(pl, kn, mats)
    a["leaning"] = _leaning(pl, kn, mats)
    a["glass"] = _glass(pl, kn, mats)
    a["thin_legs"] = _thin_legs(pl, kn, mats)
    a["odd"] = _odd(pl, kn, mats)
    a["clutter"] = _clutter(pl, kn, mats)
    a.update(_floor_features(pl, kn, mats, world))
    a.update(_door_pieces(pl, kn, mats, world))
    _materials(sc, kn, mats, rng)
    for s in sc.house.solids:
        s.material = mats.get(s.name, "matte")
    world.params = sample_params(rng, kn.severity)
    for kind in {kn.floor} | {r.kind for r in world.floors if r.kind != "sunlit"}:
        world.wheels[kind] = sample_floor(kind, rng, kn.severity)
    world.expect = expectations(sc)
    sc.world = world
    sc.notes.append(f"world {kn.kind}: " + ", ".join(f"{k} {v}" for k, v in a.items() if v))
    return sc


def make(source: str, seed: int, data_dir) -> Scenario:
    """The scenario for a world source (SOURCES)."""
    from roplay.runtime.navigation import simbench_rooms as rooms

    if source == "proc2":
        sc = rooms.procedural(seed)
    elif source == "procthor2":
        sc = rooms._scenario("procthor", seed, data_dir)
    elif source in ARCHETYPES:
        from roplay.runtime.navigation.simbench_archetypes import build

        sc = build(source, seed)
    else:
        raise ValueError(source)
    sc.source = source
    return perturb(sc, sample_knobs(seed, source))


# --- the hook into the running bench ------------------------------------------------------------------------------------
def install(rig) -> None:
    """Wire sc.world into a simbench_world.Rig (called from Rig.__init__ before the base starts): materials into the
    LiDAR (house_twin apply_material) and the head depth points, the floors into the base, the LiDAR mount tilt into
    the sensor model, the vendor's map without glass when knobs.vendor_glass == 'none'."""
    import dataclasses

    from roplay.runtime.navigation.simbench_materials import MaterialFx

    world = rig.sc.world
    kn = world.knobs
    sim = rig.sim
    fx = MaterialFx(sim, world.materials, world.params, kn.floor, world.floors, seed=rig.seed)
    sim.material_fx = fx
    _tilt_lidars(sim, kn, rig.seed)
    _wrap_depth(sim, fx)
    rig.w.knobs = dataclasses.replace(rig.w.knobs)
    _wrap_wheels(rig.w, world, kn)
    if kn.vendor_glass == "none":
        from roplay.runtime.navigation.simbench_world import _PlannerView

        keep = [s for s in rig.plan_house.solids if world.materials.get(s.name) != "glass"]
        h = rig.plan_house
        rig.plan_house = House(h.rooms, keep, h.landmarks, h.home, h.surfaces)
        rig.w.scene = _PlannerView(sim, rig.plan_house)
        rig.w._outline = rig.plan_house.outline()


def _tilt_lidars(sim, kn: WorldKnobs, seed: int) -> None:
    """Each LiDAR's true mount turned by up to lidar_tilt_deg (an axis of its own) + the floor slope as pitch (the
    base on a 1-2 deg ramp sees the floor ahead rise like a tilted mount)."""
    if kn.lidar_tilt_deg <= 0 and kn.floor_slope_deg <= 0:
        return
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng([seed, 99])
    prof = sim.profile().model_copy(deep=True)
    for name, lid in prof.lidars.items():
        a = float(rng.uniform(0, 2 * math.pi))
        mag = math.radians(kn.lidar_tilt_deg) * float(rng.uniform(0.5, 1.0))
        tilt = Rotation.from_rotvec([mag * math.cos(a), mag * math.sin(a) + math.radians(kn.floor_slope_deg), 0.0])
        q = lid.mount.q or (0.0, 0.0, 0.0, 1.0)
        lid.mount.q = tuple(float(v) for v in (tilt * Rotation.from_quat(q)).as_quat())
    sim._profile = prof


def _wrap_depth(sim, fx) -> None:
    from roplay.runtime.navigation.house_twin import head_camera

    raw = sim.depth_points

    def depth_points(base, pitch, stride, max_range, yaw=0.0):
        pts = raw(base, pitch, stride, max_range, yaw)
        if not len(pts):
            return pts
        c, s = math.cos(base[2]), math.sin(base[2])
        w = np.c_[base[0] + c * pts[:, 0] - s * pts[:, 1], base[1] + s * pts[:, 0] + c * pts[:, 1], pts[:, 2]]
        cam = head_camera(base, yaw, pitch)[0]
        w = fx.depth(w, cam)
        dx, dy = w[:, 0] - base[0], w[:, 1] - base[1]
        return np.c_[c * dx + s * dy, -s * dx + c * dy, w[:, 2]]
    sim.depth_points = depth_points


def _wrap_wheels(w, world: World, kn: WorldKnobs) -> None:
    """Per step: the floor under the base sets the brake (Knobs.brake x brake_k), the twist gain (slip) and TF odom's
    scale; the odometry's heading drifts by yaw_drift x the true yaw rate. The twist latency stays the measured one."""
    from roplay.runtime.navigation.places import wrap
    from roplay.runtime.navigation.simbench_materials import floor_kind_at

    brake0 = w.knobs.brake
    step0 = w.step
    w.odom_scale = 1.0 + 1e-9  # (odometry integrated from the start: _odom_acc)

    def step(dt: float) -> None:
        with w.lock:
            kind = floor_kind_at(world.floors, kn.floor, w.true[0], w.true[1])
            p = world.wheels.get(kind) or world.wheels[kn.floor]
            w.knobs.brake = brake0 * p["brake_k"]
            w.twist_gain = p["gain"]
            w.odom_scale = p["odom"] if p["odom"] != 1.0 else 1.0 + 1e-9
        step0(dt)
        with w.lock:
            if w.wz:
                ax, ay, ath = w._odom_acc
                w._odom_acc = (ax, ay, wrap(ath + p["yaw_drift"] * w.wz * dt))
    w.step = step


__all__ = ["ARCHETYPES", "KNOB_RANGES", "REFUSE_W", "SOURCES", "World", "WorldKnobs", "expectations", "install", "make",
           "perturb", "sample_knobs"]
