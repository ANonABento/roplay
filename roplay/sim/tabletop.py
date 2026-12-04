"""Demo 1's world: one table in front of the robot, a bin, and whatever items are on the table.

    python -m roplay.sim.tabletop data/robot/a1/scene.yaml --png out/   # look at a measured scene
    python -m roplay.sim.tabletop --seed 3 --png out/                  # a random one (twin tests)

It builds the same `Scene` as the booth generator, so the twin (SimRobot) and the real robot's model
of its surroundings (RealG2's mirror) are made the same way and the skill code can't tell them apart.

Frame: the robot's own, on the floor under base_link: +x ahead, +y to its left, metres. The robot
stands still (demo 1 doesn't drive), so this frame is the world.

Where the numbers come from:
- A1: a tape measure, written in a scene file (data/robot/<date>/a1_scene.yaml). This file is a
  stand-in for the eyes: nothing here goes into robot config.
- A2 on: the eyes fill the same structure (table plane from depth, items and bin by name).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
import yaml
from pydantic import BaseModel, Field, model_validator

from roplay.sim.scene import Box, Item, Light, RobotErrors, Scene, SensorNoise
from roplay.sim.venue import Bin, Pose2D, Station, Table, Venue


class TableMeas(BaseModel):
    near_x: float  # robot base_link -> the table's near edge, along +x
    height: float  # floor -> table top
    depth: float = 0.60  # along +x
    length: float = 1.20  # along y
    y: float = 0.0  # the table's centre line, sideways
    # False: the eyes didn't see the near edge (below the view or behind the arms), so near_x was put at
    # the robot's chassis (the table may reach the robot); None: not from the eyes (a tape scene)
    near_edge_seen: Optional[bool] = None


class BinMeas(BaseModel):
    x: float  # centre
    y: float
    size: Tuple[float, float, float]  # x, y, height
    z: float = 0.0  # its bottom: 0 on the floor, the table height when it stands on the table
    yaw: float = 0.0


class ItemMeas(BaseModel):
    name: str  # unique: "can_0"
    kind: str  # what someone would call it: "can", "cube", "paper cup"
    shape: Literal["cylinder", "box"]
    dims: List[float]  # cylinder: radius, height; box: full x, y, z
    x: float  # centre of its footprint
    y: float
    yaw: float = 0.0
    mass: Optional[float] = None  # None: the object library's band for `kind` (library_physics), with its spread
    friction: float = 0.6
    rgba: List[float] = Field(default_factory=lambda: [0.8, 0.2, 0.2, 1.0])
    # How sure (1 sigma; None = taken as exact, e.g. a tape-measured scene) and where mass / friction
    # came from (the eyes: roplay/perception/eyes/physics.py). sample_meas draws one world from these.
    mass_std: Optional[float] = None
    friction_std: Optional[float] = None
    pose_std: Optional[List[float]] = None  # [xy m, yaw rad]
    physics_source: Optional[Literal["catalogue", "vlm", "default", "measured"]] = None
    physics_note: Optional[str] = None  # what decided it ("can via 'the red can'")

    @model_validator(mode="after")
    def _library_mass(self):
        """No mass given (a tape scene, a test table): the object library's band for this kind (catalogue
        tier, else the default tier from its size), spread and source included -- never a made-up 50 g."""
        if self.mass is None:
            ph = library_physics(self.kind, self.shape, self.dims)
            self.mass, self.mass_std = ph.mass, self.mass_std if self.mass_std is not None else ph.mass_std
            if "friction" not in self.model_fields_set:
                self.friction, self.friction_std = ph.friction, self.friction_std or ph.friction_std
            self.physics_source = self.physics_source or ph.source
            self.physics_note = self.physics_note or f"library: {ph.note}"
        return self


def library_physics(kind: str, shape: str, dims: List[float]):
    """Mass / friction with a spread for an item called `kind` (roplay/library via the eyes' tiers:
    catalogue by name, else density x volume)."""
    from roplay.perception.eyes.physics import item_physics

    return item_physics([kind], {}, shape, dims)


class BoxMeas(BaseModel):
    """Static collision geometry the robot must keep clear of: something the eyes saw within reach that
    isn't the table, the bin or an item (a wall, a pillar, a shelf, a thing on the floor, the part of
    a table the twin's rectangle leaves out). Collides like the table."""
    name: str  # unique: "seen_0"
    x: float  # centre, robot floor frame
    y: float
    z: float
    size: Tuple[float, float, float]  # full x, y, z


class ViewMeas(BaseModel):
    """A camera view that saw space (the head look the scene came from; later a head sweep left /
    right): what it could see is known, the rest of the space within reach is kept out of
    (roplay.sim.keepout). T: camera -> robot floor frame (4x4, z forward, x right, y down)."""
    T: List[List[float]]
    intrinsics: Tuple[float, float, float, float]  # fx, fy, cx, cy
    size: Tuple[int, int]  # w, h
    joints: Dict[str, float] = {}  # the robot's joints at the look: the space it took then is free
    source: str = "head"


class TabletopMeas(BaseModel):
    table: TableMeas
    bin: BinMeas
    items: List[ItemMeas] = []
    obstacles: List[BoxMeas] = []  # everything else seen within reach (scenes before 12-04 have none)
    obstacle_note: Optional[Dict[str, Any]] = None  # how they were made (eyes/obstacles.py): counts, what was assumed
    views: List[ViewMeas] = []  # what saw the space: the rest within reach is kept out of (none: not checked)

    def item(self, name: str) -> ItemMeas:
        return next(i for i in self.items if i.name == name)


def load(path: str | Path) -> TabletopMeas:
    return TabletopMeas.model_validate(yaml.safe_load(Path(path).read_text()))


def pose_stds(meas: TabletopMeas) -> Dict[str, float]:
    """Each item's position spread from the eyes (ItemMeas.pose_std[0], 1 sigma xy, m), by item name:
    what SimSkills.pose_std wants (the pick keeps the open fingers 2 sigma clear of it). Items the
    eyes gave no spread are left out (positions as seen)."""
    return {it.name: float(it.pose_std[0]) for it in meas.items if it.pose_std}


def sample_meas(meas: TabletopMeas, rng: np.random.Generator) -> TabletopMeas:
    """One possible world from the items' spreads: mass log-normal (stays positive, mean and std as
    given), friction normal (clipped 0.05..2), x / y / yaw normal from pose_std. Items without a
    spread are copied as they are. For a multi-sample rehearsal (not wired in yet). A drawn world is
    exact: its spreads are cleared (so to_scene's fail-safe doesn't shift it again)."""
    out = meas.model_copy(deep=True)
    for it in out.items:
        it.physics_note = f"{it.physics_note} (sampled)" if it.physics_note and (it.mass_std or it.friction_std) else it.physics_note
        if it.mass_std:
            s2 = math.log1p((it.mass_std / it.mass) ** 2)
            it.mass = float(it.mass * math.exp(rng.normal(-s2 / 2, math.sqrt(s2))))
        if it.friction_std:
            it.friction = float(np.clip(rng.normal(it.friction, it.friction_std), 0.05, 2.0))
        if it.pose_std:
            sxy = float(it.pose_std[0])
            syaw = float(it.pose_std[1]) if len(it.pose_std) > 1 else 0.0
            it.x, it.y = float(it.x + rng.normal(0, sxy)), float(it.y + rng.normal(0, sxy))
            if syaw:
                it.yaw = float(it.yaw + rng.normal(0, syaw))
        it.mass_std = it.friction_std = it.pose_std = None
    return out


FAIL_SAFE_MU_FLOOR = 0.2  # the fail-safe friction never goes below this (nor above the item's own mean)


def grip_friction_note() -> str:
    """What the item's friction does in the twin's grip today: with the pads' priority 0 MuJoCo takes the
    larger of pad / item friction, so the pads' mu wins against any item below it -- the item's own (or
    fail-safe) friction acts on item-table / item-item / item-bin contacts only, not on the hold."""
    from roplay.sim.g2_model import GripContact

    gc = GripContact()
    if gc.pad_priority:
        return f"grip friction: the pads' own mu {gc.pad_mu} (priority {gc.pad_priority}); item friction only off the pads"
    return (f"grip friction: pads mu {gc.pad_mu} win over any item mu below it (pad_priority 0): the item's friction "
            f"(fail-safe low end included) acts on item-table / item-item contacts only, not on the hold")


def conservative_meas(meas: TabletopMeas) -> Tuple[TabletopMeas, List[str]]:
    """The single rehearsal fails safe until the multi-sample one exists: every item with a band
    rehearses at the heavy end of its mass (mean + 1 std) and the slippery end of its friction
    (mean - 1 std, floored at FAIL_SAFE_MU_FLOOR). Items without a band are untouched. The slippery
    end does not reach the grip today (grip_friction_note): the lines say so.
    Returns the shifted copy (spreads cleared: it is one world) and a line per item it changed."""
    out = meas.model_copy(deep=True)
    said = []
    for it in out.items:
        m0, f0 = it.mass, it.friction
        if it.mass_std:
            it.mass = float(it.mass + it.mass_std)
        if it.friction_std:
            it.friction = float(max(it.friction - it.friction_std, min(it.friction, FAIL_SAFE_MU_FLOOR)))
        if (it.mass, it.friction) != (m0, f0):
            said.append(f"{it.name}: mass {m0:.3f} -> {it.mass:.3f} kg, mu {f0:.2f} -> {it.friction:.2f} "
                        f"(item-table only: the pads set the grip) ({it.physics_source})")
        it.mass_std = it.friction_std = None
    return out, said


def _height(it: ItemMeas) -> float:
    return it.dims[1] if it.shape == "cylinder" else it.dims[2]


def to_scene(meas: TabletopMeas, seed: int = 0, fail_safe: bool = True) -> Scene:
    """The twin's Scene for a measured table. fail_safe (default): items with a mass / friction band
    go in at its heavy / slippery end (conservative_meas; logged) -- the rehearsal gate, RealG2's
    mirror (which RehearsedSkills rehearses from) and the twin arm all build here. False: as given."""
    if fail_safe:
        meas, said = conservative_meas(meas)
        if said:
            import logging

            logging.getLogger("roplay.sim.tabletop").info("fail-safe physics (heavy, slippery end of each band): %s",
                                                          "; ".join(said))
    t = meas.table
    table = Table(name="work", pose=Pose2D(x=t.near_x + t.depth / 2, y=t.y, yaw=0.0), size=(t.depth, t.length),
                  height=t.height)
    b = meas.bin
    venue = Venue(venue_id="tabletop", size=(6.0, 6.0), wall_height=1.0, standoff=t.near_x,
                  home=Pose2D(x=0.0, y=0.0, yaw=0.0), tables={"work": table},
                  bin=Bin(pose=Pose2D(x=b.x, y=b.y, yaw=b.yaw), size=b.size, z=b.z),
                  stations={"table": Station(name="table", role="table", stand=Pose2D(x=0.0, y=0.0, yaw=0.0),
                                             table="work")})
    items = [Item(name=i.name, kind=i.kind, station="table", shape=i.shape, dims=list(i.dims), mass=i.mass,
                  friction=i.friction, pos=(i.x, i.y, t.height + _height(i) / 2 + 0.001), yaw=i.yaw,
                  rgba=list(i.rgba), graspable=True) for i in meas.items]
    obstacles = [Box(name=o.name, pos=(o.x, o.y, o.z), size=tuple(o.size)) for o in meas.obstacles]
    return Scene(seed=seed, venue=venue, items=items, robot_start=Pose2D(x=0.0, y=0.0, yaw=0.0), obstacles=obstacles,
                 lights=[Light(pos=(1.0, 0.5, 3.0), diffuse=0.6)], floor_rgb=[0.78, 0.78, 0.76],
                 noise=SensorNoise(depth_sigma_at_1m=0.002, depth_hole_frac=0.02, rgb_gain=1.0,
                                   cam_pos_err=(0.0, 0.0, 0.0), cam_rot_err=(0.0, 0.0, 0.0)),
                 robot_errors=RobotErrors(base_stop_sigma=0.0, base_yaw_sigma=0.0), events=[])


# --- random tables for the twin tests ------------------------------------------------------
# Kinds like demo 1's props (nominal sizes; the A0 item list has the names, not sizes). Masses: the
# object library's band centre for the kind (random_tabletop also carries the band's spread).
_KIND_SHAPES: Dict[str, Tuple[str, Tuple[float, ...]]] = {
    "can": ("cylinder", (0.033, 0.122)),
    "bottle": ("cylinder", (0.032, 0.20)),
    "paper cup": ("cylinder", (0.040, 0.095)),
    "cube": ("box", (0.055, 0.055, 0.055)),
    "sock roll": ("cylinder", (0.035, 0.08)),
}


class _Kinds(dict):
    """kind: (shape, nominal dims, mass kg from the library), filled on first use."""

    def _fill(self):
        if not dict.__len__(self):
            for k, (shape, dims) in _KIND_SHAPES.items():
                dict.__setitem__(self, k, (shape, dims, library_physics(k, shape, list(dims)).mass))

    def __getitem__(self, k):
        self._fill()
        return dict.__getitem__(self, k)

    def __iter__(self):
        self._fill()
        return dict.__iter__(self)

    def __len__(self):
        self._fill()
        return dict.__len__(self)

    def items(self):
        self._fill()
        return dict.items(self)

    def keys(self):
        self._fill()
        return dict.keys(self)


KINDS: Dict[str, Tuple[str, Tuple[float, ...], float]] = _Kinds()
COLORS = [[0.85, 0.1, 0.1, 1], [0.1, 0.35, 0.8, 1], [0.95, 0.8, 0.1, 1], [0.1, 0.6, 0.3, 1], [0.95, 0.95, 0.95, 1]]


def random_tabletop(seed: int, n_items: Tuple[int, int] = (3, 6), kinds: Optional[List[str]] = None) -> TabletopMeas:
    """A table of random height and distance, a bin beside it (floor or table top), and items
    spread over the near half of the table with room for the fingers between them."""
    rng = np.random.default_rng(seed)
    t = TableMeas(near_x=float(rng.uniform(0.42, 0.52)), height=float(rng.uniform(0.70, 0.80)),
                  depth=float(rng.uniform(0.5, 0.8)), length=float(rng.uniform(1.0, 1.6)), y=float(rng.uniform(-0.1, 0.1)))
    side = -1.0 if rng.random() < 0.5 else 1.0
    if rng.random() < 0.5:  # on the table, at one end of the work area
        b = BinMeas(x=t.near_x + 0.2, y=side * 0.40, size=(0.25, 0.20, 0.15), z=t.height)
    else:  # on the floor beside the table's near corner
        b = BinMeas(x=t.near_x - 0.05, y=side * (t.length / 2 + 0.05), size=(0.30, 0.30, 0.40))
    kinds = kinds or list(KINDS)
    items: List[ItemMeas] = []
    counts: Dict[str, int] = {}
    for _ in range(200):
        if len(items) >= int(rng.integers(n_items[0], n_items[1] + 1)):
            break
        kind = kinds[int(rng.integers(len(kinds)))]
        shape, dims, _ = KINDS[kind]
        dims = [float(d * rng.uniform(0.92, 1.08)) for d in dims]
        r = dims[0] if shape == "cylinder" else 0.5 * math.hypot(dims[0], dims[1])
        x = float(rng.uniform(t.near_x + 0.06, t.near_x + min(0.32, t.depth - 0.05)))
        y = float(rng.uniform(-0.30, 0.30))
        if b.z > 0 and math.hypot(x - b.x, y - b.y) < r + 0.20:
            continue
        if any(math.hypot(x - o.x, y - o.y) < r + _radius(o) + 0.07 for o in items):
            continue
        n = counts.get(kind, 0)
        counts[kind] = n + 1
        items.append(ItemMeas(name=f"{kind.replace(' ', '_')}_{n}", kind=kind, shape=shape, dims=dims, x=x, y=y,
                              yaw=float(rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0,
                              rgba=COLORS[int(rng.integers(len(COLORS)))]))  # mass: the library's band
    return TabletopMeas(table=t, bin=b, items=items)


def _radius(it: ItemMeas) -> float:
    return it.dims[0] if it.shape == "cylinder" else 0.5 * math.hypot(it.dims[0], it.dims[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?", help="scene file (yaml); default: random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--png", help="write a picture here")
    args = ap.parse_args()
    meas = load(args.scene) if args.scene else random_tabletop(args.seed)
    print(yaml.safe_dump(meas.model_dump(), sort_keys=False))
    if args.png:
        import mujoco

        from roplay.sim.scene import build_scene

        m, d = build_scene(to_scene(meas, args.seed))
        out = Path(args.png)
        out.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(m, 480, 640) as r:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [meas.table.near_x + 0.1, 0.0, meas.table.height]
            cam.distance, cam.azimuth, cam.elevation = 2.0, 200.0, -35.0
            r.update_scene(d, cam)
            from PIL import Image

            Image.fromarray(r.render()).save(out / f"tabletop_{args.seed}.png")
        print("wrote", out / f"tabletop_{args.seed}.png")


if __name__ == "__main__":
    main()
