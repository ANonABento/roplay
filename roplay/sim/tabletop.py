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
from pydantic import BaseModel, Field, model_serializer, model_validator

from roplay.sim.scene import Box, Item, Light, RobotErrors, Scene, SensorNoise, is_binned
from roplay.sim.venue import BIN_WALL, Bin, Pose2D, Station, Table, Venue, bin_half_at, tilt_normal


class TableMeas(BaseModel):
    near_x: float  # robot base_link -> the table's near edge, along +x
    height: float  # floor -> table top
    depth: float = 0.60  # along +x
    length: float = 1.20  # along y
    y: float = 0.0  # the table's centre line, sideways
    # False: the eyes didn't see the near edge (below the view or behind the arms), so near_x was put at
    # the robot's chassis (the table may reach the robot); None: not from the eyes (a tape scene)
    near_edge_seen: Optional[bool] = None
    # The table turned about +z (rad, counter-clockwise seen from above) about its own centre (SIM-19, audit 12-08).
    # Contract with the eyes (B1: perception/eyes/obstacles.py table_meas_args / in_table_meas, measured from the
    # near edge's line): the table's own x (its depth) is robot +x turned by `yaw`, its own y (its length) robot +y
    # turned by `yaw`; its centre is at robot-frame (near_x + depth / 2, y). So near_x is the centre's x less half
    # the depth -- not the nearest corner's x. 0: square to the robot, as every table was before (and a tape scene).
    yaw: float = 0.0
    # The top's tilt (12-15: the real table reads 1.4-2.1 deg in the robot frame since the 12-10 table change; a level
    # twin put its near-right edge ~10 mm low): from the eyes' fitted table plane (eyes/objects.table_tilt), robot
    # frame, rad. pitch = atan2(nx, nz) (+: the top falls away from the robot), roll = atan2(ny, nz) (+: it falls to
    # the left); `height` is the top at its centre (`centre()`), `top_at` anywhere else. 0, 0: level (a tape scene,
    # a scene from before, or a plane fit the eyes didn't trust: `tilt_fit` says which and why).
    pitch: float = 0.0
    roll: float = 0.0
    tilt_fit: Optional[Dict[str, Any]] = None  # how the eyes got the tilt (points, residual), or why the top is level

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        """A square, level table dumps as before (no `yaw: 0.0`, `pitch`, `roll`, `tilt_fit`): scene files of the
        older format stay as they were."""
        out = handler(self)
        if isinstance(out, dict):
            for k in ("yaw", "pitch", "roll", "tilt_fit"):
                if not out.get(k):
                    out.pop(k, None)
        return out

    def top_at(self, x, y):
        """The top's height over robot-frame (x, y): its measured plane (`height` everywhere when level)."""
        cx, cy = self.centre()
        return self.height - math.tan(self.pitch) * (np.asarray(x, float) - cx) \
            - math.tan(self.roll) * (np.asarray(y, float) - cy)

    @property
    def tilt_deg(self) -> float:
        """The top's tilt from level, degrees."""
        return float(math.degrees(math.atan(math.hypot(math.tan(self.pitch), math.tan(self.roll)))))

    def tilt_receipt(self) -> Dict[str, Any]:
        """What the twin built the top as, for a receipt: tilted (pitch / roll deg, how the eyes fitted it) or level
        (and why: not measured, or the fit not trusted)."""
        if self.pitch or self.roll:
            return dict(built="tilted", tilt_deg=round(self.tilt_deg, 2), pitch_deg=round(math.degrees(self.pitch), 2),
                        roll_deg=round(math.degrees(self.roll), 2), **(self.tilt_fit or {}))
        return dict(built="level", **(self.tilt_fit or {"why": "no measured tilt in this scene (a tape scene, or "
                                                                 "one from before 12-15)"}))

    def centre(self) -> Tuple[float, float]:
        """The top's centre, robot frame."""
        return self.near_x + self.depth / 2, self.y

    def to_table(self, x, y) -> Tuple[np.ndarray, np.ndarray]:
        """Robot-frame (x, y) -> the table's own (u from its centre along its depth, v along its length)."""
        cx, cy = self.centre()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = np.asarray(x, float) - cx, np.asarray(y, float) - cy
        return c * dx + s * dy, -s * dx + c * dy

    def to_robot(self, u, v) -> Tuple[np.ndarray, np.ndarray]:
        """The table's own (u from the near edge into the table, v from its centre line, left +) -> robot frame."""
        cx, cy = self.centre()
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lu = np.asarray(u, float) - self.depth / 2
        lv = np.asarray(v, float)
        return cx + c * lu - s * lv, cy + s * lu + c * lv

    def contains(self, x, y, margin: float = 0.0):
        """Do robot-frame (x, y) lie over the table top (grown by margin)? Scalars -> bool, arrays -> bool array."""
        u, v = self.to_table(x, y)
        ok = (np.abs(u) <= self.depth / 2 + margin) & (np.abs(v) <= self.length / 2 + margin)
        return bool(ok) if np.ndim(ok) == 0 else ok

    def corners(self) -> np.ndarray:
        """(4, 2) robot-frame corners: near right, near left, far left, far right."""
        u = np.array([0.0, 0.0, self.depth, self.depth])
        v = np.array([-1, 1, 1, -1]) * self.length / 2
        x, y = self.to_robot(u, v)
        return np.c_[x, y]


class BinMeas(BaseModel):
    x: float  # centre
    y: float
    size: Tuple[float, float, float]  # x, y, height (x, y: the outer top rectangle, the rim)
    z: float = 0.0  # its bottom: 0 on the floor, the table height when it stands on the table
    yaw: float = 0.0
    # A tub (robot day 12-05: the bin's walls slope outward): its outer bottom footprint x, y, fitted by the
    # eyes from its walls' depth points (eyes/objects.fit_tub); the twin builds slanted walls from there up to
    # the rim. None (scenes before 12-05, a tape scene, walls not seen): a box, walls straight down from the rim.
    bottom: Optional[Tuple[float, float]] = None
    wall: float = BIN_WALL  # wall and floor thickness in the twin
    fit: Optional[Dict[str, Any]] = None  # how the eyes got it (per-wall slopes, points, what was assumed)

    def half_at(self, zrel):
        """Outer half extents (x, y) at height(s) zrel above its bottom: the rim at the top, the bottom
        footprint at its foot (venue.bin_half_at)."""
        return bin_half_at(self.size, self.bottom, zrel)

    @property
    def absent(self) -> Optional[str]:
        """Why this bin is not a real one (the eyes saw none: `fit.absent`, EYE-39 -- a 1 cm placeholder out of the
        way that the format needs), else None. Never a drop target: the rehearsal refuses a drop into it."""
        f = self.fit or {}
        if f.get("absent"):
            return str(f.get("how") or "no bin seen")
        return None


class ItemMeas(BaseModel):
    name: str  # unique: "can_0"
    kind: str  # what someone would call it: "can", "cube", "paper cup"
    shape: Literal["cylinder", "box", "superquadric", "mesh"]
    dims: List[float]  # cylinder: radius, height; box / superquadric / mesh: full x, y, z (its bounding box)
    # mesh: convex parts (roplay/sim/mesh_items.py: an asset name in configs/items/, or an asset folder's absolute
    # path); the twin collides with the parts, everything that treats items as boxes of `dims` stays as it was.
    # Not given: the asset its kind has for the moment (KIND_MESHES: a factory job's measured body)
    mesh: Optional[str] = None
    # superquadric (sim/superquadric.py, fitted by the eyes): its roundness (e1 vertical, e2 footprint); the
    # twin collides with its convex mesh, everything that treats items as boxes of `dims` stays as it was
    roundness: Optional[List[float]] = None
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
    physics_source: Optional[Literal["catalogue", "vlm", "default", "measured", "typical"]] = None
    physics_note: Optional[str] = None  # what decided it ("can via 'the red can'")
    # what it has been called (detector label, the person's phrase, the VLM's name) and its long-term memory
    # (roplay.storage.item_memory), when the eyes matched one: the real pick's outcome is remembered under it
    aka: Optional[List[str]] = None
    memory_id: Optional[str] = None

    @model_serializer(mode="wrap")
    def _dump(self, handler):
        """A box / cylinder dumps as before (no `roundness: null`): scene files of the older format stay as they were."""
        out = handler(self)
        if isinstance(out, dict):
            for k in ("roundness", "mesh", "aka", "memory_id"):
                if out.get(k) is None:
                    out.pop(k, None)
        return out

    @model_validator(mode="after")
    def _roundness(self):
        if self.shape == "superquadric" and (self.roundness is None or len(self.roundness) != 2):
            raise ValueError(f"{self.name}: a superquadric needs its roundness [e1, e2]")
        return self

    @model_validator(mode="after")
    def _mesh(self):
        if self.shape == "mesh" and self.mesh is None:
            self.mesh = KIND_MESHES.get(self.kind)
            if self.mesh is None:
                raise ValueError(f"{self.name}: a mesh item needs its asset (`mesh`), and kind {self.kind!r} has none")
        return self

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
    """What the item's friction does in the twin's grip: with pad x item contact pairs (the default,
    g2_model.add_grip_pairs) the grip's friction is the item's own (fail-safe low end included), capped
    at the pads' mu; without them MuJoCo's mixing gives every item the pads' mu."""
    from roplay.sim.g2_model import current_grip

    gc = current_grip()
    if gc.item_pairs:
        return (f"grip friction: the item's own mu (fail-safe low end), capped at the pads' {gc.pad_mu} "
                f"(pad x item pairs); squeeze {gc.grip_torque_nm} N*m, torsion {gc.pad_torsion * 1e3:g} mm")
    if gc.pad_priority:
        return f"grip friction: the pads' own mu {gc.pad_mu} (priority {gc.pad_priority}); item friction only off the pads"
    return (f"grip friction: pads mu {gc.pad_mu} win over any item mu below it (pad_priority 0): the item's friction "
            f"(fail-safe low end included) acts on item-table / item-item contacts only, not on the hold")


def fail_safe_on() -> bool:
    """Rehearse items at the heavy / slippery end of their band (`conservative_meas`)? Default OFF since 12-10
    (safety review D2, user: "real failures are data"): the twin plans with the best guess, a real slip is logged
    per grip and kind and feeds the grip choice. Env ROPLAY_FAIL_SAFE_PHYSICS=1 brings the worst case back."""
    import os

    return os.environ.get("ROPLAY_FAIL_SAFE_PHYSICS", "0").strip().lower() in ("1", "on", "true", "yes")


def conservative_meas(meas: TabletopMeas) -> Tuple[TabletopMeas, List[str]]:
    """The single rehearsal fails safe until the multi-sample one exists: every item with a band
    rehearses at the heavy end of its mass (mean + 1 std) and the slippery end of its friction
    (mean - 1 std, floored at FAIL_SAFE_MU_FLOOR). Items without a band are untouched. The slippery
    end reaches the grip too (pad x item pairs, grip_friction_note).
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
                        f"(table and grip) ({it.physics_source})")
        it.mass_std = it.friction_std = None
    return out, said


def _height(it: ItemMeas) -> float:
    return it.dims[1] if it.shape == "cylinder" else it.dims[2]


# Items the eyes put partly inside the bin's wall or inside each other. Two solids can't overlap, so one of
# the fits is off by that much (robot day 12-05: a cube fitted against the bin's near wall, its far corner
# 26-30 mm into the wall). Left to the twin's physics, the overlap is resolved by the contact solver at the
# first step: the item is shot out, 6 cm in one look and 25 cm (and turned 24 deg) in the next, from a
# 1 deg / 0.4 mm different fit -- every plan after that is for an item somewhere else. Resolved here instead,
# geometrically and continuously in the measurement. Item vs bin: the item stays where the eyes saw it (its
# fit comes from its own tight mask) and the bin gives way: the wall it overlaps moves back by the
# overlap plus OVERLAP_SLACK, its far side fixed (moving the item instead would plan the real grasp ~3 cm
# short of the real cube). Since the eyes fit the bin as the tub it is (BinMeas.bottom, eyes/objects.fit_tub:
# its rim turned as seen, its walls sloping in to the bottom), the item is checked against the tub's
# outline at the item's own height, and this is a guard that should rarely fire (12-05's box bin was the
# points' axis-aligned box, 42 x 39 cm round a 37.5 x 27.5 tub turned 30 deg, straight down to the table:
# it fired on 7 of 31 looks, 0 with the tub fitted from the same looks); when it does, it is logged
# (to_scene, the rehearsal's "overlaps").
# Item vs item: apart half each, along the shortest way out. A deeper overlap
# is no fit error (an item in the bin, one stacked on another): left to the twin as before, and said.
OVERLAP_SLACK = 0.002  # m: the gap left between them
OVERLAP_MAX = 0.05  # m: deeper than this isn't a fit error: not moved
_ROUND_SIDES = 16


def _footprint(x: float, y: float, yaw: float, shape: str, dims) -> np.ndarray:
    """Convex footprint polygon (CCW, xy) of an upright item or the bin."""
    if shape == "cylinder":
        r = float(dims[0]) / math.cos(math.pi / _ROUND_SIDES)  # circumscribed: never smaller than the item
        a = np.arange(_ROUND_SIDES) * 2 * math.pi / _ROUND_SIDES
        return np.c_[x + r * np.cos(a), y + r * np.sin(a)]
    hx, hy = float(dims[0]) / 2, float(dims[1]) / 2
    c, s = math.cos(yaw), math.sin(yaw)
    loc = np.array([[hx, hy], [-hx, hy], [-hx, -hy], [hx, -hy]])
    return np.c_[x + c * loc[:, 0] - s * loc[:, 1], y + s * loc[:, 0] + c * loc[:, 1]]


def _push_out(a: np.ndarray, b: np.ndarray, b_axes_only: bool = False) -> Optional[np.ndarray]:
    """Shortest xy move of convex polygon `a` that separates it from convex polygon `b` (separating
    axis), or None if they don't overlap. b_axes_only: out along b's own face normals only (out through
    a wall, square to it: continuous in a's position, where the shortest way can swap to a's own face
    normal and jump)."""
    if b_axes_only and _push_out(a, b) is None:
        return None
    best, axis = math.inf, None
    for P in ((b,) if b_axes_only else (a, b)):
        for p, q in zip(P, np.roll(P, -1, axis=0)):
            e = q - p
            n = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-12)
            pa, pb = a @ n, b @ n
            over = min(pa.max(), pb.max()) - max(pa.min(), pb.min())
            if over <= 0:
                return None
            if over < best:
                # push a toward its own side of the axis
                sgn = 1.0 if (pa.mean() - pb.mean()) >= 0 else -1.0
                best, axis = over, sgn * n
    return None if axis is None else best * axis


def resolve_overlaps(meas: TabletopMeas) -> Tuple[TabletopMeas, List[str]]:
    """The bin's wall pulled back off the items it overlaps, and items out of each other (see OVERLAP_SLACK
    above). Returns the changed copy and a line per change (or overlap left as it is). Only items standing on the table where
    the bin stands too are checked against it: the bin's height span overlaps the item's (SIM-22: was "its bottom
    within 5 cm of the table top", so a bin on a box beside the items was never checked). What the session dropped
    in the bin (binned_*) is no eyes' fit: never moved, and never moves the bin or a table item."""
    out = meas.model_copy(deep=True)
    said: List[str] = []
    b = out.bin
    h0 = out.table.height

    def beside(it) -> bool:  # the bin's bottom below the item's top and its rim above the table: they can touch
        return b.z < h0 + _height(it) and b.z + b.size[2] > h0

    for _ in range(3):  # a push can make a new overlap with a neighbour: a few passes
        moved = False
        for it in (i for i in out.items if beside(i) and not is_binned(i.name)):
            poly = _footprint(it.x, it.y, it.yaw, it.shape, it.dims)
            bin_poly = bin_outline(b, _height(it))  # the tub's outline at the item's top (its widest there)
            inside = bool(np.all(_point_in(bin_poly, poly)))
            v = None if inside else _push_out(poly, bin_poly, b_axes_only=True)
            if v is None:
                continue
            depth = float(np.linalg.norm(v))
            if depth > OVERLAP_MAX or _point_in(bin_poly, np.array([[it.x, it.y]]))[0]:
                said.append(f"{it.name}: {depth * 1e3:.0f} mm into the bin as seen: left there (no fit error)")
                continue
            # v is square to one of the bin's faces (b_axes_only), pointing out through it toward the item:
            # that face moves back by depth + slack, the opposite face stays
            n = v / depth
            ax = np.array([[math.cos(b.yaw), math.sin(b.yaw)], [-math.sin(b.yaw), math.cos(b.yaw)]])
            k = int(np.argmax(np.abs(ax @ n)))
            cut = depth + OVERLAP_SLACK
            size = list(b.size)
            size[k] = float(size[k] - cut)
            b.size = (size[0], size[1], size[2])
            if b.bottom is not None:  # a tub: the whole wall moves back (its slope kept)
                bot = list(b.bottom)
                bot[k] = float(max(bot[k] - cut, 2 * b.wall))
                b.bottom = (bot[0], bot[1])
            b.x, b.y = float(b.x - n[0] * cut / 2), float(b.y - n[1] * cut / 2)
            said.append(f"bin: its {'xy'[k]} {'wall' if b.bottom is not None else 'face'} by {it.name} pulled back "
                        f"{cut * 1e3:.0f} mm ({it.name} {depth * 1e3:.0f} mm into the "
                        f"{'tub' if b.bottom is not None else 'box'} as seen; the item stays where seen)")
            moved = True
        items = [i for i in out.items if not is_binned(i.name)]  # (binned_*: where it was let go, in the bin: no fit)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, c = items[i], items[j]
                v = _push_out(_footprint(a.x, a.y, a.yaw, a.shape, a.dims), _footprint(c.x, c.y, c.yaw, c.shape, c.dims))
                if v is None:
                    continue
                depth = float(np.linalg.norm(v))
                if depth > OVERLAP_MAX:
                    said.append(f"{a.name} / {c.name}: {depth * 1e3:.0f} mm inside each other as seen: left (stacked?)")
                    continue
                h = 0.5 * v * (depth + OVERLAP_SLACK) / depth
                a.x, a.y, c.x, c.y = float(a.x + h[0]), float(a.y + h[1]), float(c.x - h[0]), float(c.y - h[1])
                said.append(f"{a.name} / {c.name}: {depth * 1e3:.0f} mm inside each other as seen: moved apart")
                moved = True
        if not moved:
            break
    return out, list(dict.fromkeys(said))


def bin_outline(b: BinMeas, zrel: float) -> np.ndarray:
    """The bin's outer outline (CCW polygon, xy) at height zrel above its bottom: for a tub, wider the
    higher up (the rim at the top); a box's is its rim at any height."""
    hx, hy = b.half_at(zrel)
    return _footprint(b.x, b.y, b.yaw, "box", (2 * float(hx), 2 * float(hy)))


def _point_in(poly: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Which points lie inside the convex CCW polygon."""
    ok = np.ones(len(pts), bool)
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        e = q - p
        ok &= (e[0] * (pts[:, 1] - p[1]) - e[1] * (pts[:, 0] - p[0])) >= 0
    return ok


def _rigidity(it: ItemMeas) -> str:
    """The object library's rigidity for the item's category, matched on its kind and the eyes' names (the grip's
    squeeze: roplay.motion.squeeze)."""
    from roplay.motion.squeeze import rigidity_of

    return rigidity_of([it.kind, *(it.aka or [])])[0]


def to_scene(meas: TabletopMeas, seed: int = 0, fail_safe: Optional[bool] = None) -> Scene:
    """The twin's Scene for a measured table. fail_safe: items with a mass / friction band go in at its heavy /
    slippery end (conservative_meas; logged) -- the rehearsal gate, RealG2's mirror (which RehearsedSkills
    rehearses from) and the twin arm all build here. None (default): `fail_safe_on()` (off since 12-10: the best
    guess). False: as given."""
    if fail_safe is None:
        fail_safe = fail_safe_on()
    meas, moved = resolve_overlaps(meas)
    if moved:
        import logging

        logging.getLogger("roplay.sim.tabletop").warning("items overlapping as seen: %s", "; ".join(moved))
    if fail_safe:
        meas, said = conservative_meas(meas)
        if said:
            import logging

            logging.getLogger("roplay.sim.tabletop").info("fail-safe physics (heavy, slippery end of each band): %s",
                                                          "; ".join(said))
    t = meas.table
    cx, cy = t.centre()
    table = Table(name="work", pose=Pose2D(x=cx, y=cy, yaw=float(t.yaw)), size=(t.depth, t.length),
                  height=t.height, pitch=float(t.pitch), roll=float(t.roll))  # turned and tilted as the eyes measured
    #                                                                            it (TableMeas.yaw SIM-19, pitch / roll)
    tilted = bool(t.pitch or t.roll)
    n = tilt_normal(t.pitch, t.roll)
    b = meas.bin
    venue = Venue(venue_id="tabletop", size=(6.0, 6.0), wall_height=1.0, standoff=t.near_x,
                  home=Pose2D(x=0.0, y=0.0, yaw=0.0), tables={"work": table},
                  bin=Bin(pose=Pose2D(x=b.x, y=b.y, yaw=b.yaw), size=b.size, z=b.z, bottom=b.bottom, wall=b.wall,
                          absent=b.absent),
                  stations={"table": Station(name="table", role="table", stand=Pose2D(x=0.0, y=0.0, yaw=0.0),
                                             table="work")})
    # What the session already dropped in the bin (binned_*, RehearsedSkills._with_binned) stands on the bin's
    # floor, not the table (12-15: put at table height beside the table, it read "off the table" and blocked every
    # later look). With no bin seen it is left out of this look's scene: it is known to be in the bin (the session
    # keeps it), just not where this look could put it.
    bin_floor = None if b.absent else b.z + b.wall
    keep = [i for i in meas.items if not (is_binned(i.name) and bin_floor is None)]

    def pos(i):  # its centre: 1 mm over what it stands on (the bin's floor, the table's top: flat on it when tilted)
        if is_binned(i.name):
            return (i.x, i.y, bin_floor + _height(i) / 2 + 0.001)
        if not tilted:
            return (i.x, i.y, t.height + _height(i) / 2 + 0.001)
        # (x, y) is its centre, as the eyes fit it (in the table's frame) and the planner sees it: its foot on the
        # top is half its height back along the normal
        up = n * (_height(i) / 2 + 0.001)
        fx, fy = i.x - up[0], i.y - up[1]
        return (float(i.x), float(i.y), float(t.top_at(fx, fy)) + float(up[2]))

    items = [Item(name=i.name, kind=i.kind, station="table", shape=i.shape, dims=list(i.dims), mass=i.mass,
                  friction=i.friction, yaw=i.yaw, pos=pos(i),
                  rgba=list(i.rgba), graspable=True, mesh=i.mesh if i.shape == "mesh" else None,
                  roundness=list(i.roundness) if i.shape == "superquadric" else None,
                  mass_std=i.mass_std, rigidity=_rigidity(i), aka=list(i.aka) if i.aka else None,
                  tilt=(float(t.pitch), float(t.roll)) if tilted and not is_binned(i.name) else None) for i in keep]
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
# kind -> mesh asset, for kinds whose shape is "mesh" (none of the built-in ones; a factory job's measured bodies
# while its tables are built, roplay.factory.tables.scene_kinds). An ItemMeas of such a kind gets it by itself
KIND_MESHES: Dict[str, str] = {}


def builtin_kinds() -> List[str]:
    """The twin's own item kinds, in KINDS' order, whatever a job has added to KINDS for the moment (a factory
    job's measured bodies, roplay.factory.tables.scene_kinds): what a table with a fixed draw draws from."""
    return list(_KIND_SHAPES)
COLORS = [[0.85, 0.1, 0.1, 1], [0.1, 0.35, 0.8, 1], [0.95, 0.8, 0.1, 1], [0.1, 0.6, 0.3, 1], [0.95, 0.95, 0.95, 1]]


def random_tabletop(seed: int, n_items: Tuple[int, int] = (3, 6), kinds: Optional[List[str]] = None,
                    stance=None) -> TabletopMeas:
    """A table of random height and distance, a bin beside it (floor or table top), and items
    spread over the near half of the table with room for the fingers between them.

    stance (sim/coverage.Stance): the table where the stance puts it -- its near edge, turn, height and centre --
    and the bin and items laid out in the table's own frame (SIM-26 / SIM-19: the twin over the real range). None:
    the A1 draw exactly as before (near_x 0.42-0.52, square), so every seed's table stays what it was."""
    if stance is not None:
        return _stance_tabletop(seed, stance, n_items, kinds)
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


# Where a stance table's items and bin go, in the table's own frame (u: from the near edge in, v: along it), the
# same layout random_tabletop's A1 draw always used (items over the first 6-32 cm, within 30 cm of the robot's line,
# a table bin 20 cm in and 40 cm to the side, a floor bin by the near corner), so a stance moves the layout with the
# table instead of inventing a new one.
ITEM_U = (0.06, 0.32)  # m in from the near edge (the far end capped at depth - 0.05)
ITEM_V = 0.30  # m either side of where the robot's centre line meets the near edge
BIN_ON_TABLE_UV = (0.20, 0.40)  # m: in from the near edge, to the side
BIN_ON_FLOOR_U = -0.05  # m: just in front of the near edge, past the table's end
ITEM_GAP = 0.07  # m between items' sides: room for the fingers (random_tabletop's own)


def _stance_tabletop(seed: int, stance, n_items: Tuple[int, int], kinds: Optional[List[str]]) -> TabletopMeas:
    """random_tabletop with the table where `stance` puts it (its own stream: [seed, 2608])."""
    rng = np.random.default_rng([seed, 2608])
    t = TableMeas(depth=float(rng.uniform(0.5, 0.8)), length=float(rng.uniform(1.0, 1.6)), **stance.table_kw())
    # where the robot's centre line (robot y = 0) crosses the near edge, in the table's v (clipped to the table)
    _, v0 = t.to_table(t.near_x, 0.0)
    v0 = float(np.clip(v0, -t.length / 2 + ITEM_V + 0.05, t.length / 2 - ITEM_V - 0.05))
    side = -1.0 if rng.random() < 0.5 else 1.0
    if rng.random() < 0.5:  # on the table, at one end of the work area
        bx, by = t.to_robot(BIN_ON_TABLE_UV[0], v0 + side * BIN_ON_TABLE_UV[1])
        b = BinMeas(x=float(bx), y=float(by), size=(0.25, 0.20, 0.15), z=t.height, yaw=t.yaw)
    else:  # on the floor beside the table's near corner
        bx, by = t.to_robot(BIN_ON_FLOOR_U, side * (t.length / 2 + 0.05))
        b = BinMeas(x=float(bx), y=float(by), size=(0.30, 0.30, 0.40), yaw=t.yaw)
    kinds = kinds or list(KINDS)
    items: List[ItemMeas] = []
    counts: Dict[str, int] = {}
    want = int(rng.integers(n_items[0], n_items[1] + 1))
    for _ in range(300):
        if len(items) >= want:
            break
        kind = kinds[int(rng.integers(len(kinds)))]
        shape, dims, _ = KINDS[kind]
        dims = [float(d * rng.uniform(0.92, 1.08)) for d in dims]
        r = dims[0] if shape == "cylinder" else 0.5 * math.hypot(dims[0], dims[1])
        u = float(rng.uniform(ITEM_U[0], min(ITEM_U[1], t.depth - 0.05)))
        v = float(rng.uniform(v0 - ITEM_V, v0 + ITEM_V))
        x, y = (float(c) for c in t.to_robot(u, v))
        if b.z > 0 and math.hypot(x - b.x, y - b.y) < r + 0.20:
            continue
        if any(math.hypot(x - o.x, y - o.y) < r + _radius(o) + ITEM_GAP for o in items):
            continue
        n = counts.get(kind, 0)
        counts[kind] = n + 1
        items.append(ItemMeas(name=f"{kind.replace(' ', '_')}_{n}", kind=kind, shape=shape, dims=dims, x=x, y=y,
                              yaw=float(t.yaw + rng.uniform(-0.6, 0.6)) if shape == "box" else 0.0,
                              rgba=COLORS[int(rng.integers(len(COLORS)))]))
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
        from roplay.sim import gl

        with gl.renderer(m, 480, 640) as r:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [meas.table.near_x + 0.1, 0.0, meas.table.height]
            cam.distance, cam.azimuth, cam.elevation = 2.0, 200.0, -35.0
            r.update_scene(d, cam)
            from PIL import Image

            Image.fromarray(r.render()).save(out / f"tabletop_{args.seed}.png")
        print("wrote", out / f"tabletop_{args.seed}.png")


if __name__ == "__main__":
    main()
