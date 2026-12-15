"""Procedural fast-food booth: a different, reproducible world for every seed.

    python -m roplay.sim.scene --seeds 0-11 --png out_dir                 # made-up booths
    python -m roplay.sim.scene --venue demo_booth --seeds 0-11 --png out  # our booth, varied
    mjpython -m roplay.sim.scene --venue demo_booth --seed 3              # walk around one

The robot never changes (our G2 + OmniPicker from g2_model); everything around it does:

- Venue (roplay/sim/venue.py): either a venue file (our booth: furniture nudged a few cm each run,
  like a real day) or a made-up booth. Stations: counter (tray; the customer is on the other side),
  drinks, fries, burgers, trash.
- Props per station from configs/venues/roles.yaml. Food items take their nominal shape, mass and
  friction from the pick skills (so skills and scenes can't drift apart), randomized like the master
  plan's DR: size +-10 %, mass +-20 %, friction +-20 %.
- Sensors / robot errors / events: drawn here as numbers (depth noise, camera pose error, base
  stop error, interruption time, ...) and applied by SimRobot and the demo runner.

`generate(seed, venue)` is pure data (JSON-able, logged with every run); `add_scene` builds it.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
from pydantic import BaseModel

from roplay.sim.g2_model import OBJECT_CONAFF, OBJECT_CONTYPE, OBJECT_SOLREF
from roplay.sim.venue import (Pose2D, Table, Venue, jitter, jitter_shelves, load_roles, load_venue, quat_z_to, random_booth,
                              tilt_normal)
from roplay.skills import load_library

# Static furniture collides with the robot and with items (same flags as items).
ENV_CONTYPE, ENV_CONAFF = OBJECT_CONTYPE, OBJECT_CONAFF

# What a session already let go of over the bin (RehearsedSkills._with_binned): carried into each look's scene
# by name, standing in the bin (on its floor, or on what's in it), never on the table.
BINNED_PREFIX = "binned_"


def is_binned(name: str) -> bool:
    """An item the session knows is in the bin (not one the eyes saw on the table)."""
    return str(name).startswith(BINNED_PREFIX)

READY_GRIPPER_LOW_Z = 0.846  # grippers at the ready pose hang down to here; tables stay below
LOOK_AT_COUNTER = {"idx13_head_joint3": 0.45}  # head tilted ~50 deg down: the table ahead in view
# Hands at the ready pose (wrist, camera, gripper; robot frame): x range, y range, lowest z.
# Items that would reach up into them aren't placed underneath.
READY_HANDS = (((0.48, 0.78), (-0.32, -0.18), 0.846), ((0.49, 0.81), (0.165, 0.31), 0.902))
# + how far sideways the base can dock from its stand spot (seed 1 twin 2026-12-01: docked 4 cm off,
# the free hand backing away dragged a cup 2 mm outside the old 3 cm margin). The trip should also
# lift the free hand before backing over items (request to navigation, docs/research/demo2_twin.md).
HAND_CLEARANCE = 0.03 + 0.04

ITEM_SKILLS = {"soda_cup": "pick_soda_cup", "burger_box": "pick_burger_box", "fry_carton": "pick_fry_carton"}
ITEM_COLORS = {
    "soda_cup": [[0.85, 0.1, 0.1], [0.95, 0.95, 0.95], [0.1, 0.35, 0.8], [0.95, 0.8, 0.1]],
    "burger_box": [[0.95, 0.85, 0.3], [0.95, 0.95, 0.92], [0.55, 0.38, 0.2]],
    "fry_carton": [[0.85, 0.1, 0.1], [0.95, 0.75, 0.1]],
}
CLUTTER = {  # name: (shape, nominal full dims, mass)
    "napkin_stack": ("box", [0.12, 0.12, 0.03], 0.05),
    "sauce_cup": ("cylinder", [0.025, 0.035], 0.03),  # radius, height
}
TRAY_DIMS = (0.36, 0.27, 0.012)  # full x, y, base thickness
TRAY_RIM = (0.008, 0.02)  # thickness, height
GRASP_GAP = 0.035  # free space between items so open fingers fit
SIZE_DR, MASS_DR, FRICTION_DR = 0.10, 0.20, 0.20
MEASURED_JOINT_TRACK_ERR = 0.006  # rad, probe 2026-11-26
TABLE_COLORS = ([0.75, 0.75, 0.78], [0.55, 0.4, 0.28], [0.85, 0.85, 0.82], [0.3, 0.3, 0.32])


class Item(BaseModel):
    name: str
    kind: str  # soda_cup / burger_box / fry_carton / tray / napkin_stack / sauce_cup
    station: str
    shape: Literal["box", "cylinder", "tray", "mesh", "superquadric"]
    dims: list[float]  # box / mesh / superquadric (its bounding box): full x, y, z; cylinder: radius, height; tray: x, y, thickness
    mass: float
    friction: float
    pos: tuple[float, float, float]  # centre, world
    yaw: float
    rgba: list[float]
    graspable: bool
    skill: str | None = None
    mesh: str | None = None  # shape "mesh": an asset in configs/items/ (roplay/sim/mesh_items.py); a
    #                          cylinder with a mesh collides as the mesh (a can's tapered neck)
    band_rgba: list[float] | None = None  # a label band round a cylinder's middle (look only)
    roundness: list[float] | None = None  # shape "superquadric": e1 (vertical), e2 (footprint); roplay/sim/superquadric.py
    # what the grip needs to know beyond the body (roplay.motion.squeeze): the mass band's 1 sigma (the eyes'), the
    # object library's rigidity tag for its category, and what it has been called (the eyes' names). None: not known
    mass_std: float | None = None
    rigidity: str | None = None  # rigid | deformable | soft
    aka: list[str] | None = None
    tilt: tuple[float, float] | None = None  # (pitch, roll) rad of the top it stands on (venue.tilt_normal): it starts
    #                                          flat on a tilted table; None: upright (a level top)


class SensorNoise(BaseModel):
    depth_sigma_at_1m: float  # metres, grows with distance squared
    depth_hole_frac: float
    rgb_gain: float
    cam_pos_err: tuple[float, float, float]
    cam_rot_err: tuple[float, float, float]  # rad, roll/pitch/yaw


class RobotErrors(BaseModel):
    base_stop_sigma: float  # metres
    base_yaw_sigma: float  # rad
    # TODO(rehearsal): not applied anywhere yet -- the twin's joints track their targets exactly (no
    # tracking error drawn); the gate's REHEARSE_GAP is what covers the real arm's ~6 mrad today
    joint_track_sigma: float = MEASURED_JOINT_TRACK_ERR


class Event(BaseModel):
    t: float
    kind: Literal["interruption", "item_moved", "customer_repeats"]
    item: str | None = None
    to: tuple[float, float] | None = None


class Light(BaseModel):
    pos: tuple[float, float, float]
    diffuse: float


class Box(BaseModel):
    """Static collision geometry from the eyes (roplay.sim.tabletop.BoxMeas): something seen that isn't
    furniture the scene knows (a wall, a pillar). Built as a body `obstacle_<name>` (collides like the
    tables)."""
    name: str
    pos: tuple[float, float, float]  # centre, world
    size: tuple[float, float, float]  # full x, y, z


class Scene(BaseModel):
    seed: int
    venue: Venue
    items: list[Item]
    robot_start: Pose2D
    lights: list[Light]
    floor_rgb: list[float]
    noise: SensorNoise
    robot_errors: RobotErrors
    events: list[Event]
    obstacles: list[Box] = []

    @property
    def stations(self):
        return self.venue.stations


def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _footprint_r(item: Item) -> float:
    if item.shape == "cylinder":
        return item.dims[0]
    return 0.5 * math.hypot(item.dims[0], item.dims[1])


def _height(item: Item) -> float:
    if item.shape == "cylinder":
        return item.dims[1]
    if item.shape == "tray":  # the rim stands on the base plate's mid-plane (see the tray geoms)
        return item.dims[2] / 2 + TRAY_RIM[1]
    return item.dims[2]


def item_extents(item: Item) -> list[float]:
    """Full x / y / z size of an item in its own frame (what perception will report)."""
    if item.shape == "cylinder":
        return [2 * item.dims[0], 2 * item.dims[0], item.dims[1]]
    return [item.dims[0], item.dims[1], _height(item)]


def generate(seed: int, venue: str | Path | Venue | None = None, start: str | None = None,
             shelf: dict | None = None) -> Scene:
    """One world. `venue`: a venue name/file/object (nudged a few cm), or None for a made-up booth.
    `start`: station name the robot starts at (default: the venue's home spot).
    `shelf`: overrides for how the shelves are stocked (roles.yaml `shelf.cans`: levels, per_level,
    gap, back_row, brands). Shelves draw from their own random stream, so a shelf in the venue leaves
    every other draw of the seed as it was."""
    rng = np.random.default_rng(seed)
    srng = np.random.default_rng([seed, 5150])  # the shelves' own stream
    if venue is None:
        v = random_booth(rng)
    else:
        v = jitter(venue if isinstance(venue, Venue) else load_venue(venue), rng)
        v = jitter_shelves(v, srng)
    for t in v.tables.values():
        if t.is_shelf:
            t.rgba = [*SHELF_RGB, 1.0]
            continue
        base = np.array(TABLE_COLORS[rng.integers(len(TABLE_COLORS))]) * _u(rng, 0.9, 1.1)
        t.rgba = [*np.clip(base, 0, 1).round(3).tolist(), 1.0]
    robot_start = (v.stations[start].stand if start else v.home).model_copy()

    skills = load_library()
    roles = load_roles()
    props = load_props()
    items: list[Item] = []
    counts: dict[str, int] = {}

    def name(kind):
        counts[kind] = counts.get(kind, 0) + 1
        return f"{kind}_{counts[kind] - 1}"

    for st in v.stations.values():
        if st.table is None or v.tables[st.table].is_shelf:
            continue

        def blocked(x, y, r, top, stand=st.stand):  # the robot works here from its stand spot
            return _under_hands(stand, x, y, r, top)

        role = roles.get(st.role) or {}
        table = v.tables[st.table]
        u_max = min(0.40, table.size[0] - 0.05)
        if role.get("tray"):  # near the robot's edge: the order is built here, then slid across
            items += _place_on(table, [_tray(name("tray"), st.name, rng, props)], rng, (0.04, 0.12), blocked)
        group = []
        for kind, (lo, hi) in (role.get("items") or {}).items():
            group += [_food(name(kind), kind, st.name, skills, rng, props) for _ in range(int(rng.integers(lo, hi + 1)))]
        for kind, (lo, hi) in (role.get("clutter") or {}).items():
            group += [_clutter(name(kind), kind, st.name, rng) for _ in range(int(rng.integers(lo, hi + 1)))]
        taken = [it for it in items if it.station == st.name]
        items += _place_on(table, group, rng, (0.05, u_max), blocked, taken=taken)
    for st in v.stations.values():  # after the rest, from the shelves' own stream
        if st.table is not None and v.tables[st.table].is_shelf:
            spec = {**((roles.get(st.role) or {}).get("cans") or {}), **(shelf or {})}
            items += stock_shelf(v.tables[st.table], st.name, spec, srng, props, name)

    lights = [Light(pos=(_u(rng, -2, 3), _u(rng, -3, 3), _u(rng, 2.5, 3.5)), diffuse=_u(rng, 0.35, 0.75))
              for _ in range(int(rng.integers(1, 4)))]
    noise = SensorNoise(
        depth_sigma_at_1m=_u(rng, 0.001, 0.004), depth_hole_frac=_u(rng, 0.0, 0.10),
        rgb_gain=_u(rng, 0.8, 1.2),
        cam_pos_err=tuple(rng.normal(0, 0.002, 3).round(4)),
        cam_rot_err=tuple(rng.normal(0, math.radians(0.3), 3).round(5)))
    robot_errors = RobotErrors(base_stop_sigma=_u(rng, 0.01, 0.04), base_yaw_sigma=_u(rng, 0.01, 0.035))
    events: list[Event] = []
    shelf_st = {n for n, st in v.stations.items() if st.table and v.tables[st.table].is_shelf}
    graspable = [i for i in items if i.graspable and i.station not in shelf_st]  # (the shelf's draws are its own)
    if rng.random() < 0.8:
        events.append(Event(t=_u(rng, 3, 20), kind="interruption"))
    if rng.random() < 0.3 and graspable:
        it = graspable[rng.integers(len(graspable))]
        t = v.tables[v.stations[it.station].table]
        events.append(Event(t=_u(rng, 5, 30), kind="item_moved", item=it.name,
                            to=t.to_world(_u(rng, 0.08, 0.3), _u(rng, -t.size[1] / 2 + 0.1, t.size[1] / 2 - 0.1))))
    if rng.random() < 0.3:
        events.append(Event(t=_u(rng, 2, 25), kind="customer_repeats"))
    events.sort(key=lambda e: e.t)

    return Scene(seed=seed, venue=v, items=items, robot_start=robot_start, lights=lights,
                 floor_rgb=(np.array([0.78, 0.78, 0.76]) * _u(rng, 0.85, 1.1)).clip(0, 1).round(3).tolist(),
                 noise=noise, robot_errors=robot_errors, events=events)


SHELF_RGB = (0.80, 0.81, 0.84)  # chrome
# A can's side keeps from a post (its surface) what it keeps from a neighbouring can (the spec's least `gap`): a post
# is as much in the fingers' way as a can. 12-13: 3 cm, measured from the post's centre (the posts stand inside the
# deck's corners, centres at L/2 - r), left an end-of-row can 2-3 cm from the post, and no grip's finger fits there
# with the gate's 20 mm (each end can's outer finger came 5-15 mm short).


def stock_shelf(table: Table, station: str, spec: dict, rng, props: dict, name) -> list[Item]:
    """Drink cans in rows on the shelf's decks: the front row of each stocked deck (and sometimes a
    row behind it), side by side with a random gap, every brand at least once when there's room.

    spec (roles.yaml `shelf.cans`): levels (deck heights to stock, matched to the nearest deck),
    per_level [lo, hi] cans in a front row (fewer when they don't fit), gap [lo, hi] m between cans, post_gap m from
    a row's end can to the post (default: the least gap), back_row (chance), must (brands always stocked),
    front [lo, hi] m from the deck's front edge to the cans, brands (default: all in props)."""
    can = props.get("drink_can") or {}
    brands = dict(can.get("brands") or {"soda": {"body": [0.8, 0.1, 0.1], "band": [0.95, 0.95, 0.95]}})
    if spec.get("brands"):
        brands = {b: brands[b] for b in spec["brands"]}
    r0, h0 = can.get("dims") or (0.033, 0.122)
    dr = can.get("size_dr", 0.04)
    decks = table.surfaces()
    levels = [min(decks, key=lambda d, h=h: abs(d - h)) for h in (spec.get("levels") or decks)]
    lo, hi = spec.get("per_level") or (3, 6)
    g_lo, g_hi = spec.get("gap") or (0.03, 0.06)
    f_lo, f_hi = spec.get("front") or (0.02, 0.05)
    D, L = table.size
    rows = []  # (deck, u of the row's centre line, count)
    for h in levels:
        n = int(rng.integers(lo, hi + 1))
        u = float(rng.uniform(f_lo, f_hi)) + r0
        rows.append((h, u, n))
        if rng.random() < float(spec.get("back_row", 0.0)):
            u2 = u + 2 * r0 + float(rng.uniform(GRASP_GAP, GRASP_GAP + 0.02))
            if u2 + r0 < D - 0.02:
                rows.append((h, u2, int(rng.integers(lo, hi + 1))))
    total = sum(n for *_, n in rows)
    names = list(brands)
    order = [names[i] for i in rng.permutation(len(names))][:total]  # every brand once (front rows first) ...
    order += [names[int(rng.integers(len(names)))] for _ in range(total - len(order))]  # ... then any
    out, k = [], 0
    post_gap = float(spec.get("post_gap", g_lo))
    half = L / 2 - 2 * table_post_r(table) - post_gap  # (the row's ends; post centres at L/2 - r)
    for h, u, n in rows:
        r = r0 * float(rng.uniform(1 - dr, 1 + dr))
        gaps = rng.uniform(g_lo, g_hi, max(n - 1, 0))
        while n > 1 and 2 * r * n + gaps[: n - 1].sum() > 2 * (half - r) + 2 * r:  # fewer if they don't fit
            n -= 1
        width = 2 * r * n + float(gaps[: n - 1].sum())
        v = float(rng.uniform(-half, half - width))  # left end of the row, shifted at random
        for i in range(n):
            brand = order[k % len(order)]
            k += 1
            vc = v + r
            v += 2 * r + (float(gaps[i]) if i < n - 1 else 0.0)
            ht = h0 * float(rng.uniform(1 - dr, 1 + dr))
            x, y = table.to_world(u, vc)
            col = brands[brand]
            out.append(Item(name=name(brand.replace(" ", "_")), kind=brand.replace(" ", "_"), station=station,
                            shape="cylinder", dims=[round(r, 4), round(ht, 4)],
                            mass=round(float(can.get("mass_kg", 0.369)) * float(rng.uniform(0.97, 1.03)), 4),
                            friction=round(0.5 * float(rng.uniform(1 - FRICTION_DR, 1 + FRICTION_DR)), 3),
                            pos=(round(x, 4), round(y, 4), round(h + ht / 2 + 0.0005, 4)),
                            yaw=round(float(rng.uniform(-math.pi, math.pi)), 4),
                            rgba=[*col["body"], 1.0], band_rgba=[*col["band"], 1.0], graspable=True,
                            mesh=can.get("mesh")))
    return _stock_must(out, [b for b in spec.get("must") or () if b in brands], brands, rng, name)


def _stock_must(out: list[Item], must: list[str], brands: dict, rng, name) -> list[Item]:
    """Brands a scenario asks for (`must`) are on the shelf even when the decks hold fewer cans than there are brands:
    a missing one relabels a can of a brand not asked for, picked at random from a copy of the stream (the seed's own
    draws stay as they were)."""
    kinds = {b.replace(" ", "_") for b in must}
    missing = [b for b in must if b.replace(" ", "_") not in {i.kind for i in out}]
    if not missing:
        return out
    pick = np.random.Generator(type(rng.bit_generator)())
    pick.bit_generator.state = rng.bit_generator.state
    for b in missing:
        others = [j for j, i in enumerate(out) if i.kind not in kinds]
        if not others:
            break
        j = others[int(pick.integers(len(others)))]
        col = brands[b]
        out[j] = out[j].model_copy(update={"name": name(b.replace(" ", "_")), "kind": b.replace(" ", "_"),
                                           "rgba": [*col["body"], 1.0], "band_rgba": [*col["band"], 1.0]})
    return out


def table_post_r(table: Table) -> float:
    return 0.5 * float(load_props().get("wire_shelf", {}).get("post_d", 0.0254))


PROPS_FILE = Path(__file__).resolve().parents[2] / "configs" / "venues" / "props.yaml"


def load_props(path: str | Path | None = None) -> dict:
    """The props catalogue (configs/venues/props.yaml, or $ROPLAY_PROPS): {kind: {dims?, mass_kg?,
    source, size_dr}}; size_dr is how much sizes vary, from where the numbers came from."""
    import os

    import yaml

    raw = yaml.safe_load(Path(path or os.environ.get("ROPLAY_PROPS") or PROPS_FILE).read_text()) or {}
    drs = raw.get("size_dr") or {}
    out = {}
    for kind, p in (raw.get("props") or {}).items():
        p = dict(p or {})
        p.setdefault("source", "guess")
        p["size_dr"] = float(drs.get(p["source"], SIZE_DR))
        out[kind] = p
    return out


def _food(name, kind, station, skills, rng, props=None) -> Item:
    sk = skills[ITEM_SKILLS[kind]].object_abstraction
    dm = sk.dimensions_m
    if sk.primitive_type == "cylinder":
        shape, dims = "cylinder", [dm["radius"], dm["height"]]
    else:
        shape, dims = "box", [dm["x"], dm["y"], dm["z"]]
    pp = sk.physical_priors
    prop = (props or {}).get(kind, {})
    dims = list(prop.get("dims") or dims)
    mass = float(prop.get("mass_kg") or pp.estimated_mass_kg)
    dr = prop.get("size_dr", SIZE_DR)
    return Item(name=name, kind=kind, station=station, shape=shape,
                dims=[round(d * _u(rng, 1 - dr, 1 + dr), 4) for d in dims],
                mass=round(mass * _u(rng, 1 - MASS_DR, 1 + MASS_DR), 4),
                friction=round(pp.friction_coeff * _u(rng, 1 - FRICTION_DR, 1 + FRICTION_DR), 3),
                pos=(0, 0, 0), yaw=_u(rng, -math.pi, math.pi),
                rgba=[*ITEM_COLORS[kind][rng.integers(len(ITEM_COLORS[kind]))], 1.0],
                graspable=True, skill=ITEM_SKILLS[kind])


def _clutter(name, kind, station, rng) -> Item:
    shape, dims, mass = CLUTTER[kind]
    return Item(name=name, kind=kind, station=station, shape=shape,
                dims=[round(d * _u(rng, 0.9, 1.1), 4) for d in dims], mass=mass, friction=0.6,
                pos=(0, 0, 0), yaw=_u(rng, -math.pi, math.pi),
                rgba=[*rng.uniform(0.6, 1.0, 3).round(3).tolist(), 1.0], graspable=False)


def _tray(name, station, rng, props=None) -> Item:
    prop = (props or {}).get("tray", {})
    x, y, t = prop.get("dims") or TRAY_DIMS
    dr = prop.get("size_dr", SIZE_DR)
    k = _u(rng, 1 - dr, 1 + dr)
    colors = ([0.6, 0.15, 0.1], [0.2, 0.2, 0.22], [0.15, 0.35, 0.6], [0.85, 0.6, 0.2])
    return Item(name=name, kind="tray", station=station, shape="tray",
                dims=[round(x * k, 4), round(y * k, 4), t],
                mass=round(float(prop.get("mass_kg") or 0.35) * _u(rng, 1 - MASS_DR, 1 + MASS_DR), 3),
                friction=round(0.4 * _u(rng, 1 - FRICTION_DR, 1 + FRICTION_DR), 3),
                pos=(0, 0, 0), yaw=_u(rng, -0.2, 0.2), rgba=[*colors[rng.integers(len(colors))], 1.0],
                graspable=False)


def _under_hands(robot: Pose2D, x: float, y: float, r: float, top: float) -> bool:
    """Would an item (world xy, footprint radius, top z) poke into a hand at the ready pose, or
    into the strip the hands sweep over as the robot rolls in to / backs away from the table?"""
    c, s = math.cos(robot.yaw), math.sin(robot.yaw)
    lx, ly = c * (x - robot.x) + s * (y - robot.y), -s * (x - robot.x) + c * (y - robot.y)
    for (x0, x1), (y0, y1), low in READY_HANDS:
        if top < low - HAND_CLEARANCE:
            continue
        dx, dy = max(-lx, lx - x1, 0), max(y0 - ly, ly - y1, 0)  # from the base out to the hand
        if math.hypot(dx, dy) < r + HAND_CLEARANCE:
            return True
    return False


def _place_on(table: Table, items: list[Item], rng, u_range, blocked=None, taken=()) -> list[Item]:
    """Rejection-sample spots on the table top; items that don't fit are dropped.

    `blocked(x, y, r, top_z)` can veto a spot (e.g. under the robot's hands); `taken` are items
    already on this table."""
    c, s = math.cos(table.pose.yaw), math.sin(table.pose.yaw)
    placed: list[tuple[float, float, float]] = []  # u, v, r
    for it in taken:  # back to table coordinates
        dx, dy = it.pos[0] - table.pose.x, it.pos[1] - table.pose.y
        placed.append((c * dx + s * dy + table.size[0] / 2, -s * dx + c * dy, _footprint_r(it)))
    out = []
    half_len = table.size[1] / 2
    # graspable items first (every station needs them), then big before small so they still find room
    for it in sorted(items, key=lambda i: (not i.graspable, -_footprint_r(i))):
        r = _footprint_r(it)
        for _ in range(200):
            u = _u(rng, u_range[0] + r, u_range[1] + r)
            v = _u(rng, -half_len + r + 0.02, half_len - r - 0.02)
            if u + r > table.size[0] - 0.01:
                continue
            if not all(math.hypot(u - pu, v - pv) >= r + pr + GRASP_GAP for pu, pv, pr in placed):
                continue
            if blocked and blocked(*table.to_world(u, v), r, table.height + _height(it)):
                continue
            break
        else:
            continue
        placed.append((u, v, r))
        x, y = table.to_world(u, v)
        z = table.height + (it.dims[2] if it.shape == "tray" else _height(it)) / 2 + 0.0005
        it.pos = (round(x, 4), round(y, 4), round(z, 4))
        it.yaw = round(table.pose.yaw + it.yaw, 4)
        out.append(it)
    return out


# ------------------------------------------------------------------------------- build ---

def _quat_yaw(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


VISITOR_PARK = (30.0, 30.0, 0.0)


def _static_box(parent, name, pos, half, rgba, yaw=0.0):
    g = parent.add_geom()
    g.name, g.type, g.size, g.pos, g.rgba = name, mujoco.mjtGeom.mjGEOM_BOX, half, pos, rgba
    g.quat = _quat_yaw(yaw)
    g.contype, g.conaffinity = ENV_CONTYPE, ENV_CONAFF
    return g


def bin_geoms(size, bottom, wall):
    """The bin's floor and 4 walls as boxes in its own frame (origin: the middle of its bottom):
    [(name, pos, half sizes, quat)]. A box bin (bottom None): walls straight down from the rim (as
    always). A tub: each wall a slab whose outer face runs from the bottom footprint's edge up to the
    rim's, tilted about its long axis; the slab is the rim's full width (its ends overlap the next wall's
    at the rim, and reach a little past the tub's own corner lower down: never thinner than the tub)."""
    hx, hy, h = size[0] / 2, size[1] / 2, size[2]
    bx, by = (hx, hy) if bottom is None else (bottom[0] / 2, bottom[1] / 2)
    out = [("bin_floor", [0.0, 0.0, wall / 2], [bx, by, wall / 2], [1.0, 0.0, 0.0, 0.0])]
    # (axis: 0 the walls across x, 1 across y; sign: which side)
    walls = [(0, sx) for sx in (-1, 1)] + [(1, sy) for sy in (-1, 1)]
    for i, (k, sg) in enumerate(walls):
        top, foot, along = (hx, bx, hy) if k == 0 else (hy, by, hx)
        run = top - foot  # how far out the wall leans over its height
        L = math.hypot(h, run)
        phi = math.atan2(run, h)  # tilt from vertical, outward
        # outer face's middle, moved in by half the thickness along the face's inward normal
        n_out = (h / L, -run / L)  # (outward, up) components of the outer face's normal
        c_out, c_up = sg * ((top + foot) / 2 - n_out[0] * wall / 2), h / 2 - n_out[1] * wall / 2
        if k == 0:  # about y: the slab's z leans toward +x (sg +1) / -x
            a = sg * phi
            quat = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]
            pos, half = [c_out, 0.0, c_up], [wall / 2, along, L / 2]
        else:  # about x: z leans toward +y needs a negative turn
            a = -sg * phi
            quat = [math.cos(a / 2), math.sin(a / 2), 0.0, 0.0]
            pos, half = [0.0, c_out, c_up], [along, wall / 2, L / 2]
        out.append((f"bin_wall{i}", pos, half, quat))
    return out


def add_scene(spec: mujoco.MjSpec, scene: Scene) -> None:
    """Walls, tables, bin, items, lights and floor tint for `scene` (call after add_stage)."""
    wb = spec.worldbody
    v = scene.venue
    X, Y = v.size
    t, wh = 0.05, v.wall_height
    wall = [0.9, 0.9, 0.88, 1]
    walls = wb.add_body()
    walls.name = "walls"
    for nm, pos, half in (("wall_left", [0, Y / 2 + t / 2, wh / 2], [X / 2 + t, t / 2, wh / 2]),
                          ("wall_right", [0, -Y / 2 - t / 2, wh / 2], [X / 2 + t, t / 2, wh / 2]),
                          ("wall_back", [-X / 2 - t / 2, 0, wh / 2], [t / 2, Y / 2 + t, wh / 2])):
        _static_box(walls, nm, pos, half, wall)

    # a person who can step into the robot's way (SimRobot.place_visitor); parked far outside
    vis = wb.add_body()
    vis.name, vis.mocap, vis.pos = "visitor", True, list(VISITOR_PARK)
    for nm, r, z0, z1 in (("visitor_legs", 0.18, 0.0, 0.9), ("visitor_body", 0.22, 0.9, 1.7)):
        g = vis.add_geom()
        g.name, g.type, g.size = nm, mujoco.mjtGeom.mjGEOM_CYLINDER, [r, (z1 - z0) / 2, 0]
        g.pos, g.rgba = [0, 0, (z0 + z1) / 2], [0.3, 0.35, 0.6, 1]
        g.contype, g.conaffinity = ENV_CONTYPE, ENV_CONAFF

    for tb in v.tables.values():
        b = wb.add_body()
        b.name = f"table_{tb.name}"
        b.pos = [tb.pose.x, tb.pose.y, 0]
        b.quat = _quat_yaw(tb.pose.yaw)
        if tb.is_shelf:
            _wire_shelf(spec, b, tb)
            continue
        if tb.pitch or tb.roll:  # tilted as the eyes measured its top (TableMeas.pitch / roll): the box turned
            # about its top's centre, so the top face is the measured plane (and the near edge where it was seen)
            c, s_ = math.cos(tb.pose.yaw), math.sin(tb.pose.yaw)
            n = tilt_normal(tb.pitch, tb.roll)
            q = quat_z_to([c * n[0] + s_ * n[1], -s_ * n[0] + c * n[1], n[2]])  # in the table's (yawed) body frame
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(q, float))
            g = _static_box(b, f"table_{tb.name}_geom",
                            (np.array([0.0, 0.0, tb.height]) - R.reshape(3, 3)[:, 2] * tb.height / 2).tolist(),
                            [tb.size[0] / 2, tb.size[1] / 2, tb.height / 2], tb.rgba)
            g.quat = q
            site = b.add_site()
            site.name, site.pos, site.quat = f"table_{tb.name}_top", [0, 0, tb.height], q
            continue
        _static_box(b, f"table_{tb.name}_geom", [0, 0, tb.height / 2],
                    [tb.size[0] / 2, tb.size[1] / 2, tb.height / 2], tb.rgba)
        site = b.add_site()
        site.name, site.pos = f"table_{tb.name}_top", [0, 0, tb.height]

    for ob in scene.obstacles:  # what the eyes saw within reach besides the table, bin and items
        b = wb.add_body()
        b.name, b.pos = f"obstacle_{ob.name}", list(ob.pos)
        _static_box(b, f"obstacle_{ob.name}_geom", [0, 0, 0], [s_ / 2 for s_ in ob.size], [0.62, 0.36, 0.30, 1.0])

    for st in v.stations.values():  # stand spots, for the viewer and navigation tests
        site = wb.add_site()
        site.name = f"stand_{st.name}"
        site.pos = [st.stand.x, st.stand.y, 0.005]
        site.quat = _quat_yaw(st.stand.yaw)
        site.size = [0.03, 0.03, 0.03]
        site.rgba = [0.2, 0.7, 0.4, 0.6]

    bn = v.bin
    b = wb.add_body()
    b.name, b.pos, b.quat = "bin", [bn.pose.x, bn.pose.y, bn.z], _quat_yaw(bn.pose.yaw)
    h = bn.size[2]
    grey = [0.25, 0.27, 0.27, 1]
    for name, pos, half, quat in bin_geoms(bn.size, bn.bottom, bn.wall):
        _static_box(b, name, pos, half, grey).quat = quat
    site = b.add_site()
    site.name, site.pos = "bin_opening", [0, 0, h]

    for it in scene.items:
        b = wb.add_body()
        b.name, b.pos, b.quat = it.name, list(it.pos), _quat_yaw(it.yaw)
        if it.tilt:  # standing on a tilted top: flat on it (its yaw about the top's normal)
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, np.asarray(quat_z_to(tilt_normal(*it.tilt)), float), np.asarray(_quat_yaw(it.yaw), float))
            b.quat = q.tolist()
        b.add_freejoint()
        if it.shape == "tray":
            x, y, tt = it.dims
            rt, rh = TRAY_RIM
            parts = [([0, 0, 0], [x / 2, y / 2, tt / 2])]
            parts += [([sx * (x / 2 - rt / 2), 0, rh / 2], [rt / 2, y / 2, rh / 2]) for sx in (-1, 1)]
            parts += [([0, sy * (y / 2 - rt / 2), rh / 2], [x / 2, rt / 2, rh / 2]) for sy in (-1, 1)]
            for k, (pos, half) in enumerate(parts):
                _item_geom(b, f"{it.name}_geom{k}", mujoco.mjtGeom.mjGEOM_BOX, half, it, it.mass / len(parts), pos)
        elif it.shape == "cylinder" and it.mesh:  # a can: the real outline (tapered neck), a label band, the lid
            from roplay.sim.mesh_items import add_mesh_item

            r_, h_ = it.dims
            add_mesh_item(spec, b, it.model_copy(update={"dims": [2 * r_, 2 * r_, h_]}), _item_geom, mujoco)
            _label_band(b, it)
        elif it.shape == "cylinder":
            _item_geom(b, f"{it.name}_geom", mujoco.mjtGeom.mjGEOM_CYLINDER, [it.dims[0], it.dims[1] / 2, 0], it, it.mass)
            if it.band_rgba:
                _label_band(b, it)
        elif it.shape == "mesh":
            from roplay.sim.mesh_items import add_mesh_item

            add_mesh_item(spec, b, it, _item_geom, mujoco)
        elif it.shape == "superquadric":  # the eyes' fitted shape: one convex mesh (convex for e <= 2)
            from roplay.sim.superquadric import mesh as sq_mesh

            v, f = sq_mesh([d / 2 for d in it.dims], *(it.roundness or (0.1, 0.1)))
            mname = f"{it.name}_sq"
            m_ = spec.add_mesh()
            m_.name = mname
            m_.uservert = v.ravel().tolist()
            m_.userface = f.ravel().tolist()
            _item_geom(b, f"{it.name}_geom", mujoco.mjtGeom.mjGEOM_MESH, [0, 0, 0], it, it.mass).meshname = mname
        else:
            _item_geom(b, f"{it.name}_geom", mujoco.mjtGeom.mjGEOM_BOX, [d / 2 for d in it.dims], it, it.mass)
        site = b.add_site()
        site.name = f"{it.name}_centre"

    for lt in scene.lights:
        light = wb.add_light()
        p = np.array(lt.pos)
        light.pos, light.dir, light.diffuse = p, -p / np.linalg.norm(p), [lt.diffuse] * 3
    for mat in spec.materials:
        if mat.name == "grid":
            mat.rgba = [*scene.floor_rgb, 1]


def _visual(body, name, typ, size, pos, rgba, material=None, fromto=None):
    """A geom that's only looked at (no contacts, no mass)."""
    g = body.add_geom()
    g.name, g.type, g.rgba = name, typ, list(rgba)
    if fromto is not None:
        g.fromto = list(fromto)
        g.size = [size[0], 0, 0]
    else:
        g.size, g.pos = list(size), list(pos)
    g.contype = g.conaffinity = 0
    g.density = 0.0
    if material:
        g.material = material
    return g


def _label_band(body, it: Item) -> None:
    """The can's printed label: a band round its middle and a silver lid (what the eyes read)."""
    r, h = it.dims
    _visual(body, f"{it.name}_label", mujoco.mjtGeom.mjGEOM_CYLINDER, [r + 0.0006, 0.22 * h, 0], [0, 0, 0.04 * h],
            it.band_rgba or it.rgba)
    _visual(body, f"{it.name}_lid", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.82 * r, 0.001, 0], [0, 0, h / 2 - 0.0005],
            [0.75, 0.76, 0.78, 1.0])


def wire_shelf_spec() -> dict:
    """The wire shelf's build sizes (props.yaml `wire_shelf`, answer key)."""
    w = load_props().get("wire_shelf", {})
    pitch = w.get("wire_pitch", 0.025)
    return {"post_d": w.get("post_d", 0.0254), "wire_d": w.get("wire_d", 0.004), "wire_pitch": pitch,
            "wire_pitch_outer": w.get("wire_pitch_outer", pitch), "truss_h": w.get("truss_h", 0.035)}


def _deck_wires(span: float, pitch: float, outer: float) -> np.ndarray:
    """Positions (centred on 0) of a deck's front-to-back wires across `span` between the side rods:
    at least `outer` from each side rod to the first wire, `pitch` between the inner ones (centred)."""
    inner = span - 2 * outer
    if inner < 0:
        return np.zeros(0)
    n = int(inner // pitch + 1e-9)
    ys = (np.arange(n + 1) - n / 2) * pitch
    return ys


def _wire_shelf(spec: mujoco.MjSpec, body, tb: Table) -> None:
    """A chrome wire shelf in `body` (the shelf frame: x from the front edge (-depth/2) into the
    shelf, y along it). Looks: 4 posts; per deck, wires front to back on top, a truss band front and
    back (top rod, bottom rod, zigzag), side rods, two support rods under the wires.

    Collides (kept to 5 geoms a deck: the arm planner's collision limits scale with every geom pair):
    the posts; per deck a thin plate where the wires' tops are (what items stand and slide on) and
    the front and back truss's top and bottom rods -- the lip a can is pulled over, and the bar
    under each deck that a hand reaching in below it hits first. The 3 cm gap between those rods is
    where a fingertip catches."""
    w = wire_shelf_spec()
    if not any(m.name == "chrome" for m in spec.materials):
        mat = spec.add_material()
        mat.name, mat.rgba = "chrome", [*SHELF_RGB, 1.0]
        mat.specular, mat.shininess, mat.reflectance = 0.9, 0.85, 0.15
    D, L = tb.size
    pr, rw, rt = w["post_d"] / 2, w["wire_d"] / 2, w["wire_d"] / 2 + 0.001
    cap = mujoco.mjtGeom.mjGEOM_CAPSULE
    n = [0]
    rgba = [*SHELF_RGB, 1.0]

    def bar(a, b, r, collide=False):
        name = f"table_{tb.name}_bar{n[0]}"
        n[0] += 1
        if not collide:
            return _visual(body, name, cap, [r], None, rgba, material="chrome", fromto=[*a, *b])
        g = body.add_geom()
        g.name, g.type, g.size, g.fromto = name, cap, [r, 0, 0], [*a, *b]
        g.rgba, g.material = rgba, "chrome"
        g.contype, g.conaffinity = ENV_CONTYPE, ENV_CONAFF
        g.friction = [0.5, 0.005, 0.0001]
        return g

    xf, xb = -D / 2 + rt, D / 2 - rt  # front / back truss lines
    ye = L / 2 - pr  # post centres along the length
    for sx in (-1, 1):
        for sy in (-1, 1):
            g = body.add_geom()
            g.name = f"table_{tb.name}_post{(sx + 1) + (sy + 1) // 2}"
            g.type, g.size = mujoco.mjtGeom.mjGEOM_CYLINDER, [pr, (tb.height + 0.03) / 2, 0]
            g.pos = [sx * (D / 2 - pr), sy * ye, (tb.height + 0.03) / 2]
            g.rgba, g.material = rgba, "chrome"
            g.contype, g.conaffinity = ENV_CONTYPE, ENV_CONAFF
    for k, h in enumerate(tb.surfaces()):
        zt, zb = h - rw, h - w["truss_h"]
        plate = body.add_geom()  # the wires' tops, as one plate (collision only, not drawn)
        plate.name, plate.type = f"table_{tb.name}_deck{k}", mujoco.mjtGeom.mjGEOM_BOX
        plate.size, plate.pos = [D / 2 - rt, ye - pr, rw], [0, 0, h - rw]
        plate.rgba, plate.group = [0, 0, 0, 0], 3
        plate.contype, plate.conaffinity = ENV_CONTYPE, ENV_CONAFF
        plate.friction = [0.5, 0.005, 0.0001]
        for y in _deck_wires(2 * ye, w["wire_pitch"], w["wire_pitch_outer"]):  # the deck's wires
            bar((xf, y, zt), (xb, y, zt), rw)
        for x in (xf, xb):  # truss bands
            bar((x, -ye, zt + rw - rt), (x, ye, zt + rw - rt), rt, collide=True)
            bar((x, -ye, zb), (x, ye, zb), rt, collide=True)
            ys = np.linspace(-ye, ye, max(3, int(2 * ye / 0.06)) | 1)
            for i in range(len(ys) - 1):
                za, zb_ = (zt, zb) if i % 2 == 0 else (zb, zt)
                bar((x, ys[i], za), (x, ys[i + 1], zb_), rw * 0.8)
        for y in (-ye, ye):  # side rods
            bar((xf, y, zt), (xb, y, zt), rt)
            bar((xf, y, zb), (xb, y, zb), rt)
        for x in (-D / 6, D / 6):  # supports under the wires
            bar((x, -ye, zt - rw - rt), (x, ye, zt - rw - rt), rt)
    site = body.add_site()
    site.name, site.pos = f"table_{tb.name}_top", [0, 0, tb.height]


def _item_geom(body, name, typ, size, it: Item, mass, pos=(0, 0, 0)):
    g = body.add_geom()
    g.name, g.type, g.size, g.pos, g.rgba = name, typ, size, list(pos), it.rgba
    g.mass = mass
    g.friction = [it.friction, 0.01, 0.001]
    g.condim = 4
    g.solref = list(OBJECT_SOLREF)
    g.contype, g.conaffinity = OBJECT_CONTYPE, OBJECT_CONAFF
    return g


def robot_ctrl(m: mujoco.MjModel, profile, scene: Scene, overrides=None) -> np.ndarray:
    """Ready pose with the head looking down and the base at the scene's start pose."""
    from roplay.sim.view import ready_ctrl

    ctrl = ready_ctrl(m, profile, {**LOOK_AT_COUNTER, **(overrides or {})})
    for nm, val in (("base_x", scene.robot_start.x), ("base_y", scene.robot_start.y),
                    ("base_yaw", scene.robot_start.yaw)):
        ctrl[m.actuator(nm).id] = val
    return ctrl


def build_scene(scene: Scene, profile=None, joints=None, extras=()):
    """Compiled model + data for a given scene, robot at the ready pose (or `joints` over it, e.g.
    the real robot's joints right now), items settled. `extras`: callables f(spec) that add more to the world
    before it is compiled (e.g. roplay.social.twin_person's animated person); none by default."""
    from roplay.embodiment.profile import load_profile
    from roplay.sim.g2_model import add_grip_pairs, load_model
    from roplay.sim.view import add_stage, settle

    profile = profile or load_profile("agibot_g2_omnipicker")
    spec = load_model()
    add_stage(spec)
    add_scene(spec, scene)
    for add in extras:
        add(spec)
    # each item's own friction reaches the grip (pad x item contact pairs; g2_model.add_grip_pairs)
    add_grip_pairs(spec, {it.name: it.friction for it in scene.items})
    m = spec.compile()
    d = mujoco.MjData(m)
    settle(m, d, robot_ctrl(m, profile, scene, joints), secs=0.5)
    return m, d


def build(seed: int, venue=None, start: str | None = None, profile=None):
    """Compiled model + data for one seed, robot at the ready pose, items settled."""
    scene = generate(seed, venue, start)
    m, d = build_scene(scene, profile)
    return scene, m, d


# ------------------------------------------------------------------------------- CLI -----

def _seed_range(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(t) for t in text.split(",")]


def contact_sheets(seeds: list[int], out, venue=None, cols: int = 4):
    """overview.png (3D, from the customer's side), head_cam.png, plans.png (floor plans + items)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from roplay.sim.venue import plot
    from roplay.sim.view import _save_png

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles: dict[str, list[np.ndarray]] = {"overview": [], "head_cam": []}
    rows = math.ceil(len(seeds) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4 * rows), squeeze=False)
    for ax, seed in zip(axes.flat, seeds, strict=False):
        scene, m, d = build(seed, venue)
        from roplay.sim import gl

        r = gl.renderer(m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 200, -55, 5.0
        cam.lookat[:] = [0.0, 0.0, 0.4]
        r.update_scene(d, cam)
        tiles["overview"].append(r.render())
        r.update_scene(d, camera="head_color")
        tiles["head_cam"].append(r.render())
        r.close()
        plot(scene.venue, ax, items=scene.items, title=f"seed {seed}")
    for ax in list(axes.flat)[len(seeds):]:
        ax.axis("off")
    fig.tight_layout()
    paths = [out / "plans.png"]
    fig.savefig(paths[0], dpi=110)
    plt.close(fig)
    for name, imgs in tiles.items():
        while len(imgs) % cols:
            imgs.append(np.zeros_like(imgs[0]))
        grid = [np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)]
        p = out / f"{name}.png"
        _save_png(p, np.vstack(grid))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--venue", type=str, default=None, help="venue name (configs/venues); default: made-up booths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None, help="e.g. 0-11 or 1,4,9 (with --png)")
    ap.add_argument("--start", type=str, default=None, help="station the robot starts at (default: home)")
    ap.add_argument("--png", type=str, default=None)
    args = ap.parse_args()
    if args.png:
        seeds = _seed_range(args.seeds or str(args.seed))
        for p in contact_sheets(seeds, args.png, args.venue):
            print(p)
        print(f"tiles left->right, top->bottom = seeds {seeds}")
        return
    scene, m, d = build(args.seed, args.venue, args.start)
    print(scene.model_dump_json(indent=1, include={"seed", "events"}))
    from mujoco import viewer

    with viewer.launch_passive(m, d) as vw:
        while vw.is_running():
            mujoco.mj_step(m, d)
            vw.sync()


if __name__ == "__main__":
    main()
