"""Procedural fast-food counter: a different, reproducible world for every seed.

    python -m roplay.sim.scene --seeds 0-15 --png out_dir   # contact sheets for Check B
    mjpython -m roplay.sim.scene --seed 3                   # walk around one scene in the viewer

The robot never changes (our G2 + OmniPicker from g2_model); everything around it does:

- Layout: prep counter in front of the robot (items appear here), service counter with the tray
  somewhere else in the room (the robot has to drive there), bin on the floor next to the prep
  counter. Counter height/size/colour, positions and the robot's start pose vary.
- Items: soda cups, burger boxes, fry cartons (+ an empty tray sometimes, + clutter). Their nominal
  shape, mass and friction come from the pick skills, so skills and scenes can't drift apart.
  Randomized like the master plan's DR: size +-10 %, mass +-20 %, friction +-20 %.
- Sensors / robot errors / events: drawn here as numbers (depth noise, camera pose error, base
  stop error, interruption time, ...) and applied by SimRobot and the demo runner.

`generate(seed)` is pure data (JSON-able, logged with every run); `add_scene(spec, scene)` builds it.
"""

from __future__ import annotations

import argparse
import math
from typing import Literal

import mujoco
import numpy as np
from pydantic import BaseModel

from roplay.sim.g2_model import OBJECT_CONAFF, OBJECT_CONTYPE, OBJECT_SOLREF
from roplay.skills import load_library

# Static furniture collides with the robot and with items (same flags as items).
ENV_CONTYPE, ENV_CONAFF = OBJECT_CONTYPE, OBJECT_CONAFF

# Robot footprint below 0.6 m reaches x = 0.40 m in front of base_link; the grippers at the ready
# pose hang down to z = 0.846 m. Counters stay clear of both.
ROBOT_FRONT_X = 0.40
READY_GRIPPER_LOW_Z = 0.846
LOOK_AT_COUNTER = {"idx13_head_joint3": 0.45}  # head tilted ~50 deg down: prep counter in view
# Hands at the ready pose (wrist, camera, gripper; robot frame): x range, y range, lowest z.
# Items that would reach up into them aren't placed underneath.
READY_HANDS = (((0.48, 0.78), (-0.32, -0.18), 0.846), ((0.49, 0.81), (0.165, 0.31), 0.902))
HAND_CLEARANCE = 0.03

ITEM_SKILLS = {"soda_cup": "pick_soda_cup", "burger_box": "pick_burger_box", "fry_carton": "pick_fry_carton"}
ITEM_COUNTS = {"soda_cup": (1, 3), "burger_box": (1, 2), "fry_carton": (1, 2)}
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


class Pose2D(BaseModel):
    x: float
    y: float
    yaw: float


class Counter(BaseModel):
    name: str
    pose: Pose2D  # centre of the top's footprint
    size: tuple[float, float]  # depth (along its normal), length
    height: float
    rgba: list[float]

    def to_world(self, u: float, v: float) -> tuple[float, float]:
        """Counter frame (u: from the front edge into the counter, v: along it) -> world xy."""
        c, s = math.cos(self.pose.yaw), math.sin(self.pose.yaw)
        lx, ly = u - self.size[0] / 2, v
        return self.pose.x + c * lx - s * ly, self.pose.y + s * lx + c * ly


class Item(BaseModel):
    name: str
    kind: str  # soda_cup / burger_box / fry_carton / tray / napkin_stack / sauce_cup
    shape: Literal["box", "cylinder", "tray"]
    dims: list[float]  # box: full x, y, z; cylinder: radius, height; tray: x, y, thickness
    mass: float
    friction: float
    pos: tuple[float, float, float]  # centre, world
    yaw: float
    rgba: list[float]
    graspable: bool
    skill: str | None = None


class Bin(BaseModel):
    pose: Pose2D
    size: tuple[float, float, float]  # x, y, height


class SensorNoise(BaseModel):
    depth_sigma_at_1m: float  # metres, grows with distance squared
    depth_hole_frac: float
    rgb_gain: float
    cam_pos_err: tuple[float, float, float]
    cam_rot_err: tuple[float, float, float]  # rad, roll/pitch/yaw


class RobotErrors(BaseModel):
    base_stop_sigma: float  # metres
    base_yaw_sigma: float  # rad
    joint_track_sigma: float = MEASURED_JOINT_TRACK_ERR


class Event(BaseModel):
    t: float
    kind: Literal["interruption", "item_moved", "customer_repeats"]
    item: str | None = None
    to: tuple[float, float] | None = None


class Light(BaseModel):
    pos: tuple[float, float, float]
    diffuse: float


class Scene(BaseModel):
    seed: int
    prep: Counter
    service: Counter
    bin: Bin
    items: list[Item]
    stations: dict[str, Pose2D]  # where the robot stands to work at each place
    robot_start: Pose2D
    lights: list[Light]
    floor_rgb: list[float]
    noise: SensorNoise
    robot_errors: RobotErrors
    events: list[Event]


def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _counter_color(rng) -> list[float]:
    palettes = ([0.75, 0.75, 0.78], [0.55, 0.4, 0.28], [0.85, 0.85, 0.82], [0.3, 0.3, 0.32])
    base = np.array(palettes[rng.integers(len(palettes))]) * _u(rng, 0.9, 1.1)
    return [*np.clip(base, 0, 1).round(3).tolist(), 1.0]


def _station_in_front(counter: Counter, standoff: float) -> Pose2D:
    """Robot pose facing the counter's front edge, `standoff` from it to base_link."""
    c, s = math.cos(counter.pose.yaw), math.sin(counter.pose.yaw)
    fx, fy = counter.to_world(0.0, 0.0)  # front edge midpoint
    return Pose2D(x=fx - c * standoff, y=fy - s * standoff, yaw=counter.pose.yaw)


def _footprint_r(item: Item) -> float:
    if item.shape == "cylinder":
        return item.dims[0]
    return 0.5 * math.hypot(item.dims[0], item.dims[1])


def _height(item: Item) -> float:
    if item.shape == "cylinder":
        return item.dims[1]
    return item.dims[2] + (TRAY_RIM[1] if item.shape == "tray" else 0.0)


def generate(seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    skills = load_library()

    # --- layout: robot starts near the origin facing +x, prep counter ahead -------------
    height = _u(rng, 0.72, READY_GRIPPER_LOW_Z - 0.045)
    depth, length = _u(rng, 0.6, 0.75), _u(rng, 1.2, 1.8)
    edge = _u(rng, ROBOT_FRONT_X + 0.04, ROBOT_FRONT_X + 0.12)  # robot front -> counter edge
    yaw = _u(rng, -0.08, 0.08)
    prep = Counter(name="prep", pose=Pose2D(x=0, y=0, yaw=yaw), size=(depth, length),
                   height=height, rgba=_counter_color(rng))
    # place the counter so the robot (at the origin) is `edge` from its front edge, a bit off-centre
    off = _u(rng, -0.15, 0.15)
    c, s = math.cos(yaw), math.sin(yaw)
    prep.pose.x, prep.pose.y = c * (edge + depth / 2) - s * off, s * (edge + depth / 2) + c * off
    robot_start = Pose2D(x=0.0, y=0.0, yaw=0.0)

    # service counter (customer side, with the tray): left, right or behind, 2-3 m away
    side = ["left", "right", "behind"][rng.integers(3)]
    dist = _u(rng, 2.0, 3.0)
    ang = {"left": math.pi / 2, "right": -math.pi / 2, "behind": math.pi}[side] + _u(rng, -0.25, 0.25)
    s_depth, s_len, s_h = _u(rng, 0.5, 0.65), _u(rng, 1.0, 1.6), _u(rng, 0.72, READY_GRIPPER_LOW_Z - 0.045)
    s_yaw = ang + _u(rng, -0.1, 0.1)  # its normal points away from the robot
    service = Counter(name="service", pose=Pose2D(x=(dist + s_depth / 2) * math.cos(ang),
                                                  y=(dist + s_depth / 2) * math.sin(ang), yaw=s_yaw),
                      size=(s_depth, s_len), height=s_h, rgba=_counter_color(rng))

    # bin on the floor past one end of the prep counter, clear of the service counter
    first = 1 if rng.random() < 0.5 else -1
    bsize = (_u(rng, 0.3, 0.4), _u(rng, 0.3, 0.4), _u(rng, 0.45, 0.6))
    gap = _u(rng, 0.25, 0.45)
    for end in (first, -first):
        bx, by = prep.to_world(-0.05 - bsize[0] / 2, end * (length / 2 + bsize[1] / 2 + gap))
        clear = math.hypot(bx - service.pose.x, by - service.pose.y) - 0.5 * math.hypot(*service.size)
        if clear > 0.5 * math.hypot(bsize[0], bsize[1]) + ROBOT_FRONT_X + 0.3:
            break
    else:  # both ends crowded: push the service counter further out
        k = 1.0 + 1.2 / math.hypot(service.pose.x, service.pose.y)
        service.pose.x, service.pose.y = service.pose.x * k, service.pose.y * k
    bin_ = Bin(pose=Pose2D(x=bx, y=by, yaw=yaw), size=bsize)

    stations = {
        "prep": _station_in_front(prep, edge),
        "service": _station_in_front(service, edge),
        "bin": Pose2D(x=bx - c * (ROBOT_FRONT_X + 0.25), y=by - s * (ROBOT_FRONT_X + 0.25), yaw=yaw),
    }

    # --- items on the prep counter --------------------------------------------------------
    items: list[Item] = []
    wanted = [k for k, (lo, hi) in ITEM_COUNTS.items() for _ in range(int(rng.integers(lo, hi + 1)))]
    rng.shuffle(wanted)
    for kind in wanted:
        sk = skills[ITEM_SKILLS[kind]].object_abstraction
        dm = sk.dimensions_m
        if sk.primitive_type == "cylinder":
            shape, dims = "cylinder", [dm["radius"], dm["height"]]
        else:
            shape, dims = "box", [dm["x"], dm["y"], dm["z"]]
        dims = [round(v * _u(rng, 1 - SIZE_DR, 1 + SIZE_DR), 4) for v in dims]
        pp = sk.physical_priors
        items.append(Item(
            name=f"{kind}_{sum(i.kind == kind for i in items)}", kind=kind, shape=shape, dims=dims,
            mass=round(pp.estimated_mass_kg * _u(rng, 1 - MASS_DR, 1 + MASS_DR), 4),
            friction=round(pp.friction_coeff * _u(rng, 1 - FRICTION_DR, 1 + FRICTION_DR), 3),
            pos=(0, 0, 0), yaw=_u(rng, -math.pi, math.pi),
            rgba=[*ITEM_COLORS[kind][rng.integers(len(ITEM_COLORS[kind]))], 1.0],
            graspable=True, skill=ITEM_SKILLS[kind]))
    if rng.random() < 0.5:  # a spare tray on the prep counter
        items.append(_tray("tray_prep", rng))
    for i in range(int(rng.integers(0, 4))):
        name = list(CLUTTER)[rng.integers(len(CLUTTER))]
        shape, dims, mass = CLUTTER[name]
        items.append(Item(name=f"{name}_{i}", kind=name, shape=shape,
                          dims=[round(v * _u(rng, 0.9, 1.1), 4) for v in dims], mass=mass, friction=0.6,
                          pos=(0, 0, 0), yaw=_u(rng, -math.pi, math.pi),
                          rgba=[*rng.uniform(0.6, 1.0, 3).round(3).tolist(), 1.0], graspable=False))
    items = _place_on(prep, items, rng, u_range=(0.06, min(0.40, depth - 0.05)),
                      blocked=lambda x, y, r, top: _under_hands(robot_start, x, y, r, top))

    # the handover tray on the service counter, near its front edge
    tray = _tray("tray_service", rng)
    items += _place_on(service, [tray], rng, u_range=(0.05, 0.25))

    # --- look, sensors, robot errors, events -------------------------------------------
    lights = [Light(pos=(_u(rng, -2, 3), _u(rng, -3, 3), _u(rng, 2.5, 3.5)), diffuse=_u(rng, 0.35, 0.75))
              for _ in range(int(rng.integers(1, 4)))]
    noise = SensorNoise(
        depth_sigma_at_1m=_u(rng, 0.001, 0.004), depth_hole_frac=_u(rng, 0.0, 0.03),
        rgb_gain=_u(rng, 0.8, 1.2),
        cam_pos_err=tuple(rng.normal(0, 0.002, 3).round(4)),
        cam_rot_err=tuple(rng.normal(0, math.radians(0.3), 3).round(5)))
    robot_errors = RobotErrors(base_stop_sigma=_u(rng, 0.01, 0.04), base_yaw_sigma=_u(rng, 0.01, 0.035))
    events: list[Event] = []
    graspable = [i.name for i in items if i.graspable]
    if rng.random() < 0.8:
        events.append(Event(t=_u(rng, 3, 20), kind="interruption"))
    if rng.random() < 0.3 and graspable:
        events.append(Event(t=_u(rng, 5, 30), kind="item_moved", item=graspable[rng.integers(len(graspable))],
                            to=prep.to_world(_u(rng, 0.08, 0.3), _u(rng, -length / 2 + 0.1, length / 2 - 0.1))))
    if rng.random() < 0.3:
        events.append(Event(t=_u(rng, 2, 25), kind="customer_repeats"))
    events.sort(key=lambda e: e.t)

    return Scene(seed=seed, prep=prep, service=service, bin=bin_, items=items, stations=stations,
                 robot_start=robot_start, lights=lights,
                 floor_rgb=(np.array([0.78, 0.78, 0.76]) * _u(rng, 0.85, 1.1)).clip(0, 1).round(3).tolist(),
                 noise=noise, robot_errors=robot_errors, events=events)


def _tray(name, rng) -> Item:
    x, y, t = TRAY_DIMS
    k = _u(rng, 1 - SIZE_DR, 1 + SIZE_DR)
    colors = ([0.6, 0.15, 0.1], [0.2, 0.2, 0.22], [0.15, 0.35, 0.6], [0.85, 0.6, 0.2])
    return Item(name=name, kind="tray", shape="tray", dims=[round(x * k, 4), round(y * k, 4), t],
                mass=round(0.35 * _u(rng, 1 - MASS_DR, 1 + MASS_DR), 3),
                friction=round(0.4 * _u(rng, 1 - FRICTION_DR, 1 + FRICTION_DR), 3),
                pos=(0, 0, 0), yaw=_u(rng, -0.2, 0.2), rgba=[*colors[rng.integers(len(colors))], 1.0],
                graspable=False)


def _under_hands(robot: Pose2D, x: float, y: float, r: float, top: float) -> bool:
    """Would an item (world xy, footprint radius, top z) poke into a hand at the ready pose?"""
    c, s = math.cos(robot.yaw), math.sin(robot.yaw)
    lx, ly = c * (x - robot.x) + s * (y - robot.y), -s * (x - robot.x) + c * (y - robot.y)
    for (x0, x1), (y0, y1), low in READY_HANDS:
        if top < low - HAND_CLEARANCE:
            continue
        dx, dy = max(x0 - lx, lx - x1, 0), max(y0 - ly, ly - y1, 0)
        if math.hypot(dx, dy) < r + HAND_CLEARANCE:
            return True
    return False


def _place_on(counter: Counter, items: list[Item], rng, u_range, blocked=None) -> list[Item]:
    """Rejection-sample spots on the counter top; items that don't fit are dropped.

    `blocked(x, y, r, top_z)` can veto a spot (e.g. under the robot's hands)."""
    placed: list[tuple[float, float, float]] = []  # u, v, r
    out = []
    half_len = counter.size[1] / 2
    # graspable items first (every scene needs them), then big before small so they still find room
    for it in sorted(items, key=lambda i: (not i.graspable, -_footprint_r(i))):
        r = _footprint_r(it)
        for _ in range(200):
            u = _u(rng, u_range[0] + r, u_range[1] + r)
            v = _u(rng, -half_len + r + 0.02, half_len - r - 0.02)
            if u + r > counter.size[0] - 0.01:
                continue
            if not all(math.hypot(u - pu, v - pv) >= r + pr + GRASP_GAP for pu, pv, pr in placed):
                continue
            if blocked and blocked(*counter.to_world(u, v), r, counter.height + _height(it)):
                continue
            break
        else:
            continue
        placed.append((u, v, r))
        x, y = counter.to_world(u, v)
        z = counter.height + _height(it) / 2 + 0.0005
        if it.shape == "tray":
            z = counter.height + it.dims[2] / 2 + 0.0005
        it.pos = (round(x, 4), round(y, 4), round(z, 4))
        it.yaw = round(counter.pose.yaw + it.yaw, 4)
        out.append(it)
    return out


# ------------------------------------------------------------------------------- build ---

def _quat_yaw(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _static_box(parent, name, pos, half, rgba, yaw=0.0):
    g = parent.add_geom()
    g.name, g.type, g.size, g.pos, g.rgba = name, mujoco.mjtGeom.mjGEOM_BOX, half, pos, rgba
    g.quat = _quat_yaw(yaw)
    g.contype, g.conaffinity = ENV_CONTYPE, ENV_CONAFF
    return g


def add_scene(spec: mujoco.MjSpec, scene: Scene) -> None:
    """Counters, bin, items, lights and floor tint for `scene` (call after add_stage)."""
    wb = spec.worldbody
    for ctr in (scene.prep, scene.service):
        b = wb.add_body()
        b.name = f"counter_{ctr.name}"
        b.pos = [ctr.pose.x, ctr.pose.y, 0]
        b.quat = _quat_yaw(ctr.pose.yaw)
        _static_box(b, f"counter_{ctr.name}_geom", [0, 0, ctr.height / 2],
                    [ctr.size[0] / 2, ctr.size[1] / 2, ctr.height / 2], ctr.rgba)
        site = b.add_site()
        site.name, site.pos = f"counter_{ctr.name}_top", [0, 0, ctr.height]

    bn = scene.bin
    b = wb.add_body()
    b.name, b.pos, b.quat = "bin", [bn.pose.x, bn.pose.y, 0], _quat_yaw(bn.pose.yaw)
    hx, hy, h, t = bn.size[0] / 2, bn.size[1] / 2, bn.size[2], 0.008
    grey = [0.25, 0.27, 0.27, 1]
    _static_box(b, "bin_floor", [0, 0, t / 2], [hx, hy, t / 2], grey)
    walls = [([sx * (hx - t / 2), 0, h / 2], [t / 2, hy, h / 2]) for sx in (-1, 1)]
    walls += [([0, sy * (hy - t / 2), h / 2], [hx, t / 2, h / 2]) for sy in (-1, 1)]
    for i, (pos, half) in enumerate(walls):
        _static_box(b, f"bin_wall{i}", pos, half, grey)
    site = b.add_site()
    site.name, site.pos = "bin_opening", [0, 0, h]

    for it in scene.items:
        b = wb.add_body()
        b.name, b.pos, b.quat = it.name, list(it.pos), _quat_yaw(it.yaw)
        b.add_freejoint()
        if it.shape == "tray":
            x, y, t = it.dims
            rt, rh = TRAY_RIM
            parts = [([0, 0, 0], [x / 2, y / 2, t / 2])]
            parts += [([sx * (x / 2 - rt / 2), 0, rh / 2], [rt / 2, y / 2, rh / 2]) for sx in (-1, 1)]
            parts += [([0, sy * (y / 2 - rt / 2), rh / 2], [x / 2, rt / 2, rh / 2]) for sy in (-1, 1)]
            mass_each = it.mass / len(parts)
            for k, (pos, half) in enumerate(parts):
                _item_geom(b, f"{it.name}_geom{k}", mujoco.mjtGeom.mjGEOM_BOX, half, it, mass_each, pos)
        elif it.shape == "cylinder":
            _item_geom(b, f"{it.name}_geom", mujoco.mjtGeom.mjGEOM_CYLINDER, [it.dims[0], it.dims[1] / 2, 0], it, it.mass)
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


def _item_geom(body, name, typ, size, it: Item, mass, pos=(0, 0, 0)):
    g = body.add_geom()
    g.name, g.type, g.size, g.pos, g.rgba = name, typ, size, list(pos), it.rgba
    g.mass = mass
    g.friction = [it.friction, 0.01, 0.001]
    g.condim = 4
    g.solref = list(OBJECT_SOLREF)
    g.contype, g.conaffinity = OBJECT_CONTYPE, OBJECT_CONAFF


def robot_ctrl(m: mujoco.MjModel, profile, scene: Scene, overrides=None) -> np.ndarray:
    """Ready pose with the head looking at the counter and the base at the scene's start pose."""
    from roplay.sim.view import ready_ctrl

    ctrl = ready_ctrl(m, profile, {**LOOK_AT_COUNTER, **(overrides or {})})
    for name, val in (("base_x", scene.robot_start.x), ("base_y", scene.robot_start.y),
                      ("base_yaw", scene.robot_start.yaw)):
        ctrl[m.actuator(name).id] = val
    return ctrl


def build(seed: int, profile=None):
    """Compiled model + data for one seed, robot at the ready pose, items settled."""
    from roplay.embodiment.profile import load_profile
    from roplay.sim.g2_model import load_model
    from roplay.sim.view import add_stage, settle

    profile = profile or load_profile("agibot_g2_omnipicker")
    scene = generate(seed)
    spec = load_model()
    add_stage(spec)
    add_scene(spec, scene)
    m = spec.compile()
    d = mujoco.MjData(m)
    settle(m, d, robot_ctrl(m, profile, scene), secs=0.5)
    return scene, m, d


# ------------------------------------------------------------------------------- CLI -----

def _seed_range(text: str) -> list[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(t) for t in text.split(",")]


def contact_sheets(seeds: list[int], out, cols: int = 4):
    from pathlib import Path

    from roplay.sim.view import _save_png

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tiles: dict[str, list[np.ndarray]] = {"overview": [], "head_cam": []}
    for seed in seeds:
        scene, m, d = build(seed)
        r = mujoco.Renderer(m, 360, 480)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 215, -40, 4.2
        cam.lookat[:] = [0.6, 0.0, 0.6]
        r.update_scene(d, cam)
        tiles["overview"].append(r.render())
        r.update_scene(d, camera="head_color")
        tiles["head_cam"].append(r.render())
        r.close()
    paths = []
    for name, imgs in tiles.items():
        while len(imgs) % cols:
            imgs.append(np.zeros_like(imgs[0]))
        rows = [np.hstack(imgs[i:i + cols]) for i in range(0, len(imgs), cols)]
        p = out / f"{name}.png"
        _save_png(p, np.vstack(rows))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=str, default=None, help="e.g. 0-15 or 1,4,9 (with --png)")
    ap.add_argument("--png", type=str, default=None)
    args = ap.parse_args()
    if args.png:
        seeds = _seed_range(args.seeds or str(args.seed))
        for p in contact_sheets(seeds, args.png):
            print(p)
        print(f"tiles left->right, top->bottom = seeds {seeds}")
        return
    scene, m, d = build(args.seed)
    print(scene.model_dump_json(indent=1, include={"seed", "events", "stations"}))
    from mujoco import viewer

    with viewer.launch_passive(m, d) as v:
        while v.is_running():
            mujoco.mj_step(m, d)
            v.sync()


if __name__ == "__main__":
    main()
