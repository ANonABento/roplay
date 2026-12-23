"""A two-room house in MuJoCo for navigation 3 (explore, landmarks, object memory, find): its walls, a doorway, the
furniture the eyes should name, distractors they shouldn't, small items to hide, and the sensors that look at it.

    house = House.two_rooms()                  # the layout (world frame; home at the origin facing +x)
    sim = HouseSim(house)                      # the MuJoCo model built from it
    sim.lidar(pose, "lidar_front")             # one Mid-360 sweep by ray casting (sensor frame, like the GDK's)
    view = sim.look(pose, head_yaw, pitch)     # one head RGB-D look: depth, the segmentation, the camera
    sim.place_item("soda can", (x, y, z))      # hide an item (find trials)

Why MuJoCo and not the kinematic venue: exploration needs **occlusion** (a room behind a wall is unknown until the
robot looks through the door), and landmarks need **a camera**: depth + a segmentation render, lifted the way the
robot's head look will be. Both come from ray casting / rendering this one model (`mj_multiRay`, `mujoco.Renderer`).

What is modelled and what is not:
- **LiDAR**: each Mid-360 at its profile mount (t, q), a ray grid over its field of view (h 360 deg, v -7..52 deg,
  LIDAR_AZ_STEP x LIDAR_EL_STEP, shifted by a random part of a step each sweep: the Mid-360's non-repetitive
  pattern) with range noise (profile range_sigma_m). The front sensor keeps the base's front half, the rear one the
  back half (as `fake_vendor.sensor_points`). With a `lidar_model` (sim_sensors.LidarModel; the nav sim bench sets
  one, sim2-realism 12-22) also: the robot's own body (FK boxes) occludes and returns points, incidence-dependent
  noise and grazing loss, mixed points at depth edges, random dropout -- after the material hook (`apply_material`,
  sim2-world's MaterialFx when a scene installs one). Without one: range noise only, as before.
- **Head camera**: the head colour camera's intrinsics (profile head_color, 640 x 400, fy 305), placed from the head
  FK at the gaze pitch (HEAD_CAM_*: measured with `depth_reading` at head pitch -0.1 / 0 / 0.45). Depth noise:
  `depth_model` "r2" (default here) DEPTH_SIGMA_PER_M2 x r^2 (a guess); "measured" the robot's measured model
  (sim_sensors.depth_noise: z^2.3 noise, correlation, holes, outliers, flying pixels, 5 m range; the nav sim bench's).
  No lens distortion, no motion blur.
- **Not modelled**: glass (unless a material hook adds it), lighting, the robot's own arms in the head's view, wheel slip (the fake vendor's base is a
  unicycle). The furniture is boxes (a wire shelf is decks and posts; a table a top on legs).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]

# --- the house ------------------------------------------------------------------------------------------------------
WALL_T = 0.10  # m, wall thickness
WALL_H = 2.40  # m, wall height
DOOR_W = 1.20  # m, the doorway's clear width (a wide interior door: the G2 is 0.66 m wide, 0.79 m long; 0.9 m doors
#                need the vendor planner's exact footprint -- robot day)
DOOR_H = 2.05  # m, the doorway's clear height (the lintel above)
JAMB_W = 0.08  # m, a door frame's jamb (its width along the wall)
FRAME_PROUD = 0.03  # m a jamb stands out of the wall each side (what the camera sees as a door frame)
FLOOR_RGBA = (0.62, 0.58, 0.52, 1.0)
WALL_RGBA = (0.92, 0.92, 0.90, 1.0)

# --- sensors ---------------------------------------------------------------------------------------------------------
LIDAR_AZ_STEP = math.radians(1.0)  # rad between rays round (a Mid-360 sweep is ~20k points: 360 x 30 ~ 11k per sensor)
LIDAR_EL_STEP = math.radians(2.0)  # rad between rings (v fov -7..52 deg: 30 rings)
LIDAR_MAX = 12.0  # m: indoor returns past this are dropped (the house is 11 m long)
HEAD_CAM_FWD = 0.19  # m ahead of the head's yaw axis (FK at the gaze pitch: x 0.181-0.229 m over pitch -0.1..0.45)
HEAD_CAM_LEFT = 0.028  # m to the left (FK: y 0.028)
HEAD_CAM_Z = 1.75  # m over the floor (FK: 1.717 m + base_link's 0.041 m at the gaze pitch)
HEAD_PITCH0 = 0.4205  # rad the camera looks down at head pitch 0 (FK: optical axis z -0.408 -> 24.1 deg); + pitch = down
DEPTH_SIGMA_PER_M2 = 0.004  # m / m^2: depth noise sigma(r) = c r^2 (the head D-series at 2 m ~1-2 cm: plan_1211 §1)
SEG_BACKGROUND = -1  # label id of pixels on nothing named (floor, walls)


@dataclass
class Solid:
    """A piece of furniture or a wall part: a box (centre x, y, yaw; half sizes; bottom and top z). `label`: what the
    eyes should call it (a landmark's word), or None (walls, the floor). `kind`: wall / furniture / distractor / door."""
    name: str
    x: float
    y: float
    hx: float
    hy: float
    z0: float
    z1: float
    yaw: float = 0.0
    label: Optional[str] = None
    kind: str = "furniture"
    rgba: Tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    group: Optional[str] = None  # parts of one thing (a shelf's decks and posts, a table's top and legs)
    material: str = "matte"  # sim2-world: simbench_materials.MATERIALS (what it does to the LiDAR / head depth)
    render: bool = True  # False: truth only, not a box in the MuJoCo model (an articulated person's parts: capsules)


@dataclass
class Landmark:
    """The truth the landmark grader compares with: what it is, its footprint centre and size, its yaw."""
    label: str
    x: float
    y: float
    yaw: float
    depth: float  # along yaw
    length: float


@dataclass
class Item:
    """A small thing to find (find trials): its word, a primitive (cylinder: size = (r, h); box: (x, y, z); sphere:
    (r,)), its colour."""
    label: str
    shape: str
    size: Tuple[float, ...]
    rgba: Tuple[float, float, float, float]

    def half_height(self) -> float:
        return self.size[1] / 2 if self.shape == "cylinder" else self.size[2] / 2 if self.shape == "box" else self.size[0]


ITEMS: Tuple[Item, ...] = (  # what people ask for (sizes: a 330 ml can, a mug, a tennis ball, a TV remote, a book)
    Item("soda can", "cylinder", (0.033, 0.122), (0.85, 0.10, 0.10, 1.0)),
    Item("mug", "cylinder", (0.042, 0.095), (0.95, 0.95, 0.95, 1.0)),
    Item("tennis ball", "sphere", (0.034,), (0.85, 0.95, 0.20, 1.0)),
    Item("remote", "box", (0.05, 0.18, 0.022), (0.08, 0.08, 0.08, 1.0)),
    Item("book", "box", (0.16, 0.23, 0.03), (0.15, 0.30, 0.75, 1.0)),
)


@dataclass
class House:
    """Rooms (axis-aligned interiors x0, x1, y0, y1), solids, the truth landmarks, home and the item surfaces."""
    rooms: List[Tuple[float, float, float, float]]
    solids: List[Solid]
    landmarks: List[Landmark]
    home: Pose = (0.0, 0.0, 0.0)
    surfaces: Dict[str, Tuple[float, float, float, float, float]] = field(default_factory=dict)  # name -> x, y, hx, hy, z

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        xs = [r[0] for r in self.rooms] + [r[1] for r in self.rooms]
        ys = [r[2] for r in self.rooms] + [r[3] for r in self.rooms]
        return min(xs) - WALL_T, max(xs) + WALL_T, min(ys) - WALL_T, max(ys) + WALL_T

    @classmethod
    def two_rooms(cls) -> "House":
        """Room A (a lounge: the ping pong table, a bin, a sofa and an armchair) and room B (a kitchen: a counter, a
        wire shelf, a dining table, a cabinet), joined by a DOOR_W doorway in the wall between them."""
        A = (-1.0, 5.0, -2.5, 2.5)
        B = (5.1, 10.1, -2.5, 2.5)
        door_y = (0.4, 0.4 + DOOR_W)
        S: List[Solid] = []
        t, h = WALL_T, WALL_H

        def wall(name, x0, x1, y0, y1):
            S.append(Solid(name, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0, h, kind="wall",
                           rgba=WALL_RGBA))
        x0, x1, y0, y1 = A[0], B[1], A[2], A[3]
        wall("wall_s", x0 - t, x1 + t, y0 - t, y0)
        wall("wall_n", x0 - t, x1 + t, y1, y1 + t)
        wall("wall_w", x0 - t, x0, y0, y1)
        wall("wall_e", x1, x1 + t, y0, y1)
        mid0, mid1 = A[1], B[0]  # the wall between the rooms, with the doorway
        wall("wall_mid_s", mid0, mid1, y0, door_y[0])
        wall("wall_mid_n", mid0, mid1, door_y[1], y1)
        wall("lintel", mid0, mid1, door_y[0], door_y[1])
        S[-1].z0 = DOOR_H
        frame = (0.45, 0.30, 0.18, 1.0)
        mx = (mid0 + mid1) / 2
        for side, yj in (("s", door_y[0] - JAMB_W / 2), ("n", door_y[1] + JAMB_W / 2)):  # in the wall: DOOR_W clear
            S.append(Solid(f"door_jamb_{side}", mx, yj, (mid1 - mid0) / 2 + FRAME_PROUD, JAMB_W / 2, 0.0, DOOR_H,
                           label="door", kind="door", rgba=frame, group="door"))
        S.append(Solid("door_head", mx, (door_y[0] + door_y[1]) / 2, (mid1 - mid0) / 2 + FRAME_PROUD, DOOR_W / 2 + JAMB_W,
                       DOOR_H - JAMB_W, DOOR_H, label="door", kind="door", rgba=frame, group="door"))
        # room A
        pp = (2.4, -1.2, 2.74 / 2, 1.525 / 2)
        green = (0.10, 0.35, 0.22, 1.0)
        S.append(Solid("pp_top", pp[0], pp[1], pp[2], pp[3], 0.735, 0.76, label="ping pong table", rgba=green,
                       group="ping pong table"))
        _legs(S, "pp", pp, 0.735, "ping pong table", (0.15, 0.15, 0.15, 1.0))
        S.append(Solid("bin", 4.5, -2.15, 0.2, 0.2, 0.0, 0.6, label="bin", rgba=(0.25, 0.25, 0.28, 1.0)))
        S.append(Solid("sofa", 0.8, 2.05, 0.9, 0.42, 0.0, 0.8, kind="distractor", rgba=(0.45, 0.30, 0.55, 1.0)))
        S.append(Solid("armchair", -0.45, -1.95, 0.4, 0.4, 0.0, 0.9, kind="distractor", rgba=(0.55, 0.35, 0.30, 1.0)))
        # room B
        S.append(Solid("counter", 9.8, 0.0, 0.3, 1.2, 0.0, 0.9, label="counter", rgba=(0.80, 0.78, 0.70, 1.0)))
        sh = (7.0, 2.25, 0.6, 0.2)
        decks = (0.30, 0.75, 1.20)
        for i, z in enumerate(decks):
            S.append(Solid(f"shelf_deck{i}", sh[0], sh[1], sh[2], sh[3], z - 0.02, z, label="shelf",
                           rgba=(0.70, 0.70, 0.72, 1.0), group="shelf"))
        _legs(S, "shelf", sh, decks[-1], "shelf", (0.55, 0.55, 0.58, 1.0), r=0.015)
        tb = (7.4, -1.0, 0.6, 0.4)
        S.append(Solid("table_top", tb[0], tb[1], tb[2], tb[3], 0.72, 0.75, label="table", rgba=(0.60, 0.42, 0.25, 1.0),
                       group="table"))
        _legs(S, "table", tb, 0.72, "table", (0.40, 0.28, 0.18, 1.0))
        S.append(Solid("cabinet", 5.65, -2.2, 0.4, 0.25, 0.0, 0.9, kind="distractor", rgba=(0.82, 0.80, 0.74, 1.0)))
        lms = [Landmark("ping pong table", pp[0], pp[1], 0.0, 2 * pp[2], 2 * pp[3]),
               Landmark("bin", 4.5, -2.15, 0.0, 0.4, 0.4),
               Landmark("counter", 9.8, 0.0, 0.0, 0.6, 2.4),
               Landmark("shelf", sh[0], sh[1], 0.0, 2 * sh[2], 2 * sh[3]),
               Landmark("table", tb[0], tb[1], 0.0, 2 * tb[2], 2 * tb[3]),
               Landmark("door", mx, (door_y[0] + door_y[1]) / 2, 0.0, mid1 - mid0, DOOR_W)]
        surfaces = {"ping pong table": (pp[0], pp[1], pp[2], pp[3], 0.76),
                    "counter": (9.8, 0.0, 0.3, 1.2, 0.9),
                    "shelf": (sh[0], sh[1], sh[2], sh[3], decks[1]),
                    "table": (tb[0], tb[1], tb[2], tb[3], 0.75)}
        return cls([A, B], S, lms, (0.0, 0.0, 0.0), surfaces)

    # --- truth -------------------------------------------------------------------------------------------------------
    def footprints(self) -> List[Solid]:
        """Solids the base can touch (anything starting below the robot's top; not a `floor_feature` -- a rug, a sill,
        a cable: the base drives over those)."""
        return [s for s in self.solids if s.z0 < HEAD_CAM_Z and s.kind != "floor_feature"]

    def floor_free(self, res: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The truth free floor on a grid: (mask, xs, ys); free = inside a room and under no solid's footprint (a
        table's top counts: the base can't stand under it)."""
        bx0, bx1, by0, by1 = self.bounds
        xs = np.arange(bx0 + res / 2, bx1, res)
        ys = np.arange(by0 + res / 2, by1, res)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        inside = np.zeros(gx.shape, bool)
        for r in self.rooms:
            inside |= (gx >= r[0]) & (gx <= r[1]) & (gy >= r[2]) & (gy <= r[3])
        door = [s for s in self.solids if s.name == "lintel"]
        for s in door:  # the doorway's floor is free too
            inside |= (np.abs(gx - s.x) <= s.hx) & (np.abs(gy - s.y) <= s.hy)
        for s in self.footprints():
            inside &= _rect_dist(gx, gy, s) > 0.0
        return inside, xs, ys

    def clearance(self, x, y) -> np.ndarray:
        """Distance from points to the nearest solid footprint (m, vectorised)."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        best = np.full(np.broadcast(x, y).shape, np.inf)
        for s in self.footprints():
            best = np.minimum(best, _rect_dist(x, y, s))
        return best

    def footprint_clearance(self, pose: Pose, footprint=(0.40, 0.39, 0.33), step: float = 0.02) -> float:
        """The least distance from the base's footprint rectangle (front, back, side from base_link) to any solid:
        <= 0 is a contact."""
        f, b, s = footprint
        u = np.arange(-b, f + 1e-9, step)
        v = np.arange(-s, s + 1e-9, step)
        edge = np.vstack([np.c_[u, np.full_like(u, s)], np.c_[u, np.full_like(u, -s)],
                          np.c_[np.full_like(v, f), v], np.c_[np.full_like(v, -b), v]])
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        wx = pose[0] + c * edge[:, 0] - sn * edge[:, 1]
        wy = pose[1] + sn * edge[:, 0] + c * edge[:, 1]
        inside = any(bool(np.any(_rect_dist(np.array([pose[0]]), np.array([pose[1]]), so) <= 0)) for so in self.footprints())
        return -1.0 if inside else float(self.clearance(wx, wy).min())

    def outline(self, step: float = 0.05, z: float = 0.3) -> np.ndarray:
        """Points round every solid's footprint at height z (the fake vendor's own collision check)."""
        out = []
        for s in self.footprints():
            u = np.arange(-s.hx, s.hx + 1e-9, step)
            v = np.arange(-s.hy, s.hy + 1e-9, step)
            loc = np.vstack([np.c_[u, np.full_like(u, s.hy)], np.c_[u, np.full_like(u, -s.hy)],
                             np.c_[np.full_like(v, s.hx), v], np.c_[np.full_like(v, -s.hx), v]])
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            out.append(np.c_[s.x + c * loc[:, 0] - sn * loc[:, 1], s.y + sn * loc[:, 0] + c * loc[:, 1],
                             np.full(len(loc), z)])
        return np.vstack(out)


def _legs(S: List[Solid], name: str, rect, top_z: float, label: str, rgba, r: float = 0.03) -> None:
    """Four legs under a top (rect: centre x, y, half x, half y), inset by their size."""
    x, y, hx, hy = rect
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        S.append(Solid(f"{name}_leg{i}", x + sx * (hx - 2 * r), y + sy * (hy - 2 * r), r, r, 0.0, top_z, label=label,
                       rgba=rgba, group=label))


def _rect_dist(x, y, s: Solid) -> np.ndarray:
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    dx, dy = np.asarray(x) - s.x, np.asarray(y) - s.y
    lx, ly = c * dx + sn * dy, -sn * dx + c * dy
    ex = np.maximum(np.abs(lx) - s.hx, 0.0)
    ey = np.maximum(np.abs(ly) - s.hy, 0.0)
    out = np.hypot(ex, ey)
    inside = (np.abs(lx) <= s.hx) & (np.abs(ly) <= s.hy)
    return np.where(inside, -np.minimum(s.hx - np.abs(lx), s.hy - np.abs(ly)), out)


# --- the MuJoCo model -------------------------------------------------------------------------------------------------
def mjcf(house: House, items: Sequence[Item] = ITEMS, extra_xml: str = "") -> str:
    """The house as MJCF: a floor, every solid a static box geom (named as the solid; not the ones with render
    False), every item a static geom named `item:<label>` parked out of sight, `extra_xml` (more worldbody geoms: the
    bench's articulated people) and one camera the looks move."""
    g = []
    for s in house.solids:
        if not getattr(s, "render", True):
            continue
        q = (math.cos(s.yaw / 2), 0.0, 0.0, math.sin(s.yaw / 2))
        g.append(f'<geom name="{s.name}" type="box" pos="{s.x} {s.y} {(s.z0 + s.z1) / 2}" '
                 f'size="{s.hx} {s.hy} {(s.z1 - s.z0) / 2}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" '
                 f'rgba="{" ".join(map(str, s.rgba))}"/>')
    for i, it in enumerate(items):
        size = " ".join(str(v) for v in (it.size if it.shape != "box" else tuple(v / 2 for v in it.size)))
        g.append(f'<geom name="item:{it.label}" type="{it.shape}" pos="{i} 0 -10" size="{size}" '
                 f'rgba="{" ".join(map(str, it.rgba))}"/>')
    bx0, bx1, by0, by1 = house.bounds
    fovy = math.degrees(2 * math.atan(HEAD_H / 2 / HEAD_F))
    return f"""<mujoco model="house_two_rooms">
  <visual><global offwidth="{HEAD_W}" offheight="{HEAD_H}"/><quality shadowsize="0"/></visual>
  <worldbody>
    <light pos="{(bx0 + bx1) / 2} {(by0 + by1) / 2} 6" dir="0 0 -1" directional="true" diffuse="0.7 0.7 0.7"/>
    <geom name="floor" type="plane" pos="{(bx0 + bx1) / 2} {(by0 + by1) / 2} 0" size="{(bx1 - bx0) / 2 + 1} {(by1 - by0) / 2 + 1} 0.1"
          rgba="{" ".join(map(str, FLOOR_RGBA))}"/>
    {chr(10).join("    " + x for x in g)}
    {extra_xml}
    <camera name="head" pos="0 0 {HEAD_CAM_Z}" fovy="{fovy}"/>
  </worldbody>
</mujoco>"""


HEAD_W, HEAD_H = 640, 400  # profile head_color size
HEAD_F = 305.5  # px, profile head_color fx (fy 305.44)


@dataclass
class HeadView:
    """One head look: depth (m, planar), the per-pixel label id (SEG_BACKGROUND: nothing named), the label names, the
    camera (world position, rotation columns right / down / forward), the intrinsics, and where the base stood."""
    depth: np.ndarray
    seg: np.ndarray
    names: List[str]
    cam_pos: np.ndarray
    cam_rot: np.ndarray  # 3x3: columns = camera x (right), y (down), z (forward) in the world
    K: Tuple[float, float, float, float]
    base_pose: Pose
    head_yaw: float
    rgb: Optional[np.ndarray] = None
    pitch: float = 0.0

    def points_cam(self, mask: np.ndarray, stride: int = 1, max_range: float = math.inf) -> np.ndarray:
        """Camera-frame points (x right, y down, z forward) of the depth pixels in `mask`, nearer than max_range."""
        m = np.zeros_like(mask, bool)
        m[::stride, ::stride] = mask[::stride, ::stride]
        v, u = np.nonzero(m & (self.depth > 0) & (self.depth < max_range))
        z = self.depth[v, u]
        fx, fy, cx, cy = self.K
        return np.c_[(u - cx) / fx * z, (v - cy) / fy * z, z]

    def cam_in_base(self) -> Tuple[np.ndarray, np.ndarray]:
        """The camera in the base frame (position over the floor, rotation): what the head's FK gives on the robot."""
        return head_camera((0.0, 0.0, 0.0), self.head_yaw, self.pitch)

    def points(self, mask: np.ndarray, stride: int = 1) -> np.ndarray:
        """World (truth) points of the depth pixels in `mask` (N, 3): the grader's, never the robot's."""
        return self.points_cam(mask, stride) @ self.cam_rot.T + self.cam_pos


def head_camera(base: Pose, head_yaw: float, pitch: float) -> Tuple[np.ndarray, np.ndarray]:
    """(world position, rotation with columns right / down / forward) of the head colour camera."""
    yaw = base[2] + head_yaw
    c, s = math.cos(yaw), math.sin(yaw)
    pos = np.array([base[0] + c * HEAD_CAM_FWD - s * HEAD_CAM_LEFT, base[1] + s * HEAD_CAM_FWD + c * HEAD_CAM_LEFT,
                    HEAD_CAM_Z])
    down = HEAD_PITCH0 + pitch
    fwd = np.array([math.cos(down) * c, math.cos(down) * s, -math.sin(down)])
    right = np.array([s, -c, 0.0])
    dn = np.cross(fwd, right)
    return pos, np.c_[right, dn, fwd]


class HouseSim:
    """The MuJoCo house with its sensors. Thread-safe (one lock): the fake vendor's LiDAR thread and the look worker
    share it."""

    def __init__(self, house: Optional[House] = None, profile=None, seed: int = 0, items: Sequence[Item] = ITEMS,
                 extra_xml: str = ""):
        import mujoco

        from roplay.runtime.navigation import sim_sensors

        self.mj = mujoco
        self.house = house or House.two_rooms()
        self.items = {it.label: it for it in items}
        self.m = mujoco.MjModel.from_xml_string(mjcf(self.house, items, extra_xml))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self._renderer = None
        self._profile = profile
        self._rays: Dict[str, np.ndarray] = {}
        self.labels: List[str] = sorted({s.label for s in self.house.solids if s.label}
                                        | {f"item:{k}" for k in self.items} | {s.name for s in self.house.solids
                                                                              if s.kind == "distractor"})
        self._geom_label = np.full(self.m.ngeom, SEG_BACKGROUND, np.int32)
        for i in range(self.m.ngeom):
            nm = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            sol = next((s for s in self.house.solids if s.name == nm), None)
            key = (sol.label or (sol.name if sol.kind == "distractor" else None)) if sol else (nm if nm.startswith("item:") else None)
            if key is not None:
                self._geom_label[i] = self.labels.index(key)
        self.item_at: Dict[str, Optional[Tuple[float, float, float]]] = {k: None for k in self.items}
        # sensor models (module doc): the defaults keep this sim as it was; the nav sim bench sets the measured ones
        self.depth_model = "r2"  # or "measured"
        self.depth_scale = 1.0  # the measured model's noise x this
        self.lidar_model: Optional["sim_sensors.LidarModel"] = None
        self.self_points = 0  # LiDAR returns off the robot's own body (all sweeps so far)

    # --- items -------------------------------------------------------------------------------------------------------
    def place_item(self, label: str, at: Optional[Tuple[float, float, float]]) -> None:
        """Put an item with its bottom at `at` (world x, y, z of the surface), or park it out of sight (None)."""
        gid = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_GEOM, f"item:{label}")
        with self.lock:
            if at is None:
                self.m.geom_pos[gid] = (0.0, 0.0, -10.0)
            else:
                self.m.geom_pos[gid] = (at[0], at[1], at[2] + self.items[label].half_height())
            self.item_at[label] = None if at is None else tuple(at)  # type: ignore[assignment]
            self.mj.mj_forward(self.m, self.d)

    # --- LiDAR -------------------------------------------------------------------------------------------------------
    def profile(self):
        if self._profile is None:
            from roplay.embodiment.profile import load_profile

            self._profile = load_profile("agibot_g2_omnipicker")
        return self._profile

    def _ray_dirs(self, name: str) -> np.ndarray:
        if name not in self._rays:
            lid = self.profile().lidars[name]
            el = np.arange(math.radians(lid.v_fov_deg[0]), math.radians(lid.v_fov_deg[1]) + 1e-9, LIDAR_EL_STEP)
            az = np.arange(-math.pi, math.pi, LIDAR_AZ_STEP)
            self._ray_shape = getattr(self, "_ray_shape", {})
            self._ray_shape[name] = (len(az), len(el))
            A, E = np.meshgrid(az, el, indexing="ij")
            self._rays[name] = np.c_[(np.cos(E) * np.cos(A)).ravel(), (np.cos(E) * np.sin(A)).ravel(), np.sin(E).ravel()]
        return self._rays[name]

    def _jittered(self, name: str) -> np.ndarray:
        """This sweep's rays: the grid shifted by a random fraction of a step in azimuth and elevation (the Mid-360's
        pattern is non-repetitive: over a few sweeps it fills its field of view, so a 3 cm table edge is hit too)."""
        lid = self.profile().lidars[name]
        base = self._ray_dirs(name)
        el = np.arcsin(np.clip(base[:, 2], -1, 1)) + self.rng.uniform(0, LIDAR_EL_STEP)
        el = np.minimum(el, math.radians(lid.v_fov_deg[1]))
        az = np.arctan2(base[:, 1], base[:, 0]) + self.rng.uniform(0, LIDAR_AZ_STEP)
        return np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]

    def lidar(self, base: Pose, name: str, base_z: float) -> np.ndarray:
        """One sweep of `name` with base_link at `base` (world): hit points in the sensor's own frame (N, 3) float32,
        the half of the base it sees (front / rear). `base_z`: base_link over the floor."""
        from roplay.perception.camera import quat_xyzw_to_mat

        lid = self.profile().lidars[name]
        R_m = quat_xyzw_to_mat(lid.mount.q or (0, 0, 0, 1))
        t_m = np.array(lid.mount.t)
        c, s = math.cos(base[2]), math.sin(base[2])
        R_b = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        origin = R_b @ t_m + np.array([base[0], base[1], base_z])
        dirs = self._jittered(name)
        world_dirs = dirs @ (R_b @ R_m).T
        n = len(dirs)
        geomid = np.zeros(n, np.int32)
        dist = np.zeros(n, np.float64)
        normal = None
        with self.lock:
            self.mj.mj_multiRay(self.m, self.d, origin, world_dirs.ravel().copy(), None, 1, -1, geomid, dist, None, n,
                                LIDAR_MAX)
            dist = self.apply_material({"origin": origin, "dirs": world_dirs, "dist": dist, "geomid": geomid})["dist"]
            if self.lidar_model is not None:
                normal = self._normals(origin, world_dirs, dist, geomid)
        if self.lidar_model is not None:
            r_all = self._lidar_model_ranges(name, lid, world_dirs, dirs, t_m, R_m, origin, dist, geomid, normal)
            ok = np.isfinite(r_all) & (r_all > lid.range_m[0]) & (r_all < LIDAR_MAX)
            r = r_all[ok]
        else:
            ok = (dist > lid.range_m[0]) & (dist < LIDAR_MAX)
            r = dist[ok] + self.rng.normal(0.0, lid.range_sigma_m, int(ok.sum()))
        pts = dirs[ok] * r[:, None]
        base_x = (pts @ R_m.T + t_m)[:, 0]
        keep = base_x >= 0 if name == "lidar_front" else base_x < 0
        return pts[keep].astype(np.float32)

    material_fx = None  # sim2-world: a simbench_materials.MaterialFx (None: every surface a perfect diffuse return)

    def apply_material(self, hits: Dict, material_ids: Optional[np.ndarray] = None) -> Dict:
        """Per-material effects on one sweep's hits {origin, dirs, dist, geomid} (glass pass-through, mirror ghosts,
        dropout: a dropped ray's dist < 0). Identity unless a scene installed `material_fx` (minimal local hook by
        sim2-world; sim2-realism owns the sensor model)."""
        return hits if self.material_fx is None else self.material_fx.lidar(self, hits)

    def _normals(self, origin: np.ndarray, dirs: np.ndarray, dist: np.ndarray, geomid: np.ndarray) -> np.ndarray:
        """Each hit's unit surface normal (world), facing the sensor; zeros where nothing was hit. Under the lock."""
        mj = self.mj
        out = np.zeros((len(dist), 3))
        hit = (geomid >= 0) & np.isfinite(dist) & (dist >= 0)
        if not np.any(hit):
            return out
        P = origin + dirs * np.where(hit, dist, 0.0)[:, None]
        for g in np.unique(geomid[hit]):
            k = np.nonzero(hit & (geomid == g))[0]
            R = self.d.geom_xmat[g].reshape(3, 3)
            loc = (P[k] - self.d.geom_xpos[g]) @ R
            size = self.m.geom_size[g]
            ty = int(self.m.geom_type[g])
            if ty == int(mj.mjtGeom.mjGEOM_PLANE):
                nl = np.tile([0.0, 0.0, 1.0], (len(k), 1))
            elif ty == int(mj.mjtGeom.mjGEOM_BOX):
                rel = np.abs(loc) / np.maximum(size, 1e-9)
                ax = np.argmax(rel, axis=1)
                nl = np.zeros((len(k), 3))
                nl[np.arange(len(k)), ax] = np.sign(loc[np.arange(len(k)), ax])
            elif ty == int(mj.mjtGeom.mjGEOM_SPHERE):
                nl = loc
            elif ty == int(mj.mjtGeom.mjGEOM_CAPSULE):
                nl = loc - np.c_[np.zeros(len(k)), np.zeros(len(k)), np.clip(loc[:, 2], -size[1], size[1])]
            elif ty == int(mj.mjtGeom.mjGEOM_CYLINDER):
                cap = np.abs(loc[:, 2]) >= size[1] - 1e-3
                nl = np.where(cap[:, None], np.c_[np.zeros(len(k)), np.zeros(len(k)), np.sign(loc[:, 2])],
                              np.c_[loc[:, :2], np.zeros(len(k))])
            else:
                nl = -dirs[k] @ R  # (unknown shape: head on)
            nw = nl @ R.T
            nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9)
            flip = np.einsum("ij,ij->i", nw, dirs[k]) > 0
            nw[flip] *= -1
            out[k] = nw
        return out

    def _lidar_model_ranges(self, name, lid, world_dirs, dirs_sensor, t_m, R_m, origin, dist, geomid,
                            normal) -> np.ndarray:
        """The LiDAR model's range for every ray (inf: no return), after the material hook (`apply_material`, already
        applied to `dist`): the body's occlusion, then sim_sensors.lidar_effects (module doc)."""
        from roplay.runtime.navigation import sim_sensors as ss

        mdl = self.lidar_model
        d = np.where((dist > 0) & (geomid >= 0), dist, np.inf)  # (a ray the material hook dropped: dist < 0)
        g = np.where(np.isfinite(d), geomid, ss.NO_GEOM).astype(np.int32)
        normal = normal.copy()
        keep = np.isfinite(d)
        if mdl.self_occlusion:
            t_self = ss.self_range(dirs_sensor, ss.self_table(t_m, R_m, mdl.posture))
            mine = t_self < d
            d = np.where(mine, t_self, d)
            g = np.where(mine, ss.SELF_GEOM, g).astype(np.int32)
            normal[mine] = -world_dirs[mine]
            keep = np.isfinite(d) & ~(mine & (self.rng.random(len(d)) >= mdl.self_return))
            self.self_points += int(np.count_nonzero(mine))
        hits = ss.LidarHits(origin, world_dirs, d, g, normal, keep, np.zeros(len(d)))
        return ss.lidar_effects(hits, mdl, lid.range_sigma_m, self.rng, self._ray_shape.get(name))

    # --- the head camera ---------------------------------------------------------------------------------------------
    def look(self, base: Pose, head_yaw: float = 0.0, pitch: float = -0.1, rgb: bool = False) -> HeadView:
        """One head look from base_link at `base` (world), the head turned by head_yaw (+ left) and pitched by
        `pitch` (head joint, + down; the gaze pitch -0.1 by default)."""
        from roplay.sim import gl

        pos, R = head_camera(base, head_yaw, pitch)
        q = np.zeros(4)
        cam_axes = np.c_[R[:, 0], -R[:, 1], -R[:, 2]]  # MuJoCo camera: x right, y up, looking along -z
        self.mj.mju_mat2Quat(q, cam_axes.ravel())
        with self.lock:
            if self._renderer is None:
                self._renderer = gl.renderer(self.m, HEAD_H, HEAD_W)
            rd = self._renderer
            self.m.cam_pos[0], self.m.cam_quat[0] = pos, q
            self.mj.mj_forward(self.m, self.d)
            img = None
            if rgb:
                rd.update_scene(self.d, "head")
                img = rd.render().copy()
            rd.enable_depth_rendering()
            rd.update_scene(self.d, "head")
            depth = rd.render().copy()
            rd.disable_depth_rendering()
            rd.enable_segmentation_rendering()
            rd.update_scene(self.d, "head")
            seg = rd.render().copy()
            rd.disable_segmentation_rendering()
        gid = seg[..., 0]
        is_geom = seg[..., 1] == int(self.mj.mjtObj.mjOBJ_GEOM)
        lab = np.where(is_geom & (gid >= 0), self._geom_label[np.clip(gid, 0, self.m.ngeom - 1)], SEG_BACKGROUND)
        depth = self.noisy_depth(depth)
        return HeadView(depth.astype(np.float32), lab.astype(np.int32), list(self.labels), pos, R,
                        (HEAD_F, HEAD_F, HEAD_W / 2, HEAD_H / 2), tuple(base), head_yaw, img, pitch)  # type: ignore[arg-type]

    def noisy_depth(self, depth: np.ndarray, stride: int = 1) -> np.ndarray:
        """A rendered depth image (m, planar; already strided by `stride`) with this sim's depth noise (module doc)."""
        if self.depth_model == "measured":
            from roplay.runtime.navigation.sim_sensors import measured_depth

            return measured_depth(depth, self.rng, HEAD_F, HEAD_W / 2, HEAD_H / 2, stride, self.depth_scale)
        return depth + self.rng.normal(0.0, 1.0, depth.shape) * DEPTH_SIGMA_PER_M2 * depth ** 2

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


__all__ = ["House", "HouseSim", "HeadView", "ITEMS", "Item", "Landmark", "Solid", "head_camera"]
