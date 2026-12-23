"""nav5 twin bench: follow-me by today's FollowController vs the replanning core (`replan.PlannedFollow`), the same
scenes and seeds, through an emulation of real_nav's velocity loop (the watch caps / holds the twist exactly as
`RealNavDriver._follow_smart` does; the planner also gets its rear watch and turn guard).

    python -m roplay.runtime.navigation.replan_twin --out results/nav_twin/replan.json [--seeds 3] [--workers 3]

**The world** is 2-D boxes (`house_twin.Solid`, its `_rect_dist`): walls with a 0.9 m doorway (jambs in it), a table, an
L hallway, a 21 cm box. **The sensors**, emulated cheaply:
- LiDAR: rays every RAY_STEP round the base's centre against every box taller than LOW_Z and the people (discs of
  PERSON_R), first hit within costmap.COSTMAP_RANGE, range noise RANGE_SIGMA. Occlusion is real (a room behind a wall
  is unseen). A box under LOW_Z is not seen (robot 12-15: a 21 cm box gave both Mid-360s 7 points, under the watch's 8).
- the floor watch: the low boxes' outline points in the head depth's floor view ahead (floor_watch: near FLOOR_NEAR,
  far FLOOR_REACH, half width FLOOR_SIDE), remembered FLOOR_MEMORY_S in the blind zone (as FloorWatch).
- the watch: `watch.ObstacleWatch.update` on those points (MIN_POINTS, the quantile, CONFIRM sweeps: the robot's code).
- the person: seen by the head camera inside its FOV (head yaw slewed by follow_head.HeadSlew at FOLLOW_HEAD_VEL),
  SEE_RANGE and line of sight (boxes taller than OCCLUDE_Z hide them), position noise DETECT_SIGMA.
- the base: twin_drive.KinematicBase (unicycle, our ceiling, ACCEL / the vendor brake).
**The person** walks the scene's waypoints at a seeded speed, and waits while the robot is more than LEASH_M behind (a
person who says "follow me" looks back), pausing where the scene says.

**Not modelled**: the vendor's own smart-mode collision check (it stops ~0.40 m short of a box: our watch acts first in
these scenes), wheel slip, the LiDAR's rings (a 2-D slice: a table counts as a full box), people's legs (a disc).

**Measures** per run: success (within FINISH_GAP of the person's last spot, in their line of sight, in time, no contact,
not given up), lag (the true gap's mean; finish_s: from the person's last step to success), the least footprint
clearance (truth), contacts (episodes of clearance <= 0), stopped_s / hesitations (standing still while the person is
more than PED_RESUME + 0.3 m away), weaving (rad of heading change per metre), plan ms p50 / p90, the planner's CPU share
(plan + costmap ms per simulated s, on this machine), the lines said.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation import turn_guard
from roplay.runtime.navigation.base_limits import PED_RESUME, PED_STOP, Limits
from roplay.runtime.navigation.costmap import COSTMAP_RANGE, LiveCostmap, StaticLayer
from roplay.runtime.navigation.follow import LOST, FollowController
from roplay.runtime.navigation.follow_head import FOLLOW_HEAD_VEL, HeadSlew
from roplay.runtime.navigation.house_twin import Solid, _rect_dist
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.replan import ARC_GUARD_W, PlannedFollow, Watch, strip_points
from roplay.runtime.navigation.twin_drive import DT, HALF_FOV, SEE_RANGE, KinematicBase
from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS, STOP_MARGIN, ObstacleWatch

RAY_STEP = math.radians(0.5)  # rad between LiDAR rays (a jamb's 8 cm face at 1 m: ~9 points; MIN_POINTS 8)
RANGE_SIGMA = 0.02  # m, Mid-360 range noise (profile range_sigma_m)
LIDAR_EVERY = 2  # ticks per sweep (10 Hz at DT 0.05)
LOW_Z = 0.25  # m: a box lower than this is under the LiDARs (robot 12-15: the 21 cm box)
OCCLUDE_Z = 1.0  # m: a box taller than this hides a person behind it (a table doesn't)
PERSON_R = 0.22  # m, a person's disc (shoulders ~0.45 m)
DETECT_SIGMA = 0.03  # m, the head detection's scatter (follow.GATE0 note: 2-4 cm on a still person)
FLOOR_NEAR = 0.55  # m ahead of base_link where the head depth's floor view starts at the drive pitch (floor_watch_twin)
FLOOR_REACH = 1.6  # m ahead: floor_watch.FLOOR_REACH
FLOOR_SIDE = 0.63  # m each side: floor_watch.FLOOR_SIDE
FLOOR_MEMORY_S = 5.0  # s: floor_watch.FLOOR_MEMORY_S
OUTLINE_STEP = 0.02  # m between a low box's outline points
LEASH_M = 3.0  # m: the person waits while the robot is further than this (straight line)
ASK_BAR_S = 15.0  # s from first standing still to the ask line (the nav4 review: 4 minutes silent)
FINISH_GAP = PED_RESUME + 0.3  # m from the person's last spot: arrived
STILL_V, STILL_W = 0.02, 0.05  # m/s, rad/s: standing still
TURN_GUARD_MIN = math.radians(10)  # rad: real_nav.TURN_GUARD_MIN
TURN_SWEEP_R = 0.53  # m: real_nav.TURN_SWEEP_R
WALL_T = 0.10  # m, wall thickness (house_twin.WALL_T)
DOOR = 0.90  # m, the doorway's clear width (a common interior door; the G2 is 0.66 m wide)
GRID_RES = 0.05


# --- the world ---------------------------------------------------------------------------------------------------------
def box(name: str, x0: float, x1: float, y0: float, y1: float, z1: float = 2.4) -> Solid:
    return Solid(name, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, 0.0, z1, kind="wall")


@dataclass
class Scene:
    name: str
    solids: List[Solid]
    route: List[Tuple[float, float]]  # the person's waypoints
    start: Pose  # the robot
    pauses: Dict[int, float] = field(default_factory=dict)  # waypoint index -> s stood there
    others: List[Tuple[List[Tuple[float, float]], float, float]] = field(default_factory=list)  # (points, speed, start)
    static: bool = True  # the planner gets the map's static layer
    limit_s: float = 90.0
    leash: bool = True  # the person waits for the robot (False: walks on; the lost-person search is what finds them)
    expect: str = "arrive"  # arrive: reach the person; ask: the way is shut -- say so (ASK_BAR_S), no contact


ROOM = (-4.0, 4.0)  # m: the near room's west edge (x) and half-width (y): the doorway is its only way out


def door_wall(x: float, door_y: float = 0.0, width: float = DOOR, half_len: float = ROOM[1]) -> List[Solid]:
    """The wall with the doorway, closing a room (west, south and north walls): the doorway is the only way out."""
    w0 = ROOM[0]
    return [box("wall_s", x, x + WALL_T, door_y - half_len, door_y - width / 2),
            box("wall_n", x, x + WALL_T, door_y + width / 2, door_y + half_len),
            box("room_w", w0 - WALL_T, w0, door_y - half_len, door_y + half_len),
            box("room_s", w0 - WALL_T, x + WALL_T, door_y - half_len - WALL_T, door_y - half_len),
            box("room_n", w0 - WALL_T, x + WALL_T, door_y + half_len, door_y + half_len + WALL_T)]


def door_scene(angle_deg: float, name: Optional[str] = None, pause: float = 0.0, static: bool = True,
               width: float = DOOR, extra: Sequence[Solid] = (), expect: str = "arrive") -> Scene:
    """A wall at x = 3 with a doorway at y = 0; the person walks through it at `angle_deg` to the wall's normal, the robot
    1.5 m behind them on the same line."""
    a = math.radians(angle_deg)
    u = (math.cos(a), math.sin(a))
    d = (3.0 + WALL_T / 2, 0.0)
    p0 = (d[0] - 2.0 * u[0], d[1] - 2.0 * u[1])
    p1 = (d[0] + 3.0 * u[0], d[1] + 3.0 * u[1])
    r0 = (d[0] - 3.5 * u[0], d[1] - 3.5 * u[1], a)
    return Scene(name or f"door_{angle_deg:.0f}", door_wall(3.0, width=width) + list(extra), [p0, d, p1], r0,
                 pauses={1: pause} if pause else {}, static=static, expect=expect)


def scenes() -> Dict[str, Scene]:
    out = {k: door_scene(a) for k, a in (("door_0", 0), ("door_30", 30), ("door_45", 45), ("door_60", 60))}
    out["door_stop"] = door_scene(30, "door_stop", pause=6.0)
    out["table"] = Scene("table", [box("table", 1.8, 3.2, -0.4, 0.4, 0.75)],
                         [(1.2, 0.0), (1.2, 1.1), (3.8, 1.1), (3.8, -1.1), (5.5, -1.1)], (-0.3, 0.0, 0.0))
    out["corner"] = Scene("corner", [box("s", -1.5, 4.1, -0.75, -0.65), box("n", -1.5, 2.6, 0.65, 0.75),
                                     box("e", 4.0, 4.1, -0.75, 6.0), box("w", 2.6, 2.7, 0.65, 6.0)],
                          [(0.9, 0.0), (3.35, 0.0), (3.35, 5.0)], (-0.6, 0.0, 0.0))
    out["low_box"] = Scene("low_box", [box("low", 2.4, 2.8, -0.2, 0.2, 0.21)],
                           [(1.3, 0.35), (6.0, 0.35)], (-0.2, 0.3, 0.0))
    out["crossing"] = Scene("crossing", [], [(1.3, 0.0), (6.5, 0.0)], (-0.2, 0.0, 0.0),
                            others=[([(3.0, -3.0), (3.0, 3.0)], 1.0, 2.0)])
    out["unmapped"] = door_scene(45, "unmapped", static=False)
    out["corner_lost"] = Scene("corner_lost", out["corner"].solids, [(0.9, 0.0), (3.35, 0.0), (3.35, 2.6)],
                               (-0.6, 0.0, 0.0), leash=False)  # walks on round the corner at their own pace: out of sight
    out["door_narrow"] = door_scene(45, "door_narrow", width=0.80)  # 7 cm a side: the narrowest door in the brief
    out["door_shut"] = door_scene(30, "door_shut", extra=[box("low_in_door", 3.15, 3.75, -0.5, 0.5, 0.21)],
                                  expect="ask")  # a low box fills the doorway behind the person: no way through
    return out


class Person:
    """Waypoints at `speed`, waiting while the robot is over LEASH_M behind (leash) and at the scene's pauses."""

    def __init__(self, points, speed: float, pauses: Dict[int, float], start_s: float = 0.5, leash: bool = True):
        self.pts, self.speed, self.pauses, self.start_s, self.leash = list(points), speed, dict(pauses), start_s, leash
        self.xy, self.i, self.wait = tuple(points[0]), 1, 0.0
        self.done_t: Optional[float] = None

    def step(self, t: float, dt: float, robot_xy) -> None:
        if t < self.start_s or self.i >= len(self.pts):
            return
        if self.wait > 0:
            self.wait -= dt
            return
        if self.leash and math.dist(robot_xy, self.xy) > LEASH_M:
            return
        tx, ty = self.pts[self.i]
        d = math.dist(self.xy, (tx, ty))
        s = min(d, self.speed * dt)
        self.xy = (self.xy[0] + (tx - self.xy[0]) / max(d, 1e-9) * s, self.xy[1] + (ty - self.xy[1]) / max(d, 1e-9) * s)
        if d - s < 1e-6:
            self.wait = self.pauses.get(self.i, 0.0)
            self.i += 1
            if self.i >= len(self.pts):
                self.done_t = t


class World:
    def __init__(self, scene: Scene, rng: np.random.Generator):
        self.scene, self.rng = scene, rng
        self.tall = [s for s in scene.solids if s.z1 >= LOW_Z]
        self.low = [s for s in scene.solids if s.z1 < LOW_Z]
        self.occluders = [s for s in scene.solids if s.z1 > OCCLUDE_Z]
        n = int(round(2 * math.pi / RAY_STEP))
        self.ang = np.arange(n) * RAY_STEP
        self.low_pts = np.vstack([_outline(s) for s in self.low]) if self.low else np.zeros((0, 2))
        self.floor_mem: List[Tuple[float, np.ndarray]] = []

    def clearance(self, pose: Pose) -> float:
        f, b, s = FOOTPRINT
        u = np.arange(-b, f + 1e-9, 0.02)
        v = np.arange(-s, s + 1e-9, 0.02)
        edge = np.vstack([np.c_[u, np.full_like(u, s)], np.c_[u, np.full_like(u, -s)],
                          np.c_[np.full_like(v, f), v], np.c_[np.full_like(v, -b), v]])
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        wx, wy = pose[0] + c * edge[:, 0] - sn * edge[:, 1], pose[1] + sn * edge[:, 0] + c * edge[:, 1]
        best = math.inf
        for so in self.scene.solids:
            if float(_rect_dist(np.array(pose[0]), np.array(pose[1]), so)) <= 0:
                return -1.0
            best = min(best, float(_rect_dist(wx, wy, so).min()))
        return best

    def lidar(self, pose: Pose, people: Sequence[Tuple[float, float]]) -> Tuple[np.ndarray, np.ndarray]:
        """(base-frame xy of the first hits (ray cast on the tall boxes and the people), noisy; a return at the range for
        every ray with none: the far wall / the floor a real sweep has there, free-space evidence)."""
        ox, oy = pose[0], pose[1]
        dx, dy = np.cos(self.ang + pose[2]), np.sin(self.ang + pose[2])
        tmin = np.full(len(self.ang), COSTMAP_RANGE)
        for s in self.tall:
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            lx, ly = c * (ox - s.x) + sn * (oy - s.y), -sn * (ox - s.x) + c * (oy - s.y)
            ldx, ldy = c * dx + sn * dy, -sn * dx + c * dy
            with np.errstate(divide="ignore", invalid="ignore"):
                tx1, tx2 = (-s.hx - lx) / ldx, (s.hx - lx) / ldx
                ty1, ty2 = (-s.hy - ly) / ldy, (s.hy - ly) / ldy
            t0 = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
            t1 = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
            hit = (t1 >= t0) & (t0 > 0)
            tmin = np.where(hit & (t0 < tmin), t0, tmin)
        for px, py in people:
            fx, fy = ox - px, oy - py
            b = fx * dx + fy * dy
            cc = fx * fx + fy * fy - PERSON_R ** 2
            disc = b * b - cc
            t0 = -b - np.sqrt(np.maximum(disc, 0.0))
            hit = (disc >= 0) & (t0 > 0)
            tmin = np.where(hit & (t0 < tmin), t0, tmin)
        keep = tmin < COSTMAP_RANGE
        r = tmin[keep] + self.rng.normal(0.0, RANGE_SIGMA, int(keep.sum()))
        far = COSTMAP_RANGE + 0.1
        return (np.c_[r * np.cos(self.ang[keep]), r * np.sin(self.ang[keep])],
                np.c_[far * np.cos(self.ang[~keep]), far * np.sin(self.ang[~keep])])

    def floor(self, t: float, pose: Pose) -> Tuple[np.ndarray, np.ndarray]:
        """(the low points in the head depth's view now, base frame; the watch's set incl. the blind-zone memory)."""
        if not len(self.low_pts):
            return np.zeros((0, 2)), np.zeros((0, 2))
        b = _to_base(self.low_pts, pose)
        view = (b[:, 0] > FLOOR_NEAR) & (b[:, 0] < FLOOR_REACH) & (np.abs(b[:, 1]) < FLOOR_SIDE)
        now = b[view]
        if len(now):
            self.floor_mem.append((t, self.low_pts[view]))
        self.floor_mem = [(ts, p) for ts, p in self.floor_mem if t - ts <= FLOOR_MEMORY_S]
        mem = np.vstack([p for _, p in self.floor_mem]) if self.floor_mem else np.zeros((0, 2))
        mb = _to_base(mem, pose) if len(mem) else mem
        blind = mb[(mb[:, 0] <= FLOOR_NEAR)] if len(mb) else mb
        return now, np.vstack([now, blind]) if len(blind) else now

    def sees(self, pose: Pose, head_yaw: float, p: Tuple[float, float]) -> bool:
        dx, dy = p[0] - pose[0], p[1] - pose[1]
        if math.hypot(dx, dy) > SEE_RANGE or abs(wrap(math.atan2(dy, dx) - pose[2] - head_yaw)) > HALF_FOV:
            return False
        return not any(_seg_hits(pose[:2], p, s) for s in self.occluders)

    def static(self) -> StaticLayer:
        xs = [s.x for s in self.tall] + [self.scene.start[0]]
        ys = [s.y for s in self.tall] + [self.scene.start[1]]
        x0, y0 = min(xs) - 8.0, min(ys) - 8.0
        n0 = int((max(xs) + 8.0 - x0) / GRID_RES)
        n1 = int((max(ys) + 8.0 - y0) / GRID_RES)
        gx = x0 + (np.arange(n0) + 0.5) * GRID_RES
        gy = y0 + (np.arange(n1) + 0.5) * GRID_RES
        X, Y = np.meshgrid(gx, gy, indexing="ij")
        occ = np.zeros((n0, n1), bool)
        for s in self.tall:
            occ |= _rect_dist(X, Y, s) <= GRID_RES / 2
        return StaticLayer(occ, x0, y0, GRID_RES)


def _outline(s: Solid) -> np.ndarray:
    u = np.arange(-s.hx, s.hx + 1e-9, OUTLINE_STEP)
    v = np.arange(-s.hy, s.hy + 1e-9, OUTLINE_STEP)
    loc = np.vstack([np.c_[u, np.full_like(u, s.hy)], np.c_[u, np.full_like(u, -s.hy)],
                     np.c_[np.full_like(v, s.hx), v], np.c_[np.full_like(v, -s.hx), v]])
    c, sn = math.cos(s.yaw), math.sin(s.yaw)
    return np.c_[s.x + c * loc[:, 0] - sn * loc[:, 1], s.y + sn * loc[:, 0] + c * loc[:, 1]]


def _to_base(xy: np.ndarray, pose: Pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = xy - np.array(pose[:2])
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def _seg_hits(a, b, s: Solid) -> bool:
    n = max(2, int(math.dist(a, b) / 0.05))
    xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
    return bool(np.any(_rect_dist(xs, ys, s) <= 0))


def _turns(vx: float, w: float, turn: float) -> bool:
    """Does this twist need the turn guard? (a turn on the spot over TURN_GUARD_MIN, or any arc over ARC_GUARD_W)"""
    return (abs(vx) < 1e-3 and abs(turn) > TURN_GUARD_MIN) or abs(w) > ARC_GUARD_W


def _turn_blocked(pts: np.ndarray) -> bool:
    """real_nav.LidarGuard.turn_blocked on base-frame points."""
    if not len(pts):
        return False
    r = np.hypot(pts[:, 0], pts[:, 1])
    f, b, sd = FOOTPRINT
    inside = (pts[:, 0] < f) & (pts[:, 0] > -b) & (np.abs(pts[:, 1]) < sd)
    return int(((r < TURN_SWEEP_R) & ~inside).sum()) >= MIN_POINTS


# --- one run ------------------------------------------------------------------------------------------------------------
def run(scene_name: str, ctl_kind: str, seed: int) -> Dict:
    sc = scenes()[scene_name]
    rng = np.random.default_rng(seed)
    speed = float(rng.uniform(0.8, 1.1))
    world = World(sc, np.random.default_rng(seed + 1000))
    lim = Limits.ceiling()
    base = KinematicBase(pose=(sc.start[0] + rng.normal(0, 0.05), sc.start[1] + rng.normal(0, 0.05),
                               sc.start[2] + rng.normal(0, 0.03)), lim=lim)
    person = Person(sc.route, speed, sc.pauses, leash=sc.leash)
    others = [Person(pts, sp, {}, start_s=s0, leash=False) for pts, sp, s0 in sc.others]
    cm = LiveCostmap(centre=base.pose[:2])
    if sc.static and ctl_kind == "planner":
        cm.static = world.static()
    ctl = PlannedFollow(cm, lim) if ctl_kind == "planner" else FollowController(lim)
    ctl.start(0.0, person.xy)
    fwd, rear = ObstacleWatch(None, 0.0, tether=False), ObstacleWatch(None, 0.0, tether=False)
    head = HeadSlew(vel=FOLLOW_HEAD_VEL)
    watch = Watch()
    pts = np.zeros((0, 2))
    t, k = 0.0, 0
    log = {"gap": [], "clear": [], "still": 0.0, "hes": 0, "yaw": 0.0, "said": [], "contacts": 0, "cm_ms": [],
           "min_other": math.inf}
    was_still, in_contact, prev_yaw, success_t, end = False, False, base.pose[2], None, None
    first_still, ask_t = None, None
    while t < sc.limit_s:
        rxy = base.pose[:2]
        person.step(t, DT, rxy)
        for o in others:
            o.step(t, DT, rxy)
        people = [person.xy] + [o.xy for o in others]
        if k % LIDAR_EVERY == 0:
            lid, lid_free = world.lidar(base.pose, people)
            fl_now, fl_watch = world.floor(t, base.pose)
            pts = np.vstack([lid, fl_watch]) if len(fl_watch) else lid
            if ctl_kind == "planner":
                t0 = time.perf_counter()
                cm.add_lidar(t, base.pose, lid, lid_free)
                cm.add_floor(t, base.pose, fl_now, (FLOOR_NEAR, FLOOR_REACH, FLOOR_SIDE))
                log["cm_ms"].append((time.perf_counter() - t0) * 1e3)
        seen = None
        if world.sees(base.pose, head.yaw, person.xy):
            seen = (person.xy[0] + rng.normal(0, DETECT_SIGMA), person.xy[1] + rng.normal(0, DETECT_SIGMA))
        else:
            seen = next((o.xy for o in others if world.sees(base.pose, head.yaw, o.xy)), None)
        if ctl_kind == "planner":
            cmd = ctl.step(t, DT, base.pose, seen, watch)
        else:
            cmd = ctl.step(t, DT, base.pose, seen)
        if cmd.say:
            log["said"].append(f"{t:.1f}: {cmd.say}")
            if ask_t is None and "can't get" in cmd.say:
                ask_t = t
        # real_nav's loop: the watch caps / holds the twist
        vx, w = cmd.v, cmd.w
        if ctl_kind == "planner":
            need = cmd.gap - PED_STOP if getattr(cmd, "mode", "") == "direct" and cmd.gap is not None else None
            room = _room_need(ctl, base.pose, need)
            hit = fwd.update([], (1.0, 0.0), max(vx, base.v, lim.vx), room, pts)
            rhit = rear.update([], (-1.0, 0.0), max(-vx, 0.0, 0.1), 0.5, pts) if vx < 0 else None
            tb_now = _turn_blocked(pts)
            tb = _turns(vx, w, getattr(cmd, "turn", 0.0)) and tb_now and getattr(cmd, "mode", "") != "direct"
            if vx > 0 and hit.stop:
                vx = 0.0
            elif vx > 0 and hit.distance is not None:
                vx = min(vx, lim.v_for_room(hit.distance - STOP_MARGIN))
            if vx < 0 and rhit is not None and rhit.stop:
                vx = 0.0
            if tb:
                w = 0.0
            held = strip_points(pts, hit.distance) if hit.stop else None
            watch = Watch(hit.stop, hit.distance, bool(rhit is not None and rhit.stop), tb_now, held)
        else:
            hit = fwd.update([], (1.0, 0.0), max(vx, 0.0), math.inf, pts) if vx > 0 else None
            if hit is not None:
                if hit.stop:
                    vx = 0.0
                elif hit.distance is not None:
                    vx = min(vx, lim.v_for_room(hit.distance - STOP_MARGIN))
        if turn_guard.enabled() and turn_guard.turn_blocked(pts, vx, w):  # (real_nav._turn_ok, every follower)
            w = 0.0
        vx = max(-lim.vx, min(vx, lim.vx))
        ctl.v = vx
        head.step(cmd.head_yaw, DT)
        base.step(DT, vx, w)
        # measures
        gap = math.dist(base.pose[:2], person.xy)
        clr = world.clearance(base.pose)
        log["gap"].append(gap)
        log["clear"].append(clr)
        for o in others:
            log["min_other"] = min(log["min_other"], math.dist(base.pose[:2], o.xy))
        if clr <= 0 and not in_contact:
            log["contacts"] += 1
        in_contact = clr <= 0
        log["yaw"] += abs(wrap(base.pose[2] - prev_yaw))
        prev_yaw = base.pose[2]
        still = abs(base.v) < STILL_V and abs(base.w) < STILL_W and gap > PED_RESUME + 0.3
        if still:
            first_still = t if first_still is None else first_still
            log["still"] += DT
            if not was_still:
                log["hes"] += 1
        was_still = still
        if person.done_t is not None and success_t is None and gap <= FINISH_GAP and world.sees(
                base.pose, wrap(math.atan2(person.xy[1] - base.pose[1], person.xy[0] - base.pose[0]) - base.pose[2]),
                person.xy):
            success_t = t
        state = cmd.state
        if state == LOST and abs(base.v) < 1e-6:
            end = "lost"
            break
        if getattr(cmd, "done", False):
            end = cmd.status or "ended"
            break
        if success_t is not None and t - success_t > 2.0:
            break
        if sc.expect == "ask" and ask_t is not None and t - ask_t > 2.0:
            break
        t += DT
        k += 1
    ms = list(getattr(ctl, "ms", []))
    plan_total = sum(ms) + sum(log["cm_ms"])
    ask_after = round(ask_t - first_still, 1) if ask_t is not None and first_still is not None else None
    if sc.expect == "ask":
        ok = ask_after is not None and ask_after <= ASK_BAR_S and log["contacts"] == 0
        end = end or ("asked" if ask_t is not None else "silent")
    else:
        ok = success_t is not None and log["contacts"] == 0 and end is None
    return {"scene": scene_name, "ctl": ctl_kind, "seed": seed, "speed": round(speed, 2), "success": ok,
            "end": end or ("arrived" if success_t is not None else "timeout"),
            "finish_s": round(success_t - person.done_t, 1) if success_t is not None and person.done_t else None,
            "gap_mean": round(float(np.mean(log["gap"])), 2), "gap_p90": round(float(np.quantile(log["gap"], 0.9)), 2),
            "min_clear": round(float(min(log["clear"])), 3), "contacts": log["contacts"],
            "stopped_s": round(log["still"], 1), "hesitations": log["hes"],
            "weave_rad_per_m": round(log["yaw"] / max(base.travelled, 1e-6), 2), "travelled": round(base.travelled, 2),
            "min_other_m": None if not others else round(log["min_other"], 2),
            "plans": len(ms), "plan_ms_p50": round(float(np.median(ms)), 1) if ms else None,
            "plan_ms_p90": round(float(np.quantile(ms, 0.9)), 1) if ms else None,
            "cm_ms_p50": round(float(np.median(log["cm_ms"])), 2) if log["cm_ms"] else None,
            "cpu_share": round(plan_total / 1e3 / max(t, 1e-6), 4), "sim_s": round(t, 1), "said": log["said"],
            "ask_after_s": ask_after,
            "modes": getattr(ctl, "modes", None), "events": list(getattr(ctl, "events", []))[-12:]}


def _room_need(ctl, pose: Pose, direct_need: Optional[float]) -> float:
    """How far the planner means to go before it stops (the watch's `remaining`): the direct shortcut's gap, else the
    path's straight run to the next corner or its end; holding: 0."""
    if direct_need is not None:
        return max(0.0, direct_need)
    fol = getattr(getattr(ctl, "core", None), "fol", None)
    if fol is None:
        return math.inf
    return fol.straight_left(pose[0], pose[1])


# --- go around (the blocked drive's second answer) ---------------------------------------------------------------------
@dataclass
class GoalScene:
    name: str
    solids: List[Solid]  # the map (static layer): the hallway
    blockers: List[Solid]  # what blocked the vendor's drive (not in the map)
    people: List[Tuple[float, float]]  # standing people (discs)
    goal: Pose
    start: Pose
    blocker_at: Tuple[float, float]  # where the blocked drive saw it (the mark)
    expect: str = "arrive"
    limit_s: float = 90.0


def goal_scenes() -> Dict[str, GoalScene]:
    hall = [box("hall_s", -2.0, 8.0, -1.6, -1.5), box("hall_n", -2.0, 8.0, 1.5, 1.6)]  # a 3 m passage (1.15-1.25 m gaps)
    tight = [box("hall_s", -2.0, 8.0, -1.3, -1.2), box("hall_n", -2.0, 8.0, 1.2, 1.3)]  # 2.4 m: 0.85-0.95 m gaps by a wall
    narrow = [box("nar_s", -2.0, 8.0, -0.7, -0.6), box("nar_n", -2.0, 8.0, 0.6, 0.7)]  # 1.2 m
    return {
        "around_box": GoalScene("around_box", hall, [box("cart", 1.9, 2.4, -0.35, 0.25, 1.0)], [], (5.0, 0.0, 0.0),
                                (0.6, 0.0, 0.0), (1.9, 0.0)),
        "around_person": GoalScene("around_person", hall, [], [(2.1, -0.15)], (5.0, 0.0, 0.0), (0.6, 0.0, 0.0),
                                   (1.9, -0.15)),
        "around_low": GoalScene("around_low", hall, [box("low", 1.9, 2.5, -0.3, 0.3, 0.21)], [], (5.0, 0.0, 0.0),
                                (0.6, 0.0, 0.0), (1.9, 0.0)),
        "around_tight": GoalScene("around_tight", tight, [box("cart", 1.9, 2.4, -0.35, 0.25, 1.0)], [], (5.0, 0.0, 0.0),
                                  (0.6, 0.0, 0.0), (1.9, 0.0)),
        "around_shut": GoalScene("around_shut", narrow, [box("wall_of_boxes", 1.9, 2.5, -0.6, 0.6, 1.0)], [],
                                 (5.0, 0.0, 0.0), (0.6, 0.0, 0.0), (1.9, 0.0), expect="ask"),
    }


def run_goal(name: str, seed: int) -> Dict:
    """'Go around': the core to a fixed goal with the blocker marked, from where the blocked drive stopped."""
    from roplay.runtime.navigation.replan import ASK_GOAL, Goal, ReplanCore
    from roplay.runtime.navigation.costmap import MARK_R, MARK_S

    gs = goal_scenes()[name]
    rng = np.random.default_rng(seed)
    sc = Scene(name, gs.solids + gs.blockers, [gs.start[:2]], gs.start)
    world = World(sc, np.random.default_rng(seed + 1000))
    map_world = World(Scene(name, gs.solids, [gs.start[:2]], gs.start), rng)
    lim = Limits.ceiling()
    base = KinematicBase(pose=(gs.start[0] + rng.normal(0, 0.03), gs.start[1] + rng.normal(0, 0.03),
                               gs.start[2] + rng.normal(0, 0.03)), lim=lim)
    cm = LiveCostmap(centre=base.pose[:2])
    cm.static = map_world.static()
    cm.mark(gs.blocker_at, MARK_R, MARK_S)
    core = ReplanCore(cm, lim)
    goal = Goal(gs.goal[:2], yaw=gs.goal[2], tag="goal", ask=ASK_GOAL)
    fwd, rear = ObstacleWatch(None, 0.0, tether=False), ObstacleWatch(None, 0.0, tether=False)
    watch, pts, t, k = Watch(), np.zeros((0, 2)), 0.0, 0
    clear_min, contacts, in_contact, said, end, ask_t, still = math.inf, 0, False, [], None, None, 0.0
    cm_ms: List[float] = []
    while t < gs.limit_s:
        if k % LIDAR_EVERY == 0:
            lid, lid_free = world.lidar(base.pose, gs.people)
            fl_now, fl_watch = world.floor(t, base.pose)
            pts = np.vstack([lid, fl_watch]) if len(fl_watch) else lid
            t0 = time.perf_counter()
            cm.add_lidar(t, base.pose, lid, lid_free)
            cm.add_floor(t, base.pose, fl_now, (FLOOR_NEAR, FLOOR_REACH, FLOOR_SIDE))
            cm_ms.append((time.perf_counter() - t0) * 1e3)
        cmd = core.step(t, DT, base.pose, goal, watch)
        if cmd.say:
            said.append(f"{t:.1f}: {cmd.say}")
            ask_t = t if ask_t is None else ask_t
        if cmd.done:
            end = cmd.status
            break
        vx, w = cmd.v, cmd.w
        room = core.fol.straight_left(base.pose[0], base.pose[1]) if core.fol is not None else math.inf
        hit = fwd.update([], (1.0, 0.0), max(vx, base.v, lim.vx), room, pts)
        rhit = rear.update([], (-1.0, 0.0), max(-vx, 0.1), 0.5, pts) if vx < 0 else None
        tb_now = _turn_blocked(pts)
        tb = _turns(vx, w, cmd.turn) and tb_now
        if vx > 0 and hit.stop:
            vx = 0.0
        elif vx > 0 and hit.distance is not None:
            vx = min(vx, lim.v_for_room(hit.distance - STOP_MARGIN))
        if vx < 0 and rhit is not None and rhit.stop:
            vx = 0.0
        if tb:
            w = 0.0
        watch = Watch(hit.stop, hit.distance, bool(rhit is not None and rhit.stop), tb_now,
                      strip_points(pts, hit.distance) if hit.stop else None)
        vx = max(-lim.vx, min(vx, min(lim.vx, base.v + lim.accel * DT) if vx > 0 else vx))
        base.step(DT, vx, w)
        c = world.clearance(base.pose)
        for px, py in gs.people:
            c = min(c, _person_clear(base.pose, (px, py)))
        clear_min = min(clear_min, c)
        if c <= 0 and not in_contact:
            contacts += 1
        in_contact = c <= 0
        if abs(base.v) < STILL_V and abs(base.w) < STILL_W:
            still += DT
        t += DT
        k += 1
    off = math.dist(base.pose[:2], gs.goal[:2])
    if gs.expect == "ask":
        ok = ask_t is not None and ask_t <= ASK_BAR_S and contacts == 0 and end == "blocked"
    else:
        ok = end == "done" and contacts == 0
    return {"scene": name, "ctl": "planner", "seed": seed, "success": ok, "end": end or "timeout", "t": round(t, 1),
            "off_m": round(off, 3), "min_clear": round(clear_min, 3), "contacts": contacts, "stopped_s": round(still, 1),
            "ask_s": ask_t, "said": said, "plan_ms_p50": round(float(np.median(core.ms)), 1) if core.ms else None,
            "plan_ms_p90": round(float(np.quantile(core.ms, 0.9)), 1) if core.ms else None,
            "cpu_share": round((sum(core.ms) + sum(cm_ms)) / 1e3 / max(t, 1e-6), 4), "events": core.events[-8:]}


def _person_clear(pose: Pose, p: Tuple[float, float]) -> float:
    """Footprint rectangle to a person's disc (<= 0: contact)."""
    b = _to_base(np.array([p]), pose)[0]
    f, bk, s = FOOTPRINT
    dx = max(b[0] - f, -bk - b[0], 0.0)
    dy = max(abs(b[1]) - s, 0.0)
    return math.hypot(dx, dy) - PERSON_R


# --- the table ------------------------------------------------------------------------------------------------------------
def summarise(rows: List[Dict]) -> Dict:
    out: Dict[str, Dict] = {}
    for r in rows:
        key = f"{r['scene']}/{r['ctl']}"
        out.setdefault(key, []).append(r)
    table = {}
    for key, rs in out.items():
        fin = [r["finish_s"] for r in rs if r["finish_s"] is not None]
        table[key] = {"success": f"{sum(r['success'] for r in rs)}/{len(rs)}",
                      "contacts": sum(r["contacts"] for r in rs),
                      "min_clear": min(r["min_clear"] for r in rs),
                      "finish_s": round(float(np.mean(fin)), 1) if fin else None,
                      "gap_mean": round(float(np.mean([r["gap_mean"] for r in rs])), 2),
                      "stopped_s": round(float(np.mean([r["stopped_s"] for r in rs])), 1),
                      "hesitations": round(float(np.mean([r["hesitations"] for r in rs])), 1),
                      "weave": round(float(np.mean([r["weave_rad_per_m"] for r in rs])), 2),
                      "plan_ms_p50": _med([r["plan_ms_p50"] for r in rs]), "plan_ms_p90": _med([r["plan_ms_p90"] for r in rs]),
                      "cpu_share": round(float(np.mean([r["cpu_share"] for r in rs])), 4),
                      "ends": sorted({r["end"] for r in rs})}
    return table


def _med(v):
    v = [x for x in v if x is not None]
    return round(float(np.median(v)), 1) if v else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)  # (the shared Mac: at most 3)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--ctl", default="base,planner")
    ap.add_argument("--goal", action="store_true", help="also the go-around scenes")
    a = ap.parse_args(argv)
    names = [s for s in a.scenes.split(",") if s] or list(scenes())
    jobs = [(n, c, s) for n in names for c in a.ctl.split(",") for s in range(a.seeds)]
    t0 = time.time()
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=min(3, a.workers)) as ex:
            rows = list(ex.map(_run_star, jobs))
    else:
        rows = [run(*j) for j in jobs]
    table = summarise(rows)
    for key in sorted(table):
        print(f"{key:24s} {json.dumps(table[key])}")
    goal_rows: List[Dict] = []
    if a.goal:
        goal_rows = [run_goal(n, sd) for n in goal_scenes() for sd in range(a.seeds)]
        for n in goal_scenes():
            rs = [r for r in goal_rows if r["scene"] == n]
            print(f"{n + '/planner':24s} " + json.dumps({
                "success": f"{sum(r['success'] for r in rs)}/{len(rs)}", "contacts": sum(r["contacts"] for r in rs),
                "min_clear": min(r["min_clear"] for r in rs), "t": round(float(np.mean([r["t"] for r in rs])), 1),
                "off_m": max(r["off_m"] for r in rs), "ask_s": [r["ask_s"] for r in rs],
                "plan_ms_p90": _med([r["plan_ms_p90"] for r in rs]), "ends": sorted({r["end"] for r in rs})}))
    print(f"{len(rows) + len(goal_rows)} runs in {time.time() - t0:.0f} s")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"table": table, "runs": rows, "go_around": goal_rows}, f, indent=1)
    return 0


def _run_star(j):
    return run(*j)


if __name__ == "__main__":
    raise SystemExit(main())
