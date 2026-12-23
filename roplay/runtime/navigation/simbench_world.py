"""The navigation sim benchmark's world (nav-simbench): a generated room (simbench_rooms) in the MuJoCo twin, sensed the
way the robot senses (both Mid-360s ray cast, the head depth camera rendered), the fake vendor GDK on top of it with the
robot's measured stop physics, people who walk, and a truth monitor that grades every drive.

    rig = Rig(scenario, Knobs(latency=0.15, noise=1.0))   # sim + fake vendor + real_nav driver (+ floor watch)
    ...  rig.d.go_to(...), rig.d.drive_path(...), rig.d.follow(...)                 # the robot's own code paths
    rig.mon.segment()                                         # metrics of the drive since the last segment()
    rig.close()

**What the robot code sees** -- exactly what it sees on the robot, through the same classes: `real_nav.RealNavDriver`
(PoseWatch, LidarGuard / watch.ObstacleWatch, smooth, turn_guard, the squeeze, arrive, dock) over `vendor_nav.VendorNav`
over `fake_vendor`'s GDK; LiDAR sweeps by ray casting the room (`house_twin.HouseSim.lidar`, the profile's mounts and
range noise); the floor watch (`floor_watch.FloorWatch`, on by default on the robot) on head depth frames rendered at
the drive pitch; follow's person from the head (truth + the robot's measured miss rates, smooth_twin) and the LiDAR.

**The physics knobs** (`Knobs`; defaults = the measured robot):
- `brake` 0.5 m/s^2: every stop (velocity mode and the vendor's own cancel) slows at this (robot: 0.48-0.57;
  nav_doorway §1);
- `latency` 0.15 s: a twist reaches the wheels this long after we send it (robot fit, smooth.LAT_CMD);
- `noise` x1: the Mid-360 range sigma (profile 2 cm) and the head depth noise (house_twin.DEPTH_SIGMA_PER_M2) times this;
- `vendor_check`: the fake vendor's smart-mode hold / collision check (True); False = our watch alone (the sweep);
- `smart_side`: the smart mode's envelope beyond our footprint a side (fake_vendor.SMART_SIDE_GUESS: the robot's
  sphere model) -- the default bench keeps the modelled vendor;
- `vendor_sees_low` 0.10 m: clutter at least this tall is in the vendor planner's map and its collision check (its
  3-D LiDAR costmap keeps 0.06-2.0 m, nav_doorway §2; it plans round what it sees); lower boxes only our floor watch
  can see (GUESS: robot 12-15, the Mid-360s gave a 21 cm box 7 points at 0.75 m -- a 6-10 cm box far fewer).
- the vendor's normal_navi decelerates to its own goal on its own profile (VENDOR_BRAKE: it arrives within cm, robot
  12-15); `brake` is every other stop.

**What the fake vendor's planner knows**: the room's walls, furniture, the clutter above `vendor_sees_low` and the
people standing still (its costmap's obstacle layer holds them); never a walking person (it doesn't replan round one:
its collision check stops for them and fails after 5 s, as fake_vendor models).
"""

from __future__ import annotations

import math
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation import house_twin
from roplay.runtime.navigation.base_limits import VENDOR_BRAKE
from roplay.runtime.navigation.fake_vendor import (ACCEL, CALL_S, FOOTPRINT, ODOM_ORIGIN, SMART_SIDE_GUESS, Box,
                                                    FakeWorld, fake_driver)
from roplay.runtime.navigation.house_twin import House, HouseSim, Solid, _rect_dist
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.simbench_rooms import PersonSpec, Scenario

SPEEDUP = 4.0  # sim s per wall s (the LiDAR casts, the floor renders and the monitor keep up on the desktop at 4x)
MON_DT = 0.05  # s of sim time between truth samples
DEPTH_SIGMA0 = house_twin.DEPTH_SIGMA_PER_M2
WZ_DEAD = 0.05  # rad/s: base yaw rate flips counted over this (heading wiggles)
FLOOR_PERIOD = 1 / 15  # s: the head depth's frame period in the floor source (floor_watch.twin_source)


@dataclass
class Knobs:
    brake: float = 0.5
    latency: float = 0.15
    noise: float = 1.0
    vendor_check: bool = True
    smart_side: float = SMART_SIDE_GUESS
    vendor_sees_low: float = 0.10
    floor_watch: bool = True
    speedup: float = SPEEDUP
    watch_front_fix: bool = False  # A/B: the navi watch's `remaining` from the bumper (Rig; not the robot's code)
    cancel_brake: Optional[float] = None  # m/s^2 a cancelled normal_navi stops at (None: `brake`; unmeasured on the robot)
    # nav-lowbox (12-18): the head as on the robot (ROPLAY_NAV_GAZE=1 there): nav_gaze's own scheduler moves a model
    # head (the maker's 0.66 rad/s, the pan / pitch limits), the floor watch's frames are rendered where that head
    # looks (the joints reach the command HEAD_LAG_S late), and the gaze's speed cap / start gate run on the drive.
    # Before (ROPLAY_BENCH_GAZE=0) the floor camera always looked straight ahead at the drive pitch: the kind case
    gaze: bool = __import__("os").environ.get("ROPLAY_BENCH_GAZE", "1") != "0"
    # nav-goto3 (12-18): the vendor's padding (vendor_pad). `vendor_infl`: robot_node.yaml's base_link sphere inflation
    # (0.16 today) -> the smart envelope, its hold, normal_navi's goal / path margin and its own stop, all lowered by
    # the same amount; doors open to normal_navi where the body's side need (vendor_pad.door_side) fits. `plain`: our
    # velocity loops in the vendor's plain mode (ROPLAY_NAV_PLAIN=1, set by the job). `navi_vx`: normal_navi's top speed
    # (None: base_limits.VENDOR_VX 0.7)
    vendor_infl: float = 0.16
    plain: bool = False
    navi_vx: Optional[float] = None
    # sim2-infra (12-22): the lock-step clock (sim_clock.Lockstep): sim time moves only when every sim thread waits,
    # one runs at a time -> a seed gives the same run, as fast as the CPU allows. False: the scaled wall clock
    # (`speedup` sim s per wall s) as before
    lockstep: bool = False


# --- the sensing sim ------------------------------------------------------------------------------------------------------
class BenchSim(HouseSim):
    """HouseSim with people that move, extra LiDAR range noise, depth noise x k, and every GL render on one thread."""

    def __init__(self, house: House, seed: int = 0, noise: float = 1.0):
        super().__init__(house, seed=seed)
        self.noise = noise
        self.extra_sigma = 0.02 * math.sqrt(max(0.0, noise ** 2 - 1.0))  # on top of the profile's 2 cm
        house_twin.DEPTH_SIGMA_PER_M2 = DEPTH_SIGMA0 * noise  # (process-wide: one episode per process at a time)
        self.gl = ThreadPoolExecutor(1, thread_name_prefix="bench-gl")
        self._gl_thread: Optional[threading.Thread] = None
        self.gl.submit(self._mark).result()
        self.geom = {}
        for s in house.solids:
            self.geom[s.name] = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_GEOM, s.name)
        self.groups: Dict[str, List[Solid]] = {}
        for s in house.solids:
            if s.kind == "person":
                self.groups.setdefault(s.group, []).append(s)
        if Walker.WALK2:  # nav-follow3: a person's (x, y) is their body's centre (the torso over the two legs)
            cen = {g: (float(np.mean([s.x for s in ss])), float(np.mean([s.y for s in ss]))) for g, ss in self.groups.items()}
        else:  # (before: the first box, the left leg, 9 cm off the torso)
            cen = {g: (ss[0].x, ss[0].y) for g, ss in self.groups.items()}
        self._offsets = {g: [(s.x - cen[g][0], s.y - cen[g][1]) for s in ss] for g, ss in self.groups.items()}

    def _mark(self):
        self._gl_thread = threading.current_thread()

    def _on_gl(self, fn, *a, **k):
        if threading.current_thread() is self._gl_thread:
            return fn(*a, **k)
        return self.gl.submit(fn, *a, **k).result()

    def lidar(self, base: Pose, name: str, base_z: float) -> np.ndarray:
        pts = super().lidar(base, name, base_z)
        if self.extra_sigma > 0 and len(pts):
            r = np.linalg.norm(pts, axis=1)
            k = (r + self.rng.normal(0.0, self.extra_sigma, len(r))) / np.maximum(r, 1e-6)
            pts = (pts * k[:, None]).astype(np.float32)
        return pts

    def look(self, base: Pose, head_yaw: float = 0.0, pitch: float = -0.1, rgb: bool = False):
        return self._on_gl(super().look, base, head_yaw, pitch, rgb)

    def depth_points(self, base: Pose, pitch: float, stride: int, max_range: float, yaw: float = 0.0) -> np.ndarray:
        """One head depth frame at head (`yaw`, `pitch`) as floor-frame points (base_link x, y, height over the
        floor): depth only (the floor watch needs no segmentation), the same camera model and noise as `look`."""
        return self._on_gl(self._depth_points, base, pitch, stride, max_range, yaw)

    def _depth_points(self, base, pitch, stride, max_range, yaw=0.0):
        from roplay.runtime.navigation.house_twin import HEAD_F, HEAD_H, HEAD_W, head_camera
        from roplay.sim import gl

        pos, R = head_camera(base, yaw, pitch)
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, np.c_[R[:, 0], -R[:, 1], -R[:, 2]].ravel())
        with self.lock:
            if self._renderer is None:
                self._renderer = gl.renderer(self.m, HEAD_H, HEAD_W)
            rd = self._renderer
            self.m.cam_pos[0], self.m.cam_quat[0] = pos, q
            self.mj.mj_forward(self.m, self.d)
            rd.enable_depth_rendering()
            rd.update_scene(self.d, "head")
            depth = rd.render().copy()
            rd.disable_depth_rendering()
        depth = depth[::stride, ::stride]
        depth = depth + self.rng.normal(0.0, 1.0, depth.shape) * house_twin.DEPTH_SIGMA_PER_M2 * depth ** 2
        v, u = np.nonzero((depth > 0) & (depth < max_range))
        z = depth[v, u]
        u, v = u * stride, v * stride
        pc = np.c_[(u - HEAD_W / 2) / HEAD_F * z, (v - HEAD_H / 2) / HEAD_F * z, z]
        pos_b, R_b = head_camera((0.0, 0.0, 0.0), yaw, pitch)  # (lifted at the head's pose at exposure: the robot's
        return pc @ R_b.T + pos_b                                #  JointLog exposure joints, floor_watch.HEAD_LAG_S)

    def move_person(self, group: str, x: float, y: float) -> None:
        """Move a person (all its boxes) so their body's centre sits at (x, y) (Walker.WALK2 off: the first box, the
        left leg): the model (ray casts, renders) and the house's solids (the truth clearance)."""
        with self.lock:
            for s, (ox, oy) in zip(self.groups[group], self._offsets[group]):
                s.x, s.y = x + ox, y + oy
                gid = self.geom[s.name]
                self.m.geom_pos[gid][0], self.m.geom_pos[gid][1] = s.x, s.y
            self.mj.mj_forward(self.m, self.d)

    def close(self) -> None:
        try:
            self._on_gl(super().close)
        finally:
            self.gl.shutdown(wait=False)
            house_twin.DEPTH_SIGMA_PER_M2 = DEPTH_SIGMA0


class _PlannerView:
    """What the fake vendor's planner and collision check know of the room (module doc): `house` (walls, furniture,
    clutter it can see) and the LiDAR (the full room, people included: our sensors see everything)."""

    def __init__(self, sim: BenchSim, house: House):
        self.sim, self.house = sim, house

    def lidar(self, *a, **k):
        return self.sim.lidar(*a, **k)


class BenchWorld(FakeWorld):
    """FakeWorld with the measured stop (`brake` for every slow-down) and command latency (a twist is applied
    `latency` s after it was sent). `vendor_check=False`: the vendor's smart-mode hold and collision check see
    nothing (our watch alone is the stop: the clearance sweep)."""

    def __init__(self, knobs: Knobs, start: Pose, seed: int = 0, timer=None):
        super().__init__(speedup=knobs.speedup, start=start, seed=seed, timer=timer)
        self.knobs = knobs
        self.vel_brake = knobs.brake
        self._cmdq: List[Tuple[float, Tuple[float, float, float]]] = []
        pnc = self.g.Pnc()
        w = self

        def move_chassis(tw):
            w._call("move_chassis", CALL_S / 3)
            with w.lock:
                w._cmdq.append((w.t, (tw.linear.x, tw.linear.y, tw.angular.z)))
        pnc.move_chassis = move_chassis
        cancel0 = pnc.cancel_task

        def cancel_task(tid):  # (a cancel also drops the twists still in flight)
            cancel0(tid)
            with w.lock:
                w._cmdq.clear()
        pnc.cancel_task = cancel_task
        if not knobs.vendor_check:
            self.ahead = lambda direction, side=0.0: math.inf  # type: ignore[assignment]
            self.vendor_gap = lambda: math.inf  # type: ignore[assignment]

    def _ramp(self, cur: float, want: float, dt: float, top: float) -> float:
        want = max(-top, min(top, want))
        st = self.task
        # normal_navi's own approach to its goal decelerates on its own profile (the robot arrives within 1.4-3.6 cm,
        # 12-15); every other slow-down -- a velocity-mode stop, a cancel, a pause -- is the measured brake
        own = st.type == 1 and st.state in (1, 2, 5)
        stop = self.knobs.brake
        if st.type == 1 and st.state in (3, 6) and self.knobs.cancel_brake is not None:
            stop = self.knobs.cancel_brake  # (a cancelled / paused normal_navi: the vendor's stop controller)
        rate = ACCEL if abs(want) > abs(cur) and want * cur >= 0 else (VENDOR_BRAKE if own else stop)
        return cur + max(-rate * dt, min(rate * dt, want - cur))

    def step(self, dt: float) -> None:
        with self.lock:
            L = self.knobs.latency
            while self._cmdq and self._cmdq[0][0] <= self.t + dt - L:
                t0, cmd = self._cmdq.pop(0)
                self.cmd, self.cmd_t = cmd, t0 + L
                self.twists += 1
        super().step(dt)


# --- people ------------------------------------------------------------------------------------------------------------------
class Walker:
    """A person walking waypoints at a speed. `lead`: they wait while the robot is more than LEAD_WAIT m behind (a
    person leading it: follow); `polite`: they never step within KEEP of the robot's centre -- passing it, they step
    to their right instead (give way: a person walking at it)."""

    LEAD_WAIT = 3.0
    KEEP = 0.75  # m centre to centre (the base's 0.40 m front + a step)
    PASS_SIDE = 0.95  # m off the robot's centre a passing person walks by (its 0.33 half width + ~0.6 m)
    # nav-goto2 bench fix (orchestrator 12-18): a leading walker whose route turns back through the robot walks round it
    # as the polite one does. Before, it stopped at KEEP and waited -- and with the robot reversing only over floor it
    # drove forward (nav-overnight), the two deadlocked: follow 0 of 12 for a reason not in the follow code. False: the
    # old walker (A/B)
    LEAD_PASSES = __import__("os").environ.get("ROPLAY_BENCH_LEAD_PASSES", "1") != "0"
    # nav-follow3 (12-18): the walker as a person walks. (1) A step never takes their body nearer the robot's footprint
    # than WALK_CLEAR (the footprint turned to the robot's heading, not KEEP centre to centre: at 0.75 m the base's
    # corners, 0.52 m out, met a torso 0.22 m across -- a walker could step into a robot that stood still); blocked,
    # they step aside (their right first), else wait. (2) A leader skips a waypoint within LEAD_SKIP of the robot (the
    # route generator doesn't know where the robot stands: proc 7's first waypoint was 0.11 m from home, and the walker
    # circled the robot at 0.76 m for 40 s trying to reach it). (3) Their (x, y) is the body's centre (BenchSim).
    # ROPLAY_BENCH_WALKER2=0: the walker before (A/B)
    WALK2 = __import__("os").environ.get("ROPLAY_BENCH_WALKER2", "1") != "0"
    WALK_CLEAR = 0.25  # m body to the base's footprint: the least a walking person leaves (a pass in a narrow room;
    #                    above follow's 0.20 m person-gap bar, so a pass the walker chose doesn't fail the robot)
    LEAD_SKIP = 1.0  # m: a leader's waypoint this near the robot's centre is skipped (they don't walk to where it stands)
    PASS_BEYOND = 0.5  # m past the robot's centre the pass aims (along their way)
    SIDESTEP = tuple(math.radians(a) for a in (-30, 30, -60, 60, -90, 90))  # step turns tried when blocked (right first)

    def __init__(self, spec: PersonSpec, mode: str = "route"):
        self.spec, self.mode = spec, mode
        self.xy = (spec.x, spec.y)
        self.k = 0
        self.t: Optional[float] = None
        self.hist: List[Tuple[float, Tuple[float, float]]] = []
        self.path_m = 0.0
        self.start_t: float = 0.0
        self.active = True

    def seen(self, lag: float) -> Tuple[float, float]:
        if not self.hist or lag <= 0:
            return self.xy
        want = self.hist[-1][0] - lag
        for t, xy in reversed(self.hist):
            if t <= want:
                return xy
        return self.hist[0][1]

    def advance(self, t: float, robot: Pose) -> None:
        self.hist.append((t, self.xy))
        del self.hist[:-80]
        if self.t is None:
            self.t = t
            return
        dt, self.t = t - self.t, t
        if t < self.start_t or self.k >= len(self.spec.walk):
            return
        rx, ry = robot[:2]
        if self.mode == "lead" and math.dist(self.xy, (rx, ry)) > self.LEAD_WAIT:
            return
        if self.WALK2 and self.mode == "lead":
            while self.k < len(self.spec.walk) and math.dist(self.spec.walk[self.k], (rx, ry)) < self.LEAD_SKIP:
                self.k += 1
            if self.k >= len(self.spec.walk):
                return
        tx, ty = self.spec.walk[self.k]
        passes = self.mode == "polite" or (self.mode == "lead" and self.LEAD_PASSES)
        way = (tx, ty)  # the waypoint (a pass re-aims at a spot beside the robot: reaching that isn't reaching it)
        if passes:
            # a person walking at the robot passes it: while it is ahead of them within 2.5 m and nearer their line
            # than PASS_SIDE, they walk for the spot PASS_SIDE to their right of it (re-aimed every step: it moves)
            hx, hy = tx - self.xy[0], ty - self.xy[1]
            L = math.hypot(hx, hy)
            if L > 1e-6:
                hx, hy = hx / L, hy / L
                f = (rx - self.xy[0]) * hx + (ry - self.xy[1]) * hy
                lat = -(rx - self.xy[0]) * hy + (ry - self.xy[1]) * hx  # + : the robot to their left
                if 0.0 < f < 2.5 and lat > -self.PASS_SIDE and (not self.WALK2 or f < L):
                    tx, ty = rx + hy * self.PASS_SIDE, ry - hx * self.PASS_SIDE
                    if self.WALK2:  # (aim PASS_BEYOND past the robot's centre: the spot right beside it was a fixed
                        # point once the walker stood on it -- the robot still "ahead" by a hair -- and they stood there)
                        tx, ty = tx + hx * self.PASS_BEYOND, ty + hy * self.PASS_BEYOND
        d = math.dist(self.xy, (tx, ty))
        step = self.spec.speed * dt
        if d <= step:
            nxt, done = (tx, ty), True
        else:
            nxt, done = (self.xy[0] + step * (tx - self.xy[0]) / d, self.xy[1] + step * (ty - self.xy[1]) / d), False
        if self.WALK2:
            c0 = body_clear(robot, self.xy)
            if body_clear(robot, nxt) < self.WALK_CLEAR and body_clear(robot, nxt) < c0:
                hx, hy = (tx - self.xy[0]) / max(d, 1e-9), (ty - self.xy[1]) / max(d, 1e-9)
                for a in self.SIDESTEP:
                    ca, sa = math.cos(a), math.sin(a)
                    cand = (self.xy[0] + step * (ca * hx - sa * hy), self.xy[1] + step * (sa * hx + ca * hy))
                    cc = body_clear(robot, cand)
                    if cc >= self.WALK_CLEAR or cc >= c0:
                        nxt, done = cand, False
                        break
                else:
                    return  # (boxed against the robot: they wait)
            self.path_m += math.dist(self.xy, nxt)
            self.xy = nxt
            if done and (tx, ty) == way:
                self.k += 1
            return
        if math.dist(nxt, (rx, ry)) < self.KEEP and math.dist(nxt, (rx, ry)) < math.dist(self.xy, (rx, ry)):
            if not passes:
                return  # (a person doesn't walk into the robot: they wait)
            # step to their right of the way they walk
            hx, hy = (tx - self.xy[0]) / max(d, 1e-9), (ty - self.xy[1]) / max(d, 1e-9)
            nxt, done = (self.xy[0] + step * hy, self.xy[1] - step * hx), False
            if math.dist(nxt, (rx, ry)) < math.dist(self.xy, (rx, ry)):
                return
        self.path_m += math.dist(self.xy, nxt)
        self.xy = nxt
        if done:
            self.k += 1


# --- truth ---------------------------------------------------------------------------------------------------------------------
def _edge_pts(step: float = 0.02) -> np.ndarray:
    f, b, s = FOOTPRINT
    u = np.arange(-b, f + 1e-9, step)
    v = np.arange(-s, s + 1e-9, step)
    return np.vstack([np.c_[u, np.full_like(u, s)], np.c_[u, np.full_like(u, -s)], np.c_[np.full_like(v, f), v],
                      np.c_[np.full_like(v, -b), v]])


EDGE = _edge_pts()


def fp_clear(pose: Pose, solids: Sequence[Solid]) -> float:
    """The least distance from the base's footprint to these solids (<= 0: touching / overlapping; house_twin's rule)."""
    if not solids:
        return math.inf
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + c * EDGE[:, 0] - sn * EDGE[:, 1]
    wy = pose[1] + sn * EDGE[:, 0] + c * EDGE[:, 1]
    best = math.inf
    px, py = np.array([pose[0]]), np.array([pose[1]])
    for s in solids:
        if _rect_dist(px, py, s)[0] <= 0:
            return -1.0
        best = min(best, float(_rect_dist(wx, wy, s).min()))
    return best


def _contact_point(pose: Pose, solids: Sequence[Solid]) -> Tuple[float, float]:
    """The footprint edge point (base frame) nearest these solids (nav-lowbox: which corner / side met a box)."""
    if not solids:
        return (math.nan, math.nan)
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + c * EDGE[:, 0] - sn * EDGE[:, 1]
    wy = pose[1] + sn * EDGE[:, 0] + c * EDGE[:, 1]
    d = np.min(np.stack([_rect_dist(wx, wy, s) for s in solids]), axis=0)
    k = int(np.argmin(d))
    return float(EDGE[k, 0]), float(EDGE[k, 1])


def body_clear(robot: Pose, xy: Tuple[float, float]) -> float:
    """The base's footprint (at `robot`) to a person's body centred at `xy` (simbench_rooms.person_solids)."""
    from roplay.runtime.navigation.simbench_rooms import person_solids

    return fp_clear(robot, person_solids("_", xy[0], xy[1]))


CAUSE_WIN = 0.25  # s: a contact's cause is read from the last this long of both movers' motion
CAUSE_EPS = 0.005  # m: the robot's own motion closed the gap by more than this -> the robot's contact


@dataclass
class Segment:
    """One drive's truth (between two `Monitor.segment` calls)."""
    t: float
    path_m: float
    min_clear: float  # to anything
    min_clear_obst: float  # to anything but the target station (parking 6 cm off it is the point)
    contacts: int  # contact events (rising edges) with anything
    contact_with: List[str]
    box_runovers: int  # contact events with low clutter
    min_clear_low: float
    min_person_gap: float  # footprint to the nearest person
    wz_flips: int
    steer_revs: int
    poses: List[Tuple[float, float, float]] = field(default_factory=list)
    # nav-follow3: each contact event's cause. robot: the base's own motion over the last CAUSE_WIN closed the gap
    # (anything static is always the robot's); walker: a walking person stepped into a base that stood or moved away
    contacts_robot: int = 0
    contacts_walker: int = 0
    # sim2-infra: full stops mid-drive (moving -> still, then moving again; the drive's last stop is its end) and the
    # phantom ones among them: nothing truly within the stop band along the way it was going (stop_band)
    stops: int = 0
    phantom_stops: int = 0
    phantom_at: List[str] = field(default_factory=list)


class Monitor:
    """Samples the truth every MON_DT sim s on its own thread; advances the walkers and moves their geoms (and their
    boxes for the fake vendor's collision check)."""

    def __init__(self, rig: "Rig"):
        self.rig = rig
        self.w, self.sim, self.house = rig.w, rig.sim, rig.sc.house
        self.walkers: List[Walker] = []
        self.boxes: Dict[str, Box] = {}
        self.target: Optional[str] = None  # the station label being driven to (its solids don't count in min_clear_obst)
        self.lock = threading.Lock()
        self._reset()
        self.stop = threading.Event()
        from roplay.runtime.navigation.simbench_rooms import WALKER

        cats = {"low": [s for s in self.house.footprints() if s.kind == "clutter_low"],
                "static": [s for s in self.house.footprints() if s.kind not in ("person", "clutter_low")],
                "person": [s for s in self.house.footprints() if s.kind == "person"],
                "standing": [s for s in self.house.footprints() if s.kind == "person" and s.group != WALKER],
                "walker": [s for s in self.house.footprints() if s.kind == "person" and s.group == WALKER]}
        self.cats = cats
        self.th = threading.Thread(target=self._run, daemon=True, name="bench-monitor")
        self.th.start()

    def _reset(self):
        self.t0 = self.w.clock()
        self.path = 0.0
        self.last_pose: Optional[Pose] = None
        self.min_clear = self.min_obst = self.min_low = self.min_person = math.inf
        self.contacts = self.runovers = 0
        self.contacts_robot = self.contacts_walker = 0
        self.contact_with: List[str] = []
        self._in_contact = self._in_low = False
        self._cause: Optional[str] = None  # the open contact event's cause (robot / walker)
        self._phist: List[Tuple[float, Pose]] = []  # (t, pose) over the last ~1 s
        self.flips = 0
        self._last_sign = 0
        self.steer0 = self.w.steer_revs
        from roplay.runtime.navigation.simbench_stops import StopCounter

        self.stopc = StopCounter(self)  # (sim2-infra: stops / phantom stops)
        self.poses: List[Tuple[float, float, float]] = []

    def add_walker(self, wk: Walker) -> None:
        with self.lock:
            self.walkers.append(wk)
            b = Box(wk.xy[0], wk.xy[1], 0.15, 0.20, 1.7)
            self.boxes[wk.spec.name] = b
            with self.w.lock:
                self.w.obstacles.append(b)

    def segment(self) -> Segment:
        with self.lock:
            seg = Segment(round(self.w.clock() - self.t0, 2), round(self.path, 3), self.min_clear, self.min_obst,
                          self.contacts, list(self.contact_with), self.runovers, self.min_low, self.min_person,
                          self.flips, self.w.steer_revs - self.steer0, list(self.poses), self.contacts_robot,
                          self.contacts_walker, self.stopc.stops, self.stopc.phantoms,
                          list(self.stopc.phantom_at))
            self._reset()
        return seg

    def _run(self):
        ev = threading.Event()
        last = -1.0
        while not self.stop.is_set():
            self.w.wait(ev, MON_DT / 2)
            t = self.w.clock()
            if t - last < MON_DT:
                continue
            last = t
            with self.w.lock:
                pose, wz = self.w.true, self.w.wz
            with self.lock:
                for wk in self.walkers:
                    if not wk.active:
                        continue
                    wk.advance(t, pose)
                    self.sim.move_person(wk.spec.name, wk.xy[0], wk.xy[1])
                    b = self.boxes[wk.spec.name]
                    b.x, b.y = wk.xy[0], wk.xy[1]
                    if self.w._outline is not None:
                        pass
                self._sample(t, pose, wz)

    def _sample(self, t: float, pose: Pose, wz: float) -> None:
        if self.last_pose is not None:
            self.path += math.dist(pose[:2], self.last_pose[:2])
        self.last_pose = pose
        if not self.poses or math.dist(pose[:2], self.poses[-1][:2]) >= 0.05:
            self.poses.append((round(pose[0], 3), round(pose[1], 3), round(pose[2], 3)))
        self._phist.append((t, pose))
        del self._phist[:-int(1.0 / MON_DT) - 2]
        c_static = fp_clear(pose, self.cats["static"])
        c_low = fp_clear(pose, self.cats["low"])
        c_stand = fp_clear(pose, self.cats["standing"])
        c_walk = fp_clear(pose, self.cats["walker"])
        c_person = min(c_stand, c_walk)
        c_all = min(c_static, c_low, c_person)
        tgt = self.target
        if tgt is not None:
            c_obst = min(fp_clear(pose, [s for s in self.cats["static"] if s.label != tgt]), c_low, c_person)
        else:
            c_obst = c_all
        self.min_clear = min(self.min_clear, c_all)
        self.min_obst = min(self.min_obst, c_obst)
        self.min_low = min(self.min_low, c_low)
        self.min_person = min(self.min_person, c_person)
        touching = c_all <= 0.0
        if touching:
            # the cause: anything but the walker is the robot's; with the walker, whether the base's own motion closed
            # the gap (robot) or the walker stepped in while the base stood or moved away (walker)
            cause = "robot" if min(c_static, c_low, c_stand) <= 0.0 else self._walker_cause(t, pose)
            if not self._in_contact:
                self.contacts += 1
                self._cause = cause
                if cause == "robot":
                    self.contacts_robot += 1
                else:
                    self.contacts_walker += 1
                what = "low box" if c_low <= 0 else "person" if c_stand <= 0 else "walker" if c_walk <= 0 else \
                    "furniture/wall"
                # nav-lowbox: where on the footprint (base frame) and in what motion (v, w) the contact came
                cat = self.cats["low"] if c_low <= 0 else self.cats["static"] if c_static <= 0 else \
                    self.cats["standing"] if c_stand <= 0 else self.cats["walker"]
                where = _contact_point(pose, cat)
                with self.w.lock:
                    v_, w_ = math.hypot(self.w.vx, self.w.vy), self.w.wz
                self.contact_with.append(f"{what} [{cause}] t={t - self.t0:.1f} at {pose[0]:.2f},{pose[1]:.2f} "
                                         f"fp({where[0]:+.2f},{where[1]:+.2f}) v={v_:.2f} w={w_:+.2f}")
            elif cause == "robot" and self._cause == "walker":
                # the walker stepped in, then the base pressed on into them: the robot's (counted once)
                self._cause = "robot"
                self.contacts_walker -= 1
                self.contacts_robot += 1
                if self.contact_with:
                    self.contact_with[-1] = self.contact_with[-1].replace("[walker]", "[walker->robot]")
        self._in_contact = touching
        low = c_low <= 0.0
        if low and not self._in_low:
            self.runovers += 1
        self._in_low = low
        self.stopc.sample(t, pose, wz, c_person)
        s = 1 if wz > WZ_DEAD else -1 if wz < -WZ_DEAD else 0
        if s:
            if self._last_sign and s != self._last_sign:
                self.flips += 1
            self._last_sign = s

    def _walker_cause(self, t: float, pose: Pose) -> str:
        """Who closed the gap to the walker over the last CAUSE_WIN s: the base's own motion (the walker held where they
        are now) closing it by more than CAUSE_EPS is the robot's contact -- a turn on the spot that swings a corner
        into them included; else the walker's (they stepped into a base that stood or backed away)."""
        p0 = next((p for tt, p in reversed(self._phist) if tt <= t - CAUSE_WIN), self._phist[0][1])
        body = self.cats["walker"]
        r_close = fp_clear(p0, body) - fp_clear(pose, body)
        return "robot" if r_close > CAUSE_EPS else "walker"

    def close(self):
        self.stop.set()
        self.th.join(1.0)


# --- the rig ---------------------------------------------------------------------------------------------------------------------
class PersonFeed:
    """follow's person source: the followed walker as the head sees it (DETECT_LAG old, missed per the robot's measured
    rates by range, smooth_twin.SEEN_P) plus the LiDAR's torso clump, in the odometry frame (follow's)."""

    def __init__(self, rig: "Rig", seed: int):
        self.rig = rig
        self.walker: Optional[Walker] = None
        self.rng = np.random.default_rng(1000 + seed)
        self.blocks: Dict[int, float] = {}

    def detect(self, pose):
        from roplay.runtime.navigation.smooth_twin import DETECT_LAG, SEEN_BLOCK_S, head_seen_p
        from roplay.runtime.navigation.twin_hw import compose, inverse

        wk = self.walker
        if wk is None:
            return [], []
        w = self.rig.w
        xy = wk.seen(DETECT_LAG)
        q = compose(inverse(ODOM_ORIGIN), (xy[0], xy[1], 0.0))
        k = int(w.clock() / SEEN_BLOCK_S)
        if k not in self.blocks:
            self.blocks[k] = float(self.rng.random())
        x0, y0, th0 = w.true
        r = math.dist(xy, (x0, y0))
        b = wrap(math.atan2(xy[1] - y0, xy[0] - x0) - th0)
        n = self.rng.normal(0.0, 0.03, 2)
        clumps = [(q[0] + n[0], q[1] + n[1], 40)] if r < 5.0 else []
        head_ok = abs(b) < 1.2217 + 0.6
        return ([(q[0], q[1])] if head_ok and self.blocks[k] < head_seen_p(r) else []), clumps


class BenchHead:
    """The head servo in the bench (nav-lowbox): what nav_gaze sends, stamped on the sim clock; the joints reach a
    command HEAD_LAG_S late (floor_watch.HEAD_LAG_S, the 12-17 recordings' joint lag), so a frame is rendered -- and
    lifted, as the robot's exposure joints lift it -- where the head really was, not where it was told to be."""

    def __init__(self, clock: Callable[[], float], yaw: float = 0.0, pitch: Optional[float] = None, lag: Optional[float] = None):
        from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, HEAD_LAG_S

        self.clock = clock
        self.lag = HEAD_LAG_S if lag is None else lag
        p0 = DRIVE_HEAD_PITCH if pitch is None else pitch
        self.hist: List[Tuple[float, float, float]] = [(-math.inf, yaw, p0)]
        self.lock = threading.Lock()
        self.sent = 0

    def send(self, yaw: float, roll: float, pitch: float, dt: float) -> int:
        with self.lock:
            self.hist.append((self.clock(), float(yaw), float(pitch)))
            del self.hist[:-400]
            self.sent += 1
        return 0

    def at(self, t: float) -> Tuple[float, float]:
        """(yaw, pitch) the joints were at, sim time t (the command HEAD_LAG_S before, linear between commands)."""
        te = t - self.lag
        with self.lock:
            h = list(self.hist)
        if te <= h[0][0] or len(h) == 1:
            return h[0][1], h[0][2]
        for k in range(len(h) - 1, -1, -1):
            if h[k][0] <= te:
                if k == len(h) - 1:
                    return h[k][1], h[k][2]
                (t0, y0, p0), (t1, y1, p1) = h[k], h[k + 1]
                if not math.isfinite(t0):  # (before the first command: where it started)
                    return y0, p0
                f = (te - t0) / max(t1 - t0, 1e-9)
                return y0 + f * (y1 - y0), p0 + f * (p1 - p0)
        return h[0][1], h[0][2]

    def read(self) -> List[float]:
        y, p = self.at(self.clock())
        return [y, 0.0, p]


def _bench_gaze_cls():
    from roplay.runtime.navigation.nav_gaze import GazeHead

    class BenchGaze(GazeHead):
        """GazeHead stepped on the sim clock (the robot's thread sleeps TWIST_DT of wall; here sim time runs at SPEEDUP)."""
        world = None

        def _run(self) -> None:
            ev = threading.Event()
            while not self._stop.is_set():
                self.world.wait(ev, self.dt)
                if self._stop.is_set():
                    break
                try:
                    if getattr(self.d, "mode", None) is None:
                        self._end()
                        continue
                    self.tick()
                except Exception as e:  # noqa: BLE001 -- the gaze never takes the drive down
                    self._skip(f"{type(e).__name__}: {e}")
    return BenchGaze


def _install_world(rig: "Rig") -> None:
    if getattr(rig.sc, "world", None) is not None:
        from roplay.runtime.navigation.simbench_worlds import install

        install(rig)


class Rig:
    """One scenario's sim, fake vendor, driver (with the floor watch), the landmark rig's look and the monitor."""

    def __init__(self, sc: Scenario, knobs: Knobs = Knobs(), seed: int = 0, log: Callable[[str], None] = lambda s: None,
                 map_id: str = "1"):
        from roplay.runtime.navigation import floor_watch as fw
        from roplay.runtime.navigation.real_nav import TrackerSource

        self.sc, self.knobs, self.seed = sc, knobs, seed
        house = sc.house
        from roplay.runtime.navigation.sim_clock import Lockstep

        # (lock-step: this thread is the first runner; every thread started from here on is a participant)
        self.timer = Lockstep(pace=knobs.speedup).install() if knobs.lockstep else None
        self.sim = BenchSim(house, seed=seed, noise=knobs.noise)
        walker = {s.group for s in house.solids if s.kind == "person" and s.group == "walker"}
        plan_solids = [s for s in house.solids if s.group not in walker and not (
            s.kind == "clutter_low" and s.z1 < knobs.vendor_sees_low)]  # (standing people: in its costmap as obstacles)
        self.plan_house = House(house.rooms, plan_solids, house.landmarks, house.home, house.surfaces)
        self.w = BenchWorld(knobs, start=house.home, seed=seed, timer=self.timer)
        self.w.scene = _PlannerView(self.sim, self.plan_house)
        self.w._outline = self.plan_house.outline()  # (fake_vendor.vendor_gap reads it before ahead() made it)
        _install_world(self)  # sim2-world: materials, floors, mount tilt (a scenario with a world; else nothing)
        for p in sc.people:  # standing people: the vendor's collision check sees them (its LiDAR), its planner doesn't
            self.w.obstacles.append(Box(p.x, p.y, 0.12, 0.18, 1.7))
        self.w.plan_paths = True
        self.w.smart_side = knobs.smart_side
        from roplay.runtime.navigation import vendor_pad as vp
        from roplay.runtime.navigation.fake_vendor import PLAN_CLEAR, SMART_HOLD_D, VENDOR_STOP

        less = vp.less(knobs.vendor_infl)
        if knobs.smart_side == SMART_SIDE_GUESS:  # (the sweep's 0.0 stays)
            self.w.smart_side = vp.smart_side(knobs.vendor_infl)
        self.w.smart_hold_d = max(0.05, SMART_HOLD_D - less)
        self.w.plan_clear = PLAN_CLEAR - less
        self.w.goal_margin = vp.goal_clear(knobs.vendor_infl)
        self.w.navi_stop = max(0.10, VENDOR_STOP - less)
        self.w.doors, self.w.door_side = list(sc.doors), vp.door_side(knobs.vendor_infl)
        if knobs.navi_vx:
            self.w.navi_vx = knobs.navi_vx
        self.w.trace = None
        self.w.start()
        self.feed = PersonFeed(self, seed)
        self.drv_log: List[str] = []
        # (lock-step: the enrol's 8 s wait and its 0.1 s looks on the sim clock; the wall-clock bench keeps the
        # TrackerSource defaults -- wall time -- as before)
        person_t = {} if self.timer is None else {"sleep": self.timer.sleep, "clock": self.w.clock}
        self.d, _, self.gate = fake_driver(self.w, supervised=True, person=TrackerSource(self.feed.detect, **person_t),
                                           log=lambda s: self.drv_log.append(f"{self.w.clock():8.1f} {s}"))
        self.floor = None
        self.head: Optional[BenchHead] = BenchHead(self.w.clock) if knobs.gaze else None
        self.gaze = None
        if knobs.floor_watch:
            self.floor = fw.attach(self.d, self._floor_source())
            if Walker.WALK2:  # nav-follow3: the first depth render (the GL context, seconds of wall on a loaded EGL
                # host = 4x that in sim) before the drive, not in its first tick (Spark, 3 replays at once: the follow's
                # second tick came 5 sim s after its first -> "I lost you" at once)
                from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FLOOR_REACH, FLOOR_STRIDE

                self.sim.depth_points(self.w.true, DRIVE_HEAD_PITCH, FLOOR_STRIDE, FLOOR_REACH + 2.0)
        if self.head is not None:
            self._attach_gaze()
        if knobs.watch_front_fix and self.d.guard is not None:
            # A/B only (not the robot's code): in normal_navi the watch's `remaining` is base_link -> goal, but its
            # strip distance runs from the bumper -- this hands it the bumper's remaining (FOOTPRINT front less)
            check, d = self.d.guard.check, self.d

            def check_fixed(direction, speed, remaining):
                if d.mode == "navi" and math.isfinite(remaining):
                    remaining = max(0.0, remaining - FOOTPRINT[0])
                return check(direction, speed, remaining)
            self.d.guard.check = check_fixed
        self.root = Path(tempfile.mkdtemp(prefix="simbench_"))
        self.map_id = map_id
        self.mon = Monitor(self)
        self.w.wait(threading.Event(), 1.0)  # (the pose poll and the first sweeps)
        self.mon.segment()

    def _floor_source(self):
        from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FLOOR_REACH, FLOOR_STRIDE

        last = {"t": -math.inf, "out": None}
        lock = threading.Lock()

        def read():
            now = self.w.clock()
            with lock:
                if now - last["t"] >= FLOOR_PERIOD:
                    yaw, pitch = (0.0, DRIVE_HEAD_PITCH) if self.head is None else self.head.at(now)
                    pts = self.sim.depth_points(self.w.true, pitch, FLOOR_STRIDE, FLOOR_REACH + 2.0, yaw=yaw)
                    last["t"], last["out"] = now, (now, pts)
                return last["out"]
        return read

    def _attach_gaze(self) -> None:
        """nav_gaze on the bench's driver as nav_gaze.attach puts it on the robot's (the speed cap on the velocity
        loops, the memory replaced where the floor was seen, the look up before enrol, LiDAR-alone through a glance),
        its head the BenchHead, its thread on the sim clock."""
        from roplay.runtime.navigation import nav_gaze as ng

        ev = threading.Event()
        gh = _bench_gaze_cls()(self.d, self.head.send, self.head.read, self.gate, None,
                               say_log=lambda s: self.drv_log.append(f"{self.w.clock():8.1f} {s}"), clock=self.w.clock)
        gh.world = self.w
        if self.floor is not None:
            self.d.speed_cap = gh.speed_cap
            self.floor.replace_seen = True
        self.d.gaze = gh
        from roplay.runtime.navigation import seen_sweep

        seen_sweep.attach(self.d, gh)  # (nav-lowbox, ROPLAY_NAV_SEEN_SWEEP=1: as nav_gaze.attach does on the robot)
        ng.wire_person(self.d)
        if self.d.person is not None:
            self.d.person.before_enrol = lambda: gh.look_for_person(sleep=lambda s: self.w.wait(ev, s))
        self.d.on_close.append(gh.close)
        self.gaze = gh.start()

    def to_map(self, xy: Tuple[float, float]) -> Tuple[float, float]:
        from roplay.runtime.navigation.twin_hw import compose, inverse

        p = compose(inverse(self.w.map_origin), (xy[0], xy[1], 0.0))
        return p[0], p[1]

    def pose_to_map(self, pose: Pose) -> Pose:
        from roplay.runtime.navigation.twin_hw import compose, inverse

        return tuple(compose(inverse(self.w.map_origin), tuple(pose)))  # type: ignore[return-value]

    def put(self, pose: Pose) -> None:
        """Set the base down at a world pose (between tasks: no drive)."""
        self.w.put(pose)
        # (nav-goto3: 1.5 s, past real_nav.SPEED_FIT_S 1.0 + a poll: at 1.0 s a drive starting at once read the jump as
        # 2.3 m/s and stopped on "overspeed" -- doorway proc 1, plain)
        self.w.wait(threading.Event(), 1.5)

    def clock_stats(self) -> Dict:
        """sim2-infra: the timer's counters (lock-step: sim s, handoffs, stalls -- 0 stalls = a deterministic run)."""
        return self.w.timer.stats()

    def close(self) -> None:
        if self.timer is not None:  # (wall pacing first: the threads below can then be stopped and joined)
            self.timer.close()
        for f in (self.mon.close, self.d.close, self.w.close, self.sim.close):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


__all__ = ["BenchSim", "BenchWorld", "Knobs", "Monitor", "PersonFeed", "Rig", "Segment", "Walker", "body_clear", "fp_clear"]
