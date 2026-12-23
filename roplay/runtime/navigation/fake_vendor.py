"""A fake of the vendor's navigation GDK (Slam, Map, Pnc, Robot, TF, Lidar) over a simulated base, for tests, the
runbook's `--fake` rehearsal and the twin nav lane (`ROPLAY_NAV_DRIVER=fake`): every path of `real_nav` runs on it.

    w = FakeWorld(speedup=10).start()          # its own thread steps the base at SIM_DT (sim seconds)
    vendor = VendorNav.from_gdk(w.g)           # the same adapter as on the robot
    driver = RealNavDriver(vendor, FakeGate(), ..., clock=w.clock, wait=w.wait)

What it models (and where each number comes from; GUESS = ours until the robot shows otherwise):
- **Time.** A sim clock run `speedup` x faster than the wall; `wait(ev, s)` waits s sim seconds (woken by ev).
  Each GDK call takes CALL_S sim seconds (GUESS: a DDS round trip, measured by `nav_robot.py status`).
- **SLAM.** Unlocalised at start ("Slam odom is null", as 12-08). `global_local` succeeds when the hint is within
  RELOC_TRANS / RELOC_ROT of the truth (GUESS, inside the vendor's NDT init_trans_thresh 3 m / 10 deg); then the
  pose is the truth + POSE_NOISE. Mapping: the map frame is the pose where mapping started (agibot_self_answers C4);
  `stop_mapping` saves a new map id and makes it current (unlocalised until relocalised).
- **normal_navi.** Starting (state 1) for TASK_START_S, then running (2): turn toward the goal when more than
  TURN_FIRST off, drive at the vendor's 0.7 m/s / 1.0 rad/s (base_limits VENDOR_*), slowing to stop at it, then the
  final turn, then a PARK_ROLL along the heading (11-28: the parking roll after a move), then succeeded (9).
  The vendor's collision check: something within VENDOR_STOP of the footprint ahead stops it ("collision detected");
  still there after COLLISION_WAIT_S (al_ilqr_odom.yaml collision_max_wait_time_ms 5000) -> failed (8) "collision wait
  time exceeded" (the 11-28 message). pause / resume / cancel: 3 -> 4, 5 -> 2, 6 -> 7, each after the base braked at
  VENDOR_BRAKE. A new task while one runs is refused ("Task is not in IDLE ...", 12-08).
- **Velocity mode.** `request_chassis_control(2)` -> a remote-control task (type 3); `move_chassis` twists, dropped
  after SMART_TIMEOUT_S without a new one (bt_tree/remote_control.xml); the smart mode's collision check slows to
  reach the obstacle no sooner than TTC_WARN_S. `smart_ok=False`: the mode is refused (the fallback path).
- **LiDAR.** Both Mid-360 sweeps of the room's walls and the obstacle boxes, in each sensor's own frame (the profile's
  mounts), 22-byte GDK points.
- **The planner's goal margin** (nav4): `normal_navi` to a goal closer than NAV_GOAL_CLEAR to furniture drives until
  the base itself would enter that margin, then fails "No valid path" (12-15: home 0.57 m from a table edge, refused for
  the last 0.44 m). NAV_GOAL_CLEAR = the vendor footprint's circumscribed radius + its base inflation (arrive.py).
- **Plain velocity mode** (`request_chassis_control(0)`, nav4's final approach): the same twists, no collision check
  (navigation_plan_1211 §2: remote_control.xml mode 0). `plain_ok=False`: refused.
- **Speed truth** (nav4): `twist_gain` (the base drives gain x the commanded twist), `odom_scale` (TF odometry reads
  scale x the true motion), `pose_jitter_s` (get_curr_pose returns the pose of up to this long ago, uniformly, with its
  own `timestamp_ns`: a SLAM output that isn't in step with our poll). The robot's shape (12-17 S1: the map pose
  repeated on consecutive reads, then jumped; no stamp read back): `pose_hold_s` (the SLAM output refreshes only every
  ~this long, +-30 %, held -- noise included -- between), `pose_stamps=False` (no `timestamp_ns`), `odom_hold_s` (the
  same for TF odom), `read_lag_s` (a pose / TF read returns up to this long after its value was taken: a busy Thor).
- **The smart mode's hold** (nav-smooth, `smart_hold`, default on): a forward command is slowed in the gap ahead and
  held SMART_HOLD_D short, and while it is still pushed the MPPI dithers sideways (robot 12-15 / 12-18); False: the old
  TTC slow-down. **Steerable wheels** (`steer_model`): four wheels steered at STEER_RATE, the twist scaled while one is
  off its angle; `steer_revs` counts reversals. `vel_brake`: velocity mode slows at the measured 0.55 m/s^2.
  `trace` = [] records every velocity-mode step for the benches (smooth_twin).
- **Injections**: `charger`, `chassis_error`, `navi_refuse`, `smart_ok`, `plain_ok`, `pause_ok`, `lose_loc_at`,
  `force_collision`, `obstacles`, `park_roll`, `twist_gain`, `odom_scale`, `pose_jitter_s`, `pose_hold_s`,
  `pose_stamps`, `odom_hold_s`, `read_lag_s`, `goal_margin`.
"""

from __future__ import annotations

import math
import threading
import time
import types
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.base_limits import SMART_TIMEOUT_S, VENDOR_BRAKE, VENDOR_VX, VENDOR_WZ
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.twin_hw import TF, compose, inverse
from roplay.runtime.navigation.vendor_nav import LOC_OK, cloud_bytes

SIM_DT = 0.02  # s, the fake base's step (50 Hz)
CALL_S = 0.003  # s per GDK call (GUESS; measured on the Thor by nav_robot.py status)
NAVI_CALL_S = 0.02  # s for normal_navi / request_chassis_control to return (GUESS)
TASK_START_S = 0.3  # s in "starting" (the wheels steer to TO_OPTIMAL first: 11-28 logs)
TURN_FIRST = math.radians(30)  # rad: a goal further off than this is turned to on the spot (twin_drive.TURN_FIRST)
K_HEAD = 2.0  # 1/s heading correction (twin_drive.K_HEAD)
ACCEL = 0.5  # m/s^2 speeding up (base_limits.ACCEL)
GOAL_TOL = 0.01  # m, the fake controller's own goal tolerance (the 11-28 controller ended 1.0-1.4 cm past)
YAW_TOL = math.radians(1.0)
PARK_ROLL = 0.01  # m rolled after the end (11-28: 3-4 cm after relative_move; normal_navi unmeasured: GUESS)
VENDOR_STOP = 0.25  # m: the vendor check stops for something this close ahead of the footprint (GUESS)
COLLISION_WAIT_S = 5.0  # s (al_ilqr_odom.yaml collision_max_wait_time_ms 5000)
TTC_WARN_S = 1.0  # s, smart mode time-to-collision slow-down (navigation_plan_1211 §2: warn 1.0 s, stop 0.1 s)
CANCEL_DONE_S = 0.2  # s in "cancelling" after the base stopped
RELOC_TRANS, RELOC_ROT = 0.5, math.radians(10)  # m, rad: global_local's hint must be this close (GUESS)
POSE_NOISE = 0.003  # m, sigma of the SLAM pose (GUESS: the 12-11 test 2 bar is 3 cm)
LOC_CONF = 85.0  # loc_confidence once localised (GUESS)
ROOM_HALF = 4.0  # m: the room's walls around the start
WALL_STEP = 0.05  # m between wall points
WALL_HEIGHTS = (0.15, 0.35, 0.55)  # m over the floor: three rings in the watch's band (lidar.OBSTACLE_BAND)
FOOTPRINT = (0.40, 0.39, 0.33)  # m front, back, side (watch.FOOTPRINT)
BASE_Z = 0.067  # m, base_link over the floor in the twin model (tests/test_navigation.py)
LIDAR_PERIOD_S = 0.1  # s, a Mid-360 sweep (profile lidars.rate_hz 10)
GRID = dict(origin=(-10.0, -10.0), resolution=0.05, width=400, height=400)  # the 12-08 map's origin (agibot_self_answers C1)
ODOM_ORIGIN: Pose = (0.7, -1.3, 2.0)  # the odom frame in the world: anything but the identity (twin_hw.ODOM_ORIGIN)
PLAIN_MODE = 0  # request_chassis_control: plain remote control, no collision check (navigation_plan_1211 §2)
# --- the smart mode's hold (nav-smooth, `smart_hold`; robot 12-15 velmode A and 12-18 brake 084445) ---------------------
# Commanded 0.3 m/s straight at a box: the vendor slowed it from ~0.8-1 m roughly linearly in the gap, held it 0.31-0.39 m
# short (our strip distance) and, while our forward command went on, its MPPI kept trying sideways ways out: over 8 s the
# pose wandered +-1.2 cm in x, 1.5 cm in y and +-0.017 rad in yaw at 0.002-0.024 m/s (the user: "trying to go left, trying
# to go right, not really going"). With a zero command it stood still (12-15: "stopped 0.40 m short").
SMART_HOLD_D = 0.35  # m (footprint contact distance) where the smart mode holds a forward command
SMART_SLOW_K = 0.8  # 1/s: the speed it lets through = SMART_SLOW_K x (gap - SMART_HOLD_D) (12-18: 0.22 m/s at 0.48 m, 0.09
#                     at 0.38; full 0.3 m/s from ~0.73 m)
DITHER_BAND = 0.06  # m: a forward command inside SMART_HOLD_D + this sets off the MPPI's dither
DITHER_PERIOD = (0.3, 0.8)  # s a sideways try lasts before it tries the other way (GUESS: 12-18 x/yaw swung every ~0.5 s)
DITHER_VY = 0.02  # m/s sideways while trying (12-18: y wandered 1.5 cm)
DITHER_WZ = 0.05  # rad/s turning while trying (12-18: yaw swung +-0.017 rad)
DITHER_VX = 0.02  # m/s forward / back (12-18: x wandered +-1.2 cm)
VEL_BRAKE = 0.55  # m/s^2 the base slows at in velocity mode, measured (12-15 velmode B: ~0.5 after a killed sender;
#                   12-18 brake 083245: 0.57 from 0.39 m/s), not the stabilisation controller's 1.0 (VENDOR_BRAKE)
# --- the steerable wheels (nav-smooth, `steer_model`): four steer+drive wheels (docs/plan.md), steered to each wheel's
# own velocity direction (folded to +-90 deg: a wheel can drive backwards); while one is off its angle the base moves only
# cos(off) as fast (the traction pushes partly sideways) ---------------------------------------------------------------
WHEELS = ((0.25, 0.22), (0.25, -0.22), (-0.25, 0.22), (-0.25, -0.22))  # m, base_link (GUESS: inside the 0.40/0.39/0.33 box)
STEER_RATE = 3.0  # rad/s a wheel steers at (GUESS; 11-28: the wheels steer to their parking angle in ~0.3 s)
STEER_MIN_V = 0.005  # m/s at a wheel: slower than this the wheel keeps its angle
STEER_REV = math.radians(2.0)  # rad: a steering move this big against the last one counts as a reversal
NOPATH_STEP = 0.01  # m between the points checked along the way for the planner's margin
SMART_SIDE_GUESS = 0.15  # m: the smart mode's envelope beyond each side of our footprint (nav-doorway, computed from
#                          g02/robot_node.yaml: chassis half width 0.318 + base_link sphere inflation 0.16 - 0.33)
POSE_HIST_S = 1.0  # s of true poses kept for a jittered get_curr_pose (pose_jitter_s must stay under it)
# --- the planner (nav-find-rehearse, `plan_paths`: off by default, older benches unchanged): normal_navi goes ROUND
# furniture as the vendor's global planner does (12-15: the vendor drove a loop round the table), not in a straight line.
# A grid Dijkstra over the scene's footprints, the base's centre kept PLAN_CLEAR from them, a soft cost near things,
# line-of-sight shortcuts.
PLAN_RES = 0.05  # m (the vendor map's cell)
PLAN_CLEAR = 0.62  # m from any footprint for the base's centre along the way: the same costmap margin its goals need
#                   (arrive.VENDOR_GOAL_CLEAR: circumscribed 0.46 + inflation 0.16; 0.50 passed table corners close enough
#                   for our watch to hold the 0.7 m/s drive, room-1 twin 12-17)
PLAN_SOFT_R = 0.9  # m: nearer than this costs extra (keeps to the middle)
PLAN_ESCAPE = 0.40  # m round the start where cells under PLAN_CLEAR are still passable (a start beside furniture)
WAYPOINT_TOL = 0.20  # m: an intermediate waypoint this near is passed (the route's next one is steered at)
DOOR_WALL = 0.05  # m: a door's wall half thickness (simbench_rooms WALL_T / 2). nav-goto3: a door's opening counts out to
#                   where the circle margin no longer meets its jambs (DOOR_WALL + sqrt(plan_clear^2 - (width/2)^2))


def NS(**kw):
    return types.SimpleNamespace(**kw)


def _quat(yaw: float):
    return NS(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


@dataclass
class Box:
    """An obstacle on the floor (world frame): centre, half sizes, height."""
    x: float
    y: float
    hx: float = 0.15
    hy: float = 0.15
    h: float = 0.3
    z0: float = 0.0  # m: its underside over the floor (nav-doorway: > 0 = an overhang -- a table top, a shelf -- with
    #                  nothing under it; its faces are then sampled z0..h, above the watch's band)

    def points(self, step: float = 0.02) -> np.ndarray:
        """Points on its four faces in the watch's band (an overhang: from its underside to its top, every 2 cm)."""
        out = []
        zs = np.arange(0.08, min(self.h, 0.6), 0.08) if self.z0 <= 0.0 else np.arange(self.z0, self.h + 1e-9, 0.02)
        for z in zs:
            for sx in (-1, 1):
                ys = np.arange(-self.hy, self.hy + 1e-9, step)
                out.append(np.c_[np.full(len(ys), self.x + sx * self.hx), self.y + ys, np.full(len(ys), z)])
            for sy in (-1, 1):
                xs = np.arange(-self.hx, self.hx + 1e-9, step)
                out.append(np.c_[self.x + xs, np.full(len(xs), self.y + sy * self.hy), np.full(len(xs), z)])
        return np.vstack(out) if out else np.zeros((0, 3))


class FakeWorld:
    """The simulated base and the vendor's answers. All state under `lock`; the sim thread steps it."""

    def __init__(self, speedup: float = 1.0, start: Pose = (0.0, 0.0, 0.0), seed: int = 0, profile=None, timer=None):
        from roplay.runtime.navigation.sim_clock import WallClock

        self.speedup = float(speedup)
        # sim2-infra: every wait / sleep of the sim goes through one timer: WallClock(speedup) = the scaled wall clock
        # as before (default); sim_clock.Lockstep = a deterministic run as fast as the CPU allows (the bench)
        self.timer = timer if timer is not None else WallClock(self.speedup, src=self)
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.true: Pose = tuple(start)  # type: ignore[assignment]
        self.vx = self.vy = self.wz = 0.0  # base frame, now
        self.map_origin: Pose = tuple(start)  # type: ignore[assignment]  # world pose of the map frame (mapping start)
        self.maps: List[int] = [1, 3]
        self.cur_map = 3
        self.localised = False
        self.slam_state = 0
        self.task = NS(id=0, state=0, type=0, message="")
        self.goal: Optional[Pose] = None  # map frame
        self.phase = ""
        self.phase_t = 0.0
        self.blocked_since: Optional[float] = None
        self.mode: Optional[int] = None
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_t = -math.inf
        self.twists = 0
        # injections
        self.charger = 0
        self.chassis_error = 0
        self.navi_refuse: Optional[str] = None
        self.smart_ok = True
        self.pause_ok = True
        self.lose_loc_at: Optional[float] = None
        self.force_collision = False  # the vendor's own check sees something our LiDAR watch doesn't (low, glass)
        self.park_roll = PARK_ROLL
        self.plain_ok = True
        self.twist_gain = 1.0
        self.odom_scale = 1.0
        self.pose_jitter_s = 0.0
        self.pose_hold_s = 0.0  # s: the SLAM output's refresh period (0: every read is fresh)
        self.pose_stamps = True  # get_curr_pose carries timestamp_ns (the robot's, 12-17: none read back)
        self.odom_hold_s = 0.0  # s: TF odom's refresh period (0: fresh)
        self.read_lag_s = 0.0  # s: a pose / TF read returns up to this long after its value was taken
        self._slam_out: Optional[Tuple[float, Pose, Tuple[float, float]]] = None  # (t, true pose, noise) held
        self._slam_next = -math.inf
        self._odom_out: Optional[Pose] = None
        self._odom_next = -math.inf
        self.goal_margin: Optional[float] = None  # None: arrive.VENDOR_GOAL_CLEAR; 0: the planner takes any goal
        self.smart_hold = True  # the smart mode as the robot does it (hold + dither, above); False: the old TTC slow-down
        self.vel_brake: Optional[float] = VEL_BRAKE  # m/s^2 slowing in velocity mode (None: VENDOR_BRAKE as before)
        self.steer_model = True  # the steerable wheels in velocity mode (above); False: the base follows the twist at once
        # nav-doorway: the smart mode's envelope this much wider than the footprint a side (its sphere model, base_link
        # inflated 0.16 m: SMART_SIDE_GUESS); 0 = the bare footprint as before (the default: older benches unchanged)
        self.smart_side = 0.0
        self.plan_paths = False  # normal_navi plans round the scene's furniture (above; needs `scene`)
        # nav-goto3: the vendor's padding as numbers (vendor_pad: one sphere inflation sets them all on the robot; these
        # defaults are today's): the planner's margin along the way, the smart mode's hold, normal_navi's own stop ahead,
        # its top speed, and doors -- a passage cell (inside a door's opening) needs only `door_side` a side (its body
        # drives straight through), not the circle; None: no doors (as before)
        self.plan_clear = PLAN_CLEAR
        self.smart_hold_d = SMART_HOLD_D
        self.navi_stop = VENDOR_STOP
        self.navi_vx = VENDOR_VX
        self.doors: List = []  # simbench_rooms.Door-like (x, y, width, along)
        self.door_side: Optional[float] = None
        self.navi_spin_s = 0.0  # s normal_navi spent turning on the spot (its start / replans, and at its goal): turns
        #                        no check of ours saw (nav-goto3's metric)
        self.route: List[Tuple[float, float]] = []  # world xy waypoints left (the last: the route's end)
        self.route_nopath = False  # the route ends short of a goal inside the planner's margin ("No valid path" there)
        self.wheel = [0.0] * len(WHEELS)  # rad, each wheel's steering angle (0: rolling along x)
        self._steer_dir = [0] * len(WHEELS)
        self._steer_acc = [0.0] * len(WHEELS)  # rad steered in the current direction
        self.steer_revs = 0  # steering reversals (all wheels)
        self.steer_rad = 0.0  # rad steered (all wheels)
        self._dither_side, self._dither_next, self._dither_vx = 1, 0.0, 0.0
        self.dither_s = 0.0  # s the smart mode spent dithering (holding a forward command)
        self.trace: Optional[List[Tuple]] = None  # benches: [] -> (t, cmd vx, vy, wz, base vx, vy, wz, gap, steer revs so far)
        self._hist: List[Tuple[float, Pose]] = []
        self._odom_acc: Pose = compose(inverse(ODOM_ORIGIN), tuple(start))  # type: ignore[assignment]
        self._nopath_left: Optional[float] = None  # m short of the goal where the planner's path ends (None: none)
        self.obstacles: List[Box] = []
        # a world to sense instead of the square room (house_twin.HouseSim: ray-cast LiDAR with occlusion, its solids'
        # outlines for the vendor's own collision check); None: the room's walls and `obstacles` as before
        self.scene = None
        self._sweeps: Dict[str, Tuple[float, np.ndarray]] = {}
        self._outline: Optional[np.ndarray] = None
        self.calls: List[Tuple[float, str]] = []
        self.call_wall: List[Tuple[float, str]] = []
        self.walls = self._walls(start)
        self._profile = profile
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.g = self._module()

    # --- time ----------------------------------------------------------------------------------------------------
    def clock(self) -> float:
        with self.lock:
            return self.t

    def wait(self, ev: threading.Event, s: float) -> bool:
        return self.timer.wait(ev, s)

    def _call(self, name: str, s: float = CALL_S) -> None:
        with self.lock:
            self.calls.append((self.t, name))
            self.call_wall.append((time.perf_counter(), name))  # (the benches time our side on the wall clock)
        self.timer.sleep(s)

    def start(self) -> "FakeWorld":
        self._thread = threading.Thread(target=self._run, name="fake-vendor", daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)

    def _run(self) -> None:
        while not self.timer.wait(self._stop, SIM_DT):
            self.step(SIM_DT)

    # --- frames ----------------------------------------------------------------------------------------------------
    def map_pose(self) -> Pose:
        return compose(inverse(self.map_origin), self.true)

    def to_world(self, map_pose: Pose) -> Pose:
        return compose(self.map_origin, map_pose)

    def odom_pose(self) -> Pose:
        if self.odom_hold_s > 0 and self._odom_out is not None:
            return self._odom_out
        return self._odom_now()

    def odom_read(self) -> Pose:
        """TF odom as a read sees it (held, and `read_lag_s` late)."""
        with self.lock:
            p = self.odom_pose()
            lag = self.rng.uniform(0.0, self.read_lag_s) if self.read_lag_s > 0 else 0.0
        if lag:
            self.timer.sleep(lag)
        return p

    def _odom_now(self) -> Pose:
        if self.odom_scale == 1.0:
            return compose(inverse(ODOM_ORIGIN), self.true)
        return self._odom_acc  # (integrated from scaled steps: a wheel-radius error)

    def put(self, pose: Pose) -> None:
        """Set the base down at a world pose (a trial's start), odometry with it."""
        with self.lock:
            self.true = tuple(pose)  # type: ignore[assignment]
            self._odom_acc = compose(inverse(ODOM_ORIGIN), self.true)
            self._hist.clear()
            self._slam_out, self._slam_next, self._odom_out, self._odom_next = None, -math.inf, None, -math.inf

    def clearance(self, x: float, y: float) -> float:
        """Distance from a floor point to the nearest furniture footprint (the scene's solids, or the boxes): what the
        vendor's planner inflates around."""
        if self.scene is not None:
            return float(self.scene.house.clearance(np.array([x]), np.array([y]))[0])
        best = math.inf
        for b in self.obstacles:
            ex, ey = max(abs(x - b.x) - b.hx, 0.0), max(abs(y - b.y) - b.hy, 0.0)
            best = min(best, math.hypot(ex, ey))
        return best

    def _no_path_left(self) -> Optional[float]:
        """For a goal inside the planner's margin: how far short of it the straight way first enters the margin (0:
        the base is in it already), else None. (The fake drives straight lines; the vendor plans round things, but a
        goal inside the margin has no path whichever way.)"""
        margin = self._goal_clear()
        goal = self.to_world(self.goal)
        if margin <= 0 or self.clearance(goal[0], goal[1]) >= margin:
            return None
        x, y = self.true[:2]
        d = math.hypot(goal[0] - x, goal[1] - y)
        for k in range(int(d / NOPATH_STEP) + 1):
            f = k * NOPATH_STEP / max(d, 1e-9)
            if self.clearance(x + f * (goal[0] - x), y + f * (goal[1] - y)) < margin:
                return max(0.0, d - k * NOPATH_STEP)
        return 0.0

    def _goal_clear(self) -> float:
        from roplay.runtime.navigation.arrive import VENDOR_GOAL_CLEAR

        return VENDOR_GOAL_CLEAR if self.goal_margin is None else self.goal_margin

    def _plan(self, goal: Pose) -> Tuple[List[Tuple[float, float]], bool]:
        """The route (world xy waypoints) from the base to `goal` (world) round the scene's footprints, and whether
        it ends short of a goal inside the planner's margin (then at the reachable cell nearest the goal)."""
        import heapq

        from scipy import ndimage

        h = self.scene.house
        bx0, bx1, by0, by1 = h.bounds
        xs = np.arange(bx0 + PLAN_RES / 2, bx1, PLAN_RES)
        ys = np.arange(by0 + PLAN_RES / 2, by1, PLAN_RES)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        occ = h.clearance(gx, gy) <= 0.0
        occ[[0, -1], :] = occ[:, [0, -1]] = True
        clear = ndimage.distance_transform_edt(~occ) * PLAN_RES
        nx, ny = occ.shape

        def cell(x, y):
            return (min(nx - 1, max(0, int((x - bx0) / PLAN_RES))), min(ny - 1, max(0, int((y - by0) / PLAN_RES))))
        s, g = cell(*self.true[:2]), cell(goal[0], goal[1])
        ok = clear >= self.plan_clear
        if self.door_side is not None and self.doors:  # nav-goto3: a door's opening needs only its side margin
            for dr in self.doors:
                nx_, ny_ = (1.0, 0.0) if dr.along == "y" else (0.0, 1.0)
                along = (gx - dr.x) * nx_ + (gy - dr.y) * ny_
                across = (gx - dr.x) * -ny_ + (gy - dr.y) * nx_
                reach = DOOR_WALL + math.sqrt(max(0.0, self.plan_clear ** 2 - (dr.width / 2) ** 2)) + PLAN_RES
                zone = (np.abs(along) <= reach) & (np.abs(across) <= dr.width / 2)
                ok = ok | (zone & (clear >= self.door_side - PLAN_RES / 2))  # (half a cell: the centre line falls
                #   between two cells of the 5 cm grid)
        near_start = np.hypot(gx - self.true[0], gy - self.true[1]) <= PLAN_ESCAPE
        ok = ok | (near_start & ~occ & (clear > 0.30))
        goal_ok = bool(clear[g] >= self._goal_clear() or self._goal_clear() <= 0)
        cost = 1.0 + 3.0 * np.clip((PLAN_SOFT_R - clear) / PLAN_SOFT_R, 0.0, 1.0)
        dist = np.full(occ.shape, np.inf)
        prev = np.full(occ.shape + (2,), -1, np.int32)
        dist[s] = 0.0
        pq = [(0.0, s)]
        steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414),
                 (-1, -1, 1.414)]
        while pq:
            dd, (i, j) = heapq.heappop(pq)
            if dd > dist[i, j]:
                continue
            if (i, j) == g and goal_ok:
                break
            for di, dj, w in steps:
                a, b = i + di, j + dj
                if 0 <= a < nx and 0 <= b < ny and ok[a, b]:
                    nd = dd + w * PLAN_RES * cost[a, b]
                    if nd < dist[a, b]:
                        dist[a, b] = nd
                        prev[a, b] = (i, j)
                        heapq.heappush(pq, (nd, (a, b)))
        # the end: the goal when reachable (and clear of the margin), else the reached cell nearest it
        reached = np.isfinite(dist) & (clear >= self._goal_clear())
        end, nopath = g, False
        if not (goal_ok and np.isfinite(dist[g])):
            if not reached.any():
                return [], True
            k = np.argmin(np.where(reached, np.hypot(gx - goal[0], gy - goal[1]), np.inf))
            end, nopath = np.unravel_index(k, occ.shape), True
        cells = [tuple(end)]
        while cells[-1] != s and prev[cells[-1]][0] >= 0:
            cells.append(tuple(prev[cells[-1]]))
        cells.reverse()
        pts = [(float(xs[i]), float(ys[j])) for i, j in cells]
        pts[-1] = (goal[0], goal[1]) if not nopath else pts[-1]

        def los(p, q):
            n = max(2, int(math.dist(p, q) / (PLAN_RES / 2)))
            for f in np.linspace(0, 1, n):
                c = cell(p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1]))
                if not ok[c]:
                    return False
            return True
        out, k = [], 0
        cur = tuple(self.true[:2])
        while k < len(pts):
            far = k
            for m in range(len(pts) - 1, k - 1, -1):
                if los(cur, pts[m]):
                    far = m
                    break
            out.append(pts[far])
            cur, k = pts[far], far + 1
        return out, nopath

    # --- the world -----------------------------------------------------------------------------------------------------
    @staticmethod
    def _walls(c: Pose) -> np.ndarray:
        s = np.arange(-ROOM_HALF, ROOM_HALF, WALL_STEP)
        rings = []
        for z in WALL_HEIGHTS:
            for a, b in ((s, np.full_like(s, ROOM_HALF)), (s, np.full_like(s, -ROOM_HALF)),
                         (np.full_like(s, ROOM_HALF), s), (np.full_like(s, -ROOM_HALF), s)):
                rings.append(np.c_[c[0] + a, c[1] + b, np.full_like(s, z)])
        return np.vstack(rings)

    def _world_points(self) -> np.ndarray:
        pts = [self.walls] + [b.points() for b in self.obstacles]
        return np.vstack(pts)

    def _base_points(self) -> np.ndarray:
        """World obstacle points in base_link (z: over the floor)."""
        P = self._world_points()
        x, y, th = self.true
        c, s = math.cos(th), math.sin(th)
        dx, dy = P[:, 0] - x, P[:, 1] - y
        out = np.c_[c * dx + s * dy, -s * dx + c * dy, P[:, 2]]
        att = getattr(self, "attached", None)  # base-frame points riding with the robot (a strap, a cable: nav-follow2)
        return np.vstack([out, np.asarray(att, float)]) if att is not None and len(att) else out

    def vendor_gap(self) -> float:
        """The smart mode's gap ahead with its envelope `smart_side` wider than the footprint a side (nav-doorway: the
        vendor's inflated sphere model); 0 when something is already inside that envelope (a collision now: held)."""
        if self.smart_side <= 0.0:
            return self.ahead((1.0, 0.0))
        if not self.obstacles and self.scene is None:
            return math.inf
        P = np.vstack([b.points(0.05) for b in self.obstacles] + ([self._outline] if self._outline is not None else []))
        x, y, th = self.true
        c, s = math.cos(th), math.sin(th)
        dx, dy = P[:, 0] - x, P[:, 1] - y
        q = np.c_[c * dx + s * dy, -s * dx + c * dy]
        fx, bx, sy = FOOTPRINT
        if np.any((q[:, 0] > -bx) & (q[:, 0] < fx) & (np.abs(q[:, 1]) < sy + self.smart_side)):
            return 0.0
        return self.ahead((1.0, 0.0), self.smart_side)

    def ahead(self, direction: Tuple[float, float], side: float = 0.0) -> float:
        """How far the footprint (`side` wider a side) can slide along `direction` (base frame) before touching an
        obstacle box."""
        from roplay.runtime.navigation.watch import travel_to_contact

        if (not self.obstacles and self.scene is None) or math.hypot(*direction) < 1e-9:
            return math.inf
        if self.scene is not None and self._outline is None:
            self._outline = self.scene.house.outline()
        P = np.vstack([b.points(0.05) for b in self.obstacles] + ([self._outline] if self.scene is not None else []))
        x, y, th = self.true
        c, s = math.cos(th), math.sin(th)
        dx, dy = P[:, 0] - x, P[:, 1] - y
        t = travel_to_contact(np.c_[c * dx + s * dy, -s * dx + c * dy], direction, FOOTPRINT, side)
        return float(t.min()) if len(t) else math.inf

    def _ramp(self, cur: float, want: float, dt: float, top: float) -> float:
        want = max(-top, min(top, want))
        brake = VENDOR_BRAKE if self.task.type != 3 or self.vel_brake is None else self.vel_brake
        rate = ACCEL if abs(want) > abs(cur) and want * cur >= 0 else brake
        return cur + max(-rate * dt, min(rate * dt, want - cur))

    def _move(self, dt: float, vx: float, vy: float, wz: float) -> None:
        self.vx = self._ramp(self.vx, vx, dt, VENDOR_VX)
        self.vy = self._ramp(self.vy, vy, dt, VENDOR_VX)
        self.wz = max(-VENDOR_WZ, min(VENDOR_WZ, wz))
        x, y, th = self.true
        mid = th + 0.5 * self.wz * dt
        c, s = math.cos(mid), math.sin(mid)
        self.true = (x + (c * self.vx - s * self.vy) * dt, y + (s * self.vx + c * self.vy) * dt, wrap(th + self.wz * dt))
        if self.odom_scale != 1.0:
            k = self.odom_scale
            self._odom_acc = compose(self._odom_acc, (k * self.vx * dt, k * self.vy * dt, self.wz * dt))

    def _smart(self, dt: float, gap: float, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        """The smart mode on a forward command `vx` > 0 with `gap` m free ahead: slowed in the gap; inside the hold its
        MPPI dithers (a sideways try one way, then the other) instead of standing still (robot 12-18)."""
        if self.force_collision:
            gap = min(gap, self.smart_hold_d)
        if gap >= self.smart_hold_d + DITHER_BAND:
            return min(vx, max(0.0, SMART_SLOW_K * (gap - self.smart_hold_d))), vy, wz
        if self.t >= self._dither_next:
            self._dither_side = -self._dither_side if self.rng.random() < 0.7 else self._dither_side
            self._dither_next = self.t + self.rng.uniform(*DITHER_PERIOD)
            self._dither_vx = self.rng.uniform(-DITHER_VX, DITHER_VX)
        self.dither_s += dt
        s = self._dither_side
        fx = self._dither_vx if gap > self.smart_hold_d - 0.03 else -DITHER_VX
        return fx, s * DITHER_VY, s * DITHER_WZ

    def _steer(self, dt: float, vx: float, vy: float, wz: float) -> Tuple[float, float, float]:
        """Steer each wheel toward its own velocity's direction at STEER_RATE; the twist scaled by the worst wheel's
        cos(off-angle). Counts the steering reversals (a wheel steered back the way it came by more than STEER_REV)."""
        scale = 1.0
        for i, (px, py) in enumerate(WHEELS):
            ux, uy = vx - wz * py, vy + wz * px
            if math.hypot(ux, uy) < STEER_MIN_V:
                continue
            a = math.atan2(uy, ux)
            if a > math.pi / 2:
                a -= math.pi
            elif a < -math.pi / 2:
                a += math.pi
            err = a - self.wheel[i]
            step = max(-STEER_RATE * dt, min(STEER_RATE * dt, err))
            if abs(step) > 1e-9:
                d = 1 if step > 0 else -1
                if d != self._steer_dir[i]:
                    if self._steer_dir[i] != 0 and self._steer_acc[i] >= STEER_REV:
                        self.steer_revs += 1
                    self._steer_dir[i], self._steer_acc[i] = d, 0.0
                self._steer_acc[i] += abs(step)
                self.steer_rad += abs(step)
            self.wheel[i] += step
            scale = min(scale, max(0.0, math.cos(err - step)))
        return vx * scale, vy * scale, wz * scale

    def _still(self) -> bool:
        return abs(self.vx) < 1e-3 and abs(self.vy) < 1e-3

    def step(self, dt: float) -> None:
        with self.lock:
            self.t += dt
            if self.pose_jitter_s > 0:
                self._hist.append((self.t, self.true))
                while self._hist and self.t - self._hist[0][0] > POSE_HIST_S:
                    self._hist.pop(0)
            if self.pose_hold_s > 0 and self.t >= self._slam_next:  # the SLAM publishes (held until the next)
                self._slam_out = (self.t, self.true, tuple(self.rng.normal(0.0, POSE_NOISE, 2)))
                self._slam_next = self.t + self.pose_hold_s * self.rng.uniform(0.7, 1.3)
            if self.odom_hold_s > 0 and self.t >= self._odom_next:
                self._odom_out = self._odom_now()
                self._odom_next = self.t + self.odom_hold_s * self.rng.uniform(0.7, 1.3)
            if self.lose_loc_at is not None and self.t >= self.lose_loc_at:
                self.localised = False
            st = self.task
            if st.type == 3 and st.state == 2:  # velocity mode
                fresh = self.t - self.cmd_t <= SMART_TIMEOUT_S
                vx, vy, wz = self.cmd if fresh else (0.0, 0.0, 0.0)
                cmd = (vx, vy, wz)
                vx, vy = vx * self.twist_gain, vy * self.twist_gain
                gap = math.nan
                if vx > 0 and self.mode != PLAIN_MODE:  # (the smart mode's check; plain mode has none)
                    gap = self.vendor_gap()
                    if self.smart_hold:
                        vx, vy, wz = self._smart(dt, gap, vx, vy, wz)
                    else:
                        vx = min(vx, max(0.0, (gap - VENDOR_STOP / 2) / TTC_WARN_S))
                if self.steer_model:
                    vx, vy, wz = self._steer(dt, vx, vy, wz)
                self._move(dt, vx, vy, wz)
                if self.trace is not None:
                    self.trace.append((self.t, *cmd, self.vx, self.vy, self.wz, gap, self.steer_revs))
                return
            if st.state in (1, 2, 5) and st.type == 1:
                self._navi(dt)
                return
            if st.state in (3, 6):  # pausing / cancelling: brake
                self._move(dt, 0.0, 0.0, 0.0)
                if self._still():
                    self.phase_t += dt
                    if st.state == 3:
                        st.state = 4
                    elif self.phase_t >= CANCEL_DONE_S:
                        st.state = 7
                return
            self._move(dt, 0.0, 0.0, 0.0)

    def _navi(self, dt: float) -> None:
        st = self.task
        self.phase_t += dt
        if st.state == 1:
            if self.phase_t >= TASK_START_S:
                st.state, self.phase_t = 2, 0.0
            return
        if st.state == 5:
            st.state = 2
        goal = self.to_world(self.goal)
        x, y, th = self.true
        rest = 0.0  # m of the route beyond its next waypoint (plan_paths)
        if self.plan_paths and self.scene is not None and self.phase not in ("turn", "roll"):
            while len(self.route) > 1 and math.hypot(self.route[0][0] - x, self.route[0][1] - y) < WAYPOINT_TOL:
                self.route.pop(0)
            if not self.route or (self.route_nopath and len(self.route) == 1
                                  and math.hypot(self.route[0][0] - x, self.route[0][1] - y) <= GOAL_TOL):
                self._move(dt, 0.0, 0.0, 0.0)  # its route ends at the margin: it stops there and gives up (12-15)
                if self._still():
                    st.state = 8
                    st.message = f"No valid path (goal inside the planner's {self._goal_clear():.2f} m margin)"
                return
            goal = (self.route[0][0], self.route[0][1], goal[2])
            rest = sum(math.dist(a, b) for a, b in zip(self.route, self.route[1:]))
        d = math.hypot(goal[0] - x, goal[1] - y)
        if self.phase == "roll":
            self._move(dt, self.park_roll / 0.5 if self.phase_t < 0.5 else 0.0, 0.0, 0.0)
            if self.phase_t >= 0.5 and self._still():
                st.state, st.message, self.phase = 9, "", ""
            return
        dv = d + rest  # the distance it plans to drive: short of the goal when the goal is inside the planner's margin
        if self._nopath_left is not None and self.phase != "turn":
            dv = d - self._nopath_left
            if dv <= GOAL_TOL:  # its path ends at the margin: it stops there and gives up (robot 12-15)
                self._move(dt, 0.0, 0.0, 0.0)
                if self._still():
                    st.state = 8
                    st.message = f"No valid path (goal inside the planner's {self._goal_clear():.2f} m margin)"
                return
        hd_err = wrap(math.atan2(goal[1] - y, goal[0] - x) - th)
        turning_first = abs(hd_err) > TURN_FIRST and abs(self.vx) < 1e-2  # (on the spot: nothing ahead is driven at)
        if (self.force_collision or (not turning_first and self.ahead((1.0, 0.0)) < self.navi_stop)) and d > GOAL_TOL \
                and self.phase != "turn":
            self._move(dt, 0.0, 0.0, 0.0)
            self.blocked_since = self.t if self.blocked_since is None else self.blocked_since
            st.message = "collision detected"
            if self.t - self.blocked_since >= COLLISION_WAIT_S:
                st.state, st.message = 8, "collision wait time exceeded"
            return
        self.blocked_since = None
        st.message = ""
        if d > GOAL_TOL and self.phase != "turn":
            hd = math.atan2(goal[1] - y, goal[0] - x)
            err = wrap(hd - th)
            if abs(err) > TURN_FIRST and abs(self.vx) < 1e-2:
                self._move(dt, 0.0, 0.0, K_HEAD * err)
                self.navi_spin_s += dt
                return
            v = min(self.navi_vx, math.sqrt(2 * VENDOR_BRAKE * max(0.0, dv - GOAL_TOL))) * max(0.0, math.cos(err))
            if dv < 0.05:
                v = min(v, dv / 0.2)
            self._move(dt, v, 0.0, K_HEAD * err)
            return
        self.phase = "turn"
        err = wrap(goal[2] - th)
        if abs(err) > YAW_TOL or not self._still():
            self._move(dt, 0.0, 0.0, K_HEAD * err if abs(err) > YAW_TOL else 0.0)
            if abs(K_HEAD * err) > 0.1:
                self.navi_spin_s += dt
            return
        self.phase, self.phase_t = "roll", 0.0

    # --- the GDK -------------------------------------------------------------------------------------------------
    def _module(self):
        w = self

        class NaviReq:
            def __init__(self):
                self.target = NS(position=NS(x=0.0, y=0.0, z=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))
                self.timestamp_ns = 0

        class Twist:
            def __init__(self):
                self.linear, self.angular = NS(x=0.0, y=0.0, z=0.0), NS(x=0.0, y=0.0, z=0.0)

        class Pnc:
            def get_task_state(self):
                w._call("get_task_state")
                with w.lock:
                    t = w.task
                    return NS(id=t.id, state=t.state, type=t.type, message=t.message)

            def _new(self, ty: int):
                if w.task.state not in (0, 7, 8, 9):
                    raise RuntimeError("Task is not in IDLE, FAIL, SUCCESS or CANCELED state")
                w.task = NS(id=w.task.id + 1, state=1 if ty == 1 else 2, type=ty, message="")
                w.phase, w.phase_t, w.blocked_since = "", 0.0, None

            def normal_navi(self, req):
                w._call("normal_navi", NAVI_CALL_S)
                with w.lock:
                    if not w.localised:
                        raise RuntimeError("NormalNavi failed: not localised")
                    if w.navi_refuse:
                        raise RuntimeError(w.navi_refuse)
                    self._new(1)
                    p, q = req.target.position, req.target.orientation
                    w.goal = (p.x, p.y, 2 * math.atan2(q.z, q.w))
                    w.route, w.route_nopath = [], False
                    if w.plan_paths and w.scene is not None:  # round the furniture (above); its end may be short
                        w.route, w.route_nopath = w._plan(w.to_world(w.goal))
                        w._nopath_left = None
                    else:
                        w._nopath_left = w._no_path_left()

            def pause_task(self, tid):
                w._call("pause_task")
                with w.lock:
                    if not w.pause_ok:
                        raise RuntimeError("PauseTask failed")
                    if tid != w.task.id or w.task.state not in (1, 2, 5):
                        raise RuntimeError(f"Task is not in RUNNING state, current_task_state: {w.task.state}")
                    w.task.state, w.phase_t = 3, 0.0

            def resume_task(self, tid):
                w._call("resume_task")
                with w.lock:
                    if tid != w.task.id or w.task.state != 4:
                        raise RuntimeError(f"Task is not in PAUSED state, current_task_state: {w.task.state}")
                    w.task.state = 5

            def cancel_task(self, tid):
                w._call("cancel_task")
                with w.lock:
                    if tid != w.task.id or w.task.state not in (1, 2, 3, 4, 5):
                        raise RuntimeError(f"Task is not in RUNNING or PAUSED state, current_task_state: {w.task.state}")
                    w.task.state, w.phase_t, w.phase = 6, 0.0, ""
                    w.cmd, w.cmd_t = (0.0, 0.0, 0.0), -math.inf

            def request_chassis_control(self, mode):
                w._call("request_chassis_control", NAVI_CALL_S)
                with w.lock:
                    if not ((mode == 2 and w.smart_ok) or (mode == PLAIN_MODE and w.plain_ok)):
                        raise RuntimeError("RequestChassisControl failed")
                    self._new(3)
                    w.mode = mode

            def move_chassis(self, tw):
                w._call("move_chassis", CALL_S / 3)
                with w.lock:
                    w.cmd, w.cmd_t = (tw.linear.x, tw.linear.y, tw.angular.z), w.t
                    w.twists += 1

            def relative_move(self, req):
                raise RuntimeError("relative_move: not in the fake (g2base's twin_hw covers it)")

        class Slam:
            def get_curr_pose(self):
                w._call("get_curr_pose")
                with w.lock:
                    if not w.localised:
                        raise RuntimeError("Slam odom is null")
                    t_pose, true = w.t, w.true
                    n = None
                    if w.pose_jitter_s > 0 and w._hist:  # an older pose, stamped with its own time
                        want = w.t - w.rng.uniform(0.0, w.pose_jitter_s)
                        t_pose, true = min(w._hist, key=lambda h: abs(h[0] - want))
                    elif w.pose_hold_s > 0 and w._slam_out is not None:  # the last published output, as it was
                        t_pose, true, n = w._slam_out
                    x, y, th = compose(inverse(w.map_origin), true)
                    n = w.rng.normal(0.0, POSE_NOISE, 2) if n is None else n
                    lag = w.rng.uniform(0.0, w.read_lag_s) if w.read_lag_s > 0 else 0.0
                    kw = {"timestamp_ns": int(t_pose * 1e9)} if w.pose_stamps else {}
                    out = NS(position=NS(x=x + n[0], y=y + n[1], z=0.0), orientation=_quat(th), **kw)
                if lag:
                    w.timer.sleep(lag)
                return out

            def get_odom_info(self):
                w._call("get_odom_info")
                with w.lock:
                    return NS(loc_state=LOC_OK if w.localised else LOC_OK + 1, loc_confidence=LOC_CONF if w.localised else 0.0)

            def get_slam_state(self):
                w._call("get_slam_state")
                return w.slam_state

            def global_local(self, grid_pt, map_pt):
                w._call("global_local", NAVI_CALL_S)
                with w.lock:
                    x, y, th = w.map_pose()
                    if math.hypot(map_pt[0] - x, map_pt[1] - y) > RELOC_TRANS or abs(wrap(map_pt[2] - th)) > RELOC_ROT:
                        raise RuntimeError("GlobalLocal failed")
                    w.localised = True

            def start_mapping(self):
                w._call("start_mapping")
                with w.lock:
                    if not w._still():
                        raise RuntimeError("StartMapping failed: not standing still")
                    w.slam_state, w._mapping_from = 1, w.true
                    # while mapping the pose is in the new map's frame (its origin where mapping started) and SLAM
                    # tracks it (GUESS: agibot_self_answers C4; the runbook's explore row checks it)
                    w.map_origin, w.localised = w.true, True

            def stop_mapping(self):
                w._call("stop_mapping")
                with w.lock:
                    if w.slam_state != 1:
                        raise RuntimeError("StopMapping failed: not mapping")
                    w.slam_state = 2
                    w.cur_map = max(w.maps) + 1
                    w.maps.append(w.cur_map)
                    w.map_origin, w.localised = w._mapping_from, False

            def cancel_mapping(self):
                w._call("cancel_mapping")
                with w.lock:
                    w.slam_state = 0

            def check_arrived_hd(self, pose, d, a):
                raise RuntimeError("high-precision map not loaded")

        class Map:
            def get_curr_map(self):
                w._call("get_curr_map")
                return NS(id=w.cur_map)

            def get_all_map(self):
                return [NS(id=i) for i in w.maps]

            def get_map(self, mid):
                w._call("get_map")
                o = GRID["origin"]
                return NS(id=mid, grid_map=NS(origin=NS(position=NS(x=o[0], y=o[1], z=0.0)), resolution=GRID["resolution"],
                                              width=GRID["width"], height=GRID["height"]))

        class Robot:
            def get_whole_body_status(self):
                w._call("get_whole_body_status")
                return {"chassis_error": w.chassis_error}

            def get_chassis_power_state(self):
                w._call("get_chassis_power_state")
                return NS(chassis_left_traction_motor_power_state=1, chassis_right_traction_motor_power_state=1,
                          chassis_left_steering_motor_power_state=1, chassis_right_steering_motor_power_state=1,
                          charge_plug_insert_state=w.charger, emergency_stop_pedal_fault_state=1)

        class Lidar:
            def get_latest_pointcloud(self, kind, timeout_ms):
                w._call("get_latest_pointcloud")
                name = "lidar_front" if kind == 0 else "lidar_rear"
                if w.scene is not None:
                    pts = w.scene_sweep(name)
                    return NS(point_step=22, data=cloud_bytes(pts), timestamp_ns=int(w.clock() * 1e9), width=len(pts),
                              height=1)
                with w.lock:
                    pts = w._base_points()
                    stamp = int(w.t * 1e9)
                return NS(point_step=22, data=cloud_bytes(w.sensor_points(pts, name)), timestamp_ns=stamp, width=len(pts),
                          height=1)

        pnc, slam, mp, rb, li = Pnc(), Slam(), Map(), Robot(), Lidar()
        tf = TF(w.odom_read)
        return NS(NaviReq=NaviReq, Twist=Twist, LidarType=NS(kLidarFront=0, kLidarBack=1),
                  Pnc=lambda: pnc, Slam=lambda: slam, Map=lambda: mp, Robot=lambda: rb, Lidar=lambda: li, TF=lambda: tf)

    def profile(self):
        if self._profile is None:
            from roplay.embodiment.profile import load_profile

            self._profile = load_profile("agibot_g2_omnipicker")
        return self._profile

    def scene_sweep(self, name: str) -> np.ndarray:
        """The scene's newest sweep of `name` (sensor frame): cast again once per LIDAR_PERIOD_S of sim time."""
        with self.lock:
            t, true = self.t, self.true
        got = self._sweeps.get(name)
        if got is None or t - got[0] >= LIDAR_PERIOD_S:
            got = (t, self.scene.lidar(true, name, BASE_Z))
            self._sweeps[name] = got
        return got[1]

    def sensor_points(self, base_pts: np.ndarray, name: str) -> np.ndarray:
        """Base-frame points (z over the floor) -> the sensor's own frame, the half it sees (front / rear)."""
        from roplay.perception.camera import quat_xyzw_to_mat

        mt = self.profile().lidars[name].mount
        R = quat_xyzw_to_mat(mt.q or (0, 0, 0, 1))
        p = base_pts - [0.0, 0.0, BASE_Z]
        keep = p[:, 0] >= 0 if name == "lidar_front" else p[:, 0] < 0
        return ((p[keep] - np.array(mt.t)) @ R).astype(np.float32)


class FakeGate:
    """The motion gate's interface (motion_gate), in memory: open by default with a fresh dead-man."""

    class MotionStopped(RuntimeError):
        pass

    def __init__(self):
        self.closed: Optional[Tuple[str, str]] = None
        self.deadman = True
        self.owner: Optional[str] = None
        self.actives = 0
        self.stops: List[str] = []

    def state(self):
        return self.closed

    def active(self, name: str, **kw) -> None:
        self.actives += 1

    def require_deadman(self) -> None:
        if not self.deadman:
            raise self.MotionStopped("no dead-man: no console heartbeat")

    def own_motion(self, who: str = "") -> None:
        self.owner = who

    def owns_motion(self) -> bool:
        return self.owner is not None

    def release_motion(self) -> None:
        self.owner = None

    def stop(self, reason: str = "stop", pause: bool = False) -> None:
        self.closed = ("pause" if pause else "stop", reason)
        self.stops.append(reason)

    def pause(self, reason: str = "pause") -> None:
        self.closed = ("pause", reason)

    def resume(self) -> None:
        self.closed = None


def fake_driver(world: Optional[FakeWorld] = None, gate=None, lim=None, supervised: bool = True, person=None,
                localised: bool = True, log: Callable[[str], None] = lambda s: None, **kw):
    """A RealNavDriver on a fake vendor (started), localised at the start unless told otherwise."""
    from roplay.runtime.g2 import g2base
    from roplay.runtime.navigation.base_limits import Limits
    from roplay.runtime.navigation.real_nav import RealNavDriver, gdk_scans
    from roplay.runtime.navigation.vendor_nav import VendorNav

    w = world or FakeWorld(speedup=kw.pop("speedup", 10.0)).start()
    if localised:
        w.localised = True
    gate = gate or FakeGate()
    v = VendorNav.from_gdk(w.g)
    base = g2base.Base(w.g, v.robot, v.tf, v.pnc, gate, lambda r: [], log=log, sleep=lambda s: w.wait(threading.Event(), s),
                       clock=w.clock, who="fake")
    d = RealNavDriver(v, gate, base=base, scans=gdk_scans(v), profile=w.profile(), base_z=BASE_Z, person=person,
                      lim=lim or Limits.ceiling(), supervised=supervised, clock=w.clock, wait=w.wait, log=log, **kw)
    if world is None:  # (made here: closed with the driver)
        d.on_close.append(w.close)
    return d, w, gate


__all__ = ["Box", "FakeGate", "FakeWorld", "fake_driver"]
