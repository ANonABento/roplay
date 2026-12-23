"""The head while the base moves: look at the person / where it is going, glance down at the floor ahead (nav-gaze,
user 12-17 at robot 1: "look for the human, check the ground, look for the human, check the ground").

    ROPLAY_NAV_GAZE=1           # off by default until the robot stages G0-G3; replaces follow_head's yaw-only turn
    ROPLAY_NAV_GAZE_POLICY=periodic   # the 12-17 schedule; default "intent" (12-18)

**12-18: the intent policy (default).** The user: "glance, find the person, figure out what needs to be done, glance
THERE, check, then move, glance up and track me" -- floor looks only at decision points (a start onto floor not
checked, the checked strip about to run out under the motion, a path turn ahead, a low flag that isn't the person),
none while the base stands; a start waits for its look (START_WAIT_MAX, then STALE_V). The behaviour, the state
machine and the safety argument: docs/research/nav_gaze_intent.md. The rest of this doc describes the parts both
policies share (and the 12-17 periodic one).

Before this the head sat at the drive pitch (floor_watch.DRIVE_HEAD_PITCH, 0.3535 rad down) for every drive: the
floor watch saw the floor 0.65-1.6 m ahead and a standing person only up to the chest (12-16: ~0.9 m at 2 m, robot 1's
lower stance). Now the head is a scheduled resource with one owner (this module, while a nav job runs; the social
glance when the base is idle) and these attention targets:

- **FLOOR** along the way the base goes (safety): it must be seen often enough that the base's travel since the last
  look stays inside what that look + the floor watch's memory cover. Measured, not modelled: `FloorFresh` keeps, in the
  odometry frame, when each 5 cm floor cell in the floor watch's region (floor_watch.FLOOR_REACH ahead, FLOOR_SIDE a
  side) was last in a depth frame; `corridor()` is how far ahead along the heading the strip the footprint sweeps is
  contiguously fresh (seen within FRESH_S < floor_watch.FLOOR_MEMORY_S, so an obstacle there is still remembered).
  Rows nearer than BLIND (the drive pitch's own blind zone, robot 12-15 0.645 m) are excused as the floor watch has
  always excused them (they were seen further out on the way in).
- **PERSON** (follow-me): looked at between glances (yaw at the track, a pitch that frames their head with the most
  floor below it, `person_pitch`); tracked through a glance by the track's prediction and the LiDAR torso alone
  (person_tracker LIDAR_ALONE_S): at the drive pitch the head still sees their body up to the view's top edge.
- **TURNS**: the look ahead is where the base will be heading ~TURN_LEAD_S from now (the path's bearing, or the turn
  rate x the lead): the head turns into a turn before the base does, as people do, and the floor look covers the new way.
- **LOW THINGS** the LiDAR flags near the way (points in the low band within NEAR_FLAG_M ahead): floor looks come more
  often (NEAR_PERIOD_S instead of PERIOD_S).
- **IDLE**: base still and not about to move -> the head is free (the social glance machinery owns it again).

**Safe by construction.** (1) The scheduler starts a floor look while there is still time to finish it: when the time
left before the fresh corridor no longer holds the stopping zone (`room_s`) is under the head's travel time to the floor
pose + DWELL_S + MARGIN_S. (2) The base's speed follows the floor's freshness (`speed_cap`, real_nav.speed_cap): the
fastest v with FOOTPRINT front + watch.stopping_distance(v) + v x FRAME_LAG <= corridor(); a stale floor -> STALE_V
(user 12-17: slow down, not stop-and-wait) until a look sees it. The LiDAR watch and the floor watch run as before;
no bar changes (the 0.3 m/s ceiling, stop distances, person gaps are the driver's).

**Smooth.** Yaw and pitch move together on a receding-horizon minimum-jerk (quintic) path to the target, at most
HEAD_VEL / HEAD_ACC per axis: the maker's own head speed (follow_head.HEAD_YAW_VEL 0.66 rad/s, user 12-15 for yaw,
12-17 for pitch too; head only, never the arms). A floor look dwells DWELL_S once there (fresh depth frames).

Twin: nav_gaze_twin.py (fixed pitch vs follow_head yaw-only vs this). Robot: scripts/nav_robot.py gaze-g0 / gaze-g1,
then follow / gaze-g3 with ROPLAY_NAV_GAZE=1 (G2 / G3).

Twin 12-17 (results/nav_twin/nav_gaze.json, 10 seeds, 7 x 7 m furnished room, follow + a low box on the way + an L
drive with a box after the turn; 60 enrol starts): person detectable 99.9 % (fixed 97.6, yaw-only 100), their face in
view 50 % (fixed 1.5, yaw-only 3), 0 low-box points unseen inside the stopping zone (all three), follow mean speed
0.269 m/s (fixed 0.271), slowed for a stale floor 0.5 s per ~40 s run, head peaks 0.66 rad/s / 3.4 rad/s^2, jerk p99
60 rad/s^3 (yaw-only's slew 272), enrol crouched 60/60 (fixed pitch 53/60), the look into a turn 2.6 s before the base.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.floor_watch import DRIVE_HEAD_PITCH, FLOOR_BAND, FLOOR_MEMORY_S, FLOOR_REACH, FLOOR_SIDE
from roplay.runtime.navigation.follow import HEAD_YAW_MAX
from roplay.runtime.navigation.follow_head import HEAD_YAW_ACC, HEAD_YAW_VEL
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.watch import FOOTPRINT, SIDE_MARGIN, stopping_distance

FLAG_ENV = "ROPLAY_NAV_GAZE"

# --- the head ---------------------------------------------------------------------------------------------------------
HEAD_VEL = HEAD_YAW_VEL  # rad/s per axis: the maker's head speed (user 12-15 yaw, 12-17 pitch)
HEAD_ACC = HEAD_YAW_ACC  # rad/s^2 per axis: the maker's gestures' p95 head acceleration (vendor_envelope_1212 §1)
T_MIN = 0.25  # s: the shortest move (a 1 cm correction is not a 10 ms flick)
REPLAN_TOL = 0.01  # rad: a target this close to the planned one keeps the plan
PITCH_UP = -0.1  # rad: the highest look (social greeting.GAZE_PITCH)
PITCH_FLOOR = DRIVE_HEAD_PITCH  # rad: the floor look (floor_watch's validated drive pitch: view from 0.645 m)
PITCH_AHEAD = 0.10  # rad: looking where it goes with nobody to follow (eye level a little down: floor from ~1.15 m)

# --- the head camera (house_twin's, from the head FK at the gaze pitch) ---------------------------------------------
CAM_PITCH0 = 0.4205  # rad the colour camera looks down at head pitch 0 (house_twin.HEAD_PITCH0)
CAM_HALF_V = math.atan(200.0 / 305.5)  # rad: 640 x 400, fy 305.5 (profile head_color)
CAM_HALF_H = math.atan(320.0 / 305.5)
CAM_Z = 1.75  # m over the floor, upright (house_twin.HEAD_CAM_Z)
CAM_FWD = 0.19  # m ahead of the head's yaw axis
PERSON_TOP = 1.85  # m: a tall person's head + a margin, kept in view by person_pitch
PERSON_FEET = 0.10  # m: ... and their feet (people_seen needs the body from near the floor)
SEE_RANGE = 5.0  # m (twin_drive.SEE_RANGE)

# --- the floor --------------------------------------------------------------------------------------------------------
CELL = 0.05  # m (floor_watch.FLOOR_CELL)
BLIND = 0.645  # m ahead of base_link: the drive pitch's floor view starts here (robot 12-15); nearer is excused
FRESH_S = FLOOR_MEMORY_S - 0.5  # s: a cell seen this recently still has its obstacles remembered by the floor watch
ROW_FRAC = 1.0  # share of a row's cells that must be fresh: all (twin 12-17: at 0.8 the stale ones were the strip's
#                 edges, and a box there was forgotten; a depth hole -- a black thing, glare -- slows the base, never hides)
CURV_MAX = 2.0  # 1/m: the tightest arc the corridor follows (0.5 m radius; on-the-spot turns: the turn guard's)
ARC_S = 0.7  # m along the way the corridor follows the arc (the stopping zone at the ceiling, 0.66 m)
STRIP_HALF = FOOTPRINT[2] + SIDE_MARGIN  # m: the strip the footprint sweeps (watch.travel_to_contact)
FRAME_LAG = 0.2  # s: a depth frame's age + the lift when the watch reads it (15 Hz + floor_watch.WORKER_PERIOD)
STALE_V = 0.10  # m/s: the base's speed while the floor ahead isn't fresh (user 12-17: slow down, not stop)

# --- the schedule -----------------------------------------------------------------------------------------------------
DWELL_S = 0.15  # s held at the floor pose at least (2 depth frames at 15 Hz); it holds on until the corridor is fresh
#                 (robot 12-18 gaze-live: 0.35 s every look + a full drop to the drive pitch = 53 % of the time down)
DEEPEN_S = 0.3  # s after the dwell without a fresh corridor: the look goes on down to the drive pitch
FLOOR_YAW_OFF = 0.35  # rad a floor look may stay turned toward the person off the way ahead (the strip's far part
#                       stays in the 92 deg view; the corridor says if it was enough, else the next look is straight)
AIM_LEAD_S = 0.3  # s ahead the head aims at the person's predicted place (a walker at 1.2 m crosses ~0.5 rad/s)
PERSON_CLEAR = 0.6  # m round the followed person where low points are their legs, not something on the floor
MARGIN_S = 0.3  # s of slack on the must-look time
PERIOD_S = 3.5  # s: a floor look at least this often while moving (people check the ground every few steps)
NEAR_PERIOD_S = 1.5  # s: ... when the LiDAR sees something low near the way
NEAR_FLAG_M = 2.0  # m ahead: a low LiDAR point this close to the strip makes floor looks come more often
LOW_BAND = (0.05, 0.35)  # m over the floor: "low-ish" for the LiDAR flag
FLOOR_MAX_S = 1.6  # s: a floor look ends after this even if the corridor stays short (a person standing in it)
TURN_LEAD_S = 1.0  # s: look where the base will be heading this far ahead
TURN_LOOK = 0.3  # rad: a turn this big ahead makes the next floor look a look into the turn
MOVING_V = 0.02  # m/s
UP_YAW_TOL = 0.08  # rad: arrived (for the dwell)
UP_MIN_S = 0.5  # s up between two floor looks at least (no head ping-pong; the speed cap is the backstop meanwhile)

UP, FLOOR, FREE = "up", "floor", "free"

# --- the intent policy (user 12-18: "glance, find the person, figure out what needs to be done, glance THERE, check,
#     then move, glance up and track me"; docs/research/nav_gaze_intent.md) -------------------------------------------
POLICY_ENV = "ROPLAY_NAV_GAZE_POLICY"  # "intent" (default) / "periodic" (the 12-17 schedule, for comparison)
INTENT, PERIODIC = "intent", "periodic"
START_V = 0.15  # m/s: the speed a start is checked for (a follow's first second; need_reach 0.56 m)
START_WAIT_MAX = 2.5  # s a start waits for its floor look at most; then the base creeps at STALE_V (the user's
#                       "slow down, not stop": a look that can't land -- a person standing on the strip -- never parks it)
# nav-overnight 12-18, option (b) for the user to pick in the morning (default off): a start's floor look is a quick
# glance -- the base waits for it QUICK_WAIT_MAX at most (the head's min-jerk travel from the person pitch down to the
# drive pitch is ~0.6-0.7 s at the maker's 0.66 rad/s; the cap opens to the full speed the moment the strip from BLIND
# out is fresh), then creeps at STALE_V until the look lands (the floor watch and the LiDAR watch still stop it). Run
# 140957: the full gate held starts up to 2.5 s (103 ticks).
QUICK_ENV = "ROPLAY_GAZE_QUICK_START"
QUICK_WAIT_MAX = 0.8  # s a start waits for its glance at most under QUICK_ENV (user's bar: <= 0.8 s)
ANTICIPATE_V = 0.4  # m/s: the person walking away this fast (robot 12-18: at 0.25 a user milling about at 1.3-1.5 m
#                     set it off and the head looked down 5 times with the base standing)...
ANTICIPATE_GAP = 0.15  # m: ... within this of the follow's resume gap ...
ANTICIPATE_S = 0.3  # s: ... for this long: the start look goes now, before the controller asks
FLAG_SAME_M = 0.5  # m: a low flag this close (odom) to one already glanced at is that one (robot 12-18: a thing in front
FLAG_MEMORY_S = 20.0  # s  of the still base drew a glance every 3 s); remembered this long
FLAG_REFRACT_S = 3.0  # s between two glances at the same kind of LiDAR / floor flag
TURN_REFRACT_S = 2.0  # s between two looks into the path's turns
SWEEP_REQ_KEEP_S = 0.3  # s a sweep glance request (seen_sweep) stays live without being renewed
SWEEP_LOOK_MAX_S = 1.5  # s a sweep glance dwells at most (a person standing on the cells: the turn stays held by name)
SWEEP_TRAVEL_MAX_S = 3.0  # s from its start a sweep glance lasts at most (the head's travel: ~2 s for 1.2 rad)
COMMIT_S = 0.0  # s of motion one look's check should cover before the head goes back up
EARLY_S = 0.0  # s before the checked floor runs out the next look starts (so it can be a short, shallow one)


def policy(env=None) -> str:
    e = os.environ if env is None else env
    return PERIODIC if e.get(POLICY_ENV, "").strip().lower() == PERIODIC else INTENT


def quick_start(env=None) -> bool:
    return (os.environ if env is None else env).get(QUICK_ENV, "1") != "0"  # 12-18 user: on by default; =0 for the old behaviour


def enabled(env=None) -> bool:
    e = os.environ if env is None else env
    return e.get(FLAG_ENV, "").strip().lower() in ("1", "true", "on", "yes")


# --- geometry ---------------------------------------------------------------------------------------------------------
def cam_down(pitch: float) -> float:
    """The camera's optical axis below the horizon (rad) at a head pitch."""
    return CAM_PITCH0 + pitch


def floor_near(pitch: float, cam_z: float = CAM_Z) -> float:
    """Where the floor view starts straight ahead of base_link (m) at a head pitch (inf: no floor in view)."""
    low = cam_down(pitch) + CAM_HALF_V
    return CAM_FWD + cam_z / math.tan(low) if low > 1e-6 else math.inf


@dataclass(frozen=True)
class CamModel:
    """The head camera as the robot stands now: height over the floor, how far it looks down at head pitch 0, how far
    ahead of base_link (12-18 robot 1: the crouch puts it at 1.55 m, not the upright 1.75 m -- framed with the upright
    model a person 1.6 m+ out was looked at ~0.15 rad too low, and the head detector found them 24-31 % of frames)."""
    z: float = CAM_Z
    pitch0: float = CAM_PITCH0
    fwd: float = CAM_FWD


UPRIGHT = CamModel()


def cam_from_joints(joints, base_z: float = 0.067) -> Optional[CamModel]:
    """CamModel from the robot model's FK at these joints (the head depth camera's registered image pose)."""
    try:
        from roplay.perception.camera import depth_reading
        from roplay.perception.eyes.scene import _Robot

        R = _Robot.get()
        T = np.asarray(depth_reading(R.P, R.geo, "head_depth", joints).T)
        down = -math.asin(max(-1.0, min(1.0, float(T[2, 2]))))
        pitch = float(joints.get("idx13_head_joint3", 0.0))
        return CamModel(float(T[2, 3]) + base_z, down - pitch, float(math.hypot(T[0, 3], T[1, 3])))
    except Exception:  # noqa: BLE001 -- the upright model then (said by the caller)
        return None


def pitch_for_near(near: float, cam_z: float = CAM_Z, cam: CamModel = UPRIGHT) -> float:
    """The highest head pitch whose floor view starts `near` m ahead of base_link (floor_near's inverse)."""
    z = cam.z if cam is not UPRIGHT else cam_z
    return math.atan2(z, max(0.05, near - cam.fwd)) - CAM_HALF_V - cam.pitch0


def person_pitch(dist: float, cam_z: float = CAM_Z, cam: CamModel = UPRIGHT) -> float:
    """The pitch that keeps a standing person's head (PERSON_TOP) just inside the view's top at `dist` m, with as much
    floor below as that allows; within PITCH_UP .. PITCH_AHEAD + 0.06."""
    cz = cam.z if cam is not UPRIGHT else cam_z
    d = max(0.5, dist - cam.fwd)
    p = CAM_HALF_V - cam.pitch0 - math.atan2(PERSON_TOP - cz, d)
    # ... but never so high that their feet leave the frame's bottom (follow's detection needs the body from near the
    # floor up; the LiDAR judges a top the view cuts off): a person close by gets a lower look
    feet = math.atan2(cz - PERSON_FEET, d) - CAM_HALF_V - cam.pitch0 + 0.03
    return max(PITCH_UP, min(PITCH_FLOOR, max(min(PITCH_AHEAD + 0.06, p), feet)))


def in_view(base: Pose, head_yaw: float, pitch: float, p: Tuple[float, float, float], cam_z: float = CAM_Z) -> bool:
    """Is world point `p` (x, y, z) inside the head camera's frustum (range SEE_RANGE)?"""
    yaw = base[2] + head_yaw
    cx, cy = base[0] + CAM_FWD * math.cos(yaw), base[1] + CAM_FWD * math.sin(yaw)
    dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cam_z
    fwd_h = dx * math.cos(yaw) + dy * math.sin(yaw)
    side = -dx * math.sin(yaw) + dy * math.cos(yaw)
    if fwd_h <= 0.05 or math.hypot(dx, dy) > SEE_RANGE:
        return False
    if abs(math.atan2(side, fwd_h)) > CAM_HALF_H:
        return False
    el = math.atan2(-dz, math.hypot(fwd_h, side))  # below the horizon, +
    return abs(el - cam_down(pitch)) <= CAM_HALF_V


def view_floor_mask(xy_base: np.ndarray, head_yaw: float, pitch: float, cam_z: float = CAM_Z) -> np.ndarray:
    """Which base-frame floor points (z = 0) the head camera sees (vectorised in_view at the base's origin)."""
    cx, cy = CAM_FWD * math.cos(head_yaw), CAM_FWD * math.sin(head_yaw)
    dx, dy = xy_base[:, 0] - cx, xy_base[:, 1] - cy
    c, s = math.cos(head_yaw), math.sin(head_yaw)
    f, sd = dx * c + dy * s, -dx * s + dy * c
    h = np.hypot(f, sd)
    el = np.arctan2(cam_z, h)
    return (f > 0.05) & (np.abs(np.arctan2(sd, f)) <= CAM_HALF_H) & (np.abs(el - cam_down(pitch)) <= CAM_HALF_V)


# --- the head's motion ------------------------------------------------------------------------------------------------
@dataclass
class Axis:
    """One head axis on a receding-horizon minimum-jerk path: each new target (beyond REPLAN_TOL) re-plans a quintic
    from the current position / speed / acceleration to rest at the target, in the least time that keeps the
    min-jerk peaks (1.875 h/T, 5.77 h/T^2) inside `vel` / `acc`; the result is clipped to them as a last guard."""
    lo: float
    hi: float
    vel: float = HEAD_VEL
    acc: float = HEAD_ACC
    p: float = 0.0
    v: float = 0.0
    a: float = 0.0
    _goal: Optional[float] = None
    _c: Tuple[float, ...] = ()
    _T: float = 0.0
    _t: float = 0.0
    v_sent: float = 0.0  # the last step's speed as sent (p - p_prev) / dt

    def plan(self, target: float) -> None:
        h = target - self.p
        T = max(T_MIN, 1.875 * abs(h) / self.vel, math.sqrt(5.77 * abs(h) / self.acc)) + abs(self.v) / self.acc
        p0, v0, a0 = self.p, self.v, self.a
        self._c = (p0, v0, a0 / 2.0, (20 * h - 12 * v0 * T - 3 * a0 * T * T) / (2 * T ** 3),
                   (-30 * h + 16 * v0 * T + 3 * a0 * T * T) / (2 * T ** 4), (12 * h - 6 * v0 * T - a0 * T * T) / (2 * T ** 5))
        self._goal, self._T, self._t = target, T, 0.0

    def time_to(self, target: float) -> float:
        h = abs(target - self.p)
        return 0.0 if h < 1e-3 and abs(self.v) < 1e-3 else \
            max(T_MIN, 1.875 * h / self.vel, math.sqrt(5.77 * h / self.acc)) + abs(self.v) / self.acc

    def step(self, target: float, dt: float) -> float:
        target = max(self.lo, min(self.hi, target))
        if self._goal is None or abs(target - self._goal) > REPLAN_TOL:
            self.plan(target)
        self._t = min(self._t + dt, self._T)
        t = self._t
        c = self._c
        p = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))))
        v = c[1] + t * (2 * c[2] + t * (3 * c[3] + t * (4 * c[4] + t * 5 * c[5])))
        a = 2 * c[2] + t * (6 * c[3] + t * (12 * c[4] + t * 20 * c[5]))
        if t >= self._T:
            p, v, a = self._goal, 0.0, 0.0
        # the last guard, on the step actually sent: its speed within vel, its change within acc (a re-plan toward a
        # moving target can ask for more than the planned min-jerk peaks)
        v_step = (p - self.p) / dt
        v_step = max(self.v_sent - self.acc * dt, min(self.v_sent + self.acc * dt, v_step))
        v_step = max(-self.vel, min(self.vel, v_step))
        if abs(self.p + v_step * dt - p) > 1e-9:
            p = self.p + v_step * dt
            v, a = v_step, (v_step - self.v_sent) / dt
            self._goal = None  # re-plan from here next tick
        self.v_sent = v_step
        self.p, self.v, self.a = p, v, a
        return p


class HeadMotion:
    """Yaw and pitch (rad, relative to the base; pitch + down) on their own Axis each."""

    def __init__(self, yaw: float = 0.0, pitch: float = PITCH_FLOOR, vel: float = HEAD_VEL, acc: float = HEAD_ACC):
        self.yaw = Axis(-HEAD_YAW_MAX, HEAD_YAW_MAX, vel, acc, p=yaw)
        self.pitch = Axis(PITCH_UP, PITCH_FLOOR + 0.05, vel, acc, p=pitch)

    def reset(self, yaw: float, pitch: float) -> None:
        for ax, q in ((self.yaw, yaw), (self.pitch, pitch)):
            ax.p, ax.v, ax.a, ax._goal, ax.v_sent = q, 0.0, 0.0, None, 0.0

    def step(self, yaw: float, pitch: float, dt: float) -> Tuple[float, float]:
        return self.yaw.step(yaw, dt), self.pitch.step(pitch, dt)

    def time_to(self, yaw: float, pitch: float) -> float:
        return max(self.yaw.time_to(yaw), self.pitch.time_to(pitch))

    def at(self, yaw: float, pitch: float, tol: float = UP_YAW_TOL) -> bool:
        return abs(self.yaw.p - yaw) <= tol and abs(self.pitch.p - pitch) <= tol and abs(self.pitch.v) < 0.1


# --- the floor's freshness --------------------------------------------------------------------------------------------
class FloorFresh:
    """When each floor cell (odometry frame, CELL) was last in a depth frame, within the floor watch's region."""

    def __init__(self, cell: float = CELL, blind: float = BLIND, fresh_s: float = FRESH_S):
        self.cell, self.blind, self.fresh_s = cell, blind, fresh_s
        self.seen: Dict[Tuple[int, int], float] = {}
        self._pruned = -math.inf
        xs = np.arange(cell / 4, FLOOR_REACH, cell / 2)  # (half-cell samples: every odom cell the region touches)
        ys = np.arange(-FLOOR_SIDE + cell / 4, FLOOR_SIDE, cell / 2)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.region = np.c_[X.ravel(), Y.ravel()]  # base-frame cell centres of the floor watch's region (twin marks)
        self.rows = np.arange(blind, FLOOR_REACH - cell / 2 + 1e-9, cell)
        self.lat = np.arange(-STRIP_HALF, STRIP_HALF + 1e-9, cell)
        self.last_mark = -math.inf
        # nav-lowbox (seen_sweep.py): cells the floor watch's own levelled frame showed as floor with nothing in the band
        # in or next to them (`clear`), and cells it saw something in the band in (`occ`), odometry frame, stamped
        self.clear: Dict[Tuple[int, int], float] = {}
        self.occ: Dict[Tuple[int, int], float] = {}
        # ... and when each cell was in the last two frames the floor watch itself folded into its memory (a thing seen
        # in two frames is confirmed there, floor_watch._confirm): (last, the one before)
        self.fw_seen: Dict[Tuple[int, int], Tuple[float, float]] = {}
        self._pruned_clear = -math.inf

    def _mark_odom(self, t: float, xy: np.ndarray) -> None:
        if not len(xy):
            return
        ij = np.unique(np.floor(xy / self.cell).astype(np.int64), axis=0)
        s = self.seen
        for i, j in ij.tolist():
            s[(i, j)] = t
        self.last_mark = t
        if t - self._pruned > 2.0:
            self.seen = {k: v for k, v in s.items() if t - v <= 2 * self.fresh_s}
            self._pruned = t

    @staticmethod
    def _to_odom(xy: np.ndarray, pose: Pose) -> np.ndarray:
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return xy @ np.array([[c, s], [-s, c]]) + (pose[0], pose[1])

    def mark_points(self, t: float, pose: Pose, pts: np.ndarray) -> int:
        """A depth frame's floor-frame points (base_link x, y, height): every one in the floor watch's region and
        under its band's top (the floor, or a low thing on it) marks its cell seen. -> cells marked."""
        p = np.asarray(pts, float)
        if not len(p):
            return 0
        keep = (p[:, 0] > 0.0) & (p[:, 0] < FLOOR_REACH) & (np.abs(p[:, 1]) < FLOOR_SIDE) & (p[:, 2] < FLOOR_BAND[1])
        xy = p[keep, :2]
        self._mark_odom(t, self._to_odom(xy, pose))
        return len(xy)

    def mark_clear(self, t: float, pose: Pose, view, obs: Optional[np.ndarray] = None) -> None:
        """nav-lowbox: one trusted floor watch frame (floor_watch.FloorView, base frame at odom `pose`): its floor
        cells with nothing in the band in or next to them are seen clear; the cells of its points in the band are seen
        occupied (`obs`: the frame's obstacle points; None: the view's own)."""
        fxy = getattr(view, "floor_xy", None)
        o = getattr(view, "obs", None) if obs is None else obs
        seen = self.fw_seen
        if o is not None and len(o):
            ok = np.unique(np.floor(self._to_odom(np.asarray(o, float)[:, :2], pose) / self.cell).astype(np.int64), axis=0)
            near = {(int(i) + di, int(j) + dj) for i, j in ok for di in (-1, 0, 1) for dj in (-1, 0, 1)}
            for i, j in ok.tolist():
                self.occ[(i, j)] = t
                prev = seen.get((i, j))
                seen[(i, j)] = (t, prev[0] if prev is not None and prev[0] < t else (prev[1] if prev else -math.inf))
        else:
            near = set()
        if fxy is not None and len(fxy):
            fk = np.unique(np.floor(self._to_odom(np.asarray(fxy, float)[:, :2], pose) / self.cell).astype(np.int64), axis=0)
            for i, j in fk.tolist():
                if (i, j) not in near:
                    self.clear[(i, j)] = t
                prev = seen.get((i, j))
                seen[(i, j)] = (t, prev[0] if prev is not None and prev[0] < t else (prev[1] if prev else -math.inf))
        if t - self._pruned_clear > 5.0:
            from roplay.runtime.navigation.seen_sweep import SEEN_CLEAR_S

            self.clear = {k: v for k, v in self.clear.items() if t - v <= SEEN_CLEAR_S}
            from roplay.runtime.navigation.seen_sweep import OCC_KEEP_S

            self.occ = {k: v for k, v in self.occ.items() if t - v <= OCC_KEEP_S}
            self.fw_seen = {k: v for k, v in self.fw_seen.items() if t - v[0] <= self.fresh_s}
            self._pruned_clear = t

    def mark_view(self, t: float, pose: Pose, head_yaw: float, pitch: float, cam_z: float = CAM_Z) -> None:
        """The twin's: the region's cells inside the camera's floor footprint (no occlusion: a low box hides the floor
        behind it, which is further than the box)."""
        xy = self.region[view_floor_mask(self.region, head_yaw, pitch, cam_z)]
        self._mark_odom(t, self._to_odom(xy, pose))

    def corridor(self, t: float, pose: Pose, curv: float = 0.0) -> float:
        """How far ahead of base_link (m along the way) the strip the footprint sweeps is fresh without a gap, from
        BLIND (0: even the first row is stale -- nothing fresh). The way is the arc of curvature `curv` (1/m, + left:
        w / v) the base drives now, so a turn checks the floor it is turning onto, not the floor straight ahead.
        A cell of the arc's strip that lies, from where the base is now, nearer than BLIND or wider than FLOOR_SIDE is
        excused: the floor watch can't see it from here either (its blind zone, beyond its region: the LiDAR's)."""
        k = max(-CURV_MAX, min(CURV_MAX, curv))
        reach = self.blind
        c0, s0 = math.cos(pose[2]), math.sin(pose[2])
        for x in self.rows:
            if abs(k) < 1e-3:
                bx, by, hh = x, 0.0, 0.0
            else:  # the arc for ARC_S (the turn rate now says little about the path further on: twin 12-18, a
                #    follow's swinging turn rate made the arc sweep out of the checked strip in half a second), then
                #    straight on along its tangent
                a = min(x, ARC_S)
                hh = k * a
                bx, by = math.sin(hh) / k + (x - a) * math.cos(hh), (1.0 - math.cos(hh)) / k + (x - a) * math.sin(hh)
            nbx, nby = -math.sin(hh), math.cos(hh)  # the arc's normal there, base frame
            ok = n = 0
            for y in self.lat:
                px, py = bx + nbx * y, by + nby * y  # base frame
                if px < self.blind or abs(py) > FLOOR_SIDE - self.cell:  # (a cell the region only grazes)
                    continue
                n += 1
                wx, wy = pose[0] + c0 * px - s0 * py, pose[1] + s0 * px + c0 * py
                ts = self.seen.get((int(math.floor(wx / self.cell)), int(math.floor(wy / self.cell))))
                ok += ts is not None and t - ts <= self.fresh_s
            if ok < ROW_FRAC * n:
                return reach if x > self.blind + 1e-9 else 0.0
            reach = x + self.cell / 2
        return reach


def need_reach(v: float) -> float:
    """m ahead of base_link that must be fresh to drive at v: the footprint's front, the watch's stopping distance,
    the frame lag's travel."""
    return FOOTPRINT[0] + stopping_distance(v) + v * FRAME_LAG


def cap_for(reach: float, vmax: float) -> float:
    """The fastest speed (0.01 m/s steps, <= vmax) whose need_reach fits in `reach`; STALE_V when none does."""
    v = vmax
    while v > STALE_V:
        if need_reach(v) <= reach:
            return v
        v = round(v - 0.01, 2)
    return min(vmax, STALE_V)


# --- the scheduler ----------------------------------------------------------------------------------------------------
@dataclass
class GazeIn:
    pose: Pose  # odometry (the frame FloorFresh and the person are in)
    v: float  # m/s forward, now (measured or last sent)
    v_want: float = 0.0  # m/s the controller asks for (before the caps): > 0 = about to move
    w: float = 0.0  # rad/s
    person: Optional[Tuple[float, float]] = None  # odom xy of the followed person (the track's estimate)
    person_v: Optional[Tuple[float, float]] = None  # m/s, odom: the track's speed (the aim leads them)
    ahead: Optional[float] = None  # rad, relative to the base: the bearing the path takes TURN_LEAD_S ahead
    low: Optional[np.ndarray] = None  # base-frame xy of low LiDAR points (LOW_BAND)
    vmax: float = 0.3  # m/s: the ceiling the base may reach (the budget's speed when the cap isn't applied)
    capped: bool = True  # the driver applies speed_cap (velocity mode); False: plan for vmax (normal_navi)
    floor_pose: Optional[Pose] = None  # the pose the floor's freshness is judged at (None: `pose`; gaze-live: the
    #                                    pretended cruise's, the base itself standing still)


@dataclass
class GazeOut:
    yaw: float
    pitch: float
    mode: str
    target: Tuple[float, float]
    reach: float
    room_s: float
    why: str = ""
    since_floor: float = math.inf  # s since the last floor look's dwell (the periodic urgency)
    near_low: bool = False  # something low flagged near the way (the shorter period)
    lead_s: float = 0.0  # s a floor look needs from here (the must-look rule's margin)


@dataclass
class GazeStats:
    floor_looks: int = 0
    turn_looks: int = 0
    forced: int = 0  # floor looks started by the must-look rule (not the periodic one)
    stale_ticks: int = 0  # ticks the speed cap was STALE_V while moving
    floor_ticks: int = 0  # ticks in a floor look
    deepened: int = 0  # floor looks that had to go on down to the drive pitch
    sweep_looks: int = 0  # nav-lowbox: glances at floor a turn would sweep unseen
    ticks: int = 0
    by_mode: Dict[str, int] = field(default_factory=dict)


class GazeScheduler:
    """Pure, stepped at the drive tick: GazeIn -> GazeOut (the head's commanded yaw / pitch, already smoothed)."""

    def __init__(self, floor: Optional[FloorFresh] = None, yaw: float = 0.0, pitch: float = PITCH_FLOOR,
                 cam_z: float = CAM_Z, period_s: float = PERIOD_S, policy: str = INTENT):
        self.policy = policy
        self.quick = quick_start()  # (ROPLAY_GAZE_QUICK_START=1: option (b), the quick start glance)
        self.cam = UPRIGHT  # GazeHead sets the robot's real one (cam_from_joints)
        self.flags: List[Tuple[float, float, float]] = []  # (t, odom x, y) of low flags already glanced at
        self._away_since: Optional[float] = None
        self.last_flag = -math.inf
        self.last_turn = -math.inf
        self._hold_t: Optional[float] = None  # a start held for its floor look since
        self.floor = floor or FloorFresh()
        self.head = HeadMotion(yaw, pitch)
        self.cam_z, self.period_s = cam_z, period_s
        self.mode = UP
        self.since = -math.inf  # the current mode's start
        self.dwell_from: Optional[float] = None
        self.last_floor = -math.inf  # last time a floor look finished its dwell
        self.floor_yaw = 0.0
        self.stats = GazeStats()
        self.last: Optional[GazeOut] = None
        self.curv = 0.0  # 1/m: the arc the base drives (w / v), the corridor's
        self._t = 0.0
        self.deep = False  # this floor look goes to the drive pitch straight ahead
        self.deep_next = True  # the next one does (the first look; after a look that came up short)
        self.floor_pitch = PITCH_FLOOR
        # nav-lowbox: a turn's glance at floor it would sweep unseen (seen_sweep.py; `request_sweep`)
        self.sweep_req: Optional[Tuple[float, float, float]] = None  # (t, yaw, pitch)
        self.sweep_look = False
        self.sweep_target: Tuple[float, float] = (0.0, PITCH_FLOOR)
        self._pitch_hi = self.head.pitch.hi

    def request_sweep(self, t: float, yaw: float, pitch: float) -> None:
        """nav-lowbox: the driver needs the floor at head (yaw, pitch) in a frame before a turn (renewed every tick
        while it waits; the look ends DWELL_S after the requests stop, or after SWEEP_LOOK_MAX_S)."""
        self.sweep_req = (t, float(yaw), float(pitch))

    # the targets
    def _ahead(self, g: GazeIn) -> float:
        if g.ahead is not None:
            a = g.ahead
        else:
            a = g.w * TURN_LEAD_S
        return max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, a))

    def _up_target(self, g: GazeIn) -> Tuple[float, float]:
        if g.person is not None:
            px, py = g.person
            if g.person_v is not None:  # lead them: where they'll be when the head gets there
                sp = math.hypot(*g.person_v)
                k = AIM_LEAD_S * min(1.0, 1.5 / sp) if sp > 1e-6 else 0.0
                px, py = px + g.person_v[0] * k, py + g.person_v[1] * k
            dx, dy = px - g.pose[0], py - g.pose[1]
            yaw = wrap(math.atan2(dy, dx) - g.pose[2])
            return max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw)), person_pitch(math.hypot(dx, dy), self.cam_z, self.cam)
        return 0.7 * self._ahead(g), PITCH_AHEAD

    def _lean(self, up: Tuple[float, float], ahead: float) -> float:
        return ahead + max(-FLOOR_YAW_OFF, min(FLOOR_YAW_OFF, up[0] - ahead))

    def _floor_target(self, g: GazeIn, reach: float, v: float, up: Tuple[float, float], ahead: float) -> Tuple[float, float]:
        """Where a floor look goes: only as far down as the corridor's first stale row needs (the rows nearer are fresh
        from earlier looks, the floor watch remembers them) less what the base covers while the head gets there, and
        leaning toward the person; the drive pitch straight ahead when nothing is fresh or a look came up short."""
        if self.deep_next or reach <= self.floor.blind + 1e-9:
            return ahead, PITCH_FLOOR
        lead = self.head.time_to(self._lean(up, ahead), PITCH_FLOOR) + DWELL_S
        near = reach - v * lead - 0.10  # (0.1 m: the camera model's error; a short look deepens by itself)
        if near <= self.floor.blind + 0.05:
            return ahead, PITCH_FLOOR
        p = max(up[1], min(PITCH_FLOOR, pitch_for_near(near, self.cam_z, self.cam)))
        return self._lean(up, ahead), p

    def room_s(self, t: float, g: GazeIn, reach: float) -> float:
        """Seconds until the fresh corridor no longer holds the stopping zone at the planning speed."""
        v = max(g.v, g.v_want if g.capped else g.vmax, MOVING_V)
        if not g.capped:
            v = max(v, g.vmax)
        return (reach - need_reach(v)) / v

    def speed_cap(self, t: float, pose: Pose, vmax: float, curv: Optional[float] = None,
                  v_now: Optional[float] = None) -> float:
        """The fastest speed the floor's freshness allows now. Intent policy, starting from still (`v_now` under
        MOVING_V) onto floor not checked: 0 -- the start waits for its look -- for START_WAIT_MAX at most, then
        STALE_V. Moving onto floor gone stale: STALE_V (slow, never parked)."""
        reach = self.floor.corridor(t, pose, self.curv if curv is None else curv)
        cap = cap_for(reach, vmax)
        if self.policy != INTENT or v_now is None or v_now >= MOVING_V or cap > STALE_V + 1e-9:
            self._hold_t = None
            return cap
        self._hold_t = t if self._hold_t is None else self._hold_t
        return 0.0 if t - self._hold_t < (QUICK_WAIT_MAX if self.quick else START_WAIT_MAX) else cap

    def _near_low(self, g: GazeIn) -> bool:
        if g.low is None or not len(g.low):
            return False
        p = np.asarray(g.low, float)
        near = (p[:, 0] > 0.0) & (p[:, 0] < FOOTPRINT[0] + NEAR_FLAG_M) & (np.abs(p[:, 1]) < STRIP_HALF + 0.3)
        if g.person is not None and near.any():  # the person's own legs are not "something low on the floor"
            c, s = math.cos(g.pose[2]), math.sin(g.pose[2])
            dx, dy = g.person[0] - g.pose[0], g.person[1] - g.pose[1]
            bx, by = c * dx + s * dy, -s * dx + c * dy
            near &= np.hypot(p[:, 0] - bx, p[:, 1] - by) > PERSON_CLEAR
        return bool(near.any())

    def _about_to_move(self, g: GazeIn) -> bool:
        """Intent: the person walks away and will soon be past the follow's resume gap -- the start look goes now."""
        if g.person is None or g.person_v is None:
            return False
        from roplay.runtime.navigation.base_limits import PED_RESUME

        dx, dy = g.person[0] - g.pose[0], g.person[1] - g.pose[1]
        gap = math.hypot(dx, dy)
        away = (dx * g.person_v[0] + dy * g.person_v[1]) / max(gap, 1e-6)
        if away > ANTICIPATE_V and gap > PED_RESUME - ANTICIPATE_GAP:
            self._away_since = self._t if self._away_since is None else self._away_since
            return self._t - self._away_since >= ANTICIPATE_S
        self._away_since = None
        return False

    def _flag_bearing(self, g: GazeIn) -> Optional[float]:
        """The bearing (base frame) of the nearest low flag near the way that isn't the person (None: none)."""
        if not self._near_low(g):
            return None
        p = np.asarray(g.low, float)
        k = int(np.argmin(np.hypot(p[:, 0], p[:, 1])))
        c, s = math.cos(g.pose[2]), math.sin(g.pose[2])
        wx, wy = g.pose[0] + c * p[k, 0] - s * p[k, 1], g.pose[1] + s * p[k, 0] + c * p[k, 1]
        self.flags = [f for f in self.flags if self._t - f[0] <= FLAG_MEMORY_S]
        if any(math.hypot(wx - f[1], wy - f[2]) <= FLAG_SAME_M for f in self.flags):
            return None  # already glanced at: the floor watch remembers it, the stop is the watch's
        self.flags.append((self._t, wx, wy))
        return math.atan2(p[k, 1], p[k, 0])

    def step(self, t: float, dt: float, g: GazeIn) -> GazeOut:
        st = self.stats
        st.ticks += 1
        self._t = t
        antic = self.policy == INTENT and g.v <= MOVING_V and g.v_want <= MOVING_V and self._about_to_move(g)
        intend = g.v_want > MOVING_V or antic
        moving = g.v > MOVING_V or intend
        self.curv = g.w / max(g.v, 0.15) if moving else 0.0
        reach = self.floor.corridor(t, g.floor_pose or g.pose, self.curv)
        room = self.room_s(t, g, reach) if moving else math.inf
        up = self._up_target(g)
        ahead = self._ahead(g)
        v_plan = g.vmax if not g.capped else max(g.v, g.v_want, MOVING_V)
        floor_t = self._floor_target(g, reach, v_plan, up, ahead)
        why = ""
        # nav-lowbox (seen_sweep.py): a turn waits for floor its footprint would sweep that no frame has shown -- the
        # head goes straight there (the driver renews the request every tick it still needs the look)
        req = self.sweep_req if self.sweep_req is not None and t - self.sweep_req[0] <= SWEEP_REQ_KEEP_S else None
        if req is not None and not (self.mode == FLOOR and self.sweep_look):
            if self.mode != FLOOR:
                st.floor_looks += 1
            st.sweep_looks += 1
            self.mode, self.since, self.dwell_from, self.sweep_look = FLOOR, t, None, True
            from roplay.runtime.navigation.seen_sweep import SWEEP_PITCH_MAX

            self.head.pitch.hi = max(self._pitch_hi, SWEEP_PITCH_MAX)  # (down to the joint's limit for this look only)
        if self.mode == FLOOR and self.sweep_look:
            if req is not None:
                self.sweep_target = (req[1], req[2])
            target = self.sweep_target
            arrived = abs(self.head.pitch.p - target[1]) <= 0.03 and abs(self.head.pitch.v) < 0.1 and \
                abs(self.head.yaw.p - target[0]) <= 0.05
            if arrived and self.dwell_from is None:
                self.dwell_from = t
            over = (self.dwell_from is not None and t - self.dwell_from > SWEEP_LOOK_MAX_S) or \
                t - self.since > SWEEP_TRAVEL_MAX_S
            # back up the moment the driver stops asking (its turn has the frames it needed, or it gave up): no dwell
            # of our own -- the frames, not the clock, say when the look is done (bench 12-18: a fixed dwell after
            # arrival kept the head down ~6x as long as the turn waited)
            if req is None or over:
                self.last_floor = t
                self.mode, self.since, self.dwell_from, self.sweep_look = UP, t, None, False
                self.sweep_req = None
                self.head.pitch.hi = self._pitch_hi
            why = "sweep"
        elif self.mode == FLOOR:
            if self.deep:
                target = (ahead, PITCH_FLOOR)
            else:  # the pitch planned at the look's start; the yaw keeps leaning toward the person
                target = (self._lean(up, ahead), self.floor_pitch)
            # there once the pitch is (the yaw keeps following the person: it may never "arrive")
            arrived = abs(self.head.pitch.p - target[1]) <= 0.03 and abs(self.head.pitch.v) < 0.1 and \
                abs(self.head.yaw.p - target[0]) <= FLOOR_YAW_OFF
            if arrived and self.dwell_from is None:
                self.dwell_from = t
            done = self.dwell_from is not None and t - self.dwell_from >= DWELL_S
            # done when the check covers the next COMMIT_S of motion (or all the floor watch can see): one look
            # commits the base for seconds, not for the next tick (twin 12-18: looks ended at need + 0.2 m and the
            # next came 1.3 s later)
            good = reach >= min(FLOOR_REACH - 0.1, need_reach(v_plan) + v_plan * COMMIT_S)
            if done and (good or not moving):
                self.last_floor = t
                self.mode, self.since, self.dwell_from = UP, t, None
            elif done and not self.deep and t - self.dwell_from >= DWELL_S + DEEPEN_S:
                self.deep, self.dwell_from = True, None  # not enough from here: down to the drive pitch, straight
                st.deepened += 1
            elif t - self.since > FLOOR_MAX_S:
                self.mode, self.since, self.dwell_from = UP, t, None
                self.deep_next = True  # (the next look goes straight down)
            why = "dwell" if self.dwell_from is not None else "to floor"
        if self.mode in (UP, FREE):
            if not moving:
                self.mode = FREE
                target = up
            else:
                was_free = self.mode == FREE
                if was_free:
                    self.mode, self.since = UP, t
                lead = self.head.time_to(*floor_t) + DWELL_S + MARGIN_S
                if self.policy == INTENT:
                    # looks only at decision points: a start onto floor not checked, the checked floor about to run
                    # out under the motion, a turn the path makes ahead, a low thing flagged near the way
                    if g.v <= MOVING_V:
                        must = reach < need_reach(max(START_V, min(g.v_want, g.vmax))) + 0.1
                    else:
                        must = room <= lead + EARLY_S
                    # (a flag only while the base really moves or wants to: not on an anticipation)
                    flag = self._flag_bearing(g) if t - self.last_flag >= FLAG_REFRACT_S and not antic else None
                    due = flag is not None
                    if due:
                        self.last_flag = t
                    turn = g.ahead is not None and abs(ahead) >= TURN_LOOK and t - self.last_turn >= TURN_REFRACT_S
                    if turn:
                        self.last_turn = t
                else:
                    period = NEAR_PERIOD_S if self._near_low(g) else self.period_s
                    must = room <= lead
                    due = t - self.last_floor >= period or t - self.last_floor >= FRESH_S - lead
                    # a turn the path makes ahead (not the follow's own turning toward the person: its floor goes
                    # stale along the new heading by itself, and the must rule looks then)
                    turn = g.ahead is not None and abs(ahead) >= TURN_LOOK and t - self.last_floor >= 0.8
                rested = was_free or must or t - self.since >= UP_MIN_S  # (the speed cap covers this half second)
                if (must or due or turn) and rested:
                    self.mode, self.since, self.dwell_from = FLOOR, t, None
                    self.deep, self.deep_next = self.deep_next or turn, False
                    self.floor_pitch = floor_t[1]
                    st.floor_looks += 1
                    st.forced += must and not due
                    st.turn_looks += turn and not (must or due)
                    why = ("antic" if antic else "must") if must else \
                        ("flag" if self.policy == INTENT else "period") if due else "turn"
                    target = floor_t
                else:
                    target = up
        elif not self.sweep_look:
            target = (ahead, PITCH_FLOOR)
        if moving and cap_for(reach, g.vmax) <= STALE_V + 1e-9:
            st.stale_ticks += 1
        yaw, pitch = self.head.step(target[0], target[1], dt)
        st.by_mode[self.mode] = st.by_mode.get(self.mode, 0) + 1
        lead = self.head.time_to(*floor_t) + DWELL_S + MARGIN_S
        if self.mode == FLOOR:
            st.floor_ticks += 1
        self.last = GazeOut(yaw, pitch, self.mode, target, reach, room, why, t - self.last_floor, self._near_low(g), lead)
        return self.last


# --- on the robot -------------------------------------------------------------------------------------------------------
HEAD_JOINTS = ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")  # yaw, roll, pitch: the servo's order
HEAD_HOLD_S = 1.0  # s the gate's head record says the head is ours past the last tick
ENROL_LOOK_S = 2.0  # s at most for the look up before follow enrols
LOOK_MAX_S = 3.0  # s at most for find's head look (look_at)
LOOK_SETTLE_S = 0.2  # s held still after it for a frame from the still head (15 Hz depth: 3 frames)
FIND_HEAD_ENV = "ROPLAY_FIND_HEAD"  # "1": find turns the head through the gaze head owner (more than one look a place)


def find_head_on(env=None) -> bool:
    return (os.environ if env is None else env).get(FIND_HEAD_ENV, "") == "1"


def gate_refuses(gate, guard=None) -> Optional[str]:
    """Why the head may not move this tick (None: it may): a latched contact trip, the gate STOP / PAUSE, no dead-man,
    another process moving the head. (The fake vendor's gate has no check / head record: its state() is read.)"""
    try:
        if guard is not None:
            guard.before_command()
        if hasattr(gate, "check"):
            gate.check()
        elif callable(getattr(gate, "state", None)) and gate.state():
            return f"the gate is closed: {gate.state()}"
        gate.require_deadman()
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    busy = getattr(gate, "head_busy", None)
    other = busy() if callable(busy) else None
    return None if other is None else f"the head is busy ({other})"


def head_record(gate, who: Optional[str]) -> None:
    """The gate's cross-process head record: ours for HEAD_HOLD_S past now (`who`), or cleared (None)."""
    if who is None:
        f = getattr(gate, "head_still", None)
        if callable(f):
            f()
        return
    f = getattr(gate, "head_moving", None)
    if callable(f):
        f(who, time.time() + HEAD_HOLD_S)


class FakeHeadIO:
    """The fake vendor's head (rehearsals, tests): a servo that is where it was last sent."""

    def __init__(self, yaw: float = 0.0, pitch: float = PITCH_FLOOR):
        self.q = [yaw, 0.0, pitch]
        self.sent: List[Tuple[float, float, float]] = []

    def send(self, yaw: float, roll: float, pitch: float, dt: float) -> int:
        self.q = [yaw, roll, pitch]
        self.sent.append((yaw, roll, pitch))
        return 0

    def read(self) -> List[float]:
        return list(self.q)


class GazeHead:
    """The scheduler on the robot: a thread at the drive tick while the driver has a job (driver.mode), the head's yaw
    and pitch through the vendor's head servo stream (`send(yaw, roll, pitch, dt)` -> rc), every tick the checks
    follow_head.RobotHead passes (a latched contact trip, the gate STOP / PAUSE, the dead-man, another process's head
    move: it yields). `read()` -> (yaw, roll, pitch) now. The floor cells come from the floor watch's own frames
    (driver.guard.floor.source). `speed_cap(vx)` is the driver's hook (real_nav: `driver.speed_cap`).
    Idle (no job) it sends nothing and clears the gate's head record: the social glance owns the head again."""

    def __init__(self, driver, send: Callable[..., object], read: Callable[[], Sequence[float]], gate, guard=None,
                 dt: Optional[float] = None, say_log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic):
        from roplay.runtime.navigation.real_nav import TWIST_DT

        self.d, self.send, self.read, self.gate, self.guard = driver, send, read, gate, guard
        self.dt, self.say_log, self.clock = float(dt or TWIST_DT), say_log, clock
        self.sched: Optional[GazeScheduler] = None
        self.fresh = FloorFresh()
        self.roll = 0.0
        self.sent = 0
        self.skipped: Dict[str, int] = {}
        self.call_ms: List[float] = []
        self.log: List[Dict] = []  # (t, mode, yaw, pitch, reach): the last ones, for the stages' summaries
        self._last_stamp = -math.inf
        self._prev: Optional[Tuple[float, Pose]] = None
        self._w = 0.0
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self.active = False
        self.lock = threading.Lock()
        self.pretend_v = 0.0  # m/s: gaze-live -- the floor's clock runs as if the base cruised along its heading
        self.twin_floor = False  # no floor watch (the fake): floor cells from the twin camera model at the head's pose
        self._virt = 0.0  # m the pretended cruise has gone
        self.floor_pose: Optional[Pose] = None  # where the floor was last judged (gaze-live: the shadow cruise)
        self._last_now: Optional[float] = None
        self.extra: Callable[[], Dict] = lambda: {}  # more per-tick log fields (the stage: person seen / source)
        self.joints: Optional[Callable[[], Dict[str, float]]] = None  # all joints (the camera model from the FK)
        self.cam: CamModel = UPRIGHT
        self.look_sent = 0  # head steps sent by the look up before enrol

    # the driver's hook
    def speed_cap(self, vx: float) -> float:
        s = self.sched
        p = self._pose()
        if s is None or p is None:
            return vx
        return min(vx, s.speed_cap(self.clock(), p, self.d.lim.vx, v_now=float(getattr(self.d, "v_now", 0.0))))

    def _pose(self) -> Optional[Pose]:
        try:
            return self.d._follow_pose()
        except Exception:  # noqa: BLE001
            return None

    def _skip(self, why: str) -> None:
        if why not in self.skipped:
            self.say_log(f"[gaze] head not moved: {why}")
        self.skipped[why] = self.skipped.get(why, 0) + 1

    def _checks(self) -> bool:
        why = gate_refuses(self.gate, self.guard)
        if why is not None:  # (never raised into the drive: its own stops handle the base)
            self._skip(why)
            return False
        return True

    def _begin(self) -> None:
        q = [float(x) for x in self.read()]
        self.roll = q[1]
        if self.sched is None:
            self.sched = GazeScheduler(self.fresh, yaw=q[0], pitch=q[2], policy=policy())
        else:
            self.sched.head.reset(q[0], q[2])
        if self.joints is not None and self.cam is UPRIGHT:  # the camera as the robot stands (crouch / upright)
            try:
                cm = cam_from_joints(self.joints())
            except Exception:  # noqa: BLE001
                cm = None
            if cm is not None:
                self.cam = cm
                self.say_log(f"[gaze] head camera {cm.z:.2f} m up, {cm.pitch0:.3f} rad down at pitch 0")
            else:
                self.say_log("[gaze] no camera model from the joints: framing with the upright one")
        self.sched.cam = self.cam
        self.active = True

    def _end(self) -> None:
        if self.active:
            head_record(self.gate, None)
        self.active = False

    def _feed_floor(self, now: float, pose: Pose) -> None:
        fl = getattr(getattr(self.d, "guard", None), "floor", None)
        if fl is None:
            if self.twin_floor and self.sched is not None:
                self.fresh.mark_view(now, pose, self.sched.head.yaw.p, self.sched.head.pitch.p)
            return
        try:
            got = fl.source()
        except Exception:  # noqa: BLE001 -- a missing frame
            return
        if got is None or got[0] <= self._last_stamp or now - got[0] > 0.5:
            return
        self._last_stamp = got[0]
        self.fresh.mark_points(now, pose, got[1])

    def _inputs(self, pose: Pose) -> GazeIn:
        d = self.d
        person = person_v = None
        src = getattr(d, "person", None)
        tr = getattr(getattr(src, "tracker", None), "track", None)
        if getattr(d, "job_kind", None) == "follow" and tr is not None:
            person = tr.predict(self.clock() - getattr(d, "job_t0", 0.0)) if hasattr(tr, "predict") else (tr.x, tr.y)
            if hasattr(tr, "vx"):
                person_v = (float(tr.vx), float(tr.vy))
        ahead = None
        path, mp = getattr(d, "path_now", None), None
        if path:
            try:
                mp = d.poses.pose()
            except Exception:  # noqa: BLE001
                mp = None
        if path and mp is not None:
            ahead = path_bearing(path, mp, max(1.0, d.v_now * TURN_LEAD_S + 0.6))
        low = None
        guard = getattr(d, "guard", None)
        if guard is not None and getattr(guard, "last_floor", None) is not None and len(guard.last_floor):
            low = np.asarray(guard.last_floor, float)[:, :2]
        dist = getattr(guard, "last_distance", None) if guard is not None else None
        if dist is not None and dist < NEAR_FLAG_M:  # the LiDAR watch's nearest thing in the strip: look more often
            near = np.array([[FOOTPRINT[0] + dist, 0.0]])
            low = near if low is None else np.vstack([low, near])
        v = float(getattr(d, "v_now", 0.0))
        now = self.clock()
        w = 0.0
        if self._prev is not None and now - self._prev[0] > 1e-3:  # the turn rate from odometry (the corridor's arc)
            w = wrap(pose[2] - self._prev[1][2]) / (now - self._prev[0])
            w = 0.5 * w + 0.5 * self._w
        self._prev, self._w = (now, pose), w
        return GazeIn(pose, v, v_want=getattr(d, "v_want", v), w=w, person=person, person_v=person_v, ahead=ahead, low=low,
                      vmax=d.lim.vx, capped=getattr(d, "mode", None) == "smart")

    def tick(self) -> Optional[GazeOut]:
        now = self.clock()
        pose = self._pose()
        if pose is None:
            return None
        if not self.active:
            self._begin()
        # the head's path advances by the time this tick really took (12-18: a slow vendor call or a starved thread
        # must not slow the head, which would make a floor look late)
        step_dt = self.dt if self._last_now is None else min(0.25, max(1e-3, now - self._last_now))
        fpose = pose
        if self.pretend_v > 0.0 or self._virt > 0.0:  # gaze-live: the floor judged where the pretended drive got to
            if self._last_now is not None:
                self._virt += self.pretend_v * max(0.0, now - self._last_now)
            fpose = (pose[0] + self._virt * math.cos(pose[2]), pose[1] + self._virt * math.sin(pose[2]), pose[2])
        self._last_now = now
        self.floor_pose = fpose
        self._feed_floor(now, fpose)
        gin = self._inputs(pose)
        gin.floor_pose = fpose
        out = self.sched.step(now, step_dt, gin)
        if not self._checks():
            return out
        head_record(self.gate, "nav gaze")
        t0 = time.perf_counter()
        rc = self.send(out.yaw, self.roll, out.pitch, self.dt)
        self.call_ms.append((time.perf_counter() - t0) * 1e3)
        if rc not in (0, None):
            self._skip(f"the vendor refused the head step (returned {rc})")
            return out
        self.sent += 1
        self.log.append({"t": round(now, 4), "mode": out.mode, "yaw": round(out.yaw, 5), "pitch": round(out.pitch, 5),
                         "target": [round(out.target[0], 3), round(out.target[1], 3)], "reach": round(out.reach, 2),
                         "room_s": round(out.room_s, 2) if math.isfinite(out.room_s) else None,
                         "since_floor": round(out.since_floor, 2) if math.isfinite(out.since_floor) else None,
                         "lead_s": round(out.lead_s, 2), "near_low": out.near_low, "why": out.why,
                         "person": None if gin.person is None else [round(gin.person[0], 3), round(gin.person[1], 3)],
                         **self.extra()})
        del self.log[:-2000]
        return out

    def look_for_person(self, sleep: Callable[[float], None] = time.sleep) -> bool:
        """Before follow enrols (base still): the head up to the person pitch at 2 m, straight ahead, and held until
        a new frame can come. False: refused (gate, trip) -- enrol tries at the head's pose as it is."""
        if not self.active:
            self._begin()
        target = (0.0, person_pitch(2.0, cam=self.cam))
        t_end = self.clock() + ENROL_LOOK_S
        while self.clock() < t_end:
            if not self._checks():
                return False
            y, p = self.sched.head.step(*target, self.dt)
            head_record(self.gate, "nav gaze")
            self.send(y, self.roll, p, self.dt)
            self.look_sent += 1
            sleep(self.dt)
            if self.sched.head.yaw.v == 0.0 and self.sched.head.pitch.v == 0.0 and \
                    abs(self.sched.head.pitch.p - target[1]) < 1e-3:
                sleep(0.15)  # a frame from the still head
                return True
        return True

    def look_at(self, yaw: float, pitch: float, sleep: Callable[[float], None] = time.sleep,
                settle_s: float = LOOK_SETTLE_S) -> bool:
        """nav-overnight (find's second look, ROPLAY_FIND_HEAD=1): the base still and no nav job, the head to (yaw,
        pitch) on the same min-jerk path at the maker's envelope, then held settle_s for a still frame. False: refused
        (gate / trip) -- the look is skipped, never faked."""
        if getattr(self.d, "mode", None) is not None:
            return False  # (a nav job owns the head through the scheduler)
        if not self.active:
            self._begin()
        target = (max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw)), max(PITCH_UP, min(PITCH_FLOOR + 0.1, pitch)))
        t_end = self.clock() + LOOK_MAX_S
        while self.clock() < t_end:
            if not self._checks():
                return False
            y, p = self.sched.head.step(*target, self.dt)
            head_record(self.gate, "nav gaze")
            self.send(y, self.roll, p, self.dt)
            self.look_sent += 1
            sleep(self.dt)
            if self.sched.head.at(*target, tol=0.01) and abs(self.sched.head.yaw.v) < 1e-3 and \
                    abs(self.sched.head.pitch.v) < 1e-3:
                sleep(settle_s)
                return True
        return True

    def _run(self) -> None:
        while not self._stop.wait(self.dt):
            try:
                if getattr(self.d, "mode", None) is None:
                    self._end()
                    continue
                self.tick()
            except Exception as e:  # noqa: BLE001 -- the gaze never takes the drive down
                self._skip(f"{type(e).__name__}: {e}")

    def start(self) -> "GazeHead":
        if self._th is None:
            self._th = threading.Thread(target=self._run, name="nav-gaze", daemon=True)
            self._th.start()
        return self

    def close(self) -> None:
        self._stop.set()
        self._end()

    def summary(self) -> Dict:
        c = sorted(self.call_ms)
        st = self.sched.stats if self.sched else GazeStats()
        return {"sent": self.sent, "look_sent": self.look_sent, "cam": [round(self.cam.z, 3), round(self.cam.pitch0, 4)],
                "skipped": self.skipped, "floor_looks": st.floor_looks, "turn_looks": st.turn_looks,
                "floor_ticks": st.floor_ticks, "deepened": st.deepened, "sweep_looks": st.sweep_looks,
                "seen_sweep": dict(getattr(getattr(self.d, "seen_sweep", None), "stats", None) or {}) or None,
                "forced": st.forced, "stale_ticks": st.stale_ticks, "by_mode": st.by_mode,
                "call_ms_p50": round(c[len(c) // 2], 3) if c else None, "call_ms_max": round(c[-1], 3) if c else None}


def path_bearing(path: Sequence[Tuple[float, float]], pose: Pose, lead_m: float) -> Optional[float]:
    """The bearing (rad, relative to the base) of the point `lead_m` along the path past its nearest point to `pose`."""
    if not path:
        return None
    pts = [tuple(p[:2]) for p in path]
    if len(pts) == 1:
        tgt = pts[0]
    else:  # the nearest point on the path (on a segment, not just a vertex), then lead_m further along it
        best, k, cur = math.inf, 0, pts[0]
        for i in range(len(pts) - 1):
            (ax, ay), (bx, by) = pts[i], pts[i + 1]
            L2 = (bx - ax) ** 2 + (by - ay) ** 2
            f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((pose[0] - ax) * (bx - ax) + (pose[1] - ay) * (by - ay)) / L2))
            q = (ax + f * (bx - ax), ay + f * (by - ay))
            d = math.dist(q, pose[:2])
            if d < best - 1e-9:
                best, k, cur = d, i + 1, q
        left, tgt = lead_m, pts[-1]
        for q in pts[k:]:
            dd = math.dist(cur, q)
            if dd >= left:
                f = left / max(dd, 1e-9)
                tgt = (cur[0] + f * (q[0] - cur[0]), cur[1] + f * (q[1] - cur[1]))
                break
            left -= dd
            cur = q
    if math.dist(tgt, pose[:2]) < 0.2:
        return None
    return wrap(math.atan2(tgt[1] - pose[1], tgt[0] - pose[0]) - pose[2])


def gdk_head_io(robot, positions: Callable[[object, Sequence[str]], Sequence[float]]):
    """(send, read) on a GDK Robot handle: the vendor's head servo stream (yaw, roll, pitch) and the head joints."""
    def send(yaw: float, roll: float, pitch: float, dt: float):
        return robot.move_head_joint_servo([yaw, roll, pitch], dt)

    def read() -> Sequence[float]:
        return [float(x) for x in positions(robot, list(HEAD_JOINTS))]
    return send, read


def attach(driver, send, read, gate, guard=None, say_log: Callable[[str], None] = print,
           joints: Optional[Callable[[], Dict[str, float]]] = None) -> Optional[GazeHead]:
    """ROPLAY_NAV_GAZE=1: the gaze thread on a real_nav driver, its speed cap on the driver's velocity loops, the look
    up before follow enrols, LiDAR-alone tracking through a glance. None when off."""
    if not enabled():
        return None
    gh = GazeHead(driver, send, read, gate, guard, say_log=say_log, clock=getattr(driver, "clock", time.monotonic))
    gh.joints = joints  # (the camera model: crouch vs upright)
    fl = getattr(getattr(driver, "guard", None), "floor", None)
    if fl is not None:
        driver.speed_cap = gh.speed_cap  # the speed follows the floor's freshness
        fl.replace_seen = True  # the memory is replaced where a frame saw the floor (head turned / up: floor_watch)
    else:  # no floor watch (no head feed, ROPLAY_NAV_FLOOR=0): the head's pitch hides nothing the drive watches
        say_log("[gaze] no floor watch on this driver: the speed isn't tied to floor looks (the LiDAR watch alone)")
    driver.gaze = gh
    from roplay.runtime.navigation import seen_sweep

    if seen_sweep.attach(driver, gh) is not None:  # nav-lowbox (ROPLAY_NAV_SEEN_SWEEP=1): no turn over unseen floor
        say_log("[gaze] seen sweep on: a turn waits for a glance at floor its corners would sweep unseen")
    wire_person(driver)
    driver.on_close.append(gh.close)
    return gh.start()


def wire_person(driver) -> None:
    """The follow's person source on a driver with a gaze (call again after `driver.person` changes): no follow_head
    yaw hook (one owner of the head), the look up before enrol, LiDAR-alone tracking through a floor look."""
    gh, person = getattr(driver, "gaze", None), getattr(driver, "person", None)
    if gh is None or person is None:
        return
    person.head = None
    person.before_enrol = gh.look_for_person
    tr = getattr(person, "tracker", None)
    if tr is not None and hasattr(tr, "lidar_alone_s"):
        from roplay.runtime.navigation.person_tracker import LIDAR_ALONE_S

        tr.lidar_alone_s = LIDAR_ALONE_S


# --- the base-still head cycle (robot stage G0 / G1) ------------------------------------------------------------------
G0_TARGETS = (("person", 0.0, person_pitch(2.0)), ("floor", 0.0, PITCH_FLOOR), ("left", 0.6, person_pitch(2.0)),
              ("floor-left", 0.35, PITCH_FLOOR), ("right", -0.6, person_pitch(2.0)), ("floor", 0.0, PITCH_FLOOR),
              ("person", 0.0, person_pitch(2.0)), ("floor", 0.0, PITCH_FLOOR))
G0_HOLD_S = 0.6  # s at each


G0_TARGET_MAX_S = 6.0  # s at most on one target (move + hold): past it the cycle notes "timeout" and goes on
G0_MAX_S = 120.0  # s for the whole cycle at most (robot 12-18: a run under `timeout 150` left no summary)


def _ms_stats(xs: List[float]) -> Dict:
    c = sorted(xs)
    return {"p50": round(c[len(c) // 2], 2), "max": round(c[-1], 2), "n": len(c)} if c else {}


def head_cycle(send, read, gate, guard=None, cycles: int = 2, dt: float = 0.05, sleep: Callable[[float], None] = time.sleep,
               on_hold: Optional[Callable[[str, float, float], None]] = None, rec: Optional[Dict] = None,
               clock: Callable[[], float] = time.monotonic, max_s: float = G0_MAX_S) -> Dict:
    """G0 (base still, nothing else moving): the gaze's moves through G0_TARGETS `cycles` times on the head servo at
    the drive tick, the commanded vs measured yaw / pitch (trail), the peak commanded speed / acceleration.
    `on_hold(name, yaw, pitch)` runs once the head holds each target (G1: read the floor watch there).

    Bounded (robot 12-18: the G0 run moved the head but wrote nothing within 150 s): the head's path advances by the
    wall time a tick really took (a slow vendor call doesn't stretch the cycle), each target gives up after
    G0_TARGET_MAX_S, the whole after `max_s`; `rec` (the stage's summary dict) is filled as it goes, with the vendor
    calls' times, so a killed run still says where it was."""
    rec = {} if rec is None else rec
    q = [float(x) for x in read()]
    head = HeadMotion(q[0], q[2])
    worst, peak_v, peak_a, n = 0.0, 0.0, 0.0, 0
    prev = (q[0], q[2], 0.0, 0.0)
    send_ms: List[float] = []
    read_ms: List[float] = []
    tick_ms: List[float] = []
    holds: List[Dict] = []
    rec.update(ok=False, why="running", ticks=0, holds=holds, start=[round(q[0], 4), round(q[2], 4)])
    t_start = clock()

    def done(ok: bool, why: str) -> Dict:
        head_record(gate, None)
        rec.update(ok=ok, why=why, ticks=n, trail_max_rad=round(worst, 4), peak_vel=round(peak_v, 3),
                   peak_acc=round(peak_a, 3), send_ms=_ms_stats(send_ms), read_ms=_ms_stats(read_ms),
                   tick_ms=_ms_stats(tick_ms), wall_s=round(clock() - t_start, 2))
        return rec

    for _ in range(cycles):
        for name, y, p in G0_TARGETS + (("home", q[0], q[2]),):
            py = max(PITCH_UP, min(PITCH_FLOOR + 0.05, p))
            held, t_target, last = None, clock(), clock()
            while True:
                now = clock()
                if now - t_start > max_s:
                    return done(False, f"the cycle took over {max_s:.0f} s (at {name}; tick ms {_ms_stats(tick_ms)})")
                if now - t_target > G0_TARGET_MAX_S:
                    holds.append({"name": name, "timeout": True, "at": [round(head.yaw.p, 3), round(head.pitch.p, 3)]})
                    break
                why = gate_refuses(gate, guard)
                if why is not None:
                    return done(False, why)
                step_dt = min(0.25, max(dt, now - last)) if n else dt  # the time this tick really took
                last = now
                cy, cp = head.step(y, p, step_dt)
                head_record(gate, "nav gaze G0")
                t0 = time.perf_counter()
                rc = send(cy, q[1], cp, dt)
                send_ms.append((time.perf_counter() - t0) * 1e3)
                if rc not in (0, None):
                    return done(False, f"vendor refused the head step ({rc})")
                sleep(dt)
                n += 1
                t0 = time.perf_counter()
                m = [float(x) for x in read()]
                read_ms.append((time.perf_counter() - t0) * 1e3)
                tick_ms.append((clock() - now) * 1e3)
                worst = max(worst, abs(m[0] - cy), abs(m[2] - cp))
                vy, vp = (cy - prev[0]) / step_dt, (cp - prev[1]) / step_dt
                peak_v = max(peak_v, abs(vy), abs(vp))
                peak_a = max(peak_a, abs(vy - prev[2]) / step_dt, abs(vp - prev[3]) / step_dt)
                prev = (cy, cp, vy, vp)
                rec["ticks"] = n
                if head.yaw.v == 0.0 and head.pitch.v == 0.0 and abs(head.yaw.p - y) < 1e-6 and abs(head.pitch.p - py) < 1e-6:
                    held = held if held is not None else clock()
                    if clock() - held >= G0_HOLD_S:
                        holds.append({"name": name, "s": round(clock() - t_target, 2)})
                        if on_hold is not None:
                            on_hold(name, y, p)
                        break
    timeouts = [h["name"] for h in holds if h.get("timeout")]
    return done(not timeouts, "ok" if not timeouts else f"targets not reached in {G0_TARGET_MAX_S:.0f} s: {timeouts}")


__all__ = ["FLAG_ENV", "FakeHeadIO", "FloorFresh", "GazeHead", "wire_person", "GazeIn", "GazeScheduler", "HeadMotion", "attach", "cap_for", "enabled",
           "floor_near", "head_cycle", "in_view", "need_reach", "path_bearing", "person_pitch"]
