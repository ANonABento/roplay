"""A short-range nudge near furniture (pp6, 12-16): a few cm sideways / forward and a few degrees of turn, by our own
velocity loop in the vendor's plain mode, where the vendor's `relative_move` refuses ("collision wait time exceeded",
its ~0.6 m margin: 12-15 at the ping pong table, the last 5 cm and 3 deg pushed by hand).

    plan = plan_nudge((dx, dy, dyaw), points, labels, keepout)      # refuses: too far, or a point near the keepout
    res = drive_nudge(driver, plan, cancel)                          # RealNavDriver (robot or fake vendor)

**Why plain mode is safe here** (each a hard rule, none loosened to pass a test):
- **A tiny speed.** NUDGE_SPEED = NUDGE_STOP_M / STOP_TIME_S: what rolls between something seen and the wheels still
  stays under NUDGE_STOP_M. STOP_TIME_S = one LiDAR sweep + one loop tick (the watch stops on its first sight here, no
  confirm sweep) + WHEELS_STILL_S, the 12-15 measurement (wheels still 0.60 s after the stop command; ~0.5 m/s^2),
  counted at full speed for the whole stop (conservative: it decelerates). The turn rate is capped so no checked point
  (the paddle, ~1 m out) moves faster than NUDGE_SPEED.
- **A hard bound** per call: NUDGE_MAX_M and NUDGE_MAX_DEG. A longer move is the vendor's `relative_move` (it did the
  first 43 cm on 12-15) or navigation.
- **The keepout check before moving** (`plan_nudge`): the caller's robot points (base footprint, every collision geom of
  the posed body, the paddle's box: roplay.rally.table_nudge builds them from the arm's FK) are swept over every pose
  the motion can take -- the straight translation and the turn on a grid, extended by the overshoot allowance
  (NUDGE_OVERSHOOT_FRAC of the move, the vendor move's 22 %, or the stop budget, whichever is more) -- and the motion is
  refused if any comes within NUDGE_CLEAR_M of the keepout (a block from the floor to the furniture's top: legs and
  aprons unknown, so all of it counts).
- **Our watch during the motion** (`drive_nudge`), on every LiDAR sweep (+ the head-depth floor watch if the driver has
  one): any NUDGE_MIN_POINTS obstacle points (the watch's band, the robot's own box removed) within NUDGE_RING_M of the
  footprint at any pose still ahead -- a person stepping in beside the robot holds it, not only one in its strip -- with
  the keepout's own points left out (its known pose grown by KEEPOUT_GROW_M), and only for this checked motion. Held
  longer than HOLD_S: blocked. Clear again: it goes on.
- **The dead-man, PAUSE / STOP, the stop word** (`cancel`), a robot error (gate STOP) every tick; odometry closes the
  loop (the map pose isn't needed: near a table the robot may not be localised); commanded but not moving for STALL_S
  (a deadband, the vendor's own check in the smart fallback): blocked, said.
The twist goes through `real_nav.TwistLink` (its watchdog zeroes a stalled loop inside the vendor's own 200 ms drop).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.arrive import (APPROACH_MIN_SPEED, APPROACH_MIN_WZ, APPROACH_POS, APPROACH_WZ,
                                              APPROACH_YAW, COSTMAP_CELL, LIDAR_RANGE_NOISE, PLAIN_MODE, leg)
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.vendor_nav import SMART_MODE
from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS, SIDE_MARGIN

# --- the stop and the speed (12-15 measurement) ----------------------------------------------------------------------
WHEELS_STILL_S = 0.60  # s from the stop command to the wheels still (robot 1, 12-15; ~0.5 m/s^2)
LIDAR_SWEEP_S = 0.1  # s, one Mid-360 sweep (profile lidars.rate_hz 10): the oldest a point can be when it's seen
TICK_S = 0.05  # s, the loop's period (real_nav.TWIST_DT: the gate read every 50 ms, as g2base)
STOP_TIME_S = LIDAR_SWEEP_S + TICK_S + WHEELS_STILL_S  # 0.75 s: seen -> zero twist -> wheels still
NUDGE_STOP_M = 0.02  # m a stop may roll at most (well inside NUDGE_CLEAR_M and the ring)
NUDGE_SPEED = NUDGE_STOP_M / STOP_TIME_S  # 0.027 m/s (counted as if no braking happened during the stop)
NUDGE_MIN_SPEED = APPROACH_MIN_SPEED  # 0.02 m/s: the slowest useful command (the approach's; deadband: runbook N1)
NUDGE_GAIN = 1.0  # 1/s: speed = gain x distance left, capped (the approach's APPROACH_GAIN)
# --- the bounds ---------------------------------------------------------------------------------------------------
NUDGE_MAX_M = 0.10  # m of translation per call (the brief: a few cm; setup's spot tolerance is 5 cm)
NUDGE_MAX_DEG = 5.0  # deg of turn per call
NUDGE_POS_TOL = APPROACH_POS  # 5 mm: done (odometry)
NUDGE_YAW_TOL = APPROACH_YAW  # 0.3 deg
# --- the keepout check ----------------------------------------------------------------------------------------------
NUDGE_CLEAR_M = 0.05  # m any robot point keeps from the keepout over the whole motion: 12-15 setup readings of the table
#                       wander 2-5 cm run to run, so a fit can be 5 cm off
NUDGE_OVERSHOOT_FRAC = 0.22  # the vendor's relative_move overshot 22 % (12-15); ours closes on odometry, the check assumes it
REPORT_M = 0.5  # m: the clearance is reported exactly when under this (farther: a lower bound)
SWEEP_STEP_M = 0.01  # m between the translation samples of the swept check
SWEEP_STEP_RAD = math.radians(0.5)  # rad between the turn samples (a point 1 m out moves 9 mm)
# --- the watch during the motion ----------------------------------------------------------------------------------
NUDGE_RING_M = NUDGE_STOP_M + LIDAR_RANGE_NOISE + COSTMAP_CELL + SIDE_MARGIN  # 0.14 m round the footprint ahead
KEEPOUT_GROW_M = NUDGE_CLEAR_M + LIDAR_RANGE_NOISE  # 0.07 m: points this near the keepout's block are the keepout
NUDGE_MIN_POINTS = MIN_POINTS  # 8 points make an obstacle (watch.MIN_POINTS: one noisy return never stops it)
HOLD_S = 5.0  # s held by something in the ring before giving up (base_limits.PED_ABORT_S, the vendor's hold rule)
STALL_S = 1.5  # s commanded without STALL_PROGRESS_M of progress (left + turn left): blocked (a deadband, the vendor)
STALL_PROGRESS_M = 0.002  # m: smaller progress is odometry noise (the slowest command covers 30 mm in STALL_S)
STILL_SPEED = 0.005  # m/s: standing still on odometry (a fifth of the cap)
START_S = 2.0  # s: the time limit's fixed part (velocity mode set-up)
ODOM_WINDOW_S = 0.3  # s of odometry a speed is measured over


@dataclass
class Keepout:
    """A piece of furniture as a block in the start base frame: p_k = R @ p_base + t; inside = |x| <= hx, |y| <= hy,
    z <= top (from the floor up to its top: what's under it isn't known)."""
    R: np.ndarray
    t: np.ndarray
    hx: float
    hy: float
    top: float = 0.0
    name: str = "the table"

    def distance(self, p_base: np.ndarray) -> np.ndarray:
        """Distance (m) of base-frame points (N, 3) to the block; 0 inside."""
        p = np.asarray(p_base, float) @ self.R.T + self.t
        ex = np.maximum(np.abs(p[:, 0]) - self.hx, 0.0)
        ey = np.maximum(np.abs(p[:, 1]) - self.hy, 0.0)
        ez = np.maximum(p[:, 2] - self.top, 0.0)
        return np.sqrt(ex * ex + ey * ey + ez * ez)

    def contains_xy(self, xy_base: np.ndarray, grow: float) -> np.ndarray:
        """Which base-frame xy points lie over the block's footprint grown by `grow` (LiDAR points of the furniture)."""
        xy = np.asarray(xy_base, float)
        p = xy @ self.R[:2, :2].T + self.t[:2]
        return (np.abs(p[:, 0]) <= self.hx + grow) & (np.abs(p[:, 1]) <= self.hy + grow)


@dataclass
class NudgePlan:
    ok: bool
    why: str
    dx: float = 0.0
    dy: float = 0.0
    dyaw: float = 0.0
    clearance: float = math.inf  # m, the least over the swept motion (incl. the overshoot allowance)
    nearest: str = ""  # which robot part came nearest
    wz_cap: float = APPROACH_WZ
    keepout: Optional[Keepout] = None
    check_ms: float = 0.0


@dataclass
class NudgeResult:
    status: str  # done / stopped / blocked / failed / refused
    why: str
    moved: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # by odometry, in the start frame (m, m, rad)
    off: Tuple[float, float] = (math.inf, math.inf)  # m, rad left to the goal at the end
    t: float = 0.0
    max_speed: float = 0.0
    stop_ms: Optional[float] = None
    held_s: float = 0.0
    mode: str = ""
    events: List[str] = field(default_factory=list)


def footprint_points(step: float = 0.02, z: float = 0.0) -> np.ndarray:
    """The base footprint's outline (watch.FOOTPRINT) in base_link at height z, every `step`."""
    f, b, s = FOOTPRINT
    u = np.arange(-b, f + 1e-9, step)
    v = np.arange(-s, s + 1e-9, step)
    xy = np.vstack([np.c_[u, np.full_like(u, s)], np.c_[u, np.full_like(u, -s)],
                    np.c_[np.full_like(v, f), v], np.c_[np.full_like(v, -b), v]])
    return np.c_[xy, np.full(len(xy), z)]


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sweep_poses(dx: float, dy: float, dyaw: float, ext_m: float, ext_rad: float) -> List[Pose]:
    """Every pose the nudge can pass (start frame): the translation's fraction and the turn's fraction on a grid (the loop
    drives both at once at different rates), each extended past the goal by its allowance."""
    d = math.hypot(dx, dy)
    ts = np.linspace(0.0, 1.0 + (ext_m / d if d > 1e-9 else 0.0), max(2, int(math.ceil((d + ext_m) / SWEEP_STEP_M)) + 1))
    yaw_end = dyaw + math.copysign(ext_rad, dyaw) if abs(dyaw) > 1e-9 else 0.0
    ys = np.linspace(0.0, yaw_end, max(2, int(math.ceil(abs(yaw_end) / SWEEP_STEP_RAD)) + 1))
    if d <= 1e-9:  # a turn alone: the stop budget can still slide it a little either way
        return [(float(sx * ext_m), float(sy * ext_m), float(y)) for y in ys for sx in (-1, 0, 1) for sy in (-1, 0, 1)]
    return [(float(t * dx), float(t * dy), float(y)) for t in ts for y in ys]


def plan_nudge(move: Tuple[float, float, float], points: np.ndarray, labels: Sequence[str],
               keepout: Optional[Keepout], clear: float = NUDGE_CLEAR_M, max_m: float = NUDGE_MAX_M,
               max_deg: float = NUDGE_MAX_DEG) -> NudgePlan:
    """Check a nudge (dx, dy m, dyaw rad, in the robot's frame) before it moves: the bounds, then the swept clearance of
    the robot's points (N, 3 base frame; `labels` names each one's part) to the keepout. No keepout: bounds only."""
    t0 = time.perf_counter()
    dx, dy, dyaw = (float(v) for v in move)
    d = math.hypot(dx, dy)
    pts = np.asarray(points, float).reshape(-1, 3)
    r_max = float(np.hypot(pts[:, 0], pts[:, 1]).max()) if len(pts) else math.hypot(*FOOTPRINT[:2])
    r_max = max(r_max, math.hypot(FOOTPRINT[0], FOOTPRINT[2]))
    wz_cap = min(APPROACH_WZ, NUDGE_SPEED / r_max)  # no checked point faster than NUDGE_SPEED
    base = NudgePlan(False, "", dx, dy, dyaw, wz_cap=wz_cap, keepout=keepout)
    if d > max_m + 1e-9 or abs(math.degrees(dyaw)) > max_deg + 1e-9:
        base.why = (f"{d * 100:.0f} cm and {abs(math.degrees(dyaw)):.1f} deg is more than a nudge (at most "
                    f"{max_m * 100:.0f} cm and {max_deg:.0f} deg): drive.py move, or roll me")
        return base
    if d < NUDGE_POS_TOL and abs(dyaw) < NUDGE_YAW_TOL:
        base.ok, base.why, base.clearance = True, "nothing to do", math.inf
        return base
    if keepout is not None and len(pts):
        ext_m = max(NUDGE_OVERSHOOT_FRAC * d, NUDGE_STOP_M)
        ext_rad = max(NUDGE_OVERSHOOT_FRAC * abs(dyaw), wz_cap * STOP_TIME_S)
        far = math.hypot(d + ext_m, r_max * (abs(dyaw) + ext_rad))  # how far any point can move
        dist0 = keepout.distance(pts)
        near = dist0 < clear + far + REPORT_M  # the others can't come within `clear` (or the reported range)
        best, who = float(dist0.min()), int(np.argmin(dist0))
        if near.any():
            p = pts[near]
            idx = np.flatnonzero(near)
            for (x, y, yaw) in sweep_poses(dx, dy, dyaw, ext_m, ext_rad):
                dist = keepout.distance(p @ _rot(yaw).T + np.array([x, y, 0.0]))
                k = int(np.argmin(dist))
                if dist[k] < best:
                    best, who = float(dist[k]), int(idx[k])
        base.clearance, base.nearest = best, str(labels[who])
        if best < clear:
            base.why = (f"my {base.nearest} would come {best * 100:.1f} cm from {keepout.name} (keeping "
                        f"{clear * 100:.0f} cm, with {ext_m * 100:.1f} cm / {math.degrees(ext_rad):.1f} deg of overshoot)")
            base.check_ms = (time.perf_counter() - t0) * 1e3
            return base
    base.ok = True
    base.why = f"clear by {base.clearance * 100:.1f} cm ({base.nearest or 'no keepout'})"
    base.check_ms = (time.perf_counter() - t0) * 1e3
    return base


# --- the watch during the motion ---------------------------------------------------------------------------------------
def ring_hits(obst_xy_start: np.ndarray, poses: Sequence[Pose], ring: float = NUDGE_RING_M) -> np.ndarray:
    """Mask of obstacle points (start frame xy) within `ring` of the footprint at any of `poses` (start frame)."""
    f, b, s = FOOTPRINT
    hit = np.zeros(len(obst_xy_start), bool)
    for (x, y, yaw) in poses:
        c, sn = math.cos(yaw), math.sin(yaw)
        gx, gy = obst_xy_start[:, 0] - x, obst_xy_start[:, 1] - y
        lx, ly = c * gx + sn * gy, -sn * gx + c * gy
        hit |= (lx <= f + ring) & (lx >= -b - ring) & (np.abs(ly) <= s + ring)
    return hit


def _ahead_poses(cur: Pose, goal: Pose) -> List[Pose]:
    """The poses still ahead (start frame), the stop budget past the goal included, coarse (2 cm / 1 deg)."""
    dx, dy, dyaw = goal[0] - cur[0], goal[1] - cur[1], wrap(goal[2] - cur[2])
    d = math.hypot(dx, dy)
    ext = NUDGE_STOP_M / d if d > 1e-6 else 0.0
    n = max(2, int(math.ceil(max(d / 0.02, abs(dyaw) / math.radians(1.0)))) + 1)
    return [(cur[0] + t * dx, cur[1] + t * dy, cur[2] + min(t, 1.0) * dyaw)
            for t in np.linspace(0.0, 1.0 + ext, n)]


class NudgeWatch:
    """The LiDAR (and floor) watch for one checked nudge: the driver's ObstacleWatch filter (band, own box, tether), the
    keepout's points dropped, the ring round the footprint ahead."""

    def __init__(self, driver, keepout: Optional[Keepout]):
        self.d, self.keepout = driver, keepout
        self.last_n = 0
        self.last_near: Optional[float] = None
        self.blind = False  # the last check had no LiDAR sweep at all

    def check(self, o0: Pose, cur_rel: Pose, goal_rel: Pose, direction: Tuple[float, float], speed: float) -> bool:
        """True: something (not the keepout) is in the ring ahead, or no LiDAR sweep came (plain mode has no vendor
        obstacle stop: this watch is the only one, so a blind check holds -- fail closed). cur_rel / goal_rel: start
        frame."""
        g = self.d.guard
        t0 = time.perf_counter()
        sc = g.scans()
        self.blind = not sc
        if self.blind:
            self.last_n, self.last_near = 0, None
            return True
        obst = g.watch.obstacles(sc)
        if g.floor is not None:
            fl = g.floor.obstacles(direction, speed)
            if fl is not None and len(fl):
                obst = np.vstack([obst, np.asarray(fl, float)[:, :2]])
        if not len(obst):
            self.last_n = 0
            g.budget.add("nudge_watch_ms", (time.perf_counter() - t0) * 1e3)
            return False
        c, s = math.cos(cur_rel[2]), math.sin(cur_rel[2])  # base now -> start frame
        xy = np.c_[cur_rel[0] + c * obst[:, 0] - s * obst[:, 1], cur_rel[1] + s * obst[:, 0] + c * obst[:, 1]]
        if self.keepout is not None:
            xy = xy[~self.keepout.contains_xy(xy, KEEPOUT_GROW_M)]
        hit = ring_hits(xy, _ahead_poses(cur_rel, goal_rel))
        self.last_n = int(hit.sum())
        if self.last_n:
            self.last_near = float(np.hypot(xy[hit, 0] - cur_rel[0], xy[hit, 1] - cur_rel[1]).min())
        g.budget.add("nudge_watch_ms", (time.perf_counter() - t0) * 1e3)
        return self.last_n >= NUDGE_MIN_POINTS


# --- the drive -------------------------------------------------------------------------------------------------------
def _rel(o0: Pose, o: Pose) -> Pose:
    """Odometry pose o in the start frame (base_link at o0)."""
    c, s = math.cos(o0[2]), math.sin(o0[2])
    gx, gy = o[0] - o0[0], o[1] - o0[1]
    return c * gx + s * gy, -s * gx + c * gy, wrap(o[2] - o0[2])


def preflight(driver) -> Optional[str]:
    """Why the nudge may not start (None: it may). Not the carry-pose rule of navigation: the arm holds the paddle out
    on purpose, and the keepout check covers it."""
    if bad := driver.health():
        return "robot not healthy: " + "; ".join(bad)
    if driver.base is not None and (why := driver.base.base_not_ready()):
        return why
    if driver.guard is None:
        return "no obstacle watch (no LiDAR on this driver): the base never moves without it"
    if why := driver.guard.ready():
        return why
    if driver.base is None or driver.base.pose() is None:
        return "no odometry: the nudge closes its loop on it"
    return None


def drive_nudge(driver, plan: NudgePlan, cancel: threading.Event, log: Callable[[str], None] = print) -> NudgeResult:
    """Drive a checked plan (`plan_nudge`) on `driver` (real_nav.RealNavDriver: the robot's or the fake vendor's)."""
    from roplay.runtime.navigation.real_nav import TwistLink

    if not plan.ok:
        return NudgeResult("refused", plan.why)
    if math.hypot(plan.dx, plan.dy) < NUDGE_POS_TOL and abs(plan.dyaw) < NUDGE_YAW_TOL:
        return NudgeResult("done", "nothing to do", off=(math.hypot(plan.dx, plan.dy), abs(plan.dyaw)))
    if why := preflight(driver):
        return NudgeResult("refused", why)
    gate = driver.gate
    took = not gate.owns_motion()
    try:
        gate.require_deadman()
        gate.own_motion("nudge")
    except gate.MotionStopped as e:
        return NudgeResult("stopped", str(e))
    events: List[str] = []
    mode = "plain"
    try:
        try:
            driver.v.chassis_control(PLAIN_MODE)
        except Exception as e:  # noqa: BLE001 -- the smart one may stop short near furniture: said, blocked by STALL_S
            events.append(f"plain velocity mode refused ({e}): nudging in the smart mode (it may stop short)")
            log(f"[nudge] {events[-1]}")
            try:
                driver.v.chassis_control(SMART_MODE)
                mode = "smart"
            except Exception as e2:  # noqa: BLE001
                return NudgeResult("refused", f"no velocity mode: {e2}", events=events)
        res = _loop(driver, plan, cancel, TwistLink(driver.v, driver.clock, budget=driver.budget, wait=driver._wait), mode)
        res.mode, res.events = mode, events + res.events
        return res
    finally:
        driver._end_remote()
        if took:
            gate.release_motion()


def _loop(d, plan: NudgePlan, cancel: threading.Event, link, mode: str) -> NudgeResult:
    o0 = d.base.pose()
    goal_rel: Pose = (plan.dx, plan.dy, plan.dyaw)
    watch = NudgeWatch(d, plan.keepout)
    dist = math.hypot(plan.dx, plan.dy)
    limit = START_S + 3.0 * (dist / NUDGE_MIN_SPEED + abs(plan.dyaw) / APPROACH_MIN_WZ)
    r_eq = max(math.hypot(FOOTPRINT[0], FOOTPRINT[2]), NUDGE_SPEED / max(plan.wz_cap, 1e-6))  # m per rad of turn left
    res = NudgeResult("failed", "")
    hist: List[Tuple[float, Pose]] = []
    t0 = d.clock()
    paused = 0.0  # s held or paused: not counted against the time limit
    held_since: Optional[float] = None
    best_left, t_progress = math.inf, t0
    v_now, tick = 0.0, 0
    cur: Pose = (0.0, 0.0, 0.0)

    def remember(now: float, p: Pose) -> None:
        hist.append((now, p))
        while hist and hist[-1][0] - hist[0][0] > ODOM_WINDOW_S:
            hist.pop(0)

    def speed_now() -> float:
        if len(hist) < 2 or hist[-1][0] - hist[0][0] < 1e-6:
            return 0.0
        (ta, a), (tb, b) = hist[0], hist[-1]
        return math.hypot(b[0] - a[0], b[1] - a[1]) / (tb - ta)

    def finish(status: str, why: str) -> NudgeResult:
        link.zero()
        ev, ts = threading.Event(), d.clock()
        while d.clock() - ts < WHEELS_STILL_S * 3:  # the stop measured on odometry (12-15: still after 0.60 s)
            d._wait(ev, TICK_S)
            if (o := d.base.pose()) is not None:
                remember(d.clock(), _rel(o0, o))
            if d.clock() - ts >= ODOM_WINDOW_S and speed_now() < STILL_SPEED:
                break
        o = d.base.pose()
        end = _rel(o0, o) if o is not None else cur
        res.status, res.why, res.t = status, why, d.clock() - t0
        res.moved = (round(end[0], 4), round(end[1], 4), round(end[2], 5))
        lx, ly, lyaw = leg(end, goal_rel)
        res.off = (math.hypot(lx, ly), abs(lyaw))
        return res

    try:
        while True:
            woke = d._wait(cancel, TICK_S)
            t_seen = time.perf_counter()
            now = d.clock()
            d.gate.active("nudge")
            if woke or cancel.is_set():
                link.zero()
                res.stop_ms = (time.perf_counter() - t_seen) * 1e3
                return finish("stopped", "cancelled")
            if bad := d.health():
                link.zero()
                d.gate.stop("base: " + "; ".join(bad))
                return finish("failed", "robot error while nudging: " + "; ".join(bad))
            if g := d.gate.state():
                link.zero()
                v_now = 0.0
                if g[0] != "pause":
                    return finish("stopped", f"{g[0]}: {g[1]}")
                paused += TICK_S
                t_progress = now
                continue
            o = d.base.pose()
            if o is None or now - t0 - paused > limit:
                link.zero()
                return finish("failed", "lost the odometry" if o is None else f"not there after {limit:.0f} s")
            cur = _rel(o0, o)
            remember(now, cur)
            res.max_speed = max(res.max_speed, speed_now())
            lx, ly, lyaw = leg(cur, goal_rel)
            left = math.hypot(lx, ly)
            if left <= NUDGE_POS_TOL and abs(lyaw) <= NUDGE_YAW_TOL:
                out = finish("done", "")
                out.why = f"nudged to {out.off[0] * 1e3:.0f} mm / {math.degrees(out.off[1]):.2f} deg of the goal"
                return out
            direction = (lx / left, ly / left) if left > 1e-6 else (1.0, 0.0)
            if tick % max(1, int(round(LIDAR_SWEEP_S / TICK_S))) == 0:  # a new sweep can be in (10 Hz)
                if watch.check(o0, cur, goal_rel, direction, max(v_now, NUDGE_SPEED)):
                    if held_since is None:
                        res.stop_ms = (time.perf_counter() - t_seen) * 1e3
                        res.events.append(f"held at {now - t0:.2f} s: " + ("no LiDAR sweep" if watch.blind else
                                          f"{watch.last_n} points {(watch.last_near or 0.0):.2f} m away"))
                        held_since = now
                elif held_since is not None:
                    res.held_s += now - held_since
                    res.events.append(f"clear again at {now - t0:.2f} s")
                    held_since = None
            tick += 1
            if held_since is not None:
                link.zero()
                v_now = 0.0
                paused += TICK_S
                t_progress = now
                if now - held_since >= HOLD_S:
                    res.held_s += now - held_since
                    return finish("blocked", (f"no LiDAR sweep for {HOLD_S:.0f} s: I can't watch my path" if watch.blind
                                              else f"something stayed beside my path ({watch.last_n} points, "
                                                   f"{(watch.last_near or 0.0):.2f} m away) for {HOLD_S:.0f} s"))
                continue
            # progress: the distance left plus the turn left (as metres at r_eq) must shrink while we command it
            prog = left + r_eq * abs(lyaw)
            if prog < best_left - STALL_PROGRESS_M:
                best_left, t_progress = prog, now
            elif now - t_progress >= STALL_S:
                link.zero()
                return finish("blocked", f"the base didn't move for {STALL_S:.1f} s at {NUDGE_SPEED:.3f} m/s / "
                                         f"{math.degrees(plan.wz_cap):.1f} deg/s ("
                                         + ("the smart mode stops short of furniture" if mode == "smart"
                                            else "a deadband, or the vendor holding it") + ")")
            v = 0.0
            if left > NUDGE_POS_TOL:
                v = min(NUDGE_SPEED, max(NUDGE_MIN_SPEED, NUDGE_GAIN * left), v_now + d.lim.accel * TICK_S)
            wz = 0.0
            if abs(lyaw) > NUDGE_YAW_TOL:
                wz = math.copysign(min(plan.wz_cap, max(APPROACH_MIN_WZ, abs(lyaw))), lyaw)
            link.send(v * direction[0], v * direction[1], wz)
            v_now = v
    finally:
        link.close()


__all__ = ["Keepout", "NudgePlan", "NudgeResult", "NUDGE_CLEAR_M", "NUDGE_MAX_DEG", "NUDGE_MAX_M", "NUDGE_RING_M",
           "NUDGE_SPEED", "drive_nudge", "footprint_points", "plan_nudge", "preflight", "sweep_poses"]
