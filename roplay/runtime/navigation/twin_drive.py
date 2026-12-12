"""go_to(place) and follow-me in a light kinematic twin of the base (docs/research/navigation_plan_1212.md §8).

What it models, and what it doesn't:
- **The base**: a unicycle (forward speed + turn rate) at 20 Hz under `Limits` (speed ceiling, speeding up at ACCEL,
  braking at the vendor's 1.0 m/s^2). The G2 base is omnidirectional; driving it like a unicycle is how the vendor's
  MPPI drives forward-facing and how a person reads a robot's intent.
- **The vendor's go_to** (`normal_navi`): our model of it, not its code. A route on the venue's free grid (the twin's
  A*, `sim/robot.plan_path`, footprint radius), followed leg by leg (turn on the spot when the leg is more than
  TURN_FIRST off, then drive with heading correction), slowing so it can stop at the goal, then the final turn.
  The pedestrian guard is the vendor's guarded-navigation rule (`base_limits` PED_*): stop for a person within
  PED_STOP in the cone ahead, resume past PED_RESUME after PED_CLEAR_S clear, give up after PED_ABORT_S.
- **Our layer around it**: `cancel()` (a stop word, the gate, the brain) brakes at once; the result says how far
  braking took and whether the arrival meets ARRIVE_POS / ARRIVE_YAW.
- **The person** for follow-me: a scripted walker (`Walker`), seen by the head camera when inside its field of view
  (head yaw limit + half the camera's FOV) and range, and not during scripted occlusions.
Not modelled: wheel slip, the 4-6 cm overshoot seen on 11-28 (the vendor controller's job to close), costmap
inflation, other moving obstacles than the listed people. The full MuJoCo base (`SimRobot.move_base_to`) stays the
one for arm-and-base trips; this one is for the navigation logic and its timings, in milliseconds per run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from roplay.runtime.navigation.base_limits import (ARRIVE_POS, ARRIVE_YAW, PED_ABORT_S, PED_CLEAR_S, PED_CONE,
                                                   PED_RESUME, PED_STOP, Limits)
from roplay.runtime.navigation.follow import (FOLLOWING, HOLDING, LOST, SEARCHING, STOPPED, FollowCmd,
                                              FollowController)
from roplay.runtime.navigation.places import Pose, wrap

DT = 0.05  # s, the drive loop's tick (g2base.POLL_S: the gate is read every 50 ms)
TURN_FIRST = math.radians(30)  # rad, a leg further off than this is turned to on the spot before driving it
K_HEAD = 2.0  # 1/s, heading correction per radian while driving a leg (twin-tuned)
K_CROSS = 1.5  # rad/m, heading correction per metre off the leg's line (twin-tuned)
HALF_FOV = math.radians(92.0 / 2)  # rad, head colour camera ~92 deg horizontal (navigation_plan_1211 §1: 640x400)
SEE_RANGE = 5.0  # m, person detection range: the vendor lidar detector's +-5 m (vendor_assets_thor_1212 §9)
MAX_TRIP_S = 120.0  # s, a twin run gives up after this (a bug, not a robot behaviour)


@dataclass
class KinematicBase:
    pose: Pose = (0.0, 0.0, 0.0)
    v: float = 0.0
    w: float = 0.0
    lim: Limits = field(default_factory=Limits.ceiling)
    travelled: float = 0.0

    def step(self, dt: float, v_cmd: float, w_cmd: float) -> None:
        v_cmd = max(-self.lim.vx, min(self.lim.vx, v_cmd))
        w_cmd = max(-self.lim.wz, min(self.lim.wz, w_cmd))
        rate = self.lim.accel if abs(v_cmd) > abs(self.v) else self.lim.brake
        self.v += max(-rate * dt, min(rate * dt, v_cmd - self.v))
        self.w = w_cmd
        x, y, th = self.pose
        th2 = wrap(th + self.w * dt)
        mid = th + 0.5 * self.w * dt
        self.pose = (x + self.v * math.cos(mid) * dt, y + self.v * math.sin(mid) * dt, th2)
        self.travelled += abs(self.v) * dt


@dataclass
class GoResult:
    status: str  # done / stopped (cancelled) / blocked (pedestrian guard gave up, or no route)
    why: str
    pose: Pose
    t: float  # s from start
    off: Tuple[float, float] = (0.0, 0.0)  # m, rad from the goal
    brake_m: float = 0.0  # m rolled after a cancel
    min_clear: float = math.inf  # m, the least venue clearance of base_link along the drive
    held_s: float = 0.0  # s held by the pedestrian guard


def _people_ahead(pose: Pose, people: Sequence[Tuple[float, float]], within: float) -> bool:
    for px, py in people:
        dx, dy = px - pose[0], py - pose[1]
        if math.hypot(dx, dy) <= within and abs(wrap(math.atan2(dy, dx) - pose[2])) <= PED_CONE:
            return True
    return False


def go_to(base: KinematicBase, venue, goal: Pose, cancel: Callable[[], bool] = lambda: False,
          people: Callable[[float], Sequence[Tuple[float, float]]] = lambda t: (), dt: float = DT,
          radius: Optional[float] = None) -> GoResult:
    """Drive base to goal on venue (the twin's model of the vendor's normal_navi, under our cancel)."""
    from roplay.sim.robot import plan_path
    from roplay.sim.venue import ROBOT_RADIUS

    radius = ROBOT_RADIUS if radius is None else radius
    path = plan_path(venue, base.pose[:2], goal[:2], radius=radius)
    if path is None:
        return GoResult("blocked", f"no route to ({goal[0]:.2f}, {goal[1]:.2f})", base.pose, 0.0)
    legs = list(zip(path[:-1], path[1:]))
    t, held, clear_since, min_clear, hold_from = 0.0, 0.0, None, math.inf, 0.0
    leg = 0
    holding = False
    while t < MAX_TRIP_S:
        min_clear = min(min_clear, float(venue.clearance(base.pose[0], base.pose[1])))
        if cancel():
            start = base.travelled
            while abs(base.v) > 1e-6:
                base.step(dt, 0.0, 0.0)
                t += dt
            return GoResult("stopped", "cancelled", base.pose, t, _off(base.pose, goal), base.travelled - start,
                            min_clear, held)
        near = people(t)
        if holding:
            if _people_ahead(base.pose, near, PED_RESUME):
                clear_since = None
            else:
                clear_since = t if clear_since is None else clear_since
            if clear_since is not None and t - clear_since >= PED_CLEAR_S:
                holding = False
        elif _people_ahead(base.pose, near, PED_STOP):
            holding, clear_since, hold_from = True, None, t
        if holding:
            held += dt
            if t - hold_from > PED_ABORT_S and clear_since is None:  # one hold this long, not the sum of holds
                base.step(dt, 0.0, 0.0)
                return GoResult("blocked", f"a person stayed in the way for {PED_ABORT_S:.0f} s", base.pose, t,
                                _off(base.pose, goal), 0.0, min_clear, held)
            base.step(dt, 0.0, 0.0)
            t += dt
            continue
        if leg < len(legs):
            a, b = legs[leg]
            x, y, th = base.pose
            to_b = math.hypot(b[0] - x, b[1] - y)
            last = leg == len(legs) - 1
            if to_b < (ARRIVE_POS / 2 if last else 2 * ARRIVE_POS):
                leg += 1
                continue
            hd = math.atan2(b[1] - a[1], b[0] - a[0])
            ux, uy = math.cos(hd), math.sin(hd)
            cross = -(x - a[0]) * uy + (y - a[1]) * ux  # left of the line +
            err = wrap(math.atan2(b[1] - y, b[0] - x) - th) if to_b < 0.2 else wrap(hd - th - K_CROSS * cross)
            if abs(err) > TURN_FIRST and abs(base.v) < 1e-3:
                base.step(dt, 0.0, K_HEAD * err)
            else:
                room = math.hypot(goal[0] - x, goal[1] - y) if last else to_b + base.lim.vx
                v = min(base.lim.vx, base.lim.v_for_room(room - ARRIVE_POS / 2) + 0.02) * max(0.0, math.cos(err))
                base.step(dt, v, K_HEAD * err)
        else:
            err = wrap(goal[2] - base.pose[2])
            if abs(err) < ARRIVE_YAW / 2 and abs(base.v) < 1e-3:
                off = _off(base.pose, goal)
                ok = off[0] <= ARRIVE_POS and off[1] <= ARRIVE_YAW
                return GoResult("done" if ok else "failed", "arrived" if ok else f"stopped {off[0] * 100:.1f} cm off",
                                base.pose, t, off, 0.0, min_clear, held)
            base.step(dt, 0.0, K_HEAD * err)
        t += dt
    return GoResult("failed", f"no arrival in {MAX_TRIP_S:.0f} s", base.pose, t, _off(base.pose, goal), 0.0, min_clear,
                    held)


def _off(pose: Pose, goal: Pose) -> Tuple[float, float]:
    return math.hypot(goal[0] - pose[0], goal[1] - pose[1]), abs(wrap(goal[2] - pose[2]))


# --- follow-me -----------------------------------------------------------------------------------------------------
@dataclass
class Walker:
    """A scripted person: waypoints (x, y) walked at `speed` after `start_s`, standing still between `pauses`
    (list of (at_waypoint_index, seconds)); unseen during `hidden` (list of (t0, t1)) as if behind something."""
    points: List[Tuple[float, float]]
    speed: float = 1.0  # m/s, an easy indoor walk
    start_s: float = 1.0
    pauses: List[Tuple[int, float]] = field(default_factory=list)
    hidden: List[Tuple[float, float]] = field(default_factory=list)

    def at(self, t: float) -> Tuple[float, float]:
        s = t - self.start_s
        if s <= 0:
            return self.points[0]
        pause = dict(self.pauses)
        for i, (a, b) in enumerate(zip(self.points[:-1], self.points[1:])):
            s -= pause.get(i, 0.0)
            if s <= 0:
                return a
            d = math.dist(a, b) / self.speed
            if s <= d:
                f = s / d
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            s -= d
        return self.points[-1]

    def visible(self, t: float) -> bool:
        return not any(t0 <= t < t1 for t0, t1 in self.hidden)


def sees(pose: Pose, head_yaw: float, p: Tuple[float, float]) -> bool:
    dx, dy = p[0] - pose[0], p[1] - pose[1]
    return math.hypot(dx, dy) <= SEE_RANGE and abs(wrap(math.atan2(dy, dx) - pose[2] - head_yaw)) <= HALF_FOV


@dataclass
class FollowRun:
    t: List[float] = field(default_factory=list)
    gap: List[float] = field(default_factory=list)  # m, true base_link -> person
    v: List[float] = field(default_factory=list)
    state: List[str] = field(default_factory=list)
    said: List[str] = field(default_factory=list)
    brake_m: float = 0.0


def follow(base: KinematicBase, walker: Walker, duration: float, stop_at: Optional[float] = None,
           others: Sequence[Walker] = (), dt: float = DT) -> FollowRun:
    """Run follow-me against a scripted walker for `duration` s (stop word at `stop_at`). `others`: other people the
    camera also sees (the track must keep the enrolled one)."""
    ctl = FollowController(base.lim)
    ctl.start(0.0, walker.at(0.0))
    run, head, t, stop_from = FollowRun(), 0.0, 0.0, None
    while t < duration:
        if stop_at is not None and t >= stop_at and ctl.state != STOPPED:
            ctl.stop("stop word")
            stop_from = base.travelled
        p = walker.at(t)
        seen = p if walker.visible(t) and sees(base.pose, head, p) else None
        if seen is None:  # someone else in view is offered as the detection (the track's gate must refuse them)
            seen = next((o.at(t) for o in others if sees(base.pose, head, o.at(t))), None)
        cmd: FollowCmd = ctl.step(t, dt, base.pose, seen)
        head = cmd.head_yaw
        base.step(dt, cmd.v, cmd.w)
        run.t.append(t)
        run.gap.append(math.dist(base.pose[:2], walker.at(t)))
        run.v.append(base.v)
        run.state.append(cmd.state)
        if cmd.say:
            run.said.append(cmd.say)
        t += dt
    if stop_from is not None:
        run.brake_m = base.travelled - stop_from
    return run


__all__ = ["DT", "FOLLOWING", "FollowRun", "GoResult", "HOLDING", "KinematicBase", "LOST", "SEARCHING", "STOPPED",
           "Walker", "follow", "go_to", "sees"]
