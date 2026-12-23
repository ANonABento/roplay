"""RealG2's base: what the trip (runtime.navigation.trip) and the skills need to drive the real
G2, on the vendor's odometry and relative moves (runtime/g2/g2base.Base).

- Poses are in the venue frame, like the twin's. The venue <- odometry transform is fixed when
  the robot is put down at a known spot (the scene's start station); odometry drifts, so trips are
  short (Base's MAX_TRIP, 2 m per drive and per route) until LiDAR docking re-anchors it.
- A route is the twin's planner (A* on the venue with the footprint's radius); each leg turns to
  face the next waypoint, drives straight to it, and the last one turns to the goal heading.
- The arms never move while the wheels do (`moves_arms_while_driving = False`): the arm servo
  stream is closed before every drive, and the trip folds after backing / unfolds standing.
- Docking: no LiDAR on RealG2 yet, so it rolls in on odometry to DOCK_SHORT short of the stand
  spot (moves overshoot 4-6 cm, 11-30) and reports where it ended.
- Failures: the gate's STOP -> MotionStopped; a robot error -> SafetyViolation; the base's own
  obstacle check, a refusal, a timeout or no route -> PathBlocked (the robot is fine).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import mujoco
import numpy as np

from roplay.robot.interface import PathBlocked
from roplay.robot.safety import SafetyViolation

Pose = Tuple[float, float, float]
DOCK_SHORT = 0.06  # m: stop this far short of the stand spot (the drive overshoots 4-6 cm)
SHIFT_MAX = 0.6  # m: a shift longer than this is navigation (as the twin)
SHIFT_TURN_MAX = 0.5  # rad
ROBOT_BODIES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")
BASE_JOINTS = ("base_x", "base_y", "base_yaw")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a: Pose, b: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], _wrap(a[2] + b[2])


def inverse(a: Pose) -> Pose:
    c, s = math.cos(a[2]), math.sin(a[2])
    return -(c * a[0] + s * a[1]), s * a[0] - c * a[1], -a[2]


class RealBase:
    """Venue-frame driving for RealG2. `r`: the RealG2 (mirror, arms, venue); `base`: a g2base.Base
    on the robot's GDK handles; `start`: where the robot stands now, in the venue frame."""

    def __init__(self, r, base, start: Pose):
        self.r, self.base = r, base
        odom = base.wait_pose()
        if odom is None:
            raise SafetyViolation("no odometry (TF has no odom frame): can't drive")
        self.anchor(start, odom)
        self._robot_body = None

    # --- frames ----------------------------------------------------------------------------
    def anchor(self, venue_pose: Pose, odom_pose: Optional[Pose] = None) -> None:
        """The robot is at venue_pose now (or when odometry read odom_pose)."""
        odom_pose = odom_pose if odom_pose is not None else self._odom()
        self.venue_from_odom = compose(tuple(venue_pose), inverse(odom_pose))

    def _odom(self) -> Pose:
        p = self.base.pose()
        if p is None:
            raise SafetyViolation("lost odometry (TF has no odom frame)")
        return p

    def pose(self) -> Pose:
        return compose(self.venue_from_odom, self._odom())

    def to_odom(self, venue_pose: Pose) -> Pose:
        return compose(inverse(self.venue_from_odom), venue_pose)

    # --- one drive ---------------------------------------------------------------------------
    def _drive(self, goal: Pose, what: str) -> None:
        r = self.r
        r.end_servo()  # never stream the arms while the wheels move (the HAL watchdog would trip)
        if r.reflex is not None and (why := r.reflex(r.now())):
            from roplay.robot.interface import Interrupted

            r._record("interrupted", why=why)
            raise Interrupted(why, r.now())
        res = self.base.drive_to(self.to_odom(goal))
        r._record("drive", what=what, goal=[round(v, 4) for v in goal], ok=res.ok, why=res.why,
                  moved=res.moved, stopped=[round(v, 4) for v in self.pose()])
        r.sync()
        if res.ok:
            return
        if res.stopped:
            raise r.gate.MotionStopped(f"{what}: {res.why}")
        if res.fatal:
            raise SafetyViolation(f"{what}: {res.why}")
        raise PathBlocked(f"{what}: {res.why}")

    # --- what trip.py and the skills call -------------------------------------------------------
    def move_base_to(self, x: float, y: float, yaw: float, radius: Optional[float] = None) -> None:
        from roplay.sim.robot import plan_path
        from roplay.sim.venue import ROBOT_RADIUS

        here = self.pose()
        path = plan_path(self.r.venue, here[:2], (x, y), radius=radius or ROBOT_RADIUS)
        if path is None:
            raise PathBlocked(f"no route to ({x:.2f}, {y:.2f}) for a {radius or ROBOT_RADIUS:.2f} m footprint")
        length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
        if length > self.base.max_trip + 1e-9:
            raise PathBlocked(f"the route is {length:.2f} m: over the {self.base.max_trip} m trip cap (odometry only)")
        for wx, wy in path[1:]:
            p = self.pose()
            if math.hypot(wx - p[0], wy - p[1]) < 0.01:
                continue
            face = math.atan2(wy - p[1], wx - p[0])
            if abs(_wrap(face - p[2])) > math.radians(2.0):
                self._drive((p[0], p[1], face), "turn")
            self._drive((wx, wy, face), "drive")
        self._drive((x, y, yaw), "arrive")

    def creep(self, dist: float, arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        """Roll straight along the heading (negative = back); then the arms, standing."""
        if abs(dist) >= 0.01:
            self._drive(compose(self.pose(), (dist, 0.0, 0.0)), "creep")
        if arms:
            self.r.move_joints(list(arms), list(arms.values()), _near_cap(self.r.profile))

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        if math.hypot(dx, dy) > SHIFT_MAX or abs(dyaw) > SHIFT_TURN_MAX:
            raise SafetyViolation(f"base shift ({dx:.2f}, {dy:.2f}, {dyaw:.2f}) too big for a re-dock")
        self._drive(compose(self.pose(), (dx, dy, dyaw)), "shift")

    def dock_at(self, station: str):
        """Roll in to the table on odometry: DOCK_SHORT short of the stand spot."""
        from roplay.runtime.navigation.dock import DockResult

        st = self.r.venue.stations[station]
        goal = compose((st.stand.x, st.stand.y, st.stand.yaw), (-DOCK_SHORT, 0.0, 0.0))
        self._drive(goal, "dock")
        here = self.pose()
        off = compose(inverse((st.stand.x, st.stand.y, st.stand.yaw)), here)
        notes = [f"odometry dock (no LiDAR on RealG2 yet): {off[0] * 100:+.1f} cm ahead, "
                 f"{off[1] * 100:+.1f} cm left of the stand spot, {math.degrees(off[2]):+.1f} deg"]
        self.r._record("dock", stand=(st.stand.x, st.stand.y, st.stand.yaw), stopped=here, ok=True, steps=1,
                       notes=notes)
        return DockResult(ok=True, steps=1, notes=notes)

    def planning_state(self, pose: Pose):
        """(model, qpos): the mirror as now, the base at `pose`."""
        m = self.r.m
        q = self.r.d.qpos.copy()
        for n, v in zip(BASE_JOINTS, pose):
            q[m.jnt_qposadr[m.joint(n).id]] = v
        return m, q

    def bumps(self) -> List[str]:
        """Robot parts touching anything that isn't the robot or the floor, in the mirror (the held
        item sits in the fingers there too): 'part|thing'."""
        m, d = self.r.m, self.r.d
        if self._robot_body is None:
            self._robot_body = np.array([m.body(b).name.startswith(ROBOT_BODIES) for b in range(m.nbody)])
        mujoco.mj_forward(m, d)
        out = set()
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self._robot_body[b1] == self._robot_body[b2] or "floor" in (m.geom(c.geom1).name, m.geom(c.geom2).name):
                continue
            rb, ob = (b1, b2) if self._robot_body[b1] else (b2, b1)
            out.add(f"{m.body(rb).name}|{m.body(ob).name}")
        return sorted(out)

    def write_mirror(self, joints: Dict[str, float]) -> None:
        """Add the base's venue pose to a mirror state update."""
        joints.update(zip(BASE_JOINTS, self.pose()))


def _near_cap(profile) -> float:
    """The arms' fold before a drive: at the profile's NEAR cap (roplay.robot.speed_policy)."""
    from roplay.robot import speed_policy

    return speed_policy.near_cap(profile)
