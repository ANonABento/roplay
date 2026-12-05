"""The G2 base under our code: odometry pose + relative moves through the vendor Pnc, under the
motion gate. One loop for both users: drive.py (the console's drive buttons, a CLI on the Thor)
and RealG2 (the brain's go_to, via roplay.runtime.navigation.real_base).

Standalone like g2common (no roplay imports, no GDK import): the caller hands in the GDK module
`g` (for NaviReq), the robot, TF and Pnc handles, the motion gate and the health check.

Each move goes as legs: the translation, then the turn, each one vendor `Pnc.relative_move`
("small translation, simple obstacle stop, no avoidance"). The vendor brakes for obstacles itself;
on top of that the gate is checked every 50 ms: PAUSE cancels the task (the base brakes) and
RESUME drives what is left (from odometry, never further than asked); STOP, a lost heartbeat or a
robot error cancels for good. "collision wait time exceeded" = the base's own check refused:
reported as blocked, never retried. Known from 11-28/11-30: a move overshoots ~4-6 cm, turns end
~2 deg off, moves under ~1 cm are ignored, ~1 s parking roll after a move.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

MAX_STEP = 0.5  # m, one CLI leg
MAX_TURN = 90.0  # deg, one CLI leg
MAX_TRIP = 2.0  # m, one drive (odometry drifts; there is no map)
MIN_MOVE, MIN_TURN = 0.01, 2.0  # m, deg: smaller is left out (the base ignores < ~1 cm anyway)
RUNNING, FAILED, SUCCEEDED = 2, 8, 9  # PNCTaskState.state, as seen on 11-28
BLOCKED = "collision wait time exceeded"
POLL_S = 0.05
SETTLE_S = 1.0  # the parking roll (~3-4 cm on 11-28) is part of what moved

Pose = Tuple[float, float, float]


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def relative_to(pose: Pose, goal: Pose) -> Pose:
    """goal (x, y, yaw in odom) seen from pose: (dx, dy in base_link, dyaw)."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    wx, wy = goal[0] - x, goal[1] - y
    return c * wx + s * wy, -s * wx + c * wy, wrap(goal[2] - th)


def compose(pose: Pose, rel: Pose) -> Pose:
    """pose then a move rel (base_link of pose): the pose it ends at."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * rel[0] - s * rel[1], y + s * rel[0] + c * rel[1], wrap(th + rel[2])


def legs(dx: float, dy: float, dyaw: float) -> List[Pose]:
    """The relative moves to send: the translation, then the turn (rad); tiny parts left out."""
    out = []
    if math.hypot(dx, dy) >= MIN_MOVE:
        out.append((dx, dy, 0.0))
    if abs(math.degrees(dyaw)) >= MIN_TURN:
        out.append((0.0, 0.0, dyaw))
    return out


def check_limits(dx: float, dy: float, dyaw: float, trip: bool = False) -> Optional[str]:
    if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
        return "not a number"
    if math.hypot(dx, dy) > (MAX_TRIP if trip else MAX_STEP):
        return f"{math.hypot(dx, dy):.2f} m is over the {MAX_TRIP if trip else MAX_STEP} m limit"
    if abs(math.degrees(dyaw)) > (180.0 if trip else MAX_TURN):
        return f"a {math.degrees(dyaw):.0f} deg turn is over the {MAX_TURN:.0f} deg limit"
    return None


def task(s) -> Tuple[int, int, str]:
    """(id, state, message) of a PNCTaskState (attributes, or its repr as logged on 11-28)."""
    if hasattr(s, "state") and not isinstance(s, str):
        return int(getattr(s, "id", -1)), int(s.state), str(getattr(s, "message", "") or "")
    m = re.search(r"id=(-?\d+), state=(-?\d+).*message='(.*)'", str(s))
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (-1, -1, str(s))


def base_pose_in_odom(t_odom_in_base, q_odom_in_base) -> Pose:
    """TF gives the odom frame's pose in base_link; return base_link's (x, y, yaw) in odom."""
    x, y, z, w = q_odom_in_base
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    tx, ty = t_odom_in_base[0], t_odom_in_base[1]
    return -(c * tx + s * ty), -(-s * tx + c * ty), -yaw


@dataclass
class DriveResult:
    ok: bool
    why: str
    moved: Optional[List[float]] = None  # [dx m, dy m, dyaw deg] by odometry, in the start's base_link
    left: Optional[List[float]] = None  # what's left to the goal, same units
    blocked: bool = False  # the base's own obstacle check refused
    fatal: bool = False  # a robot error: stop everything
    stopped: bool = False  # the gate said STOP (or lost heartbeat)
    log: List[str] = field(default_factory=list)


class Base:
    max_trip = MAX_TRIP  # m, one drive and one route

    def __init__(self, g, robot, tf, pnc, gate, health: Callable, log: Callable[[str], None] = print,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time,
                 who: str = "base"):
        self.g, self.robot, self.tf, self.pnc, self.gate, self.health = g, robot, tf, pnc, gate, health
        self.log, self.sleep, self.clock, self.who = log, sleep, clock, who

    # --- state ---------------------------------------------------------------------------------
    def pose(self) -> Optional[Pose]:
        """base_link (x, y, yaw) in odom, or None (TF has no odom frame)."""
        for x in self.tf.get_all_tf_from_base_link():
            if x.child_frame_id == "odom":
                t, q = x.transform.translation, x.transform.rotation
                return base_pose_in_odom((t.x, t.y), (q.x, q.y, q.z, q.w))
        return None

    def wait_pose(self, timeout: float = 3.0) -> Optional[Pose]:
        t0 = self.clock()
        while (p := self.pose()) is None and self.clock() - t0 < timeout:  # TF needs ~1 s after it's made
            self.sleep(0.1)
        return p

    def not_ready(self) -> Optional[str]:
        """Why it can't drive now (None = it can)."""
        if bad := self.health(self.robot):
            return "robot not healthy: " + "; ".join(bad)
        if int(getattr(self.robot.get_chassis_power_state(), "charge_plug_insert_state", 0)) == 1:
            return "the charger is plugged in: unplug it first"
        if self.wait_pose() is None:
            return "no odometry (TF has no odom frame)"
        tid, st, _ = task(self.pnc.get_task_state())
        if st == RUNNING:
            return f"the base is already running a task (id {tid})"
        return None

    # --- driving -------------------------------------------------------------------------------
    def _issue(self, dx: float, dy: float, dyaw: float) -> int:
        req = self.g.NaviReq()
        req.target.position.x, req.target.position.y, req.target.position.z = dx, dy, 0.0
        req.target.orientation.x = req.target.orientation.y = 0.0
        req.target.orientation.z, req.target.orientation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
        before = task(self.pnc.get_task_state())[0]
        self.pnc.relative_move(req)
        return before

    def _cancel(self, tid) -> None:
        try:
            self.pnc.cancel_task(tid)
        except Exception as e:  # noqa: BLE001
            self.log(f"[{self.who}] cancel_task({tid}): {e}")

    def drive_to(self, goal: Pose, max_len: Optional[float] = None) -> DriveResult:
        """Drive to goal (odom): the translation, then the turn. Refuses beyond max_len / a half
        turn; pauses with the gate and drives only what is left on RESUME."""
        max_len = self.max_trip if max_len is None else max_len
        p0 = self.wait_pose()
        if p0 is None:
            return DriveResult(False, "no odometry (TF has no odom frame)")
        asked = relative_to(p0, goal)
        if math.hypot(asked[0], asked[1]) > max_len + 1e-9 or not all(math.isfinite(v) for v in asked):
            return DriveResult(False, f"{math.hypot(asked[0], asked[1]):.2f} m is over the {max_len} m limit")

        def moved():
            p = self.pose()
            if p is None:
                return None
            d = relative_to(p0, p)
            return [round(d[0], 4), round(d[1], 4), round(math.degrees(d[2]), 2)]

        def fail(why, **kw):
            return DriveResult(False, why, moved=moved(), **kw)

        def what_is_left(turn_leg: bool):
            d = relative_to(self.pose(), goal)
            if turn_leg:
                return [(0.0, 0.0, d[2])] if abs(math.degrees(d[2])) >= MIN_TURN else []
            n, full = math.hypot(d[0], d[1]), math.hypot(asked[0], asked[1])
            if n > full > 0:  # a resume never goes further than asked
                d = (d[0] * full / n, d[1] * full / n, d[2])
            return legs(*d)

        todo = legs(*asked)
        self.log(f"[{self.who}] {len(todo)} leg(s) {[tuple(round(v, 3) for v in leg) for leg in todo]}")
        while todo:
            leg = todo.pop(0)
            turn_leg = leg[0] == leg[1] == 0.0
            if gate := self.gate.state():
                return fail(f"gate {gate[0]}: {gate[1]}", stopped=gate[0] != "pause")
            before = self._issue(*leg)
            t0, tid, seen_new, last = self.clock(), None, False, None
            limit = 8.0 + math.hypot(leg[0], leg[1]) / 0.05 + abs(math.degrees(leg[2])) / 10
            while True:
                self.gate.active(self.who)
                tid_now, st, msg = task(self.pnc.get_task_state())
                if (tid_now, st, msg) != last:
                    self.log(f"[{self.who}] t={self.clock() - t0:5.2f}s task {tid_now} state {st} {msg!r}")
                    last = (tid_now, st, msg)
                if tid_now != before or st == RUNNING:
                    seen_new, tid = True, tid_now
                if bad := self.health(self.robot):
                    self._cancel(tid if tid is not None else tid_now)
                    self.gate.stop("base: " + "; ".join(bad))
                    return fail("robot error while driving: " + "; ".join(bad), fatal=True)
                if gate := self.gate.state():
                    self._cancel(tid if tid is not None else tid_now)
                    if gate[0] != "pause":
                        return fail(f"{gate[0]}: {gate[1]}", stopped=True)
                    self.log(f"[{self.who}] PAUSE ({gate[1]}): task cancelled, waiting")
                    while (gate := self.gate.state()) and gate[0] == "pause":
                        self.gate.active(self.who)
                        self.sleep(POLL_S)
                    if gate:
                        return fail(f"{gate[0]} while paused: {gate[1]}", stopped=True)
                    self.sleep(SETTLE_S)  # the wheels settle before measuring what is left
                    todo = what_is_left(turn_leg) + todo
                    self.log(f"[{self.who}] RESUME: {[tuple(round(v, 3) for v in leg) for leg in todo]}")
                    break
                if BLOCKED in msg and seen_new:
                    self._cancel(tid)
                    return fail("base blocked: its own obstacle check refused (collision wait time exceeded). "
                                "Look around it; if nothing is there, on 11-28 only a robot restart cleared this",
                                blocked=True)
                if seen_new and st == FAILED:
                    return fail(f"the base refused: {msg or 'task failed'}")
                if seen_new and st == SUCCEEDED:
                    break
                if self.clock() - t0 > limit:
                    self._cancel(tid if tid is not None else tid_now)
                    return fail(f"no result after {limit:.0f} s: cancelled")
                self.sleep(POLL_S)
        self.sleep(SETTLE_S)
        m = moved()
        left = relative_to(self.pose(), goal)
        return DriveResult(True, f"moved {m[0] * 100:+.1f} cm ahead, {m[1] * 100:+.1f} cm left, {m[2]:+.1f} deg"
                           f" ({math.hypot(left[0], left[1]) * 100:.1f} cm, {math.degrees(left[2]):+.1f} deg from the goal)",
                           moved=m, left=[round(left[0], 4), round(left[1], 4), round(math.degrees(left[2]), 2)])
