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
reported as blocked, never retried. A failed or timed-out move is never retried either: the task
state is logged after it and the drive ends.

Base readiness (`readiness()`, read-only GDK getters; docs/research/base_motion_debug_1208.md):
a move is sent only when the nav task is idle/terminal (0/7/8/9; a task stuck in 6 "cancelling"
refuses everything), `get_whole_body_status()['chassis_error']` is 0, all four chassis traction /
steering power rails are on and the charger is unplugged. Checked before every leg, not just once.
`emergency_stop_pedal_fault_state` is 1 on every boot, driving included: reported, never blocking.
Known from 11-28/11-30: a move overshoots ~4-6 cm, turns end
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
NEW_TASK_POLLS = 20  # polls (1 s) a cancel waits for a just-issued move to show in the task state

Pose = Tuple[float, float, float]

# --- base readiness (read-only; states/types as the GDK docs give them for Pnc.get_task_state) ---
TERMINAL = (0, 7, 8, 9)  # idle, cancelled, failed, succeeded: the task manager takes a new task
TASK_STATES = {0: "idle", 1: "starting", 2: "running", 3: "pausing", 4: "paused", 5: "resuming",
               6: "cancelling", 7: "cancelled", 8: "failed", 9: "succeeded"}
TASK_TYPES = {0: "idle", 1: "point nav", 2: "high-precision nav", 3: "remote control", 4: "relative move",
              5: "path nav"}
RAILS = {"left traction": "chassis_left_traction_motor_power_state",  # Robot.get_chassis_power_state()
         "right traction": "chassis_right_traction_motor_power_state",
         "left steering": "chassis_left_steering_motor_power_state",
         "right steering": "chassis_right_steering_motor_power_state"}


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


def task_type(s) -> int:
    """PNCTaskState.type (-1 if it isn't there)."""
    if hasattr(s, "state") and not isinstance(s, str):
        return int(getattr(s, "type", -1))
    m = re.search(r"type=(-?\d+)", str(s))
    return int(m.group(1)) if m else -1


def task_line(s) -> str:
    """A PNCTaskState as one readable log line."""
    tid, st, msg = task(s)
    ty = task_type(s)
    return (f"task {tid} state {st} ({TASK_STATES.get(st, '?')}) type {ty} ({TASK_TYPES.get(ty, '?')})"
            + (f" {msg!r}" if msg else ""))


def _int(v) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def readiness(task_state=None, whole_body=None, power=None, errors: Optional[dict] = None) -> dict:
    """Can the base take a move now? Pure, from what Pnc.get_task_state(),
    Robot.get_whole_body_status() and Robot.get_chassis_power_state() returned (None: it couldn't be
    read, `errors[task|whole_body|power]` says why; that blocks, as does a missing field: on 12-08
    the wheels died with no other sign). -> {ready, why: [reasons], task, chassis_error, rails, plug,
    pedal_fault}. pedal_fault (emergency_stop_pedal_fault_state) is info only: 1 on every boot."""
    errors = errors or {}
    why: List[str] = []
    out: dict = {"ready": False, "why": why}
    if task_state is None:
        why.append("can't read the nav task state" + (f": {errors['task']}" if errors.get("task") else ""))
        out["task"] = None
    else:
        tid, st, msg = task(task_state)
        ty = task_type(task_state)
        out["task"] = {"id": tid, "state": st, "type": ty, "name": TASK_STATES.get(st, "?"), "message": msg}
        if st not in TERMINAL:
            why.append(f"the nav task is not idle: {task_line(task_state)}"
                       + (" (stuck cancelling: restart the nav stack or power-cycle)" if st == 6 else ""))
    ce = _int(whole_body.get("chassis_error")) if isinstance(whole_body, dict) else None
    out["chassis_error"] = ce
    if ce is None:
        why.append("can't read chassis_error" + (f": {errors['whole_body']}" if errors.get("whole_body") else ""))
    elif ce != 0:
        why.append(f"chassis_error {ce}")
    have = power is not None
    rails = {k: (_int(getattr(power, f, None)) if have else None) for k, f in RAILS.items()}
    plug = _int(getattr(power, "charge_plug_insert_state", None)) if have else None
    out.update(rails=rails, plug=plug,
               pedal_fault=_int(getattr(power, "emergency_stop_pedal_fault_state", None)) if have else None)
    if not have:
        why.append("can't read the chassis power state" + (f": {errors['power']}" if errors.get("power") else ""))
    else:
        if off := [k for k, v in rails.items() if v != 1]:
            why.append("chassis power rail off: " + ", ".join(f"{k}={rails[k]}" for k in off))
        if plug is None:
            why.append("can't read charge_plug_insert_state")
        elif plug != 0:
            why.append("the charger is plugged in: unplug it first")
    out["ready"] = not why
    return out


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

    def pose_stamped(self) -> Tuple[Optional[Pose], Optional[float]]:
        """(pose(), the transform's own stamp in s or None): nav speed truth dedupes repeated odometry by it."""
        from roplay.runtime.navigation.vendor_nav import stamp_of

        for x in self.tf.get_all_tf_from_base_link():
            if x.child_frame_id == "odom":
                t, q = x.transform.translation, x.transform.rotation
                return base_pose_in_odom((t.x, t.y), (q.x, q.y, q.z, q.w)), stamp_of(x)
        return None, None

    def wait_pose(self, timeout: float = 3.0) -> Optional[Pose]:
        t0 = self.clock()
        while (p := self.pose()) is None and self.clock() - t0 < timeout:  # TF needs ~1 s after it's made
            self.sleep(0.1)
        return p

    def readiness(self) -> dict:
        """readiness() from the robot's read-only getters now (a getter that raises blocks)."""
        got, errs = {}, {}
        for k, f in (("task", lambda: self.pnc.get_task_state()),
                     ("whole_body", lambda: self.robot.get_whole_body_status()),
                     ("power", lambda: self.robot.get_chassis_power_state())):
            try:
                got[k] = f()
            except Exception as e:  # noqa: BLE001
                got[k], errs[k] = None, repr(e)[:120]
        return readiness(got["task"], got["whole_body"], got["power"], errs)

    def base_not_ready(self) -> Optional[str]:
        """Why the base can't take a move now (None = it can), logged. Sends nothing."""
        r = self.readiness()
        if r["ready"]:
            if r["pedal_fault"]:
                self.log(f"[{self.who}] info: emergency_stop_pedal_fault_state={r['pedal_fault']} "
                         "(set on every boot, driving works with it): not blocking")
            return None
        why = "base not ready: " + "; ".join(r["why"])
        self.log(f"[{self.who}] {why}")
        return why

    def not_ready(self) -> Optional[str]:
        """Why it can't drive now (None = it can)."""
        if bad := self.health(self.robot):
            return "robot not healthy: " + "; ".join(bad)
        if why := self.base_not_ready():
            return why
        if self.wait_pose() is None:
            return "no odometry (TF has no odom frame)"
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

    def _cancel(self, tid) -> bool:
        """Ask the vendor to cancel task `tid`. False: the call itself failed (the base may still move)."""
        try:
            self.pnc.cancel_task(tid)
            return True
        except Exception as e:  # noqa: BLE001
            self.log(f"[{self.who}] cancel_task({tid}): {e}")
            return False

    def _cancel_issued(self, before: int, tid: Optional[int]) -> bool:
        """Cancel the move this leg issued. `tid` is its task id once the task state showed it. While it is
        None the state still shows the task from `before` the move: the new one appears a poll or so after
        relative_move returns, and cancelling the old (finished) id would leave the new move running to its
        end. So wait for it to show (up to NEW_TASK_POLLS), then cancel that. False: the cancel call failed,
        or the state couldn't be read to find the task."""
        for _ in range(NEW_TASK_POLLS):
            if tid is not None:
                break
            try:
                tid_now, st, _ = task(self.pnc.get_task_state())
            except Exception as e:  # noqa: BLE001
                self.log(f"[{self.who}] task state unreadable while cancelling: {e}")
                self._cancel(before)
                return False
            if tid_now != before or st == RUNNING:
                tid = tid_now
                break
            self.sleep(POLL_S)
        if tid is None:  # it never showed: the vendor took no move (it ignores < ~1 cm); nothing of ours runs
            self.log(f"[{self.who}] no new task after {NEW_TASK_POLLS * POLL_S:.1f} s: nothing to cancel")
            return True
        return self._cancel(tid)

    def drive_to(self, goal: Pose, max_len: Optional[float] = None) -> DriveResult:
        """Drive to goal (odom): the translation, then the turn. Refuses beyond max_len / a half
        turn; pauses with the gate and drives only what is left on RESUME. Like every motion loop it
        starts only with a fresh dead-man (or the bench opt-out) and as the one mover (the lock is
        given back after the drive unless this process had it already: RESET's home.py must get it)."""
        took = not self.gate.owns_motion()
        try:
            self.gate.require_deadman()
            self.gate.own_motion(self.who)
        except self.gate.MotionStopped as e:
            return DriveResult(False, str(e), stopped=True)
        try:
            return self._drive_to(goal, max_len)
        finally:
            if took:
                self.gate.release_motion()

    def _drive_to(self, goal: Pose, max_len: Optional[float] = None) -> DriveResult:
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
            try:  # what the task manager says after it (a task stuck in 6 refuses every later move)
                after = task_line(self.pnc.get_task_state())
            except Exception as e:  # noqa: BLE001
                after = f"task state unreadable: {e!r}"[:160]
            self.log(f"[{self.who}] drive failed: {why} | after: {after} | not retrying")
            if not kw.get("stopped") and not why.startswith("base not ready"):
                why = f"{why} (after: {after})"
            return DriveResult(False, why, moved=moved(), log=[f"after: {after}"], **kw)

        def what_is_left(turn_leg: bool):
            """The legs still to drive, or None: odometry is gone (nothing to measure the rest from)."""
            p = self.wait_pose()
            if p is None:
                return None
            d = relative_to(p, goal)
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
            if why := self.base_not_ready():  # every leg, a resume too: nothing goes into dead wheels
                return fail(why)
            before = self._issue(*leg)
            t0, tid, seen_new, last = self.clock(), None, False, None
            limit = 8.0 + math.hypot(leg[0], leg[1]) / 0.05 + abs(math.degrees(leg[2])) / 10
            try:
                while True:
                    self.gate.active(self.who)
                    tid_now, st, msg = task(self.pnc.get_task_state())
                    if (tid_now, st, msg) != last:
                        self.log(f"[{self.who}] t={self.clock() - t0:5.2f}s task {tid_now} state {st} {msg!r}")
                        last = (tid_now, st, msg)
                    if tid_now != before or st == RUNNING:
                        seen_new, tid = True, tid_now
                    if bad := self.health(self.robot):
                        self._cancel_issued(before, tid)
                        self.gate.stop("base: " + "; ".join(bad))
                        return fail("robot error while driving: " + "; ".join(bad), fatal=True)
                    if gate := self.gate.state():
                        cancelled = self._cancel_issued(before, tid)
                        if gate[0] != "pause":
                            return fail(f"{gate[0]}: {gate[1]}" + ("" if cancelled else " (the cancel call failed: "
                                                                                       "check the base stopped)"),
                                        stopped=True)
                        if not cancelled:  # can't tell the base stopped: nothing more is sent
                            self.gate.stop("base: couldn't cancel its move on PAUSE")
                            return fail("couldn't cancel the base's move on PAUSE (cancel_task failed): stopped",
                                        fatal=True)
                        self.log(f"[{self.who}] PAUSE ({gate[1]}): task cancelled, waiting")
                        while (gate := self.gate.state()) and gate[0] == "pause":
                            self.gate.active(self.who)
                            self.sleep(POLL_S)
                        if gate:
                            return fail(f"{gate[0]} while paused: {gate[1]}", stopped=True)
                        self.sleep(SETTLE_S)  # the wheels settle before measuring what is left
                        # everything that is left, from odometry: the rest of this leg and, after a translation,
                        # the turn (already in what_is_left: the queued turn leg on top of it turned the base twice)
                        left = what_is_left(turn_leg)
                        if left is None:
                            return fail("lost odometry while paused (TF has no odom frame): not resuming", fatal=True)
                        todo = left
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
                        self._cancel_issued(before, tid)
                        return fail(f"no result after {limit:.0f} s: cancelled")
                    self.sleep(POLL_S)
            except BaseException:
                # anything that ends this loop early (a GDK read that raises, Ctrl-C, SIGTERM): the vendor would
                # finish the move on its own with nobody watching the gate. Cancel it, then let it out.
                self._cancel_issued(before, tid)
                raise
        self.sleep(SETTLE_S)
        m, p1 = moved(), self.wait_pose()
        if m is None or p1 is None:
            return DriveResult(False, "lost odometry at the end of the drive (TF has no odom frame)", fatal=True)
        left = relative_to(p1, goal)
        return DriveResult(True, f"moved {m[0] * 100:+.1f} cm ahead, {m[1] * 100:+.1f} cm left, {m[2]:+.1f} deg"
                           f" ({math.hypot(left[0], left[1]) * 100:.1f} cm, {math.degrees(left[2]):+.1f} deg from the goal)",
                           moved=m, left=[round(left[0], 4), round(left[1], 4), round(math.degrees(left[2]), 2)])
