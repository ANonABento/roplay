"""Drive the base: one small relative move, or to a station, under the motion gate (run ON the Thor).

    source ~/app/env.sh ~/app && python3 drive.py check                    # could it drive now? moves nothing
    source ~/app/env.sh ~/app && python3 drive.py move DX DY [DYAW_DEG]    # base_link: +x ahead, +y left
    source ~/app/env.sh ~/app && python3 drive.py to X Y YAW_DEG           # a pose in odometry (a station)

The console runs it for the Navigation pane's drive buttons (gate opened for the move, START after).
Each leg is the vendor's `Pnc.relative_move` ("small translation, simple obstacle stop, no
avoidance"): translation first, then the turn, each its own task. The vendor controller brakes for
obstacles itself; on top of that the gate is checked every 50 ms: PAUSE cancels the task (the base
brakes) and RESUME drives what is left (from odometry, never further than asked); STOP, a lost
heartbeat or a robot error cancels for good. "collision wait time exceeded" means the base's own
check is blocked (on 11-28 only a robot restart cleared it): reported, never retried.
Limits: MAX_STEP per leg, MAX_TURN, MAX_TRIP to a station; the charger must be unplugged.
Known from 11-28: a move overshoots ~4-6 cm (the drive), moves under ~1 cm are ignored. The last
line printed is `RESULT {json}` (ok, why, moved: [dx, dy, dyaw_deg] by odometry, blocked, fatal).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time

MAX_STEP = 0.5  # m, one leg
MAX_TURN = 90.0  # deg, one leg
MAX_TRIP = 2.0  # m, to a station (odometry drifts; there is no map)
MIN_MOVE, MIN_TURN = 0.01, 2.0  # m, deg: smaller is left out (the base ignores < ~1 cm anyway)
RUNNING, FAILED, SUCCEEDED = 2, 8, 9  # PNCTaskState.state, as seen on 11-28
BLOCKED = "collision wait time exceeded"


def result(**kw) -> None:
    print("RESULT " + json.dumps(kw), flush=True)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def task(s) -> tuple[int, int, str]:
    """(id, state, message) of a PNCTaskState (attributes, or its repr as logged on 11-28)."""
    if hasattr(s, "state") and not isinstance(s, str):
        return int(getattr(s, "id", -1)), int(s.state), str(getattr(s, "message", "") or "")
    m = re.search(r"id=(-?\d+), state=(-?\d+).*message='(.*)'", str(s))
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else (-1, -1, str(s))


def legs(dx: float, dy: float, dyaw: float) -> list[tuple[float, float, float]]:
    """The relative moves to send: the translation, then the turn (rad); tiny parts left out."""
    out = []
    if math.hypot(dx, dy) >= MIN_MOVE:
        out.append((dx, dy, 0.0))
    if abs(math.degrees(dyaw)) >= MIN_TURN:
        out.append((0.0, 0.0, dyaw))
    return out


def relative_to(pose, goal) -> tuple[float, float, float]:
    """goal (x, y, yaw in odom) seen from pose: (dx, dy in base_link, dyaw)."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    wx, wy = goal[0] - x, goal[1] - y
    return c * wx + s * wy, -s * wx + c * wy, wrap(goal[2] - th)


def check_limits(dx: float, dy: float, dyaw: float, trip: bool = False) -> str | None:
    if not all(math.isfinite(v) for v in (dx, dy, dyaw)):
        return "not a number"
    if math.hypot(dx, dy) > (MAX_TRIP if trip else MAX_STEP):
        return f"{math.hypot(dx, dy):.2f} m is over the {MAX_TRIP if trip else MAX_STEP} m limit"
    if abs(math.degrees(dyaw)) > (180.0 if trip else MAX_TURN):
        return f"a {math.degrees(dyaw):.0f} deg turn is over the {MAX_TURN:.0f} deg limit"
    return None


def main(argv) -> int:
    if len(argv) < 2 or argv[1] not in ("check", "move", "to"):
        print(__doc__)
        return 2
    cmd = argv[1]
    try:
        nums = [float(x) for x in argv[2:]]
    except ValueError:
        result(ok=False, why="numbers please")
        return 2
    if cmd == "move" and len(nums) not in (2, 3) or cmd == "to" and len(nums) != 3:
        print(__doc__)
        return 2
    if cmd == "move":
        dx, dy, dyaw = nums[0], nums[1], math.radians(nums[2] if len(nums) > 2 else 0.0)
        if (bad := check_limits(dx, dy, dyaw)):
            result(ok=False, why=bad)
            return 1
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import motion_gate
    from g2common import gdk, health
    from g2math import base_pose_in_odom

    with gdk() as g:
        robot, tf, pnc = g.Robot(), g.TF(), g.Pnc()

        def pose():
            for x in tf.get_all_tf_from_base_link():
                if x.child_frame_id == "odom":
                    t, q = x.transform.translation, x.transform.rotation
                    return base_pose_in_odom((t.x, t.y), (q.x, q.y, q.z, q.w))
            return None

        for _ in range(30):  # TF needs ~1 s after it is created
            if pose() is not None:
                break
            time.sleep(0.1)
        p0 = pose()

        def moved():
            p = pose()
            if p is None or p0 is None:
                return None
            d = relative_to(p0, p)
            return [round(d[0], 4), round(d[1], 4), round(math.degrees(d[2]), 2)]

        why = None
        if (bad := health(robot)):
            why = "robot not healthy: " + "; ".join(bad)
        elif int(getattr(robot.get_chassis_power_state(), "charge_plug_insert_state", 0)) == 1:
            why = "the charger is plugged in: unplug it first"
        elif p0 is None:
            why = "no odometry (TF has no odom frame)"
        else:
            tid, st, msg = task(pnc.get_task_state())
            if st == RUNNING:
                why = f"the base is already running a task (id {tid})"
        if why:
            result(ok=False, why=why, blocked=False, fatal=False)
            return 1
        if cmd == "check":
            result(ok=True, why="ready to drive", pose=[round(p0[0], 4), round(p0[1], 4), round(math.degrees(p0[2]), 2)])
            return 0
        goal = (p0[0], p0[1], p0[2])
        if cmd == "move":
            c, s = math.cos(p0[2]), math.sin(p0[2])
            goal = (p0[0] + c * dx - s * dy, p0[1] + s * dx + c * dy, wrap(p0[2] + dyaw))
        else:
            goal = (nums[0], nums[1], math.radians(nums[2]))
            r = relative_to(p0, goal)
            if (bad := check_limits(*r, trip=True)):
                result(ok=False, why="station too far: " + bad, blocked=False, fatal=False)
                return 1
        asked = relative_to(p0, goal)

        def issue(dx_, dy_, dyaw_):
            req = g.NaviReq()
            req.target.position.x, req.target.position.y, req.target.position.z = dx_, dy_, 0.0
            req.target.orientation.x = req.target.orientation.y = 0.0
            req.target.orientation.z, req.target.orientation.w = math.sin(dyaw_ / 2), math.cos(dyaw_ / 2)
            before = task(pnc.get_task_state())[0]
            pnc.relative_move(req)
            return before

        def cancel(tid):
            try:
                pnc.cancel_task(tid)
            except Exception as e:  # noqa: BLE001
                print(f"[drive] cancel_task({tid}): {e}", flush=True)

        def what_is_left(turn_leg: bool):
            d = relative_to(pose(), goal)
            if turn_leg:
                return [(0.0, 0.0, d[2])] if abs(math.degrees(d[2])) >= MIN_TURN else []
            n, full = math.hypot(d[0], d[1]), math.hypot(asked[0], asked[1])
            if n > full > 0:  # a resume never goes further than asked
                d = (d[0] * full / n, d[1] * full / n, d[2])
            return legs(*d)

        todo = legs(*asked)
        print(f"[drive] {cmd}: {len(todo)} leg(s) {[tuple(round(v, 3) for v in l) for l in todo]}", flush=True)
        while todo:
            leg = todo.pop(0)
            turn_leg = leg[0] == leg[1] == 0.0
            if (gate := motion_gate.state()):
                result(ok=False, why=f"gate {gate[0]}: {gate[1]}", moved=moved(), blocked=False, fatal=False)
                return 1
            before = issue(*leg)
            t0, tid, seen_new, last = time.time(), None, False, None
            limit = 8.0 + math.hypot(leg[0], leg[1]) / 0.05 + abs(math.degrees(leg[2])) / 10
            while True:
                motion_gate.active("drive.py")
                tid_now, st, msg = task(pnc.get_task_state())
                if (tid_now, st, msg) != last:
                    print(f"[drive] t={time.time() - t0:5.2f}s task {tid_now} state {st} {msg!r}", flush=True)
                    last = (tid_now, st, msg)
                if tid_now != before or st == RUNNING:
                    seen_new, tid = True, tid_now
                if (bad := health(robot)):
                    cancel(tid if tid is not None else tid_now)
                    motion_gate.stop("base: " + "; ".join(bad))
                    result(ok=False, why="robot error while driving: " + "; ".join(bad), moved=moved(), blocked=False, fatal=True)
                    return 1
                if (gate := motion_gate.state()):
                    cancel(tid if tid is not None else tid_now)
                    if gate[0] != "pause":
                        result(ok=False, why=f"{gate[0]}: {gate[1]}", moved=moved(), blocked=False, fatal=False)
                        return 1
                    print(f"[drive] PAUSE ({gate[1]}): task cancelled, waiting", flush=True)
                    while (gate := motion_gate.state()) and gate[0] == "pause":
                        motion_gate.active("drive.py")
                        time.sleep(0.05)
                    if gate:
                        result(ok=False, why=f"{gate[0]} while paused: {gate[1]}", moved=moved(), blocked=False, fatal=False)
                        return 1
                    time.sleep(1.0)  # the wheels settle (parking roll) before measuring what is left
                    todo = what_is_left(turn_leg) + todo
                    print(f"[drive] RESUME: {[tuple(round(v, 3) for v in l) for l in todo]}", flush=True)
                    break
                if BLOCKED in msg and seen_new:
                    cancel(tid)
                    result(ok=False, blocked=True, moved=moved(), fatal=False,
                           why="base blocked: its own obstacle check refused (collision wait time exceeded). "
                               "Look around it; if nothing is there, on 11-28 only a robot restart cleared this")
                    return 1
                if seen_new and st == FAILED:
                    result(ok=False, why=f"the base refused: {msg or 'task failed'}", moved=moved(), blocked=False, fatal=False)
                    return 1
                if seen_new and st == SUCCEEDED:
                    break
                if time.time() - t0 > limit:
                    cancel(tid if tid is not None else tid_now)
                    result(ok=False, why=f"no result after {limit:.0f} s: cancelled", moved=moved(), blocked=False, fatal=False)
                    return 1
                time.sleep(0.05)
        time.sleep(1.0)  # the parking roll (~3-4 cm on 11-28) is part of what moved
        m = moved()
        left = relative_to(pose(), goal)
        result(ok=True, why=f"moved {m[0] * 100:+.1f} cm ahead, {m[1] * 100:+.1f} cm left, {m[2]:+.1f} deg"
               f" ({math.hypot(left[0], left[1]) * 100:.1f} cm, {math.degrees(left[2]):+.1f} deg from the goal)",
               moved=m, left=[round(left[0], 4), round(left[1], 4), round(math.degrees(left[2]), 2)], blocked=False, fatal=False)
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
