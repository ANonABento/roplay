"""Drive the base: one small relative move, or to a station, under the motion gate (run ON the Thor).

    source ~/app/env.sh ~/app && python3 drive.py check                    # could it drive now? moves nothing
    source ~/app/env.sh ~/app && python3 drive.py move DX DY [DYAW_DEG]    # base_link: +x ahead, +y left
    source ~/app/env.sh ~/app && python3 drive.py to X Y YAW_DEG           # a pose in odometry (a station)

The console runs it for the Navigation pane's drive buttons (gate opened for the move, START after).
The loop lives in g2base.py (RealG2 drives with it too). Each leg is the vendor's
`Pnc.relative_move` ("small translation, simple obstacle stop, no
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
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g2base import (BLOCKED, FAILED, MAX_STEP, MAX_TRIP, MAX_TURN, MIN_MOVE, MIN_TURN, RUNNING,  # noqa: E402,F401
                  SUCCEEDED, Base, check_limits, legs, relative_to, task, wrap)


def result(**kw) -> None:
    print("RESULT " + json.dumps(kw), flush=True)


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
    import motion_gate
    from g2common import gdk, health

    with gdk() as g:
        base = Base(g, g.Robot(), g.TF(), g.Pnc(), motion_gate, health,
                    log=lambda s: print(s, flush=True), who="drive.py")
        if why := base.not_ready():
            result(ok=False, why=why, blocked=False, fatal=False)
            return 1
        p0 = base.pose()
        if cmd == "check":
            result(ok=True, why="ready to drive", pose=[round(p0[0], 4), round(p0[1], 4), round(math.degrees(p0[2]), 2)])
            return 0
        if cmd == "move":
            c, s = math.cos(p0[2]), math.sin(p0[2])
            goal = (p0[0] + c * dx - s * dy, p0[1] + s * dx + c * dy, wrap(p0[2] + dyaw))
        else:
            goal = (nums[0], nums[1], math.radians(nums[2]))
            if (bad := check_limits(*relative_to(p0, goal), trip=True)):
                result(ok=False, why="station too far: " + bad, blocked=False, fatal=False)
                return 1
        r = base.drive_to(goal)
        out = dict(ok=r.ok, why=r.why, moved=r.moved, blocked=r.blocked, fatal=r.fatal)
        if r.ok:
            out["left"] = r.left
        result(**out)
        return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
