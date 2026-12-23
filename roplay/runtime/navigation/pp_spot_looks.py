"""pp_spot's head looks: on the robot (the head servo stream + the head depth feed) and on the fake's ping pong room
twin (rendered frames), for scripts/nav_robot.py `pp-spot` (nav-fix1, 12-22).

`robot_look(send, read, gate, frames, pose)` -> look(yaw, pitch): the head moved there at the maker's speed
(nav_gaze.HeadMotion: HEAD_VEL / HEAD_ACC, the vendor envelope), held SETTLE_S, then the head feed's newest depth frame
(its own joints at exposure: the camera model) and the map pose. Every head tick checks the gate (STOP / PAUSE /
dead-man: nav_gaze.gate_refuses) -- a refusal ends the look (None) and the head stays where it is.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, Optional, Tuple

from roplay.runtime.navigation.places import Pose

SETTLE_S = 0.4  # s the head holds before the frame is read (the feed's 10 Hz frame + the servo's settle)
MOVE_MAX_S = 6.0  # s for one head move (a yaw 1.2 -> -1.2 at the maker's ~0.66 rad/s is ~4 s)
DT = 0.05  # s, the head stream's tick
FRESH_S = 0.35  # s: a frame read must be newer than the hold's start by this (a frame from before the head stopped)


def robot_look(send, read, gate, frames: Callable[[], object], pose: Callable[[], Optional[Pose]],
               sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
               log: Callable[[str], None] = print):
    """(yaw, pitch) -> (HeadFrames, map pose) or None (module doc). Ends with the head where the last look left it."""
    from roplay.runtime.navigation.nav_gaze import HeadMotion, gate_refuses, head_record

    q = [float(x) for x in read()]
    head = HeadMotion(q[0], q[2])

    def look(yaw: float, pitch: float) -> Optional[Tuple[object, Pose]]:
        t0, last = clock(), clock()
        roll = float(read()[1])
        while True:
            now = clock()
            if now - t0 > MOVE_MAX_S:
                log(f"pp_spot: the head didn't reach ({yaw:+.2f}, {pitch:+.2f}) in {MOVE_MAX_S:.0f} s")
                return None
            why = gate_refuses(gate, None)
            if why is not None:
                log(f"pp_spot: head look refused: {why}")
                return None
            step = min(0.25, max(DT, now - last))
            last = now
            cy, cp = head.step(yaw, pitch, step)
            head_record(gate, "pp_spot look")
            rc = send(cy, roll, cp, DT)
            if rc not in (0, None):
                log(f"pp_spot: the vendor refused the head step ({rc})")
                return None
            sleep(DT)
            want_y = max(head.yaw.lo, min(head.yaw.hi, yaw))
            want_p = max(head.pitch.lo, min(head.pitch.hi, pitch))
            if head.yaw.v == 0.0 and head.pitch.v == 0.0 and abs(head.yaw.p - want_y) < 1e-3 \
                    and abs(head.pitch.p - want_p) < 1e-3:
                break
        t_hold = clock()
        while clock() - t_hold < SETTLE_S:
            send(head.yaw.p, roll, head.pitch.p, DT)
            sleep(DT)
        head_record(gate, None)
        f = frames()
        p = pose()
        if f is None or p is None:
            log("pp_spot: no head frame / map pose for the look")
            return None
        return f, p
    return look


def twin_look(sim, world, wait: Callable[[threading.Event, float], None], pose: Callable[[], Optional[Pose]]):
    """The fake's look: a head depth frame rendered from the twin where the fake base truly is (world.true), at the
    eyes' crouch-carry camera (simbench_people.RobotEyesFeed's model), after the head's ~0.8 s turn."""
    from roplay.runtime.navigation.simbench_people import RobotEyesFeed

    class _R:
        pass
    r = _R()
    r.sim = sim
    eyes = RobotEyesFeed(r)
    ev = threading.Event()

    def look(yaw: float, pitch: float):
        wait(ev, 0.8)
        p = pose()
        if p is None:
            return None
        return eyes.frames(world.true, yaw, pitch), p
    return look


def end_person(fit, robot_xy: Tuple[float, float], end: str) -> Optional[Tuple[float, float]]:
    """--end near / far: the person's end given by hand (near: the end nearer the robot is theirs), as a map point
    1 m past that end line on the axis (pp_spot only needs which end)."""
    if end not in ("near", "far"):
        return None
    ux, uy = math.cos(fit.axis), math.sin(fit.axis)
    s = 1.0 if (robot_xy[0] - fit.x) * ux + (robot_xy[1] - fit.y) * uy >= 0 else -1.0
    if end == "far":
        s = -s
    from roplay.runtime.navigation.table_fit import PP_L

    return fit.x + s * ux * (PP_L / 2 + 1.0), fit.y + s * uy * (PP_L / 2 + 1.0)


__all__ = ["end_person", "robot_look", "twin_look"]
