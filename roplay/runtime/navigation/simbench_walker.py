"""The nav sim bench's walking person (moved from simbench_world, sim2-realism 12-22; simbench_world re-exports it):
waypoints at a speed, leading (follow) or passing politely (give way), and -- sim2-realism -- how people really walk:
stopping, turning round to look back, hesitating near the robot (`behave`). Its body is simbench_people's (the
articulated person) or the old boxes (simbench_world.BenchSim.move_person).
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.simbench_rooms import PersonSpec


def body_clear(robot: Pose, xy: Tuple[float, float]) -> float:
    from roplay.runtime.navigation.simbench_world import body_clear as bc

    return bc(robot, xy)


class Walker:
    """A person walking waypoints at a speed. `lead`: they wait while the robot is more than LEAD_WAIT m behind (a
    person leading it: follow); `polite`: they never step within KEEP of the robot's centre -- passing it, they step
    to their right instead (give way: a person walking at it)."""

    LEAD_WAIT = 3.0
    KEEP = 0.75  # m centre to centre (the base's 0.40 m front + a step)
    PASS_SIDE = 0.95  # m off the robot's centre a passing person walks by (its 0.33 half width + ~0.6 m)
    # nav-goto2 bench fix (orchestrator 12-18): a leading walker whose route turns back through the robot walks round it
    # as the polite one does. Before, it stopped at KEEP and waited -- and with the robot reversing only over floor it
    # drove forward (nav-overnight), the two deadlocked: follow 0 of 12 for a reason not in the follow code. False: the
    # old walker (A/B)
    LEAD_PASSES = __import__("os").environ.get("ROPLAY_BENCH_LEAD_PASSES", "1") != "0"
    # nav-follow3 (12-18): the walker as a person walks. (1) A step never takes their body nearer the robot's footprint
    # than WALK_CLEAR (the footprint turned to the robot's heading, not KEEP centre to centre: at 0.75 m the base's
    # corners, 0.52 m out, met a torso 0.22 m across -- a walker could step into a robot that stood still); blocked,
    # they step aside (their right first), else wait. (2) A leader skips a waypoint within LEAD_SKIP of the robot (the
    # route generator doesn't know where the robot stands: proc 7's first waypoint was 0.11 m from home, and the walker
    # circled the robot at 0.76 m for 40 s trying to reach it). (3) Their (x, y) is the body's centre (BenchSim).
    # ROPLAY_BENCH_WALKER2=0: the walker before (A/B)
    WALK2 = __import__("os").environ.get("ROPLAY_BENCH_WALKER2", "1") != "0"
    WALK_CLEAR = 0.25  # m body to the base's footprint: the least a walking person leaves (a pass in a narrow room;
    #                    above follow's 0.20 m person-gap bar, so a pass the walker chose doesn't fail the robot)
    LEAD_SKIP = 1.0  # m: a leader's waypoint this near the robot's centre is skipped (they don't walk to where it stands)
    PASS_BEYOND = 0.5  # m past the robot's centre the pass aims (along their way)
    SIDESTEP = tuple(math.radians(a) for a in (-30, 30, -60, 60, -90, 90))  # step turns tried when blocked (right first)

    # sim2-realism (12-22): how a person walks beyond the route. "plain": as before. "stop": stands 1-3 s at each
    # waypoint; "turn": at each waypoint turns round to look back at the robot for 1-2 s; "hesitate": once the robot is
    # within HESITATE_R ahead-ish of them, stops 0.5-1.5 s (at most every 6 s); "mixed": each of those at random
    HESITATE_R = 1.5  # m
    BEHAVES = ("plain", "stop", "turn", "hesitate", "mixed")

    def __init__(self, spec: PersonSpec, mode: str = "route", behave: str = "plain", seed: int = 0):
        self.spec, self.mode = spec, mode
        self.behave = behave
        self.brng = np.random.default_rng([seed, 4242])
        self.hold_until = -math.inf
        self.last_hes = -math.inf
        self.face: Optional[float] = None  # a heading the body turns to (None: the way they walk)
        # m their body reaches beyond the box person (simbench_rooms.person_solids) they keep WALK_CLEAR with: an
        # articulated person's arms, coat or bag (set by the monitor from simbench_people; 0 for the boxes)
        self.extra_r = 0.0
        self.xy = (spec.x, spec.y)
        self.k = 0
        self.t: Optional[float] = None
        self.hist: List[Tuple[float, Tuple[float, float]]] = []
        self.path_m = 0.0
        self.start_t: float = 0.0
        self.active = True

    def _held(self, t: float, robot: Pose) -> bool:
        """The behaviour's pauses (class doc): True while the person stands."""
        if self.behave == "plain":
            return False
        if self.k != getattr(self, "_k_seen", 0):  # (a waypoint was reached on the last step)
            self._k_seen = self.k
            b = self.behave if self.behave in ("stop", "turn") else \
                str(self.brng.choice(["stop", "turn", "none"])) if self.behave == "mixed" else "none"
            if b == "stop":
                self.hold_until = t + float(self.brng.uniform(1.0, 3.0))
            elif b == "turn":
                self.hold_until = t + float(self.brng.uniform(1.0, 2.0))
                self.face = math.atan2(robot[1] - self.xy[1], robot[0] - self.xy[0])
        if t < self.hold_until:
            return True
        self.face = None
        if self.behave in ("hesitate", "mixed") and t - self.last_hes > 6.0 and \
                math.dist(self.xy, robot[:2]) < self.HESITATE_R and (self.behave == "hesitate" or self.brng.random() < 0.5):
            self.last_hes = t
            self.hold_until = t + float(self.brng.uniform(0.5, 1.5))
            return True
        return False

    def seen(self, lag: float) -> Tuple[float, float]:
        if not self.hist or lag <= 0:
            return self.xy
        want = self.hist[-1][0] - lag
        for t, xy in reversed(self.hist):
            if t <= want:
                return xy
        return self.hist[0][1]

    def advance(self, t: float, robot: Pose) -> None:
        self.hist.append((t, self.xy))
        del self.hist[:-80]
        if self.t is None:
            self.t = t
            return
        dt, self.t = t - self.t, t
        if t < self.start_t or self.k >= len(self.spec.walk) or self._held(t, robot):
            return
        rx, ry = robot[:2]
        if self.mode == "lead" and math.dist(self.xy, (rx, ry)) > self.LEAD_WAIT:
            return
        if self.WALK2 and self.mode == "lead":
            while self.k < len(self.spec.walk) and math.dist(self.spec.walk[self.k], (rx, ry)) < self.LEAD_SKIP:
                self.k += 1
            if self.k >= len(self.spec.walk):
                return
        tx, ty = self.spec.walk[self.k]
        passes = self.mode == "polite" or (self.mode == "lead" and self.LEAD_PASSES)
        way = (tx, ty)  # the waypoint (a pass re-aims at a spot beside the robot: reaching that isn't reaching it)
        if passes:
            # a person walking at the robot passes it: while it is ahead of them within 2.5 m and nearer their line
            # than PASS_SIDE, they walk for the spot PASS_SIDE to their right of it (re-aimed every step: it moves)
            hx, hy = tx - self.xy[0], ty - self.xy[1]
            L = math.hypot(hx, hy)
            if L > 1e-6:
                hx, hy = hx / L, hy / L
                f = (rx - self.xy[0]) * hx + (ry - self.xy[1]) * hy
                lat = -(rx - self.xy[0]) * hy + (ry - self.xy[1]) * hx  # + : the robot to their left
                if 0.0 < f < 2.5 and lat > -self.PASS_SIDE and (not self.WALK2 or f < L):
                    tx, ty = rx + hy * self.PASS_SIDE, ry - hx * self.PASS_SIDE
                    if self.WALK2:  # (aim PASS_BEYOND past the robot's centre: the spot right beside it was a fixed
                        # point once the walker stood on it -- the robot still "ahead" by a hair -- and they stood there)
                        tx, ty = tx + hx * self.PASS_BEYOND, ty + hy * self.PASS_BEYOND
        d = math.dist(self.xy, (tx, ty))
        step = self.spec.speed * dt
        if d <= step:
            nxt, done = (tx, ty), True
        else:
            nxt, done = (self.xy[0] + step * (tx - self.xy[0]) / d, self.xy[1] + step * (ty - self.xy[1]) / d), False
        if self.WALK2:
            c0 = body_clear(robot, self.xy) - self.extra_r
            if body_clear(robot, nxt) - self.extra_r < self.WALK_CLEAR and body_clear(robot, nxt) - self.extra_r < c0:
                hx, hy = (tx - self.xy[0]) / max(d, 1e-9), (ty - self.xy[1]) / max(d, 1e-9)
                for a in self.SIDESTEP:
                    ca, sa = math.cos(a), math.sin(a)
                    cand = (self.xy[0] + step * (ca * hx - sa * hy), self.xy[1] + step * (sa * hx + ca * hy))
                    cc = body_clear(robot, cand) - self.extra_r
                    if cc >= self.WALK_CLEAR or cc >= c0:
                        nxt, done = cand, False
                        break
                else:
                    return  # (boxed against the robot: they wait)
            self.path_m += math.dist(self.xy, nxt)
            self.xy = nxt
            if done and (tx, ty) == way:
                self.k += 1
            return
        if math.dist(nxt, (rx, ry)) < self.KEEP and math.dist(nxt, (rx, ry)) < math.dist(self.xy, (rx, ry)):
            if not passes:
                return  # (a person doesn't walk into the robot: they wait)
            # step to their right of the way they walk
            hx, hy = (tx - self.xy[0]) / max(d, 1e-9), (ty - self.xy[1]) / max(d, 1e-9)
            nxt, done = (self.xy[0] + step * hy, self.xy[1] - step * hx), False
            if math.dist(nxt, (rx, ry)) < math.dist(self.xy, (rx, ry)):
                return
        self.path_m += math.dist(self.xy, nxt)
        self.xy = nxt
        if done:
            self.k += 1


__all__ = ["Walker"]
