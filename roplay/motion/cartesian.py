"""Straight-line gripper moves on any Robot backend: rehearse the line as joint sets (IK every cm,
one arm shape), then stream them through robot.servo (so every tick passes the same safety checks
as everything else). What runs is what was rehearsed."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mink
import numpy as np

from roplay.motion.ik import ArmIK
from roplay.motion.shared import GRASP_TOL_M
from roplay.robot.interface import Robot

TCP_SPEED = 0.10  # m/s default; slow until the real arm's tracking is measured
TCP_TURN = 0.6  # rad/s
PEAK = 1.5  # the hand's peak speed / turn rate on a rehearsed line, x the mean rates above (as the old ease had it)


PATH_STEP = 0.01  # m between rehearsed points on a straight move
PATH_TURN = 0.05  # rad
PATH_JUMP = 0.25  # rad: a bigger joint change between neighbouring points = the arm switched shape
PATH_TOL = GRASP_TOL_M  # m: a rehearsed point this close to its target counts (the arm's edge of reach; = the grab's MEAS_GRASP_TOL: shared)
from roplay.motion.ik import COLLISION_GAP as START_GAP_LOOK  # noqa: E402 -- a move that starts closer than the
#   gate's REHEARSE_GAP to something may stay that close ...
GAP_SLACK = 0.002  # m: ... give or take this, never closer
SPLIT = 4  # parts a big step is split in, to tell a fast smooth turn from a change of shape
FALLBACK_VEL_SHARE = 0.7  # of the cap: a move_tcp with no timed plan streams at most this (A; MOT-31, was a bare 0.7)


def straight_path(ik: ArmIK, start: dict, p0, q0, p1, q1, frame: str, ignore: Sequence[str] = (),
                  orient: bool = True, tol: float = PATH_TOL) -> Optional[list]:
    """Rehearse a straight TCP line: IK solved every PATH_STEP m / PATH_TURN rad, each from the last
    solution, so the joints stay on one arm shape. Returns the joint sets (start first), or None
    if a point can't be solved or the arm would have to jump (another shape)."""
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    m = max(1, math.ceil(max(dist / PATH_STEP, ang / PATH_TURN)))
    R0, R1 = mink.SO3(q0), mink.SO3(q1)
    delta = (R0.inverse() @ R1).log()

    def pose(a):
        return p0 + a * (p1 - p0), (R0 @ mink.SO3.exp(a * delta)).wxyz

    return _rehearse(ik, start, [pose(k / m) for k in range(1, m + 1)], frame, ignore, orient,
                     between=lambda i, f: pose((i + f) / m), tol=tol)


def _rehearse(ik: ArmIK, start: dict, poses, frame: str, ignore: Sequence[str], orient: bool = True,
              between=None, tol: float = 0.0, natural: bool = False) -> Optional[list]:
    """IK at each pose from the last solution. A step whose joints move more than PATH_JUMP is
    split in SPLIT parts (poses from `between(i, f)`, f in 0..1 past pose i-1): if every part moves
    less than half that, the arm is turning fast but smoothly (near a wrist singularity, a top-down
    hand), not changing shape, and the parts are kept. `tol`: a pose missed by at most this much
    (and nothing else wrong) counts as reached."""
    path = [dict(start)]
    start_gap = None

    def near_ok(r) -> bool:
        """Only 'misses by' (within tol) and 'arm N mm from something' problems, and the arm no
        closer to anything than where the move started (a hand that starts by the item or the
        table edge may move along it or away from it)."""
        nonlocal start_gap
        for pr in r.problems:
            if pr.startswith("misses by"):
                if r.pos_err > tol:
                    return False
            elif not (pr.startswith("arm ") and pr.endswith("from something")):
                return False
        if any(pr.startswith("arm ") for pr in r.problems):
            saved = ik.cfg.q.copy()
            if start_gap is None:
                ik.set_joints(start)
                start_gap = ik.min_gap(ignore)
            ik.set_joints(r.q)
            gap = ik.min_gap(ignore)
            ik.cfg.update(saved)
            if gap < min(start_gap, START_GAP_LOOK) - GAP_SLACK:
                return False
        return True

    def solve(p, q, seed):
        r = ik.solve(p, q if orient else None, frame=frame, seed=seed, ignore=ignore, natural=natural, max_iters=120)
        if not r.ok and near_ok(r):
            r.ok = True  # at the edge of reach, or sliding along something it started next to
        return r

    def jump(qa, qb):
        return max(abs(qb[j] - qa[j]) for j in ik.joints)

    for i, (p, q) in enumerate(poses):
        r = solve(p, q, path[-1])
        if r.ok and jump(path[-1], r.q) <= PATH_JUMP:
            path.append(r.q)
            continue
        if not r.ok or between is None:
            return None
        parts = []
        for k in range(1, SPLIT + 1):
            pk, qk = between(i, k / SPLIT)
            rk = solve(pk, qk, parts[-1] if parts else path[-1])
            if not rk.ok or jump(parts[-1] if parts else path[-1], rk.q) > PATH_JUMP / 2:
                return None
            parts.append(rk.q)
        path += parts
    return path


def rehearse_poses(ik: ArmIK, start: dict, poses, frame: str = "world", ignore: Sequence[str] = (),
                   natural: bool = False, tol: float = 0.0) -> Optional[list]:
    """Rehearse a TCP path through `poses` [(pos, wxyz), ...] (each a cm or a few degrees from the
    last; the first is where the hand starts): IK at every pose from the last solution, one arm
    shape. Returns the joint sets (start first) or None. Nothing moves. `natural`: the IK keeps
    pulling the elbow low as the hand goes (an arm lowered the way a person does)."""
    def between(i, f):
        (pa, qa), (pb, qb) = poses[i], poses[i + 1]
        Ra = mink.SO3(np.asarray(qa, float))
        d = (Ra.inverse() @ mink.SO3(np.asarray(qb, float))).log()
        return np.asarray(pa, float) + f * (np.asarray(pb, float) - np.asarray(pa, float)), (Ra @ mink.SO3.exp(f * d)).wxyz

    return _rehearse(ik, start, [(np.asarray(p, float), np.asarray(q, float)) for p, q in poses[1:]], frame, ignore,
                     between=between, natural=natural, tol=tol)


def servo_path(robot: Robot, ik: ArmIK, path: list, dist: float = 0.0, ang: float = 0.0,
               speed: float = TCP_SPEED, classes=None) -> None:
    """Stream rehearsed joint sets as one move (no stop at the corners), timed by roplay.motion.timing:
    time-optimal under the joint speed / acceleration limits and, per segment, the hand's speed and turn
    rate. `speed` / TCP_TURN were the old ease's mean rates, whose peak was 1.5x that: the hand's peak
    stays there (PEAK x speed), it just gets there in a fraction of a second instead of over the whole
    move. `dist` / `ang`: kept for callers (the segments' own TCP lengths set the time now). `classes`: the speed
    class (roplay.robot.speed_policy; None: the profile's default, approach), or "reach": transit, then approach
    for the hand's last speed_classes.approach_dist_m."""
    from roplay.motion import timing

    if len(path) < 2:
        return
    poses = [ik.fk(q, frame="world") for q in path]
    Q = np.array([[q[j] for j in ik.joints] for q in path], float)
    caps = timing.tcp_caps(poses, speed=PEAK * speed, turn=PEAK * TCP_TURN, Q=Q)
    if classes == "reach":
        from roplay.robot import speed_policy

        classes = timing.tail_classes(poses, speed_policy.approach_dist(robot.profile))
    timing.stream(robot, ik.joints, Q, sd_max=caps, classes=classes)  # (a start a hair past a joint's range: clipped in)
    ik.set_joints(path[-1])


def timing_default_vel(robot: Robot) -> float:
    """The default speed class's joint speed (rad/s) on `robot` now (an unrehearsed fallback stream's ceiling)."""
    from roplay.motion import timing
    from roplay.robot import speed_policy

    cap = timing.limits_for(robot).cap
    return speed_policy.class_limits(robot.profile, cap)[speed_policy.default_class(robot.profile)][0]


def move_tcp(robot: Robot, ik: ArmIK, pos, quat_wxyz=None, frame: str = "base",
             speed: float = TCP_SPEED, ignore: Sequence[str] = (), settle_ticks: int = 30,
             sync_qpos: Optional[np.ndarray] = None, start_q: Optional[dict] = None, strict: bool = False,
             classes=None) -> float:
    """Move the arm's TCP in a straight line to (pos, quat). Returns the final TCP error (m) of
    the commanded joints. `sync_qpos`: full model state to start from (the twin passes d.qpos so
    the IK sees the items and the base where they are); the arm itself starts from its joints, or
    from `start_q` -- the last commanded joints when chaining moves (the measured ones lag a little,
    and the servo's speed check compares against the last command).

    The line is rehearsed first (`straight_path`: IK along it, one arm shape) and the robot then
    servos through exactly those joints -- what runs is what was checked. If the line can't be
    rehearsed, it falls back to streaming IK steps toward the target (and reports the error) --
    or, `strict`, doesn't move at all and returns the full distance (a move near other things,
    where an unrehearsed stream could push them). `classes`: servo_path's (None: the default class, approach)."""
    if sync_qpos is not None:
        ik.sync(sync_qpos)
    ik.set_joints(dict(start_q) if start_q else dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
    p0, q0 = ik.fk(frame=frame)
    p1 = np.asarray(pos, float)
    q1 = np.asarray(quat_wxyz, float) if quat_wxyz is not None else q0
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    from roplay.robot.speed_cap import current_cap

    vmax = FALLBACK_VEL_SHARE * min(current_cap(robot), timing_default_vel(robot))
    start = ik.arm_q()
    path = straight_path(ik, start, p0, q0, p1, q1, frame, ignore, orient=quat_wxyz is not None)
    if path is not None:
        servo_path(robot, ik, path, speed=speed, classes=classes)
        pe, _ = ik.fk(frame=frame)
        return float(np.linalg.norm(pe - p1))
    if strict:  # only what was rehearsed: don't move, report the whole distance
        ik.set_joints(start)
        return dist
    # fallback: stream IK steps (keeps the arm's shape; may stall short, reported in the error)
    end = ik.solve(p1, q1 if quat_wxyz is not None else None, frame=frame, ignore=ignore, natural=False)
    joint_t = max(abs(end.q[j] - start[j]) for j in ik.joints) / vmax
    n = max(1, math.ceil(max(dist / speed, ang / TCP_TURN, joint_t) / dt))
    R0, R1 = mink.SO3(q0), mink.SO3(q1)
    delta = (R0.inverse() @ R1).log()
    # the IK's steps toward the target (each collision-checked by the IK's limits), then streamed as one timed path:
    # streamed tick by tick as they came, a step the IK cut short (a collision or joint limit binding) stopped a
    # joint in one tick (twin 12-08, demo_table 3: 16 rad/s^2 in a recovery's lift)
    steps = [dict(start)]
    for k in range(1, n + settle_ticks + 1):
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)  # ease in/out
        p = p0 + a * (p1 - p0)
        q = (R0 @ mink.SO3.exp(a * delta)).wxyz
        steps.append(dict(ik.step(p, q if quat_wxyz is not None else None, frame=frame, dt=dt, ignore=ignore)))
    servo_path(robot, ik, steps, speed=speed, classes=classes)
    pe, _ = ik.fk(frame=frame)
    return float(np.linalg.norm(pe - p1))
