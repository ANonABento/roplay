"""Straight-line gripper moves on any Robot backend: rehearse the line as joint sets (IK every cm,
one arm shape), then stream them through robot.servo (so every tick passes the same safety checks
as everything else). What runs is what was rehearsed."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mink
import numpy as np

from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot

TCP_SPEED = 0.10  # m/s default; slow until the real arm's tracking is measured
TCP_TURN = 0.6  # rad/s


PATH_STEP = 0.01  # m between rehearsed points on a straight move
PATH_TURN = 0.05  # rad
PATH_JUMP = 0.25  # rad: a bigger joint change between neighbouring points = the arm switched shape


def straight_path(ik: ArmIK, start: dict, p0, q0, p1, q1, frame: str, ignore: Sequence[str] = (),
                  orient: bool = True) -> Optional[list]:
    """Rehearse a straight TCP line: IK solved every PATH_STEP m / PATH_TURN rad, each from the last
    solution, so the joints stay on one arm shape. Returns the joint sets (start first), or None
    if a point can't be solved or the arm would have to jump (another shape)."""
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    m = max(1, math.ceil(max(dist / PATH_STEP, ang / PATH_TURN)))
    R0, R1 = mink.SO3(q0), mink.SO3(q1)
    delta = (R0.inverse() @ R1).log()
    path = [dict(start)]
    for k in range(1, m + 1):
        a = k / m
        p = p0 + a * (p1 - p0)
        q = (R0 @ mink.SO3.exp(a * delta)).wxyz
        r = ik.solve(p, q if orient else None, frame=frame, seed=path[-1], ignore=ignore, natural=False,
                     max_iters=120)
        if not r.ok or max(abs(r.q[j] - path[-1][j]) for j in ik.joints) > PATH_JUMP:
            return None
        path.append(r.q)
    return path


def move_tcp(robot: Robot, ik: ArmIK, pos, quat_wxyz=None, frame: str = "base",
             speed: float = TCP_SPEED, ignore: Sequence[str] = (), settle_ticks: int = 30,
             sync_qpos: Optional[np.ndarray] = None, start_q: Optional[dict] = None) -> float:
    """Move the arm's TCP in a straight line to (pos, quat). Returns the final TCP error (m) of
    the commanded joints. `sync_qpos`: full model state to start from (the twin passes d.qpos so
    the IK sees the items and the base where they are); the arm itself starts from its joints, or
    from `start_q` -- the last commanded joints when chaining moves (the measured ones lag a little,
    and the servo's speed check compares against the last command).

    The line is rehearsed first (`straight_path`: IK along it, one arm shape) and the robot then
    servos through exactly those joints -- what runs is what was checked. If the line can't be
    rehearsed, it falls back to streaming IK steps toward the target (and reports the error)."""
    if sync_qpos is not None:
        ik.sync(sync_qpos)
    ik.set_joints(dict(start_q) if start_q else dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
    p0, q0 = ik.fk(frame=frame)
    p1 = np.asarray(pos, float)
    q1 = np.asarray(quat_wxyz, float) if quat_wxyz is not None else q0
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    vmax = 0.7 * robot.profile.control.max_joint_vel_rad_s
    start = ik.arm_q()
    path = straight_path(ik, start, p0, q0, p1, q1, frame, ignore, orient=quat_wxyz is not None)
    if path is not None:
        travel = [max(abs(b[j] - a[j]) for j in ik.joints) for a, b in zip(path, path[1:])]
        m = len(path) - 1
        # every segment gets the same time; the ease peaks at 1.5x the mean rate
        n = max(1, math.ceil(max(dist / speed, ang / TCP_TURN, max(travel) * m * 1.5 / vmax) / dt))
        for k in range(1, n + 1):
            a = k / n
            u = (a * a * (3 - 2 * a)) * m  # ease in/out along the rehearsed points
            i = min(m - 1, int(u))
            f = u - i
            robot.servo(ik.joints, [path[i][j] + f * (path[i + 1][j] - path[i][j]) for j in ik.joints])
        robot.end_servo()
        ik.set_joints(path[-1])
        pe, _ = ik.fk(frame=frame)
        return float(np.linalg.norm(pe - p1))
    # fallback: stream IK steps (keeps the arm's shape; may stall short, reported in the error)
    end = ik.solve(p1, q1 if quat_wxyz is not None else None, frame=frame, ignore=ignore, natural=False)
    joint_t = max(abs(end.q[j] - start[j]) for j in ik.joints) / vmax
    n = max(1, math.ceil(max(dist / speed, ang / TCP_TURN, joint_t) / dt))
    R0, R1 = mink.SO3(q0), mink.SO3(q1)
    delta = (R0.inverse() @ R1).log()
    for k in range(1, n + settle_ticks + 1):
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)  # ease in/out
        p = p0 + a * (p1 - p0)
        q = (R0 @ mink.SO3.exp(a * delta)).wxyz
        cmd = ik.step(p, q if quat_wxyz is not None else None, frame=frame, dt=dt, ignore=ignore)
        robot.servo(ik.joints, [cmd[j] for j in ik.joints])
    robot.end_servo()
    pe, _ = ik.fk(frame=frame)
    return float(np.linalg.norm(pe - p1))
