"""Straight-line gripper moves on any Robot backend: interpolate the TCP pose, IK each tick, stream
joints through robot.servo (so every tick passes the same safety checks as everything else)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import mink
import numpy as np

from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot

TCP_SPEED = 0.10  # m/s default; slow until the real arm's tracking is measured
TCP_TURN = 0.6  # rad/s


def move_tcp(robot: Robot, ik: ArmIK, pos, quat_wxyz=None, frame: str = "base",
             speed: float = TCP_SPEED, ignore: Sequence[str] = (), settle_ticks: int = 30,
             sync_qpos: Optional[np.ndarray] = None, start_q: Optional[dict] = None) -> float:
    """Move the arm's TCP in a straight line to (pos, quat). Returns the final TCP error (m) of
    the commanded joints. `sync_qpos`: full model state to start from (the twin passes d.qpos so
    the IK sees the items and the base where they are); the arm itself starts from its joints, or
    from `start_q` -- the last commanded joints when chaining moves (the measured ones lag a little,
    and the servo's speed check compares against the last command)."""
    if sync_qpos is not None:
        ik.sync(sync_qpos)
    ik.set_joints(dict(start_q) if start_q else dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
    p0, q0 = ik.fk(frame=frame)
    p1 = np.asarray(pos, float)
    q1 = np.asarray(quat_wxyz, float) if quat_wxyz is not None else q0
    dist = float(np.linalg.norm(p1 - p0))
    ang = 2 * math.acos(min(1.0, abs(float(np.dot(q0, q1)))))
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    # time it by the joints too: a short TCP move can need a lot of joint travel
    end = ik.solve(p1, q1 if quat_wxyz is not None else None, frame=frame, ignore=ignore, natural=False)
    start = ik.arm_q()
    joint_t = max(abs(end.q[j] - start[j]) for j in ik.joints) / (0.7 * robot.profile.control.max_joint_vel_rad_s)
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
