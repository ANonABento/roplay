"""The grab's torso lean: the hands held where they are in the room, or one of them reaching while the torso leans
(moved from roplay/motion/grab.py, which still offers every name).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from roplay.motion.grab_common import LEAN_VEL, _in_range
from roplay.motion.ik import ArmIK
from roplay.robot.interface import Robot

ARM_FRAC_VMAX = 0.6  # of the joint speed cap for an arm's mean speed in a lean (the ease peaks at 1.5x: 0.9)
TORSO_HOLD = 0.01  # rad: a torso target this close to where the joint is now means "stay": held exactly


def torso_targets(robot: Robot, torso: Mapping[str, float]):
    """(from, to) arrays for the torso joints in `torso`: a joint whose target is within TORSO_HOLD
    of its reading is held exactly at the reading (from = to = now, never re-commanded off it: a
    plan made a moment ago, or a target clamped into the safe range, can differ by a few mrad, and
    a robot with torso motion off refuses any torso change). A joint that does move starts from its
    reading clamped into the safe range (a stiff joint can sag a hair outside it)."""
    names = list(torso)
    now = robot.commanded_positions(names)
    q0, q1 = [], []
    for n, v in zip(names, now, strict=True):
        if abs(torso[n] - v) <= TORSO_HOLD:
            q0.append(v)
            q1.append(v)
        else:
            lo, hi = robot.profile.safe_range(n)
            q0.append(min(max(v, lo + 1e-4), hi - 1e-4))
            q1.append(torso[n])
    return np.array(q0, float), np.array(q1, float)


def lean_holding_hands(robot: Robot, iks: Mapping[str, ArmIK], torso: Mapping[str, float],
                       vel: float = LEAN_VEL, settle_ticks: int = 30, sync_qpos: Optional[np.ndarray] = None,
                       start_q: Optional[Mapping[str, Mapping[str, float]]] = None) -> Dict[str, Dict[str, float]]:
    """Move the torso joints to `torso` while every arm in `iks` keeps its gripper still in the room.
    Timed so the arms can keep up (their joints must unfold while the torso tips; a lagging hand
    would drop onto the table). start_q: each arm's last commanded joints, if chaining.
    Returns each arm's last commanded joints."""
    names = list(torso)
    q0, q1 = torso_targets(robot, torso)
    hold = {}
    for a, ik in iks.items():
        if sync_qpos is not None:
            ik.sync(sync_qpos)
        ik.set_joints(dict(zip(names, q0, strict=True)))
        ik.set_joints(dict((start_q or {}).get(a) or zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
        hold[a] = ik.fk(frame="world")
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    # how far each arm must move to keep its hand still at the end pose
    from roplay.robot.speed_cap import current_cap

    vmax = current_cap(robot)
    arm_t = 0.0
    for a, ik in iks.items():
        saved = ik.cfg.q.copy()
        before = ik.arm_q()
        ik.set_joints(dict(zip(names, q1, strict=True)))
        end = ik.solve(*hold[a], frame="world", natural=False)
        ik.cfg.update(saved)
        arm_t = max(arm_t, max(abs(end.q[j] - before[j]) for j in ik.joints) / (ARM_FRAC_VMAX * vmax))
    torso_t = float(np.abs(q1 - q0).max(initial=0.0)) / vel
    n = max(1, math.ceil(max(torso_t, arm_t) / dt))
    rows, cmd_names = [], []
    for k in range(1, n + settle_ticks + 1):  # the path first (nothing moves yet) ...
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)
        qt = dict(zip(names, q0 + a * (q1 - q0), strict=True))
        cmd_names = [n for n, a0, a1 in zip(names, q0, q1) if a1 != a0]  # held torso joints aren't commanded
        cmd = [qt[n] for n in cmd_names]
        for arm, ik in iks.items():
            ik.set_joints(qt)
            q = ik.step(*hold[arm], frame="world", dt=dt)
            cmd_names += ik.joints
            cmd += [q[j] for j in ik.joints]
        rows.append(_in_range(robot, cmd_names, cmd))
    _stream_rows(robot, cmd_names, rows)  # ... then timed along it
    return {arm: ik.arm_q() for arm, ik in iks.items()}


def _stream_rows(robot: Robot, names: Sequence[str], rows) -> None:
    """Servo a path worked out tick by tick (a lean's IK steps), from where the joints are commanded now,
    timed by roplay.motion.timing (the geometry the dry run found, the timing of every other move)."""
    from roplay.motion import timing

    if not rows:
        return
    start = _in_range(robot, list(names), robot.commanded_positions(list(names)))
    timing.stream(robot, list(names), np.array([start] + [list(r) for r in rows], float))


def reach_while_leaning(robot: Robot, iks: Mapping[str, ArmIK], torso: Mapping[str, float], arm: str,
                        pos, quat_wxyz, speed: float = 0.10, turn: float = 0.6, settle_ticks: int = 30,
                        sync_qpos: Optional[np.ndarray] = None, ignore: Sequence[str] = (),
                        grip_width: Optional[float] = None, start_q: Optional[Mapping[str, Mapping[str, float]]] = None,
                        dry: bool = False):
    """One move instead of two: the torso goes to `torso` while `arm`'s gripper travels in a
    straight line (world) to (pos, quat); every other arm rides along as it is (its joints held: a
    hand held still in the room while the torso tips swings its forearm through the table). Timed by
    whichever is slowest: torso travel, joint travel of the arm, TCP distance / turn.
    Returns each arm's last commanded joints. `start_q`: arm -> joints to start from (default: as
    commanded now); `dry`: nothing moves, returns (joint names, the path's rows) instead."""
    import mink

    names = list(torso)
    q0, q1 = torso_targets(robot, torso)
    start = {}
    for a, ik in iks.items():
        if sync_qpos is not None:
            ik.sync(sync_qpos)
        if grip_width is not None and a == arm:
            # the gripper opens while the arm travels: plan around it fully open
            from roplay.motion.stance import set_gripper

            q = ik.cfg.q.copy()
            set_gripper(ik.m, q, robot.profile, robot.profile.arms[arm].end_effector, grip_width)
            ik.cfg.update(q)
        ik.set_joints(dict(zip(names, q0, strict=True)))
        ik.set_joints(dict((start_q or {}).get(a) or zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
        start[a] = ik.fk(frame="world")
    goal = {a: ((np.asarray(pos, float), np.asarray(quat_wxyz, float)) if a == arm else start[a]) for a in iks}
    from roplay.robot.speed_cap import current_cap

    vmax = current_cap(robot)
    t_need = float(np.abs(q1 - q0).max(initial=0.0)) / LEAN_VEL
    for a, ik in iks.items():
        saved = ik.cfg.q.copy()
        before = ik.arm_q()
        ik.set_joints(dict(zip(names, q1, strict=True)))
        end = ik.solve(*goal[a], frame="world", natural=False, ignore=ignore if a == arm else ())
        ik.cfg.update(saved)
        t_need = max(t_need, max(abs(end.q[j] - before[j]) for j in ik.joints) / (ARM_FRAC_VMAX * vmax))
    p0, r0 = start[arm]
    dist = float(np.linalg.norm(goal[arm][0] - p0))
    R0, R1 = mink.SO3(r0), mink.SO3(goal[arm][1])
    delta = (R0.inverse() @ R1).log()
    t_need = max(t_need, dist / speed, float(np.linalg.norm(delta)) / turn)
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    n = max(1, math.ceil(t_need / dt))
    rows, cmd_names = [], []
    for k in range(1, n + settle_ticks + 1):  # the path first (nothing moves yet), then timed along it
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)
        qt = dict(zip(names, q0 + a * (q1 - q0), strict=True))
        cmd_names = [n for n, a0, a1 in zip(names, q0, q1) if a1 != a0]  # held torso joints aren't commanded
        cmd = [qt[n] for n in cmd_names]
        for name, ik in iks.items():
            ik.set_joints(qt)
            # the other arms keep their hands still in the room (letting them ride along with the
            # trunk left them where the drive's fold had no room: twin demo-2 sweep 2026-12-03)
            tgt = (p0 + a * (goal[arm][0] - p0), (R0 @ mink.SO3.exp(a * delta)).wxyz) if name == arm else start[name]
            q = ik.step(*tgt, frame="world", dt=dt, ignore=ignore if name == arm else ())
            cmd_names += ik.joints
            cmd += [q[j] for j in ik.joints]
        rows.append(_in_range(robot, cmd_names, cmd))
    if dry:  # the path only (the IKs are left at its end): the caller streams it, maybe with more after it
        return cmd_names, rows
    _stream_rows(robot, cmd_names, rows)
    return {a: ik.arm_q() for a, ik in iks.items()}
