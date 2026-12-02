"""Doing a grab at a chosen stance, on any Robot backend (the twin today, the G2 later):

1. base shift (if the stance has one; a short re-dock, when the backend can do it),
2. lean the torso while both hands stay where they are in the room (the arm IK follows the torso
   every tick, so nothing in front of the hands gets swept),
3. straight-line gripper moves: pre-grasp -> grasp (may touch the item) -> close -> lift.

Every tick goes through robot.servo, so the usual safety checks (limits, speed, watchdog) apply.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from roplay.motion.cartesian import move_tcp
from roplay.motion.ik import ArmIK
from roplay.motion.stance import Check, GripOption, Stance, world_waypoints
from roplay.robot.interface import Robot

LEAN_VEL = 0.15  # rad/s average torso speed (peak 1.5x with the ease in/out)
SHIFT_MIN = 0.01  # m / rad: smaller base shifts are inside the docking error, skip them
STAGING_BACK = 0.04  # m behind the pre-grasp where the fast lean+reach move ends
RETRY_GRASP_ERR = 0.004  # m: the hand ended further than this from the grasp point -> one more try
REACH_TOL = 0.03  # m: the hand ends the reach further than this from the staging point -> stop there


def lean_holding_hands(robot: Robot, iks: Mapping[str, ArmIK], torso: Mapping[str, float],
                       vel: float = LEAN_VEL, settle_ticks: int = 30, sync_qpos: Optional[np.ndarray] = None,
                       start_q: Optional[Mapping[str, Mapping[str, float]]] = None) -> Dict[str, Dict[str, float]]:
    """Move the torso joints to `torso` while every arm in `iks` keeps its gripper still in the room.
    Timed so the arms can keep up (their joints must unfold while the torso tips; a lagging hand
    would drop onto the table). start_q: each arm's last commanded joints, if chaining.
    Returns each arm's last commanded joints."""
    names = list(torso)
    # start from the reading, clamped into the safe range (a stiff joint can sag a hair outside it)
    lo_hi = [robot.profile.safe_range(n) for n in names]
    q0 = np.array([min(max(v, lo + 1e-4), hi - 1e-4)
                   for v, (lo, hi) in zip(robot.commanded_positions(names), lo_hi, strict=True)])
    q1 = np.array([torso[n] for n in names])
    hold = {}
    for a, ik in iks.items():
        if sync_qpos is not None:
            ik.sync(sync_qpos)
        ik.set_joints(dict(zip(names, q0, strict=True)))
        ik.set_joints(dict((start_q or {}).get(a) or zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
        hold[a] = ik.fk(frame="world")
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    # how far each arm must move to keep its hand still at the end pose
    vmax = robot.profile.control.max_joint_vel_rad_s
    arm_t = 0.0
    for a, ik in iks.items():
        saved = ik.cfg.q.copy()
        before = ik.arm_q()
        ik.set_joints(dict(zip(names, q1, strict=True)))
        end = ik.solve(*hold[a], frame="world", natural=False)
        ik.cfg.update(saved)
        arm_t = max(arm_t, max(abs(end.q[j] - before[j]) for j in ik.joints) / (0.7 * vmax))
    torso_t = float(np.abs(q1 - q0).max(initial=0.0)) / vel
    n = max(1, math.ceil(max(torso_t, arm_t) / dt))
    for k in range(1, n + settle_ticks + 1):
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)
        qt = dict(zip(names, q0 + a * (q1 - q0), strict=True))
        cmd_names, cmd = list(names), list(qt.values())
        for arm, ik in iks.items():
            ik.set_joints(qt)
            q = ik.step(*hold[arm], frame="world", dt=dt)
            cmd_names += ik.joints
            cmd += [q[j] for j in ik.joints]
        robot.servo(cmd_names, cmd)
    robot.end_servo()
    return {arm: ik.arm_q() for arm, ik in iks.items()}


def reach_while_leaning(robot: Robot, iks: Mapping[str, ArmIK], torso: Mapping[str, float], arm: str,
                        pos, quat_wxyz, speed: float = 0.10, turn: float = 0.6, settle_ticks: int = 30,
                        sync_qpos: Optional[np.ndarray] = None, ignore: Sequence[str] = (),
                        grip_width: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """One move instead of two: the torso goes to `torso` while `arm`'s gripper travels in a
    straight line (world) to (pos, quat) and every other arm holds its gripper still. Timed by
    whichever is slowest: torso travel, joint travel of each arm, TCP distance / turn.
    Returns each arm's last commanded joints."""
    import mink

    names = list(torso)
    lo_hi = [robot.profile.safe_range(n) for n in names]
    q0 = np.array([min(max(v, lo + 1e-4), hi - 1e-4)
                   for v, (lo, hi) in zip(robot.commanded_positions(names), lo_hi, strict=True)])
    q1 = np.array([torso[n] for n in names])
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
        ik.set_joints(dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
        start[a] = ik.fk(frame="world")
    goal = {a: ((np.asarray(pos, float), np.asarray(quat_wxyz, float)) if a == arm else start[a]) for a in iks}
    vmax = robot.profile.control.max_joint_vel_rad_s
    t_need = float(np.abs(q1 - q0).max(initial=0.0)) / LEAN_VEL
    for a, ik in iks.items():
        saved = ik.cfg.q.copy()
        before = ik.arm_q()
        ik.set_joints(dict(zip(names, q1, strict=True)))
        end = ik.solve(*goal[a], frame="world", natural=False, ignore=ignore if a == arm else ())
        ik.cfg.update(saved)
        t_need = max(t_need, max(abs(end.q[j] - before[j]) for j in ik.joints) / (0.7 * vmax))
    p0, r0 = start[arm]
    dist = float(np.linalg.norm(goal[arm][0] - p0))
    R0, R1 = mink.SO3(r0), mink.SO3(goal[arm][1])
    delta = (R0.inverse() @ R1).log()
    t_need = max(t_need, dist / speed, float(np.linalg.norm(delta)) / turn)
    dt = 1.0 / robot.profile.control.joint_servo_rate_hz
    n = max(1, math.ceil(t_need / dt))
    for k in range(1, n + settle_ticks + 1):
        a = min(1.0, k / n)
        a = a * a * (3 - 2 * a)
        qt = dict(zip(names, q0 + a * (q1 - q0), strict=True))
        cmd_names, cmd = list(names), list(qt.values())
        for name, ik in iks.items():
            ik.set_joints(qt)
            if name == arm:
                tgt = (p0 + a * (goal[arm][0] - p0), (R0 @ mink.SO3.exp(a * delta)).wxyz)
            else:
                tgt = start[name]
            q = ik.step(*tgt, frame="world", dt=dt, ignore=ignore if name == arm else ())
            cmd_names += ik.joints
            cmd += [q[j] for j in ik.joints]
        robot.servo(cmd_names, cmd)
    robot.end_servo()
    return {a: ik.arm_q() for a, ik in iks.items()}


REHEARSED_MAX = 0.6  # rad: further than this in any joint and the glide is skipped (a different arm shape)


def joint_glide(robot: Robot, joints: Sequence[str], q_from: Mapping[str, float], q_to: Mapping[str, float],
                frac_vmax: float = 0.5) -> Optional[Dict[str, float]]:
    """Short straight move in joint space (servo stream) from q_from to q_to, if every joint is
    within REHEARSED_MAX. Returns the commanded end joints, or None if it was skipped."""
    d = max(abs(q_to[j] - q_from[j]) for j in joints)
    if d > REHEARSED_MAX:
        return None
    rate = robot.profile.control.joint_servo_rate_hz
    vmax = robot.profile.control.max_joint_vel_rad_s * frac_vmax
    n = max(1, math.ceil(d / vmax * rate))
    for k in range(1, n + 1):
        a = k / n
        a = a * a * (3 - 2 * a)
        robot.servo(list(joints), [q_from[j] + a * (q_to[j] - q_from[j]) for j in joints])
    robot.end_servo()
    return {j: q_to[j] for j in joints}


def grab(robot: Robot, iks: Mapping[str, ArmIK], stance: Stance, option: GripOption, check: Check,
         base_pose_then, base_z: float, object_width_m: float, item: Sequence[str] = (),
         gripper_open_m: float = 0.11,
         sync=None, speed: float = 0.08, on_stage=None, max_grasp_err: Optional[float] = None) -> Dict[str, float]:
    """Run the grab. `base_pose_then` / `base_z`: where the base was when the waypoints were
    written (they're turned into fixed room positions, so docking error after the shift doesn't
    matter). `sync()`: returns the full model state for the IK (the twin's d.qpos), or None.
    `on_stage(name)`: told as each stage starts (reach, pre, grasp, close, lift) -- for receipts
    and for anything that reacts to what the robot is doing (an interruption mid-lift).
    `max_grasp_err`: if the hand ends further than this from the grasp point, don't close --
    back off to the pre-grasp and return with errs["aborted"] = 1 (a staged check: closing
    off-centre is how a cup gets knocked or slips).
    Returns the TCP error (m) at each step and whether the gripper ends up holding something."""
    from roplay.embodiment import make_end_effector

    ik = iks[stance.arm]
    dx, dy, dyaw = stance.shift
    if (math.hypot(dx, dy) > SHIFT_MIN or abs(dyaw) > SHIFT_MIN) and hasattr(robot, "shift_base"):
        robot.shift_base(dx, dy, dyaw)
    tool = make_end_effector(robot, robot.profile.arms[stance.arm].end_effector)
    tool.open_to(gripper_open_m)  # opens while the arm moves
    wps = world_waypoints(option.waypoints, base_pose_then, base_z)
    errs = {}
    s = sync() if sync else None
    # lean + reach in one fast move to a staging point a little behind the pre-grasp (the real arm
    # lags the command by a cm or two while moving fast), then the slow straight move to it
    import mink

    stage = on_stage or (lambda name: None)
    approach = mink.SO3(np.asarray(check.quat, float)).as_matrix()[:, 2]
    staging = wps[0][0] - STAGING_BACK * approach
    stage("reach")
    last = reach_while_leaning(robot, iks, stance.torso, stance.arm, staging, check.quat, speed=speed * 1.5,
                               sync_qpos=s, grip_width=gripper_open_m)[stance.arm]
    # onto the rehearsed solution: the streamed reach can end on another arm shape (or stuck a few
    # cm short beside the neighbours) where the straight moves that follow can't track; the plan's
    # IK found this pre-grasp joint set at this stance, so go there in joint space (short move)
    if check.q:
        last = joint_glide(robot, ik.joints, last, check.q[0]) or last
    # staged check: the hand must be at the staging point before anything goes near the item. A
    # streamed reach can slide onto another arm shape and end far off (behind a table edge, low)
    ik.set_joints(last)
    off = float(np.linalg.norm(ik.fk(frame="world")[0] - staging))
    if off > REACH_TOL + STAGING_BACK:
        errs["reach"] = off
        errs["aborted"] = 1.0
        errs["holding"] = 0.0
        errs["grasp"] = off
        return errs
    for i, ((p, _), label) in enumerate(zip(wps, ("pre", "grasp", "lift"), strict=False)):
        if label == "lift":
            stage("close")
            tool.grasp(object_width_m)
            if hasattr(robot, "_record"):
                robot._record("grasp_steps", item_width_m=round(object_width_m, 4), steps=list(getattr(tool, "steps", [])))
            robot.advance(0.8) if hasattr(robot, "advance") else None
        if label == "grasp" and hasattr(tool, "pre_shape"):
            tool.pre_shape(object_width_m)  # at the pre-grasp, away from the item
        s = sync() if sync else None
        stage(label)
        errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed,
                               ignore=tuple(item) if i else (), sync_qpos=s, start_q=last)
        last = ik.arm_q()
        if label == "grasp" and errs[label] > RETRY_GRASP_ERR:  # once more, from where it ended
            errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed / 2, ignore=tuple(item),
                                   sync_qpos=sync() if sync else None, start_q=last)
            last = ik.arm_q()
        if label == "grasp" and hasattr(robot, "_record"):
            # where the hand really is (measured joints), not just where it was told to go
            ik.set_joints(dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True)))
            meas = np.asarray(ik.fk(frame="world")[0])
            ik.set_joints(last)
            robot._record("grasp_pose", target=[round(float(v), 4) for v in p],
                          measured=[round(float(v), 4) for v in meas],
                          err_m=round(float(np.linalg.norm(meas - np.asarray(p))), 4))
        if label == "grasp" and max_grasp_err is not None and errs[label] > max_grasp_err:
            stage("back_off")
            move_tcp(robot, ik, wps[0][0], check.quat, frame="world", speed=speed, ignore=tuple(item),
                     sync_qpos=sync() if sync else None, start_q=last)
            errs["aborted"] = 1.0
            errs["holding"] = 0.0
            return errs
    errs["holding"] = float(tool.is_holding())
    return errs
