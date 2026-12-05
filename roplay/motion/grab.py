"""Doing a grab at a chosen stance, on any Robot backend (the twin today, the G2 later):

1. base shift (if the stance has one; a short re-dock, when the backend can do it),
2. lean the torso while both hands stay where they are in the room (the arm IK follows the torso
   every tick, so nothing in front of the hands gets swept),
3. straight-line gripper moves: pre-grasp -> grasp (may touch the item) -> close -> lift.

Every tick goes through robot.servo, so the usual safety checks (limits, speed, watchdog) apply.
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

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
# Before the fingers close, the hand must really be at the grasp point: the joints' readings, not the
# commands (the commanded pose always reads 0 error; real pick 2026-12-04 12:59 sat 8 mm high on the
# cube's edge, 9.5 mm off, and closed anyway). After a short settle the measured TCP (FK of the
# measured joints) is compared with the grasp point:
SETTLE_BEFORE_CLOSE_S = 0.25  # s the arm settles at the grasp point before it's measured
LAND_SHORT_M = 0.004  # m: stopped this much short along the approach = landed on something
MEAS_GRASP_TOL = 0.006  # m: and never further than this from the grasp point overall
LAND_RETRIES = 1  # back off to the pre-grasp and come in again (slower) this many times, then abort
# Fingers stalled much NARROWER than the pads on the item would: recorded as a warning (not refused yet).
# Robot day 12-05 16:41: a 25-deg side grip on a 71 mm cube stalled at 68 mm against an expected ~80 mm
# (the twin, same grip: 76 mm) and the cube slipped out at the lift -- the pads weren't where the finger
# model put them (pads giving, the cube turning in the fingers or held on its edges)
STALL_NARROW_M = 0.008  # m narrower than expected (or STALL_K sigma, if more)
STALL_K = 3.0  # fingers stalled wider than the predicted pad-contact reading + this many sigma = not on the pads


def _in_range(robot: Robot, names: Sequence[str], values: Sequence[float]) -> list:
    """Commands clipped a hair inside each joint's safe range: an IK that can't find a step (an
    infeasible QP holds the tick) or a start read a hair past the margin must not become a command the
    safety check refuses mid-move (twin demo-2 seed 23: the left wrist 12 mrad past, the whole run crashed)."""
    out = []
    for n, v in zip(names, values, strict=True):
        lo, hi = robot.profile.safe_range(n)
        out.append(min(max(float(v), lo + 1e-4), hi - 1e-4))
    return out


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
    vmax = robot.profile.control.max_joint_vel_rad_s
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
                        grip_width: Optional[float] = None) -> Dict[str, Dict[str, float]]:
    """One move instead of two: the torso goes to `torso` while `arm`'s gripper travels in a
    straight line (world) to (pos, quat); every other arm rides along as it is (its joints held: a
    hand held still in the room while the torso tips swings its forearm through the table). Timed by
    whichever is slowest: torso travel, joint travel of the arm, TCP distance / turn.
    Returns each arm's last commanded joints."""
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
    _stream_rows(robot, cmd_names, rows)
    return {a: ik.arm_q() for a, ik in iks.items()}


REHEARSED_MAX = 0.6  # rad: further than this in any joint and the glide is skipped (a different arm shape)


def joint_glide(robot: Robot, joints: Sequence[str], q_from: Mapping[str, float], q_to: Mapping[str, float],
                frac_vmax: Optional[float] = None) -> Optional[Dict[str, float]]:
    """Short straight move in joint space (servo stream, timed by roplay.motion.timing) from q_from to
    q_to, if every joint is within REHEARSED_MAX. Returns the commanded end joints, or None if it was
    skipped. `frac_vmax`: an optional lower peak speed (share of the cap)."""
    from roplay.motion.jointplan import stream_joint_path

    d = max(abs(q_to[j] - q_from[j]) for j in joints)
    if d > REHEARSED_MAX:
        return None
    if d > 0:
        stream_joint_path(robot, [{j: q_from[j] for j in joints}, {j: q_to[j] for j in joints}], frac_vmax=frac_vmax)
    return {j: q_to[j] for j in joints}


from roplay.motion.ik import COLLISION_GAP as REACH_GAP  # noqa: E402 -- every arm part keeps the gate's REHEARSE_GAP
#   from the world on a joint-space reach (robot-self: ik.SELF_GAP, min_gap's units)
BODY_GAP = 0.03  # m the torso, head and base keep from the world while the torso moves (it sags a little)


def body_gap(ik: ArmIK) -> float:
    """Smallest gap between the robot's trunk (torso, head, base) and the world, in this IK's model
    as it is set now."""
    from roplay.motion.stance import ROBOT_BODY, body_clearance

    return body_clearance(ik.m, ik.cfg.data, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_"))
REACH_SAMPLES = 16  # poses checked along it, at least
REACH_STEP = 0.015  # rad: and at most this far apart in any joint (~1 cm at the hand: no tunnelling past a cup)


def joint_reach_clear(iks: Mapping[str, ArmIK], q_from: Mapping[str, float], q_to: Mapping[str, float],
                      sync_qpos: Optional[np.ndarray] = None, grip: Optional[Tuple[str, float]] = None,
                      profile=None, ignore: Sequence[str] = ()) -> bool:
    """Is a straight joint-space move q_from -> q_to (arm and torso joints) clear of the world for
    every arm all the way (REACH_GAP)? Checked on the IKs' own models; nothing moves. `grip`:
    (arm, width) the moving hand is open to on the way. `ignore`: bodies that don't count (the item
    just let go of, as for the retreat's line). Their states are restored after."""
    saved = {a: ik.cfg.q.copy() for a, ik in iks.items()}
    try:
        for a, ik in iks.items():
            if sync_qpos is not None:
                ik.sync(sync_qpos)
            if grip is not None and a == grip[0] and profile is not None:
                from roplay.motion.stance import set_gripper

                q = ik.cfg.q.copy()
                set_gripper(ik.m, q, profile, profile.arms[a].end_effector, grip[1])
                ik.cfg.update(q)
            ik.set_joints(dict(q_from))
        span = max((abs(q_to[j] - q_from[j]) for j in q_to), default=0.0)
        arm_joints = {j for ik in iks.values() for j in ik.joints}
        trunk = any(j not in arm_joints and abs(q_to[j] - q_from[j]) > 1e-9 for j in q_to)
        for f in np.linspace(0.0, 1.0, max(REACH_SAMPLES, math.ceil(span / REACH_STEP) + 1)):
            q = {j: q_from[j] + f * (q_to[j] - q_from[j]) for j in q_to}
            for ik in iks.values():
                ik.set_joints(q)
                if ik.min_gap(tuple(ignore)) < REACH_GAP:
                    return False
            if trunk and body_gap(next(iter(iks.values()))) < BODY_GAP:
                return False  # the torso moves too: the chest and head must clear the table
        return True
    finally:
        for a, ik in iks.items():
            ik.cfg.update(saved[a])


def joint_move(robot: Robot, q_from: Mapping[str, float], q_to: Mapping[str, float],
               frac_vmax: Optional[float] = None) -> None:
    """A straight joint-space move (servo stream, timed by roplay.motion.timing), only the joints that change."""
    from roplay.motion.jointplan import stream_joint_path

    names = [j for j in q_to if abs(q_to[j] - q_from[j]) > 1e-6]
    if not names:
        return
    stream_joint_path(robot, [{j: q_from[j] for j in names}, {j: q_to[j] for j in names}], frac_vmax=frac_vmax)


REACH_PLAN_ITERS = 150  # RRT samples for a reach around something (kept small: it's tried per grip)


def reach_path(iks, q_from, q_to, sync_qpos, profile, arm: str, grip: float):
    """A planned joint path to the pre-grasp around whatever a straight joint move would sweep
    (the gripper open to `grip`), or None."""
    from roplay.motion.jointplan import plan_joint_path
    from roplay.motion.stance import set_gripper

    q = np.array(sync_qpos, float) if sync_qpos is not None else iks[arm].cfg.q.copy()
    set_gripper(iks[arm].m, q, profile, profile.arms[arm].end_effector, grip)
    return plan_joint_path(iks, q_from, q_to, sync_qpos=q, profile=profile, iters=REACH_PLAN_ITERS)


def line_reach(ik: ArmIK, q_from: Mapping[str, float], staging, quat_wxyz, q_pre: Mapping[str, float],
               sync_qpos=None) -> Optional[list]:
    """The hand in a (rehearsed) straight line from where it is to the staging point, turning to the
    grasp's rotation on the way, the IK keeping the elbow low -- the way a person reaches -- ending
    close enough in joints to glide onto the planned pre-grasp shape. The joint path (or None).
    Only for a reach without a lean (the line is solved with the torso as it is).

    The hand's rotation along the line: first as a joint-space blend from here to the planned
    pre-grasp would turn it (FK of the blend: the wrist unwinds the way the plan's arm shape has it,
    never past a limit), then the shortest rotation (from the hanging rest that one wound joint 7
    to its -1.50 limit and the line failed, so the reach fell back to an RRT with the elbow high)."""
    import mink

    from roplay.motion.cartesian import PATH_TOL, rehearse_poses

    saved = ik.cfg.q.copy()
    try:
        if sync_qpos is not None:
            ik.sync(sync_qpos)
        ik.set_joints(dict(q_from))
        p0, q0 = ik.fk(frame="world")
        p1 = np.asarray(staging, float)
        R0 = mink.SO3(np.asarray(q0))
        R1 = mink.SO3(np.asarray(quat_wxyz, float))
        d = (R0.inverse() @ R1).log()
        n = max(2, math.ceil(max(float(np.linalg.norm(p1 - p0)) / 0.01, float(np.linalg.norm(d)) / 0.05)))
        eases = [(k / n) * (k / n) * (3 - 2 * k / n) for k in range(n + 1)]

        def blended(a: float):
            # the rotation a joint blend toward the plan's pre-grasp shape has at a, ending exactly on
            # the grasp rotation (the plan's IK hit it within 2 deg: the residual is spread along)
            qb = {j: q_from[j] + a * (q_pre[j] - q_from[j]) for j in ik.joints}
            return mink.SO3(np.asarray(ik.fk(qb, frame="world")[1]))

        fix = (blended(1.0).inverse() @ R1).log()
        rots = [(blended(a) @ mink.SO3.exp(a * fix)).wxyz for a in eases]
        ik.set_joints(dict(q_from))
        tries = [rots, [(R0 @ mink.SO3.exp(a * d)).wxyz for a in eases]]
        for rot in tries:
            poses = [(p0 + a * (p1 - p0), r_) for a, r_ in zip(eases, rot, strict=True)]
            path = rehearse_poses(ik, {j: q_from[j] for j in ik.joints}, poses, natural=True, tol=PATH_TOL)
            ik.set_joints(dict(q_from))
            if path is not None and max(abs(path[-1][j] - q_pre[j]) for j in ik.joints) <= REHEARSED_MAX:
                return path
        return None
    finally:
        ik.cfg.update(saved)


def joint_reach(robot: Robot, ik: ArmIK, stance: Stance, check: Check):
    """(from, to) of the joint-space reach: the arm's commanded joints and the torso's now -> the
    plan's pre-grasp joints and the stance's torso. (from, None) without a planned pre-grasp."""
    names = list(ik.joints) + list(stance.torso)
    q_from = dict(zip(names, robot.commanded_positions(names), strict=True))
    if not check.q:
        return q_from, None
    t0, t1 = torso_targets(robot, stance.torso)
    q_from.update(zip(stance.torso, t0))
    return q_from, {**{j: check.q[0][j] for j in ik.joints}, **dict(zip(stance.torso, t1))}


def bring_in(robot: Robot, iks: Mapping[str, ArmIK], tuck: Mapping[str, Mapping[str, float]],
             sync_qpos: Optional[np.ndarray] = None) -> bool:
    """Bring the free arms the plan marked (`Check.tuck`: arm -> joints) in before the base shifts or
    the torso leans under them: straight in joint space, or around what's in the way. False if one
    has no clear way (nothing else moved)."""
    from roplay.motion.jointplan import plan_joint_path, stream_joint_path

    for other, q_in in tuck.items():
        oik = iks[other]
        now = dict(zip(oik.joints, robot.commanded_positions(oik.joints), strict=True))
        path = [now, dict(q_in)] if joint_reach_clear(iks, now, q_in, sync_qpos) else \
            plan_joint_path(iks, now, q_in, sync_qpos=sync_qpos, profile=robot.profile)
        if path is None:
            return False
        stream_joint_path(robot, path)
    return True


def measured_tcp(robot: Robot, ik: ArmIK, restore: Mapping[str, float]) -> np.ndarray:
    """Where the hand really is: FK of the measured joints (the IK's model is put back to `restore`)."""
    ik.set_joints(dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True)))
    p = np.asarray(ik.fk(frame="world")[0], float)
    ik.set_joints(dict(restore))
    return p


def _free_air_err(robot: Robot) -> float:
    """Calibration: the measured-TCP error a still arm shows in free air (robot day; 0 in the twin)."""
    if getattr(robot, "sees_truth", True):
        return 0.0
    from roplay.motion.fingers import calibration

    v = calibration(robot.profile.embodiment_id).get("free_air_settle_err_m")
    return float(v) if v is not None else 0.0


def grab(robot: Robot, iks: Mapping[str, ArmIK], stance: Stance, option: GripOption, check: Check,
         base_pose_then, base_z: float, object_width_m: float, item: Sequence[str] = (),
         gripper_open_m: float = 0.11,
         sync=None, speed: float = 0.08, on_stage=None, max_grasp_err: Optional[float] = None,
         stall_m: Optional[float] = None, stall_sigma_m: Optional[float] = None,
         replay_reach=None) -> Dict[str, float]:
    """Run the grab. `base_pose_then` / `base_z`: where the base was when the waypoints were
    written (they're turned into fixed room positions, so docking error after the shift doesn't
    matter). `sync()`: returns the full model state for the IK (the twin's d.qpos), or None.
    `on_stage(name)`: told as each stage starts (reach, pre, grasp, close, lift) -- for receipts
    and for anything that reacts to what the robot is doing (an interruption mid-lift).
    `max_grasp_err`: if the commanded hand ends further than this from the grasp point (the line in
    couldn't be rehearsed), don't close -- back off to the pre-grasp and return with
    errs["aborted"] = 1 (a staged check: closing off-centre is how a cup gets knocked or slips).
    Then, after SETTLE_BEFORE_CLOSE_S, the *measured* hand: stopped more than LAND_SHORT_M short
    along the approach (a finger on the item or a neighbour) or more than MEAS_GRASP_TOL off ->
    back off and come in again (LAND_RETRIES), then abort (errs["landed_short"] / ["grasp_meas"]).
    `gripper_open_m`: the opening the plan verified (the finger fit's); the fingers stay at it until
    they close (no narrower pre-shape than what was checked).
    `stall_m` / `stall_sigma_m`: the reading the fingers should stall at with the pads on the item
    (the finger fit's) and its spread: a stall wider than stall_m + STALL_K sigma is an edge or the
    finger roots, not the pads -> open, back off, abort (errs["off_pads"]).
    `replay_reach()`: the real run's reach -- streams the rehearsal's own reach and returns its last
    joints, or None (nothing moved: then the reach is planned here as usual).
    Returns the TCP error (m) at each step and whether the gripper ends up holding something."""
    from roplay.embodiment import make_end_effector

    ik = iks[stance.arm]
    if not bring_in(robot, iks, check.tuck, sync() if sync else None):
        return {"reach": 1.0, "aborted": 1.0, "holding": 0.0, "grasp": 1.0, "tuck_blocked": 1.0}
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
    q_from, q_to = joint_reach(robot, ik, stance, check)
    how = None
    if replay_reach is not None and (done := replay_reach()) is not None:
        last = {j: done[j] for j in ik.joints}
        # onto the plan's exact pre-grasp, as the rehearsal's reach ended: the recording is sampled (25 Hz)
        # and its last sample can be the arm still gliding in -- robot day 12-05 the next move started
        # 17 mrad away in one tick and the 0.3 rad/s rule stopped the arm
        if check.q:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
        how = "replay"
    # first choice when the torso stays: the hand along a straight line to the staging point, then a
    # short glide onto the planned shape (as a person reaches: from a tucked arm, a joint-space move
    # arcs the hand up over a shelf's deck)
    if how is None and q_to is not None and all(abs(q_to[j] - q_from[j]) < 1e-9 for j in stance.torso):
        line = line_reach(ik, q_from, staging, check.quat, check.q[0], s)
        glide_ok = line is not None and joint_reach_clear(iks, line[-1], {j: check.q[0][j] for j in ik.joints}, s,
                                                          (stance.arm, gripper_open_m), robot.profile)
        if hasattr(robot, "_record"):
            robot._record("line_reach", solved=line is not None, glide_clear=bool(glide_ok))
        if glide_ok:
            from roplay.motion.cartesian import servo_path

            servo_path(robot, ik, line, speed=speed * 1.5)
            last = joint_glide(robot, ik.joints, dict(line[-1]), check.q[0]) or dict(line[-1])
            how = "line"
    # else straight to the planned pre-grasp in joint space (lean included) when that's clear all the
    # way, or around whatever that would sweep by a planned joint path
    if how is None and q_to is not None:
        path = [q_from, q_to] if joint_reach_clear(iks, q_from, q_to, s, (stance.arm, gripper_open_m), robot.profile) \
            else reach_path(iks, q_from, q_to, s, robot.profile, stance.arm, gripper_open_m)
        if path is not None:
            from roplay.motion.jointplan import stream_joint_path

            stream_joint_path(robot, path)
            last = dict(check.q[0])
            how = "joints"
    if how is None:
        last = reach_while_leaning(robot, iks, stance.torso, stance.arm, staging, check.quat, speed=speed * 1.5,
                                   sync_qpos=s, grip_width=gripper_open_m)[stance.arm]
        # onto the rehearsed solution: the streamed reach can end on another arm shape (or stuck a few
        # cm short beside the neighbours) where the straight moves that follow can't track; the plan's
        # IK found this pre-grasp joint set at this stance, so go there in joint space (short move)
        if check.q:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
    if hasattr(robot, "_record"):
        robot._record("reach_how", how=how or "lean")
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
    rec = getattr(robot, "_record", lambda kind, **data: None)

    def back_off() -> None:
        nonlocal last
        stage("back_off")
        move_tcp(robot, ik, wps[0][0], check.quat, frame="world", speed=speed, ignore=tuple(item),
                 sync_qpos=sync() if sync else None, start_q=last)
        last = ik.arm_q()

    for i, ((p, _), label) in enumerate(zip(wps, ("pre", "grasp", "lift"), strict=False)):
        if label == "lift":
            stage("close")
            tool.grasp(object_width_m, **({"expect_m": stall_m} if stall_m is not None else {}))
            rec("grasp_steps", item_width_m=round(object_width_m, 4), steps=list(getattr(tool, "steps", [])))
            if stall_m is not None:
                # the pads on the item stall where the finger model says; much wider = an edge or the
                # finger roots (real 12:59: 92.7 mm on a 75 mm cube), which a lift drops or tips
                from roplay.motion.fingers import reading_offset, stall_sigma

                sig = stall_sigma_m if stall_sigma_m is not None else stall_sigma(robot.profile)
                want = stall_m + reading_offset(robot.profile, real=not getattr(robot, "sees_truth", True))
                got = tool.width()
                rec("stall_check", expected_m=round(want, 4), got_m=round(got, 4), sigma_m=round(sig, 4),
                    ok=bool(got <= want + STALL_K * sig))
                errs["stall_off"] = got - want
                narrow = max(STALL_NARROW_M, STALL_K * sig)
                if got < want - narrow:
                    errs["stall_narrow"] = want - got
                    rec("stall_warning", expected_m=round(want, 4), got_m=round(got, 4), narrow_by_m=round(want - got, 4),
                        note="fingers stalled much narrower than the pads on the item would: the hold may slip")
                if got > want + STALL_K * sig:
                    tool.open_to(gripper_open_m)
                    robot.wait(0.4)
                    back_off()
                    errs.update(aborted=1.0, holding=0.0, off_pads=got - want)
                    return errs
            robot.advance(0.8) if hasattr(robot, "advance") else None
        if label == "grasp" and hasattr(tool, "pre_shape"):
            # at the pre-grasp, away from the item: the opening the plan verified, never narrower
            tool.pre_shape(object_width_m, open_m=gripper_open_m)
        s = sync() if sync else None
        stage(label)
        # in to the item only along a rehearsed line (a blind stream can sweep a neighbour over); the
        # few cm from the staging point to the pre-grasp are in the clear
        errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed,
                               ignore=tuple(item) if i else (), sync_qpos=s, start_q=last, strict=label == "grasp")
        last = ik.arm_q()
        if label == "grasp" and errs[label] > RETRY_GRASP_ERR:  # once more, from where it ended
            errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed / 2, ignore=tuple(item),
                                   sync_qpos=sync() if sync else None, start_q=last, strict=True)
            last = ik.arm_q()
        if label == "grasp" and max_grasp_err is not None and errs[label] > max_grasp_err:
            back_off()
            errs["aborted"] = 1.0
            errs["holding"] = 0.0
            return errs
        if label == "grasp":
            # the gate on where the hand really is (measured joints), after a short settle
            approach_v = np.asarray(approach, float)
            allow = _free_air_err(robot)
            for attempt in range(LAND_RETRIES + 1):
                robot.wait(SETTLE_BEFORE_CLOSE_S)
                meas = measured_tcp(robot, ik, last)
                e = meas - np.asarray(p, float)
                short = -float(e @ approach_v)  # > 0: stopped short of the grasp point along the approach
                total = float(np.linalg.norm(e))
                ok = short <= LAND_SHORT_M + allow and total <= MEAS_GRASP_TOL + allow
                rec("grasp_pose", target=[round(float(v), 4) for v in p], measured=[round(float(v), 4) for v in meas],
                    err_m=round(total, 4), short_m=round(short, 4), attempt=attempt, ok=ok)
                errs["grasp_meas"], errs["landed_short"] = total, short
                if ok:
                    break
                back_off()  # off whatever it landed on, before anything else moves
                if attempt == LAND_RETRIES:
                    errs["aborted"] = 1.0
                    errs["holding"] = 0.0
                    return errs
                # once more along the same rehearsed line, slower (a transient: the arm still
                # settling, a nudged item that has since rocked back); a second landing aborts and
                # the skill looks again before choosing a grip (a fresh look re-centres it)
                stage("grasp")
                errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed / 2, ignore=tuple(item),
                                       sync_qpos=sync() if sync else None, start_q=last, strict=True)
                last = ik.arm_q()
                if max_grasp_err is not None and errs[label] > max_grasp_err:
                    back_off()
                    errs["aborted"] = 1.0
                    errs["holding"] = 0.0
                    return errs
    errs["holding"] = float(tool.is_holding())
    return errs
