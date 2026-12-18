"""Doing a grab at a chosen stance, on any Robot backend (the twin today, the G2 later):

1. base shift (if the stance has one; a short re-dock, when the backend can do it),
2. lean the torso while both hands stay where they are in the room (the arm IK follows the torso
   every tick, so nothing in front of the hands gets swept),
3. straight-line gripper moves: pre-grasp -> grasp (may touch the item) -> close -> lift.

Every tick goes through robot.servo, so the usual safety checks (limits, speed, watchdog) apply.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.motion.cartesian import move_tcp
from roplay.motion.ik import ArmIK
from roplay.motion.shared import GRAB_SPEED_M_S, GRASP_TOL_M, REACH_SPEED_X, max_opening
from roplay.motion.stance import Check, GripOption, Stance, world_waypoints
from roplay.robot.interface import Robot

LEAN_VEL = 0.15  # rad/s average torso speed (peak 1.5x with the ease in/out)
SHIFT_MIN = 0.01  # m / rad: smaller base shifts are inside the docking error, skip them
STAGING_BACK = 0.04  # m behind the pre-grasp where the fast lean+reach move ends
RETRY_GRASP_ERR = 0.004  # m: the hand ended further than this from the grasp point -> one more try
REACH_TOL = 0.03  # m: the hand ends the reach further than this from the staging point -> stop there
# After the grab's base move, the base's real pose against the plan's (after_base_move): how far the waypoints (fixed in
# the room) moved relative to the arm. Up to REACH_TOL the grab runs as it always ran with docking error: its moves aim
# at the room-fixed points from the arm as it is, and its own measured checks stop it safely (the reach ending more
# than REACH_TOL from its staging point, the hand landing LAND_SHORT_M short or MEAS_GRASP_TOL off). Past REACH_TOL the
# plan's pre-grasp arm shape would leave the hand further from its staging point than the grab's own reach check
# allows: a plan the grab can't run as verified, so it's checked again from where the base is before anything moves
# (twin 12-16, fry carton: a re-dock the stop cut 5 cm short ran on blind and aborted at the grasp, landed_short 90 mm).
# Not tighter: the twin's shift error (2 mm + 3 % of the move, the turn's likewise: ~5-7 mm at the hand, 1 sigma) would
# re-check about half the picks that shift, at ~0.5 s each (the IK, the reach's dry run and the lines). The real base's
# 4-6 cm overshoot (11-28) is past it: re-checked (or, a real run replaying its rehearsal, stopped).
BASE_OFF_TOL = REACH_TOL
# Before the fingers close, the hand must really be at the grasp point: the joints' readings, not the
# commands (the commanded pose always reads 0 error; real pick 2026-12-04 12:59 sat 8 mm high on the
# cube's edge, 9.5 mm off, and closed anyway). After a short settle the measured TCP (FK of the
# measured joints) is compared with the grasp point:
SETTLE_BEFORE_CLOSE_S = 0.25  # s the arm settles at the grasp point before it's measured
LAND_SHORT_M = 0.004  # m: stopped this much short along the approach = landed on something (A: a tolerance)
MEAS_GRASP_TOL = GRASP_TOL_M  # m: and never further than this from the grasp point overall (A; = cartesian.PATH_TOL)
# On top of both, the arm's own steady error at a still pose (settle_allowance): 0 in the twin; on the real robot
# the measured free-air error (gripper calib free_air_settle_err_m) or, while that is unmeasured, the static-sag
# model scaled to the logged real errors -- never more than SETTLE_ALLOW_MAX_M (A: past that it is a calibration
# problem, not something to wave through)
SETTLE_ALLOW_MAX_M = 0.006
HOLD_AFTER_CLOSE_S = 0.4  # s the closed fingers hold still before the lift (was 0.8; the stall check has settled them)
LAND_RETRIES = 1  # back off to the pre-grasp and come in again (slower) this many times, then abort
# Fingers stalled much NARROWER than the pads on the item would: a MISS since 12-12 (was a warning): let go, back off,
# report it (the pick fails at the close; the voice path's caller homes). Robot day 12-05 16:41: a 25-deg side grip
# on a 71 mm cube stalled at 68 mm against an expected ~80 mm (the twin, same grip: 76 mm) and the cube slipped out at
# the lift; 12-12 11:36: a full can planned at 72 mm stalled 10.7 mm narrower (the real can was 66 mm, held 36 mm above
# its centre) and slipped out at the lift -- the pads weren't where the finger model put them. Narrower than expected
# by more than STALL_MISS_K sigma (the item's width spread, the reading offset's on the robot: stall_gate_sigma) +
# STALL_MISS_TOL_M. DESIGN VALUES 2026-12-12 (user: -10.7 mm against today's spread is a miss): the eyes read
# cylinders +4 mm wide on average (sd ~5, physics.WIDTH_STD), so a real can read wide can trip it -- the robot's
# stall_check records (got - want per pick) say how often; widen K or fix the eyes' bias if it refuses good grips
STALL_MISS_K = 1.0

STALL_MISS_TOL_M = 0.003
# The real robot, refit 12-14 (docs/research/grip_trials_1214.md, 25 real stalls): the stall reading sits at the item's
# measured width +-7 mm on grips the eyes confirmed, and the finger model's expected reading runs 3-10 mm wider than
# that (the real pads squash ~10 mm), so "want - (sigma + 3 mm)" let go of confirmed holds at -8..-10 mm (the red can
# 3 of 3). The ~-17 mm stalls were one real miss, one crush, one cube the eyes read 13 mm wide: the stall can't tell
# them apart. On the robot a miss is a stall past the item's own width less this squash (and the same sigma + tol);
# whether it's in the hand is the hold at the top of the lift (with the effort squeeze a grip closed on nothing
# reads shut). The twin keeps the model's rule
REAL_MISS_SQUASH_M = 0.010
STALL_K = 3.0  # fingers stalled wider than the predicted pad-contact reading + this many sigma = not on the pads
# Self-check S6 (per pick): the running mean of the stall's got - want over a session's real picks. The applied
# reading offset (+4.7 mm, gripper calib) should leave it near 0; drifting past this = the offset (or the finger
# model) is off -- logged loudly (robot log `stall_drift`), the console/receipt shows it, nothing is refused.
STALL_DRIFT_WARN_M = 0.002
STALL_DRIFT_MIN_N = 3  # picks before the running mean is judged
# Lift probe (grip plan step 3; docs/research/landscape/grip_realism.md rec. 2): where the item first leaves
# the table, lift it LIFT_PROBE_UP_M, hold LIFT_PROBE_HOLD_S and watch the width reading. The servo still
# drives inward, so a slip or a pivot shows as the reading falling: by more than LIFT_PROBE_FALL_M, or down
# to the close command (robot day 12-05 16:43, the slipped side25: 81.4 -> 67.9 mm, closing on air; the held
# grips stayed ~81 mm) -> put it back down (the probe line in reverse), open, back off to the pre-grasp
# and report a slip, so the retry takes the next grip family. Switch: configs/motion_timing.yaml
# `lift_probe` (env ROPLAY_LIFT_PROBE=on|off). The rehearsal and the real run read the same switch
# (same process), so the real run replays what was rehearsed.
LIFT_PROBE_UP_M = 0.015  # m up (toward the lift point)
LIFT_PROBE_HOLD_S = 0.3  # s held there, the reading watched
LIFT_PROBE_SAMPLE_S = 0.05  # s between width readings in the hold
LIFT_PROBE_FALL_M = 0.0005  # m: the reading fell more than this from before the lift = slipping
LIFT_PROBE_AT_CMD_M = 0.001  # m: the reading within this of the close command = the fingers closed on air
LIFT_PROBE_SPEED = 0.08  # m/s mean hand speed of the probe and its put-back (the lift's own)


def stall_miss_log_only() -> bool:
    """ROPLAY_STALL_MISS=log (real-robot probe only): a stall far narrower than planned is logged, not a let-go."""
    import os

    return os.environ.get("ROPLAY_STALL_MISS", "").strip().lower() == "log"


def hold_check_log_only() -> bool:
    """ROPLAY_HOLD_CHECK=log (real-robot grip trials only): after the lift, a finger reading at the close command (the
    'closed on air' rule, EndEffector.is_holding) is logged, not called empty -- the fingers aren't shut, so the hand
    carries on and the put-back's labels (reading, head camera) say whether it held. Robot 12-14: the half-empty can
    crept 0.08 rad onto the command and sat still through the lift, held, and the rule opened the hand."""
    import os

    return os.environ.get("ROPLAY_HOLD_CHECK", "").strip().lower() == "log"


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
                if ik.min_gap(tuple(ignore), below=REACH_GAP) < REACH_GAP:  # (below: the same yes / no, sooner)
                    return False
            if trunk and body_gap(next(iter(iks.values()))) < BODY_GAP:
                return False  # the torso moves too: the chest and head must clear the table
        return True
    finally:
        for a, ik in iks.items():
            ik.cfg.update(saved[a])


CORNER_DU = 0.3  # a waypoint where the joints' direction turns more than this (inf-norm of the unit change) is a corner
CORNER_RHO = 0.12  # rad of path (lead joint) a corner is rounded over on each side, at most
CORNER_N = 10  # poses on a rounded corner


def blend_corners(iks: Mapping[str, ArmIK], W, corners: Sequence[int], sync_qpos=None,
                  grip: Optional[Tuple[str, float]] = None, profile=None, ignore: Sequence[str] = (),
                  after_max: Optional[Mapping[int, float]] = None):
    """Round the corners of a joint path where two moves meet (a rise into the way home, a reach into the
    lines in), so the motion flows through instead of nearly stopping to turn: each corner's last
    CORNER_RHO (or 40 % of the stretch, less) before and first after it -> a quadratic Bezier tangent to
    both (no step in velocity). Kept only if every pose on it (every REACH_STEP) keeps every arm part at
    least as far from the world as the joint path did there (at most REACH_GAP is asked; never under
    GAP_MIN), the gripper open to `grip` (arm, width) and `ignore` not counting -- else that corner stays.
    `after_max`: {corner: rad} caps the rounding after a corner (a line in to an item stays straight).
    W: list of {joint: rad} (one arm's joints). Returns the new list, how many corners were rounded, and
    for each new pose the index in W it stands for (a rounded corner's poses: the corner's). Nothing moves."""
    from roplay.motion.jointplan import GAP_MIN

    names = list(W[0])
    Q = np.array([[w[j] for j in names] for w in W], float)
    seg = np.abs(np.diff(Q, axis=0)).max(axis=1)
    ss = np.concatenate([[0.0], np.cumsum(seg)])

    def at(x):
        i = int(np.clip(np.searchsorted(ss, x, side="right") - 1, 0, len(seg) - 1))
        f = 0.0 if seg[i] < 1e-12 else (x - ss[i]) / seg[i]
        return Q[i] + min(max(f, 0.0), 1.0) * (Q[i + 1] - Q[i]), i

    saved = {a: ik.cfg.q.copy() for a, ik in iks.items()}
    done = 0
    try:
        for a, ik in iks.items():
            if sync_qpos is not None:
                ik.sync(sync_qpos)
            if grip is not None and a == grip[0] and profile is not None:
                from roplay.motion.stance import set_gripper

                q = ik.cfg.q.copy()
                set_gripper(ik.m, q, profile, profile.arms[a].end_effector, grip[1])
                ik.cfg.update(q)

        def gap(x) -> float:
            q = dict(zip(names, map(float, x)))
            g = math.inf
            for ik in iks.values():
                ik.set_joints(q)
                g = min(g, ik.min_gap(tuple(ignore)))
            return g

        out = Q
        src = np.arange(len(Q), dtype=float)  # for each pose of `out`: the waypoint of W it stands for
        floor = len(Q)  # a rounding may not reach into the one after it (done first)
        for c in sorted(corners, reverse=True):
            if c <= 0 or c >= len(Q) - 1:
                continue
            sc = ss[c]
            ra = min(CORNER_RHO, 0.4 * sc)
            rb = min(CORNER_RHO, 0.4 * (ss[-1] - sc), (after_max or {}).get(c, math.inf))
            rho = min(ra, rb)
            if rho < 0.01:
                continue
            Pa, ia = at(sc - rho)
            Pb, ib = at(sc + rho)
            if ib + 1 >= floor:
                continue
            P = Q[c]
            pts = [(1 - u) ** 2 * Pa + 2 * u * (1 - u) * P + u ** 2 * Pb for u in np.linspace(0.0, 1.0, CORNER_N + 1)]
            # what the path kept there, and so what the rounded corner must keep
            old = [at(x)[0] for x in np.arange(sc - rho, sc + rho + 1e-9, REACH_STEP)]
            need = max(GAP_MIN, min(REACH_GAP, min(gap(x) for x in old)) - 0.002)
            dense = [pts[0]]
            for x, y in zip(pts, pts[1:]):
                m = max(1, math.ceil(float(np.abs(y - x).max()) / REACH_STEP))
                dense += [x + (k / m) * (y - x) for k in range(1, m + 1)]
            if any(gap(x) < need for x in dense):
                continue
            # (the corner's index in `out`: corners are done last to first, so the indices before it hold)
            out = np.vstack([out[:ia + 1], np.array(pts), out[ib + 1:]])
            src = np.concatenate([src[:ia + 1], np.full(len(pts), float(c)), src[ib + 1:]])
            floor = ia + 1
            done += 1
        return [dict(zip(names, map(float, r))) for r in out], done, src
    finally:
        for a, ik in iks.items():
            ik.cfg.update(saved[a])


def corners_of(W, du_min: float = CORNER_DU) -> list:
    """Waypoint indices where a joint path turns sharply (see blend_corners)."""
    names = list(W[0])
    Q = np.array([[w[j] for j in names] for w in W], float)
    d = np.diff(Q, axis=0)
    n = np.abs(d).max(axis=1)
    out = []
    for k in range(1, len(Q) - 1):
        if n[k - 1] > 1e-9 and n[k] > 1e-9 and float(np.abs(d[k] / n[k] - d[k - 1] / n[k - 1]).max()) > du_min:
            out.append(k)
    return out


def turn_on_the_way(iks: Mapping[str, ArmIK], line, q_to: Mapping[str, float], sync_qpos=None,
                    grip: Optional[Tuple[str, float]] = None, profile=None):
    """The reach's hand line ending exactly on the plan's pre-grasp shape: the difference between where
    the line ends (joints) and `q_to` is added along the line, growing smoothly from nothing at its start
    to all of it at its end -- the wrist (and the elbow) turn while the hand travels, as a person's do,
    instead of a separate glide at the end. Kept only if every pose on it (every REACH_STEP) keeps every
    arm part as far from the world as the line and the glide did (at most REACH_GAP asked, never under
    GAP_MIN), the gripper open to `grip`; else None. Every pose keeps to the profile's safe ranges and
    coupled rules (jointplan.keep_in_rules). Nothing moves."""
    from roplay.motion.jointplan import GAP_MIN, keep_in_rules

    names = list(q_to)
    Q = np.array([[w[j] for j in names] for w in line], float)
    end = np.array([q_to[j] for j in names], float)
    d = end - Q[-1]
    seg = np.abs(np.diff(Q, axis=0)).max(axis=1)
    ss = np.concatenate([[0.0], np.cumsum(seg)])
    if ss[-1] < 1e-6:
        return None
    u = ss / ss[-1]
    w = u * u * (3 - 2 * u)
    T = Q + w[:, None] * d[None, :]
    # the offset added along the line is no blend of checked poses: where the line rides the wrist rule (the IK
    # keeps it RULE_MARGIN_RAD under |j6| + |j7| <= 1.92) and the offset turns the wrist further out, T went over
    # it (twin 12-11, greeting demo: the sock roll after the can, 1.920 > 1.92, the twin's servo check stopped the
    # pick). Kept inside -- no further out than the plain blend of the line's pose and the pre-grasp (the ends
    # stay exactly where they are) -- before the gaps below are measured, so they are the poses that run
    blend = (1.0 - w)[:, None] * Q + w[:, None] * end[None, :]
    T = keep_in_rules(profile if profile is not None else next(iter(iks.values())).profile, names, T, blend)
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

        def gaps(P):
            out = []
            for k in range(len(P) - 1):
                m = max(1, math.ceil(float(np.abs(P[k + 1] - P[k]).max()) / REACH_STEP))
                for f in range(m):
                    q = dict(zip(names, map(float, P[k] + (f / m) * (P[k + 1] - P[k]))))
                    g = math.inf
                    for ik in iks.values():
                        ik.set_joints(q)
                        g = min(g, ik.min_gap())
                    out.append(g)
            return out

        before = min(gaps(np.vstack([Q, end[None, :]])))
        need = max(GAP_MIN, min(REACH_GAP, before) - 0.002)
        if min(gaps(T)) < need:
            return None
        return [dict(zip(names, map(float, r))) for r in T]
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

    # the planner's dry run of this reach (stance._reach_miss) solved this very line a moment ago: the grab takes
    # its answer (a reach its planner rehearsed from where the arm reads; the grab starts from where it was
    # commanded, LINE_REUSE_TOL away at most), not a second solve of the same ~50 IK points
    memo = ik.__dict__.setdefault("_line_memo", {})
    key = _line_key(ik, q_from, staging, quat_wxyz, q_pre, sync_qpos)
    got = memo.get(key[0])
    if got is not None and all(abs(float(q_from[j]) - got[0][j]) <= LINE_REUSE_TOL for j in got[0]):
        return None if got[1] is None else [dict(w) for w in got[1]]
    saved = ik.cfg.q.copy()
    try:
        path = _line_reach(ik, q_from, staging, quat_wxyz, q_pre, sync_qpos, mink, PATH_TOL, rehearse_poses)
    finally:
        ik.cfg.update(saved)
    if len(memo) >= LINE_MEMO:
        memo.clear()
    memo[key[0]] = (key[1], None if path is None else [dict(w) for w in path])
    return path


LINE_REUSE_TOL = 1e-6  # rad: a line_reach from this close to an earlier one's start (all else exactly equal) is that one
LINE_MEMO = 16  # lines remembered per arm solver (a plan's shortlist and its grab)


def _line_key(ik: ArmIK, q_from, staging, quat_wxyz, q_pre, sync_qpos):
    """(key, start): everything line_reach's answer depends on but its start joints -- the scene state with those
    joints left out, the target, the planned pre-grasp, what the hand holds, the solver's restarts -- and the
    start joints themselves."""
    q = np.array(ik.cfg.q if sync_qpos is None else sync_qpos, float)
    m = ik.m
    start = {j: float(v) for j, v in q_from.items()}
    for j in start:
        q[m.jnt_qposadr[m.joint(j).id]] = 0.0
    key = (q.tobytes(), tuple(sorted(start)), np.asarray(staging, float).tobytes(),
           np.asarray(quat_wxyz, float).tobytes(), tuple(sorted((j, float(v)) for j, v in q_pre.items())),
           tuple(ik.held), ik.restarts)
    return key, start


def _line_reach(ik, q_from, staging, quat_wxyz, q_pre, sync_qpos, mink, PATH_TOL, rehearse_poses):
    """line_reach's solve (the arm left wherever it ends: the caller restores it)."""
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
        stream_joint_path(robot, path, classes="transit")  # (the free arm out of the way: free space)
    return True


def _approach(robot: Robot, ik: ArmIK, reach, wps, quat, item: Tuple[str, ...], sync, speed: float, stage,
              errs: Dict[str, float], blend=None):
    """Stream the reach (`reach`: (how, arm waypoints ending on the plan's pre-grasp joints, index where a
    hand line ends)) and, when they can be rehearsed from its end, the straight lines to the pre-grasp and
    into the grasp, as ONE motion: no stop until the hand is at the grasp point. The hand keeps its line
    speeds (reach line 1.5x `speed`, the lines near the item `speed`; peaks x PEAK as before) and slows
    into the grasp; the stage names change as it passes each start ("pre", "grasp"). Lines that can't be
    rehearsed (or a grasp line that ends further than RETRY_GRASP_ERR off) stay separate moves after it,
    as before. `blend`: (iks, qpos, (arm, open width), profile) -> the corner where the reach meets the
    lines is rounded where that keeps the arm as clear (blend_corners). Returns (last commanded arm
    joints, the stages it covered)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
    from roplay.robot import speed_policy

    how, Q, line_end = reach
    covered: set = set()
    parts = [list(Q)]
    labels = {}
    qsync = sync() if sync else None
    if qsync is not None:
        ik.sync(qsync)
    if blend is not None and qsync is not None:
        # the lines in run with the fingers open (all the way by the "pre" mark, before they start), as the planner
        # rehearsed them (GrabPlanner._lines): not as the fingers are now, still opening or shut at rest
        from roplay.motion.stance import set_gripper

        _, _, (g_arm, g_w), g_profile = blend
        q = ik.cfg.q.copy()
        set_gripper(ik.m, q, g_profile, g_profile.arms[g_arm].end_effector, g_w)
        ik.cfg.update(q)
    for label, (p, _) in zip(("pre", "grasp"), wps[:2]):
        ik.set_joints(dict(parts[-1][-1]))
        p0, r0 = ik.fk(frame="world")
        line = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(p, float), np.asarray(quat, float), "world",
                             ignore=item if label == "grasp" else ())
        if line is None:
            break
        ik.set_joints(dict(line[-1]))
        err = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(p, float)))
        if label == "grasp" and err > RETRY_GRASP_ERR:
            break
        labels[sum(len(x) - 1 for x in parts)] = label
        parts.append(line)
        errs[label] = err
        covered.add(label)
    W = [dict(w) for w in parts[0]] + [dict(w) for part in parts[1:] for w in part[1:]]
    k0 = len(parts[0]) - 1  # where the reach ends and the lines in begin
    src = np.arange(len(W), dtype=float)
    rounded = 0
    if blend is not None and len(W) - 1 > k0 and k0 in corners_of(W):
        # the reach flows into the line in (rounded where clear; the line's last 70 % stays straight)
        iks, qpos, grip, profile = blend
        rest = float(sum(max(abs(b[j] - a[j]) for j in ik.joints) for a, b in zip(W[k0:], W[k0 + 1:])))
        W, rounded, src = blend_corners(iks, W, [k0], qpos, grip, profile, after_max={k0: 0.3 * rest})
    A = np.array([[w[j] for j in ik.joints] for w in W], float)
    poses = [ik.fk(w, frame="world") for w in W]
    caps = np.full(len(W) - 1, np.inf)
    for i in range(len(W) - 1):
        if src[i] >= k0:  # the lines near the item (and the rounding into them)
            caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * speed, PEAK * TCP_TURN, A[i:i + 2])[0]
        elif line_end is not None and src[i + 1] <= line_end:  # the reach's hand line, at its own speed
            caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 1.5 * speed, PEAK * TCP_TURN, A[i:i + 2])[0]
    # speed classes: the reach is transit until the hand is within approach_dist_m of where the lines in begin
    # (the pre-grasp's staging point), then approach; the lines in to the pre-grasp and the grasp are approach
    i0 = int(np.argmax(src >= k0)) if np.any(src >= k0) else len(W) - 1
    head = timing.tail_classes(poses[:i0 + 1], speed_policy.approach_dist(robot.profile)) if i0 > 0 else []
    classes = head + ["approach"] * (len(W) - 1 - len(head))
    marks = {int(np.argmax(src >= k)): (lambda lb=lb: stage(lb)) for k, lb in labels.items()}
    timing.stream(robot, ik.joints, A, sd_max=caps, marks=marks, classes=classes)
    last = dict(W[-1])
    ik.set_joints(last)
    if hasattr(robot, "_record"):
        robot._record("approach", how=how, merged=sorted(covered), waypoints=len(W), rounded=rounded)
    return {j: last[j] for j in ik.joints}, covered


def measured_tcp(robot: Robot, ik: ArmIK, restore: Mapping[str, float]) -> np.ndarray:
    """Where the hand really is: FK of the measured joints (the IK's model is put back to `restore`)."""
    ik.set_joints(dict(zip(ik.joints, robot.joint_positions(ik.joints), strict=True)))
    p = np.asarray(ik.fk(frame="world")[0], float)
    ik.set_joints(dict(restore))
    return p


def static_sag(ik: ArmIK, q: Mapping[str, float]) -> float:
    """Model (m): how far the TCP sags at arm pose `q` under the gripper's own weight held by the joint impedance
    alone: |J_tcp K^-1 sum_b J_b^T m_b g| over the gripper's bodies (the twin model's masses), K = the profile's
    arms.*.impedance_kp. The vendor's gravity compensation is identified without a gripper
    (configs/robots/*_arm_dynamics.yaml), so the gripper is what it may not carry; how much of this really shows
    is fitted (gripper calib sag_residual_k). 0 if the profile has no impedance gains."""
    import mujoco

    spec = ik.profile.arms[ik.arm]
    if not spec.impedance_kp or len(spec.impedance_kp) != len(ik.joints):
        return 0.0
    m = ik.m
    saved = ik.cfg.q.copy()
    try:
        ik.set_joints(dict(q))
        d = ik.cfg.data
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        dofs = [int(m.jnt_dofadr[m.joint(j).id]) for j in ik.joints]
        s = "r" if ik.arm == "right" else "l"
        tau = np.zeros(m.nv)
        jac = np.zeros((3, m.nv))
        for b in range(m.nbody):
            if m.body(b).name.startswith(f"gripper_{s}_") and m.body_mass[b] > 0:
                mujoco.mj_jac(m, d, jac, None, d.xipos[b], b)
                tau += jac.T @ np.array([0.0, 0.0, -9.81 * float(m.body_mass[b])])
        dq = tau[dofs] / np.asarray(spec.impedance_kp, float)
        mujoco.mj_jacSite(m, d, jac, None, m.site(ik.site).id)
        return float(np.linalg.norm(jac[:, dofs] @ dq))
    finally:
        ik.cfg.update(saved)


def settle_allowance(robot: Robot, ik: ArmIK, q: Mapping[str, float]) -> Tuple[float, str, Optional[float]]:
    """What the pre-close gate allows on top of LAND_SHORT_M / MEAS_GRASP_TOL for the arm's own steady error at
    the grasp pose `q`: (allow m, where it came from, the sag model m or None). MOT-02 (audit 12-08).
    - the twin: 0 (its arm is gravity-compensated and exact: what it measures is what happened);
    - the real robot, gripper calib free_air_settle_err_m measured: that;
    - unmeasured (12-08): max(tracking_floor_m, sag_residual_k x static_sag(q)) -- the logged real settle error,
      or the static-sag model scaled to it, whichever is larger, so a far reach gets the larger sag its pose
      implies instead of a blind constant;
    capped at SETTLE_ALLOW_MAX_M. Logged on every grasp_pose record (allow_m / allow_src / sag_model_m)."""
    if getattr(robot, "sees_truth", True):
        return 0.0, "twin", None
    from roplay.motion.fingers import calib_value

    v, prov = calib_value(robot.profile, "free_air_settle_err_m")
    if v is not None:
        return min(SETTLE_ALLOW_MAX_M, float(v)), f"free_air_settle_err_m ({prov})", None
    floor, _ = calib_value(robot.profile, "tracking_floor_m")
    k, kprov = calib_value(robot.profile, "sag_residual_k")
    sag = static_sag(ik, q)
    model = float(k) * sag if k is not None else 0.0
    allow = max(float(floor or 0.0), model)
    src = (f"model: max(tracking floor {float(floor or 0) * 1e3:.1f} mm, {k} x sag {sag * 1e3:.1f} mm) "
           f"(free_air_settle_err_m unmeasured; k {kprov})")
    if allow > SETTLE_ALLOW_MAX_M:
        src += f", capped at {SETTLE_ALLOW_MAX_M * 1e3:.0f} mm"
    return min(SETTLE_ALLOW_MAX_M, allow), src, sag


def _free_air_err(robot: Robot) -> float:
    """(Old name) the pose-free part of settle_allowance: the calibrated free-air error, else the tracking floor
    (real robot), 0 in the twin."""
    if getattr(robot, "sees_truth", True):
        return 0.0
    from roplay.motion.fingers import calib_value

    v, _ = calib_value(robot.profile, "free_air_settle_err_m")
    if v is None:
        v, _ = calib_value(robot.profile, "tracking_floor_m")
    return float(v or 0.0)


def lift_probe_on() -> bool:
    """The lift probe's switch: env ROPLAY_LIFT_PROBE (on/off, 1/0, true/false) over
    configs/motion_timing.yaml `lift_probe` (default off until the robot day has checked it)."""
    import os

    v = os.environ.get("ROPLAY_LIFT_PROBE")
    if v is None or not v.strip():
        from roplay.motion import timing

        v = timing._config().get("lift_probe", False)
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("on", "1", "true", "yes")


def _timed_line(robot: Robot, ik: ArmIK, path, speed: float):
    """A rehearsed joint line's waypoints, per-segment caps and the samples the stream will send (one per
    servo tick), as servo_path times it: (Q, caps, samples)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import PEAK, TCP_TURN

    poses = [ik.fk(q, frame="world") for q in path]
    Q = np.array([[q[j] for j in ik.joints] for q in path], float)
    caps = timing.tcp_caps(poses, speed=PEAK * speed, turn=PEAK * TCP_TURN, Q=Q)
    return Q, caps, timing.time_path(Q, timing.limits_for(robot), caps, link=timing.link_for(robot, ik.joints),
                                     classes="contact")  # (the fingers on the item: the lift probe's lines)


def _peak_accel(ik: ArmIK, samples: np.ndarray, q0: np.ndarray, dt: float) -> float:
    """The hand's peak acceleration (m/s^2) over a timed line's commanded samples (from rest, to rest)."""
    if len(samples) < 1:
        return 0.0
    rows = [q0] + list(samples) + [samples[-1], samples[-1]]
    P = np.array([ik.fk(dict(zip(ik.joints, map(float, q))), frame="world")[0] for q in rows], float)
    a = np.diff(P, n=2, axis=0) / (dt * dt)
    return float(np.linalg.norm(a, axis=1).max()) if len(a) else 0.0


def lift_probe(robot: Robot, iks: Mapping[str, ArmIK], arm: str, tool, last: Mapping[str, float], quat, lift_to,
               pre_grasp, item: Sequence[str], gripper_open_m: float, sync=None, stage=None, weigher=None):
    """The lift probe (LIFT_PROBE_*), from the grasp: fingers closed on the item, the arm at `last` (the
    grasp joints, commanded). Plans first, moves nothing unless all of it plans: the probe line (the grasp
    point -> LIFT_PROBE_UP_M toward `lift_to`) and the put-back's way out (the grasp point -> `pre_grasp`,
    the line the hand came in on, the fingers at the opening they came in with, `gripper_open_m`), both
    rehearsed straight lines clear of everything but the item (straight_path's check), and, on a robot
    with a tube (RealG2.set_tube), every pose of both within it. Then: lift, hold, watch the reading.
    A slip: the probe line in reverse (joint for joint: the poses just commanded), open, the way out.
    Returns (info, last commanded arm joints): info["ok"] False = slipped (put back, open, backed off);
    info["skipped"] = why it didn't run (nothing moved). `weigher` (roplay.motion.payload.Weigher): the hold's
    joint efforts are its loaded window (a read in each sample; nothing else changes)."""
    from roplay.motion import timing
    from roplay.motion.cartesian import straight_path

    stage = stage or (lambda name: None)
    rec = getattr(robot, "_record", lambda kind, **data: None)
    ik = iks[arm]
    last = {j: float(last[j]) for j in ik.joints}

    def skip(why: str):
        rec("lift_probe", skipped=why)
        return {"ok": True, "skipped": why}, last

    qpos = sync() if sync else None
    if qpos is not None:
        ik.sync(qpos)
    ik.set_joints(dict(last))
    p0, r0 = ik.fk(frame="world")
    p0 = np.asarray(p0, float)
    d = np.asarray(lift_to, float) - p0
    dist = float(np.linalg.norm(d))
    if dist < 1e-3:
        return skip("no lift to probe")
    top = p0 + d / dist * min(LIFT_PROBE_UP_M, dist)
    up = straight_path(ik, dict(last), p0, r0, top, np.asarray(quat, float), "world", ignore=tuple(item))
    if up is None:
        ik.set_joints(dict(last))
        return skip("the probe line doesn't plan")
    # the way out after a put-back: planned with the fingers open as they came in
    saved = ik.cfg.q.copy()
    try:
        if robot.profile is not None:
            from roplay.motion.stance import set_gripper

            q = ik.cfg.q.copy()
            set_gripper(ik.m, q, robot.profile, robot.profile.arms[arm].end_effector, gripper_open_m)
            ik.cfg.update(q)
        ik.set_joints(dict(last))
        away = straight_path(ik, dict(last), p0, r0, np.asarray(pre_grasp, float), np.asarray(quat, float), "world",
                             ignore=tuple(item))
    finally:
        ik.cfg.update(saved)
        ik.set_joints(dict(last))
    if away is None:
        return skip("the put-back's way out doesn't plan")
    tube_off = getattr(robot, "tube_off", None)
    if callable(tube_off) and getattr(robot, "tube", None) is not None:
        worst = max((tube_off({j: w[j] for j in ik.joints}) or 0.0) for w in list(up) + list(away))
        if worst > robot.tube["rad"]:
            return skip(f"the put-back would leave the rehearsed tube ({worst * 1e3:.0f} mrad)")
    lim = timing.limits_for(robot)
    Q, caps, samples = _timed_line(robot, ik, up, LIFT_PROBE_SPEED)
    accel = _peak_accel(ik, samples, Q[0], lim.dt)
    target = getattr(tool, "_grasp_target", None)
    w0 = float(tool.width())
    t0 = robot.now()
    stage("probe")
    timing.stream(robot, ik.joints, Q, sd_max=caps, classes="contact")
    last = {j: float(up[-1][j]) for j in ik.joints}
    ik.set_joints(dict(last))
    trace = [(0.0, round(w0, 5)), (round(robot.now() - t0, 3), round(float(tool.width()), 5))]
    hold = [trace[-1][1]]
    for _ in range(max(1, int(round(LIFT_PROBE_HOLD_S / LIFT_PROBE_SAMPLE_S)))):
        robot.wait(LIFT_PROBE_SAMPLE_S)
        w = float(tool.width())
        trace.append((round(robot.now() - t0, 3), round(w, 5)))
        hold.append(w)
        if weigher is not None:
            weigher.sample("loaded")
    lo = min(hold)
    fall = w0 - lo
    at_cmd = target is not None and lo <= target + LIFT_PROBE_AT_CMD_M
    slipped = fall > LIFT_PROBE_FALL_M or at_cmd
    info = {"ok": not slipped, "fall_m": round(fall, 5), "width_before_m": round(w0, 5), "width_min_m": round(lo, 5),
            "close_cmd_m": None if target is None else round(float(target), 5), "at_cmd": bool(at_cmd),
            "up_m": round(float(np.linalg.norm(top - p0)), 4), "lift_accel_m_s2": round(accel, 3),
            "lift_s": round(len(samples) * lim.dt, 3), "trace": trace}
    rec("lift_probe", **info)
    if not slipped:
        return info, last
    # slipped: down the same line (the poses just commanded, reversed), open, out the way the hand came in
    stage("put_back")
    timing.stream(robot, ik.joints, Q[::-1], sd_max=caps[::-1], classes="contact")
    last = {j: float(up[0][j]) for j in ik.joints}
    stage("open")  # (down at the grasp point: from here the hand lets go; "put_back" still holds it)
    tool.open_to(gripper_open_m)
    robot.wait(0.4)
    stage("back_off")
    Qa, caps_a, _ = _timed_line(robot, ik, away, LIFT_PROBE_SPEED)
    timing.stream(robot, ik.joints, Qa, sd_max=caps_a, classes="approach")  # (empty-handed, out the way it came in)
    last = {j: float(away[-1][j]) for j in ik.joints}
    ik.set_joints(dict(last))
    info["put_back_s"] = round(robot.now() - t0, 3)
    rec("lift_probe_put_back", out_m=round(float(np.linalg.norm(np.asarray(pre_grasp, float) - p0)), 4),
        took_s=info["put_back_s"])
    return info, last


OPEN_STEP = 0.005  # m: the widths tried for an opening that keeps the hand clear where it is (open_here)


def finger_geoms(ik: ArmIK, profile, arm: str) -> List[int]:
    """The arm's collision geoms that move when the gripper opens or closes (the fingers and their linkage),
    found once per IK from its own model: the geoms whose place changes between the gripper shut and open."""
    got = getattr(ik, "_finger_geoms", None)
    if got is not None:
        return got
    from roplay.motion.stance import set_gripper

    saved = ik.cfg.q.copy()
    ee = profile.arms[arm].end_effector
    try:
        at = []
        for w in (0.0, max_opening(profile, ee)):
            q = saved.copy()
            set_gripper(ik.m, q, profile, ee, w)
            ik.cfg.update(q)
            at.append(np.array(ik.cfg.data.geom_xpos))
    finally:
        ik.cfg.update(saved)
    mine = ik._pairs(())[0][0]
    ik._finger_geoms = [int(g) for g in mine if float(np.linalg.norm(at[0][g] - at[1][g])) > 1e-6]
    return ik._finger_geoms


def open_here(iks: Mapping[str, ArmIK], arm: str, qpos, profile, full: float, now: float) -> Optional[float]:
    """The fingers open as the arm sets out on a reach. Opened all the way where the hand rests now, do the
    fingers keep REACH_GAP from the world -- or, where they rest closer than that already, get no closer?
    None if they do (open fully now, as ever). Else the widest opening that does, never narrower than they are
    (`now`): the rest of the opening waits until the hand is on its way to the item (`grab`: at the pre-grasp,
    which the planner checked with the fingers open). A hand at rest beside the bin opened its fingers 10 mm from
    the bin's wall before it moved; the plan's reach checks allow a start that close, the rehearsal's gate
    doesn't: twin 12-06, 30 of the right arm's refusals in the realistic bench.

    Only the fingers count (`finger_geoms`): the opening moves nothing else. Judged by the whole arm, a wrist
    resting 12 mm from the item kept the fingers shut through the reach, which the planner had checked (and the
    grasp search approved) with them open; shut, this linkage's fingertips reach further forward, and the reach
    knocked the can over 20 mm before the pre-grasp (twin 12-08, test_grip_log: '93 mm off, so didn't close')."""
    if qpos is None:
        return None
    from roplay.motion.stance import set_gripper

    ik = iks[arm]
    saved = ik.cfg.q.copy()
    ee = profile.arms[arm].end_effector
    fingers = finger_geoms(ik, profile, arm)

    def gap(w: float) -> float:
        ik.sync(qpos)
        q = ik.cfg.q.copy()
        set_gripper(ik.m, q, profile, ee, w)
        ik.cfg.update(q)
        return ik.min_gap(only=fingers)

    try:
        need = min(REACH_GAP, gap(max(now, 0.0))) - 1e-4  # (fingers resting closer than REACH_GAP: no closer)
        w = full
        while True:
            if gap(w) >= need:
                return None if w >= full else w
            if w <= now + 1e-9:
                return max(now, 0.0)
            w = max(now, w - OPEN_STEP)
    finally:
        ik.cfg.update(saved)


def _call_replay(replay_reach, stage):
    """replay_reach(on_stage=stage) when it takes the stage hook (SimSkills' replays: the rehearsal's stage marks
    reach the grab as they pass), else replay_reach()."""
    import inspect

    try:
        takes = "on_stage" in inspect.signature(replay_reach).parameters
    except (TypeError, ValueError):
        takes = False
    return replay_reach(on_stage=stage) if takes else replay_reach()


BACK_LINE_TOL = 0.02  # m: the reversed rehearsed line must pass this close to the pre-grasp point (a blended
# approach cuts the corner there by ~1 cm)
BACK_START_TOL = 0.03  # rad: ... and start at the arm's commanded joints (as SimSkills._replay's REPLAY_START_TOL)


def reversed_line(seg, ik: ArmIK, pos, now: Optional[Dict[str, float]] = None, tol: float = BACK_LINE_TOL):
    """The rehearsed motion the arm came in on (`seg`: rehearse.rehearsed_segment samples), walked backwards from the
    sample the arm is at (`now`, its commanded joints; default the segment's end) to the earlier sample where the
    hand is nearest `pos` (the pre-grasp point): the back-off along the very joints the rehearsal went in on.
    Untimed (no "_t" / "_stage": timed again as a path). None when the arm isn't on the segment or the line never
    comes within `tol` of `pos` (another kind of approach): the caller plans the back-off as before."""
    if not seg or len(seg) < 2 or not all(j in seg[0] for j in ik.joints):
        return None
    Q = np.array([[w[j] for j in ik.joints] for w in seg], float)
    k1 = len(seg) - 1
    if now is not None:
        off = np.abs(Q - np.array([now[j] for j in ik.joints], float)).max(axis=1)
        k1 = int(np.argmin(off))
        if off[k1] > BACK_START_TOL:
            return None
    saved = ik.arm_q()
    try:
        d = [float(np.linalg.norm(ik.fk({j: w[j] for j in ik.joints}, frame="world")[0] - np.asarray(pos, float)))
             for w in seg[:k1 + 1]]
    finally:
        ik.set_joints(saved)
    k0 = int(np.argmin(d))
    if d[k0] > tol or k0 >= k1:
        return None
    return [{j: v for j, v in w.items() if not j.startswith("_")} for w in reversed(seg[k0:k1 + 1])]


def _effort_now(tool) -> Optional[float]:
    """The gripper's effort reading now, for receipts (None when the tool or backend gives none; never raises)."""
    try:
        e = tool.effort() if hasattr(tool, "effort") else None
        return None if e is None else round(float(e), 3)
    except Exception:  # noqa: BLE001 -- a receipt field
        return None


def base_moved(base_pose_then, now) -> Tuple[float, float, float]:
    """The base's move from base_pose_then to `now` (both x, y, yaw in the room), in base_pose_then's frame."""
    c, s = math.cos(base_pose_then[2]), math.sin(base_pose_then[2])
    ex, ey = now[0] - base_pose_then[0], now[1] - base_pose_then[1]
    yaw = (now[2] - base_pose_then[2] + math.pi) % (2 * math.pi) - math.pi
    return (c * ex + s * ey, -s * ex + c * ey, yaw)


def base_off(option: GripOption, planned, moved) -> float:
    """How far (m) the grab's waypoints sit from where the plan had them, seen from the robot: the base made the move
    `moved` instead of `planned` (both in the frame the waypoints were written in). The arm targets move by this
    relative to the arm (waypoints are fixed in the room)."""
    from roplay.motion.stance import shift_point

    return max((float(np.linalg.norm(shift_point(w.pos, moved) - shift_point(w.pos, planned))) for w in option.waypoints),
               default=0.0)


def after_base_move(robot: Robot, stance: Stance, option: GripOption, check: Check, base_pose_then, recheck=None,
                    replaying: bool = False) -> Tuple[Stance, Optional[Check], float]:
    """After the grab's base move: where the base really is (the twin's pose; on the robot its pose feedback,
    `base_pose()`: odometry composed with where it was put down) against the planned stance. Within BASE_OFF_TOL of
    the plan: carry on as planned. Further (the base's obstacle stop cut the move short, a slip, the real base's
    overshoot): the plan was verified for another spot, so it isn't run blind -- `recheck(moved)` checks the same grip
    from here (a new Check: the reach goes on from here), else (no recheck, a real run replaying the rehearsal's own
    reach, or it doesn't hold from here) (stance, None, off): stop, nothing else moved. Logged as `base_check`."""
    import time as _time

    if not hasattr(robot, "base_pose"):
        return stance, check, 0.0
    t0 = _time.perf_counter()
    now = robot.base_pose()
    moved = base_moved(base_pose_then, now)
    off = base_off(option, stance.shift, moved)
    rec = getattr(robot, "_record", lambda kind, **data: None)
    data = dict(planned=[round(float(v), 4) for v in stance.shift], moved=[round(float(v), 4) for v in moved],
                off_m=round(off, 4), tol_m=BASE_OFF_TOL)
    if off <= BASE_OFF_TOL:
        rec("base_check", **data, ok=True, ms=round((_time.perf_counter() - t0) * 1e3, 3))
        return stance, check, off
    if replaying or recheck is None:
        rec("base_check", **data, ok=False, replanned=False,
            why="a real run replays the rehearsal's reach: not from another spot" if replaying else "no recheck")
        return stance, None, off
    chk = recheck(moved)
    rec("base_check", **data, ok=False, replanned=chk is not None, ms=round((_time.perf_counter() - t0) * 1e3, 1))
    if chk is None:
        return stance, None, off
    return replace(stance, shift=tuple(float(v) for v in moved)), chk, off


def grab(robot: Robot, iks: Mapping[str, ArmIK], stance: Stance, option: GripOption, check: Check,
         base_pose_then, base_z: float, object_width_m: float, item: Sequence[str] = (),
         gripper_open_m: Optional[float] = None,
         sync=None, speed: float = GRAB_SPEED_M_S, on_stage=None, max_grasp_err: Optional[float] = None,
         stall_m: Optional[float] = None, stall_sigma_m: Optional[float] = None,
         replay_reach=None, lift: bool = True, replay_line=None, replay_back=None,
         squeeze_m: Optional[float] = None, squeeze_effort: Optional[float] = None,
         recheck=None) -> Dict[str, float]:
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
    finger roots, not the pads -> open, back off, abort (errs["off_pads"]); narrower than stall_m - (STALL_MISS_K
    sigma + STALL_MISS_TOL_M): the pads aren't on it where the plan put them -> open, back off, abort
    (errs["stall_miss"]). `squeeze_m`: how far past the stall the fingers keep closing (roplay.motion.squeeze, from
    the item's weight and rigidity; ParallelGripper.grasp); None: stop at the stall. `squeeze_effort`: instead, close
    on past the stall until the gripper's settled effort reads this (squeeze effort mode, roplay.motion.squeeze).
    `replay_reach()`: the real run's reach -- streams the rehearsal's own reach and returns its last
    joints, or None (nothing moved: then the reach is planned here as usual). `replay_line(label)`: the same for
    the rehearsal's own line to the pre-grasp / into the grasp ("pre" / "grasp") when it was a move of its own (a
    reach streamed alone while the fingers opened on the way), else None. `replay_back(samples)`: the real run's
    back-off -- streams the given rehearsed samples (the rehearsed motion that ended at the grasp, `replay_back.seg`,
    reversed back to its pre-grasp: `reversed_line`) and returns the last joints, or None (nothing moved: the back-off
    is planned as before). `lift` False: stop after
    the close (the fingers on it, checked), the lift left to the caller. `recheck(moved)`: after a base move that ended
    off the plan (after_base_move), the plan's checks again from where the base is (GrabPlanner.recheck): the new
    Check or None; None given: such a grab stops there (errs["base_off"]).
    Returns the TCP error (m) at each step and whether the gripper ends up holding something."""
    from roplay.embodiment import make_end_effector

    ik = iks[stance.arm]
    if gripper_open_m is None:  # (callers pass the plan's verified opening; else the widest it can really open)
        gripper_open_m = max_opening(robot.profile, robot.profile.arms[stance.arm].end_effector)
    if not bring_in(robot, iks, check.tuck, sync() if sync else None):
        return {"reach": 1.0, "aborted": 1.0, "holding": 0.0, "grasp": 1.0, "tuck_blocked": 1.0}
    dx, dy, dyaw = stance.shift
    if (math.hypot(dx, dy) > SHIFT_MIN or abs(dyaw) > SHIFT_MIN) and hasattr(robot, "shift_base"):
        robot.shift_base(dx, dy, dyaw)
        stance, check, off = after_base_move(robot, stance, option, check, base_pose_then, recheck,
                                             replaying=replay_reach is not None)
        if check is None:  # the base ended elsewhere and the plan doesn't hold from there: nothing else moved
            return {"base_off": off, "aborted": 1.0, "holding": 0.0}
    tool = make_end_effector(robot, robot.profile.arms[stance.arm].end_effector)
    from roplay.motion import payload

    # weighing what it lifts (read-only: the joints' efforts in the holds below; roplay.motion.payload)
    weigher = payload.Weigher(robot, ik.joints, ik.site, item=item[0] if item else None) \
        if payload.weigh_on(robot) and payload.Weigher.able(robot) and hasattr(robot, "advance") else None
    if getattr(robot, "_weigh_pending", None) is not None:
        robot._weigh_pending = None  # (an earlier pick's: never weighed now)
    s = sync() if sync else None
    # opens while the arm moves: all the way, unless that would put the fingers by something where the hand rests
    # (open_here); then the rest of the way as the hand gets to the pre-grasp (the "pre" mark: a gripper command
    # between two servo ticks of the reach's stream, as the stage marks are)
    w_first = open_here(iks, stance.arm, s, robot.profile, gripper_open_m, tool.width()) if s is not None else None
    tool.open_to(gripper_open_m if w_first is None else w_first)
    opened = {"full": w_first is None}

    def open_full() -> None:
        if not opened["full"]:
            opened["full"] = True
            tool.open_to(gripper_open_m)
            if hasattr(robot, "_record"):
                robot._record("open_on_the_way", first_m=round(float(w_first), 4), full_m=round(gripper_open_m, 4))

    wps = world_waypoints(option.waypoints, base_pose_then, base_z)
    errs = {}
    # lean + reach in one fast move to a staging point a little behind the pre-grasp (the real arm
    # lags the command by a cm or two while moving fast), then the slow straight move to it
    import mink

    told = on_stage or (lambda name: None)

    def stage(name: str) -> None:
        if name in ("pre", "grasp", "back_off", "close"):
            open_full()  # (the fingers all the way open before anything goes near the item)
        if name == "grasp" and weigher is not None:  # the line into the grasp starts here: which way each joint
            weigher.mark("ref")  # comes to rest at the grasp (its friction's side, for the weighing)
        told(name)

    approach = mink.SO3(np.asarray(check.quat, float)).as_matrix()[:, 2]
    staging = wps[0][0] - STAGING_BACK * approach
    stage("reach")
    q_from, q_to = joint_reach(robot, ik, stance, check)
    how = None
    done_moves: set = set()  # the stages the approach already did, in one motion with the reach
    if replay_reach is not None and (done := _call_replay(replay_reach, stage)) is not None:
        last = {j: done[j] for j in ik.joints}
        ik.set_joints(last)
        at = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
        if at <= RETRY_GRASP_ERR:  # the rehearsal's approach ran on into the grasp in one motion: so did this
            errs.update(pre=0.0, grasp=at)
            done_moves = {"pre", "grasp"}
        # else onto the plan's exact pre-grasp, as the rehearsal's reach ended: the recording is sampled (25 Hz)
        # and its last sample can be the arm still gliding in -- robot day 12-05 the next move started
        # 17 mrad away in one tick and the 0.3 rad/s rule stopped the arm
        elif check.q and replay_line is None:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
        # (with the rehearsal's own lines in to replay, no glide onto the real plan's pre-grasp shape: planned again
        # from the real arm it can be another wrist roll -- twin 12-07, the left arm 100 mrad out of the tube on j7)
        how = "replay"
    # first choice when the torso stays: the hand along a straight line to the staging point, onto the
    # planned shape (as a person reaches: from a tucked arm, a joint-space move arcs the hand up over a
    # shelf's deck), else straight to the planned pre-grasp in joint space, or around whatever that would
    # sweep by a planned joint path -- and, when the lines in can be rehearsed from there, on to the
    # pre-grasp and into the grasp in the same motion (no stop until the hand is at the grasp point)
    if how is None and q_to is not None and all(abs(q_to[j] - q_from[j]) < 1e-9 for j in stance.torso):
        pre_q = {j: check.q[0][j] for j in ik.joints}
        reach = None  # (how, arm waypoints ending on pre_q, index where the line ends / the glide begins)
        lp = getattr(robot, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None:
            cur = lp.reach(iks, stance.arm, q_from, q_to, s, gripper_open_m, "grab")
            why = lp.trial(cur) if cur is not None else None
            if cur is not None and why is None:
                reach = ("curobo", cur, None)
                lp.used("grab", "curobo")
            elif cur is not None and lp.asks:
                lp.asks[-1]["gate"] = why
        if reach is None:  # today's reach
            line = line_reach(ik, q_from, staging, check.quat, check.q[0], s)
            glide_ok = line is not None and joint_reach_clear(iks, line[-1], pre_q, s, (stance.arm, gripper_open_m),
                                                              robot.profile)
            if glide_ok and getattr(ik, "reach_unseen", None) is not None and \
                    ik.reach_unseen(list(line) + [pre_q], s, q_from) is not None:
                glide_ok = False  # (hook, grasp_search) the line passes through space the eyes didn't see: the joint move
            if hasattr(robot, "_record"):
                robot._record("line_reach", solved=line is not None, glide_clear=bool(glide_ok))
            if glide_ok:
                turned = turn_on_the_way(iks, line, pre_q, s, (stance.arm, gripper_open_m), robot.profile)
                if hasattr(robot, "_record"):
                    robot._record("reach_turn", on_the_way=turned is not None)
                reach = ("line_turn", turned, len(turned) - 1) if turned is not None else \
                    ("line", [dict(w) for w in line] + [pre_q], len(line) - 1)
            else:
                path = [q_from, q_to] if joint_reach_clear(iks, q_from, q_to, s, (stance.arm, gripper_open_m),
                                                           robot.profile) \
                    else reach_path(iks, q_from, q_to, s, robot.profile, stance.arm, gripper_open_m)
                if path is not None:
                    reach = ("joints", [{j: w[j] for j in ik.joints} for w in path], None)
        if reach is not None:
            how = reach[0]
            if hasattr(tool, "pre_shape"):  # the opening the plan verified, before anything moves (never narrower)
                tool.pre_shape(object_width_m, open_m=gripper_open_m)
            # (fingers still opening on the way: the rest of the opening at the "pre" mark, in the same motion)
            last, done_moves = _approach(robot, ik, reach, wps, check.quat, tuple(item), sync, speed, stage, errs,
                                         blend=(iks, s, (stance.arm, gripper_open_m), robot.profile))
    # a lean: torso and arm straight to the planned pre-grasp in joint space when that's clear all the way,
    # or around whatever it would sweep by a planned joint path -- what the planner's dry run
    # (StanceChooser._reach_miss) accepts a lean stance for. (Motion step 2 had folded this into the
    # torso-stays branch, leaving a lean only the streamed reach below: demo-2 hothead's tray push slid
    # onto another arm shape 114 mm off the rim, a stance the dry run had passed for its joint reach.)
    if how is None and q_to is not None and any(abs(q_to[j] - q_from[j]) >= 1e-9 for j in stance.torso):
        path = [q_from, q_to] if joint_reach_clear(iks, q_from, q_to, s, (stance.arm, gripper_open_m), robot.profile) \
            else reach_path(iks, q_from, q_to, s, robot.profile, stance.arm, gripper_open_m)
        if path is not None:
            from roplay.motion.jointplan import stream_joint_path

            stream_joint_path(robot, path, classes="reach", ik=ik)  # (transit, then approach into the pre-grasp)
            last = dict(check.q[0])
            how = "joints"
    if how is None:
        last = reach_while_leaning(robot, iks, stance.torso, stance.arm, staging, check.quat, speed=speed * REACH_SPEED_X,
                                   sync_qpos=s, grip_width=gripper_open_m)[stance.arm]
        # onto the rehearsed solution: the streamed reach can end on another arm shape (or stuck a few
        # cm short beside the neighbours) where the straight moves that follow can't track; the plan's
        # IK found this pre-grasp joint set at this stance, so go there in joint space (short move)
        if check.q:
            last = joint_glide(robot, ik.joints, last, check.q[0]) or last
    open_full()  # (a reach that didn't pass a "pre" mark: before the lines in)
    if hasattr(robot, "_record"):
        robot._record("reach_how", how=how or "lean")
    # staged check: the hand must be at the staging point before anything goes near the item. A
    # streamed reach can slide onto another arm shape and end far off (behind a table edge, low)
    # (an approach that ran on into the grasp: where its reach part ended, on the plan's pre-grasp joints)
    # (the IK's model of the rest of the robot synced first: a joint-space lean -- "joints" -- moves the torso without
    # it, and the hand read from the torso before the lean: a 0.42 rad lean onto the tray's rim measured 269 mm off a
    # reach that had arrived 41 mm from staging, as planned; demo-2 tray slide from a lean, 12-17)
    if sync is not None:
        ik.sync(sync())
    ik.set_joints(dict(check.q[0]) if done_moves and check.q else last)
    off = float(np.linalg.norm(ik.fk(frame="world")[0] - staging))
    ik.set_joints(last)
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
        # the real run: back out along the rehearsal's own line in, reversed (the same joints, so inside the tube).
        # A line planned again from the grasp can take another arm shape for the same hand line: twin 12-08, forced
        # off-pads back-offs 6-53 mrad off the rehearsed path, every other stage <= 10; the realistic bench's
        # cube_right 6 stop (102 mrad, 12-07) was one
        if replay_back is not None:
            back = reversed_line(getattr(replay_back, "seg", None), ik, wps[0][0],
                                 dict(zip(ik.joints, robot.commanded_positions(ik.joints), strict=True)))
            done = replay_back(back) if back else None
            if done is not None:
                last = {j: done[j] for j in ik.joints}
                ik.set_joints(last)
                return
        move_tcp(robot, ik, wps[0][0], check.quat, frame="world", speed=speed, ignore=tuple(item),
                 sync_qpos=sync() if sync else None, start_q=last)
        last = ik.arm_q()

    for i, ((p, _), label) in enumerate(zip(wps, ("pre", "grasp", "lift"), strict=False)):
        if label in done_moves:
            pass  # moved there already, in the approach's one motion: only its checks below
        elif label == "lift":
            stage("close")
            real = not getattr(robot, "sees_truth", True)
            want = off = None
            if stall_m is not None:
                from roplay.motion.fingers import calib_value

                # the reading the pads on the item should stall at, as THIS backend reads it: the finger model's
                # (twin) reading + the real gripper's reading offset (+4.7 mm, fitted 12-05, applied 12-08: MOT-01).
                # The close's fast phase stops short of the same number
                want = stall_expected(robot.profile, stall_m, real)
                off = want - stall_m
            kw = {"expect_m": want} if want is not None else {}
            if squeeze_m:
                kw["squeeze_m"] = float(squeeze_m)
            if squeeze_effort is not None:
                kw["squeeze_effort"] = float(squeeze_effort)
            tool.grasp(object_width_m, **kw)
            rec("grasp_steps", item_width_m=round(object_width_m, 4), steps=list(getattr(tool, "steps", [])),
                efforts=list(getattr(tool, "efforts", [])), effort_now=_effort_now(tool),
                **({"squeeze_m": round(float(squeeze_m), 4)} if squeeze_m else {}),
                **({"squeeze_effort": round(float(squeeze_effort), 3)} if squeeze_effort is not None else {}))
            if stall_m is not None:
                # the pads on the item stall where the finger model says; much wider = an edge or the
                # finger roots (real 12:59: 92.7 mm on a 75 mm cube), which a lift drops or tips.
                # sigma: the caller's (exactly), else the item's width spread the plan carries (from the eyes:
                # GrabPlanner.fit_fingers) or the calibration's model error, on the real robot with the applied
                # offset's own spread in quadrature (fingers.stall_sigma)
                wstd = getattr(option, "width_std", None)
                sig = stall_gate_sigma(robot.profile, real, wstd, stall_sigma_m)
                got = getattr(tool, "contact_m", None) or tool.width()  # (where it stalled, before any squeeze)
                rec("stall_check", expected_m=round(want, 4), got_m=round(got, 4), sigma_m=round(sig, 4),
                    ok=bool(got <= want + STALL_K * sig), off_m=round(got - want, 4), reading_offset_m=round(off, 4),
                    reading_offset_src=calib_value(robot.profile, "reading_offset_real_m")[1] if real else "twin",
                    width_std_m=None if wstd is None else round(float(wstd), 4))
                errs["stall_off"] = got - want
                _stall_drift(robot, got - want, real, rec)
                miss = miss_allowance(want, object_width_m, sig, real)
                if got < want - miss and stall_miss_log_only():
                    # robot-day probe (ROPLAY_STALL_MISS=log, one run, owner's OK): the can stall model reads ~10 mm
                    # wide on real cans (12-12/12-14: 65.8-66.3 mm got vs ~76 mm wanted at three depths) -- log it
                    # and carry on, so the lift shows whether the grip holds
                    rec("stall_miss_logged", expected_m=round(want, 4), got_m=round(got, 4),
                        narrow_by_m=round(want - got, 4), allowed_m=round(miss, 4),
                        note="ROPLAY_STALL_MISS=log: not letting go")
                elif got < want - miss:  # the pads aren't on it where the plan put them: a miss, not a hold to carry
                    rec("stall_miss", expected_m=round(want, 4), got_m=round(got, 4), narrow_by_m=round(want - got, 4),
                        allowed_m=round(miss, 4), note="fingers stalled much narrower than the pads on the item would")
                    tool.open_to(gripper_open_m)
                    robot.wait(0.4)
                    back_off()
                    errs.update(aborted=1.0, holding=0.0, stall_miss=want - got)
                    return errs
                if got > want + STALL_K * sig:
                    tool.open_to(gripper_open_m)
                    robot.wait(0.4)
                    back_off()
                    errs.update(aborted=1.0, holding=0.0, off_pads=got - want)
                    return errs
            if weigher is not None:  # the same hold, read as it passes: the reference (the table carries the item)
                weigher.note_item()
                weigher.hold("ref", HOLD_AFTER_CLOSE_S)
            else:
                robot.advance(HOLD_AFTER_CLOSE_S) if hasattr(robot, "advance") else None
            if lift_probe_on():  # where the item first leaves the table, in both flows (lift here, or the caller's)
                probe, last = lift_probe(robot, iks, stance.arm, tool, last, check.quat, p, wps[0][0], item,
                                         gripper_open_m, sync=sync, stage=stage, weigher=weigher)
                if "skipped" not in probe:
                    errs["probe_fall"] = probe["fall_m"]  # (the trace: the robot log's "lift_probe")
                if not probe["ok"]:  # put back down, open, backed off to the pre-grasp: a slip, not a hold
                    errs.update(holding=0.0, probe_slip=1.0)
                    return errs
                _weigh_out(robot, weigher)
            if not lift:  # the caller lifts it, in one motion with what it does next (SimSkills._transport)
                stage("lift")
                errs["lift"] = 0.0
                continue
        if label not in done_moves:
            if label == "grasp" and hasattr(tool, "pre_shape"):
                # at the pre-grasp, away from the item: the opening the plan verified, never narrower
                tool.pre_shape(object_width_m, open_m=gripper_open_m)
            s = sync() if sync else None
            stage(label)
            done_line = replay_line(label) if replay_line is not None and label in ("pre", "grasp") else None
            if done_line is not None:  # the real run: the rehearsal's own line, sample for sample
                last = {j: done_line[j] for j in ik.joints}
                ik.set_joints(last)
                errs[label] = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(p, float)))
            else:
                # in to the item only along a rehearsed line (a blind stream can sweep a neighbour over); the
                # few cm from the staging point to the pre-grasp are in the clear
                errs[label] = move_tcp(robot, ik, p, check.quat, frame="world", speed=speed,
                                       ignore=tuple(item) if i else (), sync_qpos=s, start_q=last,
                                       strict=label == "grasp")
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
            allow, allow_src, sag_model = settle_allowance(robot, ik, last)
            for attempt in range(LAND_RETRIES + 1):
                robot.wait(SETTLE_BEFORE_CLOSE_S)
                meas = measured_tcp(robot, ik, last)
                e = meas - np.asarray(p, float)
                short = -float(e @ approach_v)  # > 0: stopped short of the grasp point along the approach
                total = float(np.linalg.norm(e))
                ok = short <= LAND_SHORT_M + allow and total <= MEAS_GRASP_TOL + allow
                rec("grasp_pose", target=[round(float(v), 4) for v in p], measured=[round(float(v), 4) for v in meas],
                    err_m=round(total, 4), short_m=round(short, 4), attempt=attempt, ok=ok,
                    allow_m=round(allow, 4), allow_src=allow_src,
                    sag_model_m=None if sag_model is None else round(sag_model, 4),
                    side_m=None if getattr(option, "side_m", None) is None else round(option.side_m, 4))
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
    hold_s = payload.weigh_hold_s()  # (0 by default: no hold of its own; the probe's is the loaded window)
    if hold_s > 0 and lift and errs.get("lift") is not None and not lift_probe_on() and hasattr(robot, "advance") \
            and tool.is_holding():  # (the rehearsal holds too: the real run does what was rehearsed)
        if weigher is not None:
            weigher.hold("loaded", hold_s)
            _weigh_out(robot, weigher)
        else:
            robot.advance(hold_s)
    errs["holding"] = float(tool.is_holding())
    try:  # the hold's reading and effort at the top of the lift, every pick (12-14: we'd never logged the effort)
        rec("hold_reading", reading_m=round(float(tool.width()), 4), effort=_effort_now(tool),
            holding=bool(errs["holding"]),
            close_cmd_m=None if getattr(tool, "_grasp_target", None) is None else round(float(tool._grasp_target), 4))
    except Exception:  # noqa: BLE001 -- a receipt
        pass
    if not errs["holding"] and hold_check_log_only() and float(tool.width()) >= 0.005:
        rec("holding_logged", reading_m=round(float(tool.width()), 4),
            close_cmd_m=None if getattr(tool, "_grasp_target", None) is None else round(float(tool._grasp_target), 4),
            note="ROPLAY_HOLD_CHECK=log: the reading is at the close command, not shut: carrying on")
        errs["holding"] = 1.0
        errs["holding_logged"] = 1.0
    if weigher is not None and weigher.samples["ref"] and not weigher.samples["loaded"] and lift and errs["holding"]:
        robot._weigh_pending = weigher  # no loaded window yet: the next still moment with it in the hand (weigh_at_rest)
    return errs


def stall_gate_sigma(profile, real: bool, width_std: Optional[float] = None,
                     override: Optional[float] = None) -> float:
    """The stall gate's sigma: the caller's `override` exactly, else fingers.stall_sigma (the item's width spread
    from the eyes or the calibration's model error, the real robot's reading-offset spread in quadrature)."""
    if override is not None:
        return float(override)
    from roplay.motion.fingers import stall_sigma

    return stall_sigma(profile, width_std, real=real)


def miss_allowance(want_m: float, object_width_m: float, sigma_m: float, real: bool) -> float:
    """How much narrower than `want_m` (the expected stall reading) the fingers may stall before it's a miss. The
    twin: STALL_MISS_K sigma + STALL_MISS_TOL_M. The real robot (12-14 refit): at least down to the item's own width
    less REAL_MISS_SQUASH_M and the same sigma + tol (its stall sits at the item's width, not at the model's)."""
    miss = STALL_MISS_K * sigma_m + STALL_MISS_TOL_M
    if real:
        miss = max(miss, want_m - (object_width_m - REAL_MISS_SQUASH_M - STALL_MISS_K * sigma_m - STALL_MISS_TOL_M))
    return miss


def stall_expected(profile, stall_m: float, real: bool) -> float:
    """The reading the pads on the item should stall at on this backend: the finger model's + the reading offset."""
    from roplay.motion.fingers import reading_offset

    return float(stall_m) + reading_offset(profile, real=real)


def _stall_drift(robot: Robot, off: float, real: bool, rec) -> None:
    """Self-check S6, per pick: keep the session's stall residuals (got - want) on the robot and log their running
    mean (`stall_drift`); past STALL_DRIFT_WARN_M after STALL_DRIFT_MIN_N picks = the applied reading offset or the
    finger model is off (a warning: logged, nothing refused). A later gauge-block test reads the same records."""
    hist = getattr(robot, "_stall_residuals", None)
    if hist is None:
        hist = []
        try:
            robot._stall_residuals = hist
        except AttributeError:
            return
    hist.append(float(off))
    mean = float(np.mean(hist))
    warn = bool(real and len(hist) >= STALL_DRIFT_MIN_N and abs(mean) > STALL_DRIFT_WARN_M)
    rec("stall_drift", n=len(hist), mean_m=round(mean, 4), last_m=round(float(off), 4), real=real, warn=warn)
    if warn:
        import logging

        logging.getLogger(__name__).warning(
            "stall drift: the last %d stalls read %+.1f mm off the finger model + reading offset on average (> %.0f mm):"
            " check the gripper calib reading_offset_real_m (gauge-block test)", len(hist), mean * 1e3,
            STALL_DRIFT_WARN_M * 1e3)


def weigh_at_rest(robot: Robot, item: str, n: int = 8, dt: float = 0.01) -> Optional[Dict]:
    """A pick that lifted without a hold of its own leaves its weighing pending (the reference window taken): the
    next time the arm is at rest with the item in the hand (the real run: the start of the drop, the brain's turn
    after the pick has passed meanwhile), a few quick readings are the loaded window -- no hold, no motion, ~n x dt.
    Returns the `payload` record, or None (nothing pending for this item, or the arm wasn't still)."""
    w = getattr(robot, "_weigh_pending", None)
    robot._weigh_pending = None
    if w is None or w.item != item:
        return None
    for _ in range(max(2, n)):
        w.sample("loaded")
        robot.wait(dt)
    from roplay.motion import payload

    est = w.estimate(payload.BiasModel.load() if not getattr(robot, "sees_truth", True) else None, skip_s=0.0)
    if est is None:
        return None
    rec = dict(est.as_dict(), at="rest")
    if hasattr(robot, "_record"):
        robot._record("payload", **rec)
    return rec


def _weigh_out(robot: Robot, weigher) -> None:
    """The weighing's estimate into the robot log (`payload`), once, when it has a loaded window."""
    if weigher is None or not weigher.samples["loaded"] or getattr(weigher, "done", False):
        return
    weigher.done = True
    from roplay.motion import payload

    est = weigher.estimate(payload.BiasModel.load() if not getattr(robot, "sees_truth", True) else None)
    if est is not None and hasattr(robot, "_record"):
        robot._record("payload", **est.as_dict())
