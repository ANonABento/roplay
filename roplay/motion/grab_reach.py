"""The grab's joint-space reach: the glide, the clearance check along a joint move, rounded corners, the turn on the
way, the planned path around something and the solved line to the staging point (moved from roplay/motion/grab.py,
which still offers every name; `line_reach` itself stays there: a test counts its `_line_reach` calls through it).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.motion.grab_lean import torso_targets
from roplay.motion.ik import COLLISION_GAP as REACH_GAP  # every arm part keeps the gate's REHEARSE_GAP
#   from the world on a joint-space reach (robot-self: ik.SELF_GAP, min_gap's units)
from roplay.motion.ik import ArmIK
from roplay.motion.stance import Check, Stance
from roplay.robot.interface import Robot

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
