"""Checking a stance with the real arm IK in a twin of the scene (split out of stance.py, moved as it was):
verify_in_scene, the same-arm twin pose, the collision-free first try and the riding arms' check. stance.py re-exports
every name here; this module never imports stance.py. (GrabPlanner calls verify_in_scene through stance.py's own name:
tests swap it there.)"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from roplay.motion.stance_common import (BASE_JOINTS, CHECK_RIDING_ARMS, LEAN_SAG, OTHER_ARM_GAP, OTHER_ARM_SAMPLES,
                                         ROBOT_BODY, Check, GripOption, Stance, body_clearance, set_gripper,
                                         shifted_pose, turn_z_to, world_waypoints)


def verify_in_scene(iks: Mapping[str, "ArmIK"], qpos: np.ndarray, stance: Stance, option: GripOption,  # noqa: F821
                    base_pose, touch: Sequence[str] = (), grip_width: "Optional[float] | str" = "max",
                    prune_reach: bool = False) -> Check:
    """Run the real arm IK through every waypoint at this stance in a twin of the scene.
    prune_reach: a waypoint provably out of the arm's reach (ArmIK.out_of_reach) fails the check without a solve;
    the failed Check then has no `miss` (callers that step the base or lean by the miss must not ask for it).

    iks: ArmIK per arm built on the scene model; qpos: the scene state now (robot at base_pose);
    touch: body-name prefixes the finger pads may touch on the grasp/lift waypoints (the item);
    grip_width: the gripper is checked open this wide (the grab opens it before the approach); "max" (default):
    the widest it can really open (shared.max_opening, the profile's gripper model); None: as it is."""
    import mink

    ik = iks[stance.arm]
    m = ik.m
    q2 = np.array(qpos, float)
    if grip_width == "max":
        from roplay.motion.shared import max_opening

        grip_width = max_opening(ik.profile, ik.profile.arms[stance.arm].end_effector)
    if grip_width is not None:
        set_gripper(m, q2, ik.profile, ik.profile.arms[stance.arm].end_effector, grip_width)
    for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, stance.shift), strict=True):
        q2[m.jnt_qposadr[m.joint(n).id]] = v
    for n, v in stance.torso.items():
        q2[m.jnt_qposadr[m.joint(n).id]] = v
    ik.sync(q2)
    problems: List[str] = []
    gap = body_clearance(m, ik.cfg.data, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_"))
    moves = [n for n in stance.torso if abs(q2[m.jnt_qposadr[m.joint(n).id]] - qpos[m.jnt_qposadr[m.joint(n).id]]) > 1e-6]
    if moves:
        gap -= LEAN_SAG  # a trunk that leans droops a little under the arm's load: keep that much more room
    if moves and gap >= 0.02:
        # and on the way there, with room for the sag: a lean can pass the chest over the table edge
        # before it settles (and the twin's torso droops a cm or two under load while it moves)
        for f in (0.25, 0.5, 0.75):
            qf = q2.copy()
            for n in moves:
                a_ = m.jnt_qposadr[m.joint(n).id]
                qf[a_] = qpos[a_] + f * (q2[a_] - qpos[a_])
            ik.sync(qf)
            gap = min(gap, body_clearance(m, ik.cfg.data, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_")) - LEAN_SAG)
        ik.sync(q2)
    if gap < 0.02:
        problems.append(f"torso/base {gap * 1e3:.0f} mm from something")
    # the other arms ride along on the base shift and the lean, as they are: they must stay clear too
    # (a free hand at the ready pose swung into a cup beside the one being picked, twin seed 18). One
    # that wouldn't is brought in to the carry pose first (`Check.tuck`), as a person keeps the free
    # hand out of the way; if even that isn't clear, the stance is refused.
    tuck: Dict[str, Dict[str, float]] = {}
    from roplay.motion.grab import SHIFT_MIN

    # only a shift the grab really drives counts (it skips those inside the docking error): an arm
    # tucked for one it skips is only a cost
    dx_, dy_, dyaw_ = stance.shift
    shifts = math.hypot(dx_, dy_) > SHIFT_MIN or abs(dyaw_) > SHIFT_MIN
    # the grabbing arm rides a base shift as it is, before it reaches (twin 2026-12-03: a 0.3 rad turn at
    # the drinks table swept the hand hanging by the counter through the cup it was about to pick): if it
    # wouldn't stay clear it's brought in to the carry pose first, like a free arm. Checked whatever
    # CHECK_RIDING_ARMS says (that switch is about the other arm)
    if shifts and not _rides_clear(ik, qpos, stance, base_pose):
        from roplay.runtime.navigation.posture import carry_pose

        cq = {j: v for j, v in carry_pose(ik.profile).q.items() if j in ik.joints}
        if len(cq) == len(ik.joints) and _rides_clear(ik, qpos, stance, base_pose, cq):
            tuck[stance.arm] = cq
        else:
            problems.append(f"the {stance.arm} hand would pass close to something as the base shifts (even brought in)")
            return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
    if shifts or (CHECK_RIDING_ARMS and moves):
        # (the base shift alone unless CHECK_RIDING_ARMS: the lean's part is that switch's -- demo-2 seed 4,
        # a 1 cm step with a crouch tucked the free arm for the crouch, and the held burger then found no
        # way in past it)
        ride = stance if CHECK_RIDING_ARMS else replace(stance, torso={})
        for other, oik in iks.items():
            if other == stance.arm:
                continue
            if _rides_clear(oik, qpos, ride, base_pose):
                continue
            if oik.held:  # a holding arm stays where its carry step put it (not swung down to the carry pose)
                problems.append(f"the {other} arm, holding {', '.join(oik.held)}, would pass close to something on the way")
                return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
            from roplay.runtime.navigation.posture import carry_pose

            cq = {j: v for j, v in carry_pose(oik.profile).q.items() if j in oik.joints}
            if len(cq) == len(oik.joints) and _rides_clear(oik, qpos, ride, base_pose, cq):
                tuck[other] = cq
                continue
            problems.append(f"the {other} arm would pass close to something on the way (even brought in)")
            return Check(ok=False, q=[], problems=problems, body_gap=gap, blocked=True)
    base_z = float(ik.cfg.data.body(ik.profile.base_frame).xpos[2])
    wps = world_waypoints(option.waypoints, base_pose, base_z)
    seed = stance.seed
    quat = None
    qs: List[Dict[str, float]] = []
    Rb = option.rotation()
    if Rb is not None:
        c, s_ = math.cos(base_pose[2]), math.sin(base_pose[2])
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
        quat = mink.SO3.from_matrix(Rz @ Rb).wxyz
    for i, ((p, a), w) in enumerate(zip(wps, option.waypoints, strict=True)):
        if a is not None and quat is None:
            start = seed or ik.arm_q()
            saved = ik.cfg.q.copy()
            R0 = mink.SO3(ik.fk(start)[1]).as_matrix()
            ik.sync(saved)
            quat = mink.SO3.from_matrix(turn_z_to(R0, a)).wxyz
        if prune_reach and (why := ik.out_of_reach(p, quat)) is not None:
            # provably out of reach (ArmIK.out_of_reach: further than the arm stretches, torso and base as they
            # are): no solve can pass, so none is run. Only for a caller that never reads the miss (no base nudge,
            # no lean follow a failed check: GrabPlanner._verify_one), which is all the miss is for
            problems.append(f"waypoint {i}: {why}")
            return Check(ok=False, q=qs, problems=problems, body_gap=gap, quat=quat)
        # cheap rejection first: the same solve without the collision limits (most of the cost). If
        # even that can't get within FREE_MISS of the waypoint, the full one can't either
        fik = _free_ik(ik)
        fik.sync(ik.cfg.q)
        rf = fik.solve(p, quat, frame="world", seed=seed)
        r = rf if (not rf.ok and rf.pos_err > FREE_MISS) else \
            ik.solve(p, quat, frame="world", seed=seed, ignore=tuple(touch) if i else ())
        if not r.ok:
            problems.append(f"waypoint {i}: " + "; ".join(r.problems))
            ik.set_joints(r.q)
            miss = p - ik.fk()[0]
            blocked = any(("from" in pr) or ("rotated" in pr) for pr in r.problems)
            return Check(ok=False, q=qs, problems=problems, body_gap=gap, quat=quat, miss=miss, blocked=blocked)
        qs.append(r.q)
        seed = r.q
        ik.set_joints(r.q)  # next waypoint starts here (and sees the arm here)
    if qs and not problems:
        qs = same_arm_twin(ik, qs, {j: float(qpos[m.jnt_qposadr[m.joint(j).id]]) for j in ik.joints}, touch)
    return Check(ok=not problems, q=qs, problems=problems, body_gap=gap, quat=quat, tuck=tuck)


TWIN_ATOL = 1e-4  # m (and rotation-matrix entries): every link where it was = the same arm pose
TWIN_GAP = 0.02  # m: the turned links keep at least this from everything (or as much as before)
TWIN_SAMPLES = 12  # poses along the joint move from the arm now, to measure how far its links travel


def _link_travel(ik, q0: Mapping[str, float], q1: Mapping[str, float], bodies: np.ndarray) -> float:
    """How far the arm's links travel (m, summed over its bodies) on a straight joint move q0 -> q1."""
    d = ik.cfg.data
    last, total = None, 0.0
    for f in np.linspace(0.0, 1.0, TWIN_SAMPLES + 1):
        ik.set_joints({j: q0[j] + f * (q1[j] - q0[j]) for j in ik.joints})
        x = d.xpos[bodies].copy()
        if last is not None:
            total += float(np.linalg.norm(x - last, axis=1).sum())
        last = x
    return total


def same_arm_twin(ik, qs: List[Dict[str, float]], q_now: Mapping[str, float],
                  touch: Sequence[str] = ()) -> List[Dict[str, float]]:
    """The planned joint sets `qs` (pre-grasp first), on the joint "branch" the arm is on now.

    A 7-joint arm reaches the same pose with two sets of shoulder (or wrist) angles: (a, b, c) and
    (a +- pi, -b, c +- pi) when three joint axes meet -- every link exactly where it was. The IK takes
    whichever its seed (the reach map's) leads to; a joint move from the arm now onto the other one
    swings the whole arm out and round (the upper arm sweeps up through the side) although the
    hand ends in the same place, and the straight hand reach -- which keeps the arm's own branch --
    ends too far from it in joints to glide on. So: try every such twin (found by forward
    kinematics, not assumed: three neighbouring joints, within their safe ranges, every link past
    them in the same place and turned the same way for every waypoint, and the two links in between
    -- turned half a turn about their own axes -- no closer to anything) and keep the set whose
    joint move from now moves the arm's links least."""
    joints = list(ik.joints)
    m, d = ik.m, ik.cfg.data
    saved = ik.cfg.q.copy()
    try:
        root = int(m.jnt_bodyid[m.joint(joints[0]).id])

        def under_root(b: int) -> bool:
            while b > 0:
                if b == root:
                    return True
                b = int(m.body_parentid[b])
            return False

        arm_bodies = np.array([b for b in range(m.nbody) if under_root(b)], int)  # the arm and its hand

        def subtree(top: int) -> np.ndarray:
            out = []
            for b in range(m.nbody):
                x = b
                while x > 0 and x != top:
                    x = int(m.body_parentid[x])
                if x == top:
                    out.append(b)
            return np.array(out, int)

        def links(q, k):
            ik.set_joints({j: q[j] for j in joints})
            return d.xpos.copy(), d.xmat.copy(), ik.min_gap(tuple(touch) if k else ())

        ref = [links(q, k) for k, q in enumerate(qs)]
        best, best_cost = qs, _link_travel(ik, q_now, qs[0], arm_bodies)
        for i in range(len(joints) - 2):
            a, b, c = joints[i], joints[i + 1], joints[i + 2]
            past = subtree(int(m.jnt_bodyid[m.joint(c).id]))  # turned the same way (the two above: half a turn)
            for sa in (math.pi, -math.pi):
                for sc in (math.pi, -math.pi):
                    twin = []
                    for k, (q, (xp, xm, gap)) in enumerate(zip(qs, ref, strict=True)):
                        t = dict(q)
                        t[a], t[b], t[c] = q[a] + sa, -q[b], q[c] + sc
                        if not all(ik.profile.safe_range(j)[0] <= t[j] <= ik.profile.safe_range(j)[1] for j in (a, b, c)):
                            break
                        xp2, xm2, gap2 = links(t, k)
                        if not (np.allclose(xp, xp2, atol=TWIN_ATOL) and np.allclose(xm[past], xm2[past], atol=TWIN_ATOL)) \
                                or gap2 < min(gap, TWIN_GAP) - 1e-3:
                            break
                        twin.append(t)
                    else:
                        cost = _link_travel(ik, q_now, twin[0], arm_bodies)
                        if cost < best_cost - 1e-3:
                            best, best_cost = twin, cost
        return best
    finally:
        ik.cfg.update(saved)


FREE_MISS = 0.01  # m: a collision-free IK that misses a waypoint by more than this rejects it outright


def _free_ik(ik):
    """A collision-free twin of this arm IK (same model), made once: a cheap first try at a waypoint."""
    f = getattr(ik, "_free_twin", None)
    if f is None:
        from roplay.motion.ik import ArmIK

        f = ik._free_twin = ArmIK(ik.profile, ik.m, ik.arm, collisions=False, torso=ik.torso)
    shared = ik.__dict__.get("_solve_memo")
    if shared is not None and f.__dict__.get("_solve_memo") is not shared and getattr(ik, "_memo_shared", False):
        f._solve_memo, f._memo_shared = shared, True  # (a look's shared IK memo: its own make-up is in the key)
    return f


def _rides_clear(oik, qpos, stance: Stance, base_pose, arm_q: Optional[Dict[str, float]] = None) -> bool:
    """Does an arm that isn't grabbing stay clear (OTHER_ARM_GAP, or as close as it starts) while the
    base shifts and the torso leans under it, held at its joints now (or at `arm_q`)?"""
    m = oik.m
    saved = oik.cfg.q.copy()
    try:
        oik.sync(np.asarray(qpos, float))
        if arm_q:
            oik.set_joints(arm_q)
        start_gap = oik.min_gap()
        worst = np.inf
        for f in np.linspace(0.0, 1.0, OTHER_ARM_SAMPLES):
            qf = np.array(qpos, float)
            for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, tuple(f * c for c in stance.shift)), strict=True):
                qf[m.jnt_qposadr[m.joint(n).id]] = v
            for n, v in stance.torso.items():
                a_ = m.jnt_qposadr[m.joint(n).id]
                qf[a_] = qpos[a_] + f * (v - qpos[a_])
            for n, v in (arm_q or {}).items():
                qf[m.jnt_qposadr[m.joint(n).id]] = v
            oik.sync(qf)
            worst = min(worst, oik.min_gap())
        return worst >= min(OTHER_ARM_GAP, start_gap - 0.002)
    finally:
        oik.cfg.update(saved)
