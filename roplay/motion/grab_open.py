"""How far the fingers can open where the hand is (moved from roplay/motion/grab.py, which still offers every
name).
"""

from __future__ import annotations

from typing import List, Mapping, Optional

import numpy as np

from roplay.motion.grab_reach import REACH_GAP
from roplay.motion.ik import ArmIK
from roplay.motion.shared import max_opening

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
