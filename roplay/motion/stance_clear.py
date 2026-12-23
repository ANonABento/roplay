"""Which grips have a clear way in and up (split out of stance.py, moved as it was): clear_options (the ghost
gripper's sweep), the fingertips backing out and the lift cut under a deck. stance.py re-exports every name here; this
module never imports stance.py."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from roplay.motion.stance_common import GripOption, Waypoint, world_waypoints


LIFT_CUT_STEPS = 6  # halvings when a blocked lift is lowered (~1.5 mm on a 9 cm range)


def _straight_lift(opt: GripOption) -> Optional[float]:
    """The rise (m) of a grip's third waypoint straight above its grasp (a pick's lift), else None."""
    if len(opt.waypoints) != 3:
        return None
    g, up = np.asarray(opt.waypoints[1].pos, float), np.asarray(opt.waypoints[2].pos, float)
    rise = float(up[2] - g[2])
    return rise if rise > 1e-6 and np.linalg.norm(up[:2] - g[:2]) <= 1e-6 else None


def clear_options(options: Sequence[GripOption], clearance, base_pose, base_z: float,
                  item: Sequence[str] = (), ride: Sequence[str] = (), push: bool = False,
                  min_lift: Optional[float] = None, tip_back: float = 0.0) -> Tuple[List[int], List[str]]:
    """Which grips have a clear approach (ghost gripper sweep in the scene)? Returns the indices
    kept and a reason per dropped grip. Grips without a full rotation are kept unchecked.
    min_lift (a pick: PICK_LIFT_MIN, its item off what it stands on): a grip whose way in is clear
    but whose straight lift runs into something overhead (the deck above a shelf's: 12-13, every can grip's wrist
    camera came within 13-17 mm of the band above the 79 cm deck at the 12 cm lift, the gate's gap is 20) lifts
    only as high as stays clear, never under min_lift -- as a person lifts a can off a shelf just enough to slide
    it out. Sets that grip's lift waypoint. None: lifts as given (places, drops, pushes).
    tip_back (m, > 0: the clearance checks fingertips end-on, `Clearance.tips`): a grip whose fingertips would stand
    on a surface of the item ahead of them (a tray's floor inside the rim it pinches) backs out along its approach
    until they keep the touch gap, at most this far (the pads then still cover pad_min_engage of what they pinch);
    all its waypoints move with it."""
    keep, why = [], []
    c, s = math.cos(base_pose[2]), math.sin(base_pose[2])
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    for i, opt in enumerate(options):
        Rb = opt.rotation()
        if Rb is None:
            keep.append(i)
            continue
        R = Rz @ Rb
        poses = [(p, R) for p, _ in world_waypoints(opt.waypoints, base_pose, base_z)]
        v, what = clearance.sweep(poses, item, ride=ride, any_part=push)
        if v < 0 and tip_back > 0.0 and not push and str(what).endswith(" tip)"):
            moved = _tip_back(opt, clearance, base_pose, base_z, R, item, ride, tip_back)
            if moved is not None:
                opt.waypoints, poses = moved
                v, what = clearance.sweep(poses, item, ride=ride)
        rise = _straight_lift(opt) if (v < 0 and min_lift is not None and not push) else None
        if rise is not None and rise > min_lift + 1e-4:
            cut = _cut_lift(opt, clearance, poses, rise, min_lift, item, ride)
            if cut is not None:
                g = opt.waypoints[1].pos
                wp = opt.waypoints[2]
                opt.waypoints[2] = Waypoint(np.array([g[0], g[1], g[2] + cut]), wp.approach, wp.cone_deg)
                v = 0.0
        if v >= 0:
            keep.append(i)
        else:
            why.append(f"{opt.name}: gripper {(-v) * 1e3:.0f} mm too close to {what}")
    return keep, why


TIP_BACK_STEP = 0.001  # m per try when a grip backs out to keep its fingertips off the item (clear_options tip_back)


def _tip_back(opt: GripOption, clearance, base_pose, base_z: float, R, item, ride, most: float):
    """The grip backed out along its approach by the least multiple of TIP_BACK_STEP (<= `most`) after which no
    fingertip stands on the item end-on (a tip violation no longer the worst one), as (waypoints, world poses);
    None if none does."""
    a = opt.waypoints[1].approach
    if a is None:
        return None
    a = np.asarray(a, float) / max(1e-9, float(np.linalg.norm(a)))
    for k in range(1, int(round(most / TIP_BACK_STEP)) + 1):
        b = k * TIP_BACK_STEP
        wps = [Waypoint(np.asarray(wp.pos, float) - b * a, wp.approach, wp.cone_deg) for wp in opt.waypoints]
        poses = [(p, R) for p, _ in world_waypoints(wps, base_pose, base_z)]
        v, what = clearance.sweep(poses, item, ride=ride)
        if v >= 0 or not str(what).endswith(" tip)"):
            return wps, poses
    return None


def _cut_lift(opt: GripOption, clearance, poses, rise: float, min_lift: float, item, ride) -> Optional[float]:
    """The highest straight lift in [min_lift, rise) whose sweep is clear (the way in clear too), less the planners'
    slack over the gate's gap (ik.PLAN_SLACK: the arm's own check keeps COLLISION_GAP), never under min_lift; else
    None. (A lift cut to exactly the ghost's gap put the wrist camera 21 mm from the deck above, and the arm check's
    23 mm refused the grip; straight down from under a deck, each mm lower is a mm more gap.)"""
    from roplay.motion.ik import PLAN_SLACK

    z = np.array([0.0, 0.0, 1.0])

    def clear(h: float) -> bool:
        p = [poses[0], poses[1], (poses[1][0] + h * z, poses[1][1])]
        return clearance.sweep(p, item, ride=ride)[0] >= 0

    if not clear(min_lift):
        return None
    lo, hi = min_lift, rise
    for _ in range(LIFT_CUT_STEPS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if clear(mid) else (lo, mid)
    return max(min_lift, lo - PLAN_SLACK)
