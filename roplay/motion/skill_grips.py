"""Grip options from a SkillPackage's grasps (schema 1.2) for an object sitting upright.

The skill says where the fingers go (contact keypoints) and which way the gripper comes in, in
the object's own frame. Here each grasp is tried at every turn the object's symmetry allows
(only those whose approach faces the robot), at a few downward tilts, and rolled 180 deg, and
turned into the planner's pre-grasp -> grasp -> lift waypoints. The planner then keeps what
clears the scene and rehearses clean, as for the shape-only `pick_options`.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from roplay.motion.shared import MOUNT_BASE_XY, PICK_LIFT_M
from roplay.motion.stance import BOX_FACE_MAX_DEG, PICK_AZIMUTHS_DEG, GripOption, Waypoint
from roplay.skills.adapt import scaled_keypoints
from roplay.storage.schemas import SkillPackage

UP = np.array([0.0, 0.0, 1.0])
SIDE_AZIMUTHS_DEG = PICK_AZIMUTHS_DEG[:3]  # any-angle objects: approach this far off the shoulder bearing (0, -35, 35:
#                                           the shape-only grid's inner three, stance.PICK_AZIMUTHS_DEG; MOT-61)
TURNS = {"none": (0.0,), "rot_z_180": (0.0, math.pi), "rot_z_90": tuple(k * math.pi / 2 for k in range(4))}


def _rz(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _tilts(lo: float, hi: float) -> List[float]:
    return [lo] if hi - lo < 1e-6 else [lo, (lo + hi) / 2, hi]


def contact_move(skill: SkillPackage, default=(0.0, 0.0, PICK_LIFT_M)) -> np.ndarray:
    """Where the held / pushed keypoints go once in contact: the last offset of the first
    `follow` constraint after the approach (a lift: straight up; a push: along the object's x),
    in the object's yaw frame (x / y turn with it, z is up). `default` if the skill has none."""
    for st in skill.stages:
        for c in st.constraints:
            if c.kind == "follow" and c.path:
                return np.asarray(c.path[-1].pos, float)
    return np.asarray(default, float)


def lift_height(skill: SkillPackage, default: float = PICK_LIFT_M) -> float:
    """How far the lift stage raises the object (its follow path's last z), else `default`."""
    for st in skill.stages:
        if st.name == "lift":
            for c in st.constraints:
                if c.kind == "follow" and c.path:
                    return float(c.path[-1].pos[2])
    return default


def skill_grip_options(skill: SkillPackage, center_base, live_extents: Sequence[float],
                       item_yaw: Optional[float] = None, mount_base=MOUNT_BASE_XY,
                       cone_deg: float = 15.0) -> List[GripOption]:
    """center_base: the object's centre (base_link); live_extents: its full x / y / z size;
    item_yaw: its yaw in base_link (None = any, e.g. a cylinder)."""
    oa = skill.object_abstraction
    sym = oa.symmetry if oa else "none"
    c = np.asarray(center_base, float)
    ext = np.asarray(live_extents, float)
    origin = c - np.array([0.0, 0.0, ext[2] / 2])  # object frame: bottom centre
    b = c[:2] - np.asarray(mount_base)
    bearing = math.atan2(b[1], b[0])
    move = contact_move(skill)
    out: List[GripOption] = []
    for g in skill.grasps:
        if g.kind == "suction":
            continue  # this planner generates parallel jaw and push options
        a_obj = np.asarray(g.approach_obj_frame, float)
        a_obj /= np.linalg.norm(a_obj)
        side = abs(a_obj[2]) < 0.7
        # which turns of the object to try
        if sym == "rot_z" or item_yaw is None and sym != "none":
            if side:  # turn so the approach heading points along bearing + azimuth
                h_obj = math.atan2(a_obj[1], a_obj[0])
                yaws = [bearing + math.radians(az) - h_obj for az in SIDE_AZIMUTHS_DEG]
            else:  # from above: fingers across, then along, the bearing, then the diagonals
                yaws = [bearing, bearing + math.pi / 2, bearing + math.pi / 4, bearing - math.pi / 4]
        else:
            base_yaw = item_yaw or 0.0
            yaws = [base_yaw + t for t in TURNS[sym if sym in TURNS else "none"]]
        seen = set()
        for yaw in yaws:
            R = _rz(yaw)
            a0 = R @ a_obj
            if side:
                off = (math.atan2(a0[1], a0[0]) - bearing + math.pi) % (2 * math.pi) - math.pi
                if abs(off) > math.radians(BOX_FACE_MAX_DEG) + 1e-6:
                    continue  # that side faces away from the robot
            # the skill turned by (yaw - item yaw) sees the object's x / y sizes swapped on odd
            # quarter turns: adapt the keypoints in the turned frame
            q = round(((yaw - (item_yaw or 0.0)) % math.pi) / (math.pi / 2)) % 2 if item_yaw is not None else 0
            kps = scaled_keypoints(skill, ext[[1, 0, 2]] if q else ext)
            pts = [origin + R @ kps[n] for n in g.contacts]
            grip = np.mean(pts, axis=0)
            if g.standoff_m:
                h0 = a0.copy()
                h0[2] = 0.0 if side else h0[2]
                grip = grip - g.standoff_m * h0 / np.linalg.norm(h0)
            width = float(np.linalg.norm(pts[1] - pts[0])) if len(pts) == 2 else 0.0
            close = (pts[1] - pts[0]) if len(pts) == 2 else np.cross(UP, a0)
            if not side:  # from above, a turn that only swaps the pads is the same grip
                key = (round(math.atan2(close[1], close[0]) % math.pi, 3), tuple(np.round(grip, 3)))
                if key in seen:
                    continue
                seen.add(key)
            tilts = _tilts(*g.tilt_deg) if side else [0.0]
            for t in tilts:
                r = math.radians(t)
                if side:
                    hz = a0[:2] / np.linalg.norm(a0[:2])
                    a = np.array([hz[0] * math.cos(r), hz[1] * math.cos(r), -math.sin(r)])
                else:
                    a = a0
                f = close - np.dot(close, a) * a
                f /= np.linalg.norm(f)
                tag = f"{g.name}{t:.0f}" if side else g.name
                turn = f"@{math.degrees((yaw - (item_yaw or 0.0)) % (2 * math.pi)):.0f}" if sym != "none" else ""
                for sign, roll in ((1.0, ""), (-1.0, "~")):  # rolled 180 deg: wrist camera on the other side
                    out.append(GripOption(name=tag + turn + roll, finger=sign * f, width=width, waypoints=[
                        Waypoint(grip - g.pre_m * a, a, cone_deg), Waypoint(grip, a, cone_deg),
                        Waypoint(grip + R @ np.array([move[0], move[1], 0.0]) + move[2] * UP, a, cone_deg)]))
    return out
