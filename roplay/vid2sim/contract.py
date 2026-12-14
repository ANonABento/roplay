"""V1: what a SkillPackage 1.2 draft made from a human video must fill in (docs/research/vid2sim.md).

A video tells us the *what*: which item, which part of it the hand takes, from which side, how the
item moves after, how it ends. It does not tell us the gripper's contact or anything about a robot.
So a draft fills the object, keypoints, grasps (contacts + approach), stages with their end-state
rules and the object's path; it leaves every per-robot field empty. The twin loop (V3) is the only
writer of `verified_embodiments`.

`check_draft(skill)` returns the problems (empty = the draft meets the contract).
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from roplay.storage.schemas import SkillPackage

VERBS = ("pick", "place", "slide", "drop", "push", "pour", "fold")
SURFACE_TOL_M = 0.01  # a keypoint must sit within this of the fitted object's surface (or inside its box for meshes)
PICK_STAGES = ("approach", "close", "lift")
DIMS = {"cylinder": {"radius", "height"}, "box": {"x", "y", "z"}, "sphere": {"radius"},
        "mesh": {"x", "y", "z"},  # a mesh's bounding box in the object frame (adapt scales by it)
        "deformable": {"x", "y"}}


def is_video_draft(skill: SkillPackage) -> bool:
    return not skill.source_metadata.video_uri.startswith("handwritten://")


def surface_distance(skill: SkillPackage, p) -> Optional[float]:
    """Distance (m) from an object-frame point to the fitted primitive's surface; None if unknown
    (mesh: 0 inside its bounding box grown by the tolerance, else the distance to the box)."""
    oa = skill.object_abstraction
    if oa is None:
        return None
    d, p = oa.dimensions_m, np.asarray(p, float)
    if oa.primitive_type == "cylinder":
        r, h = d["radius"], d["height"]
        q = np.array([np.hypot(p[0], p[1]) - r, abs(p[2] - h / 2) - h / 2])  # capped cylinder's signed distance
        return abs(float(min(q.max(), 0.0) + np.linalg.norm(np.maximum(q, 0.0))))
    if oa.primitive_type in ("box", "mesh"):
        half = np.array([d["x"] / 2, d["y"] / 2, d["z"] / 2])
        q = np.abs(p - np.array([0.0, 0.0, half[2]])) - half
        outside = float(np.linalg.norm(np.maximum(q, 0.0)))
        if oa.primitive_type == "mesh":
            return outside  # anywhere inside the bounding box may be on the mesh
        return outside if outside > 0 else float(-q.max())
    if oa.primitive_type == "sphere":
        return abs(float(np.linalg.norm(p - np.array([0, 0, d["radius"]]))) - d["radius"])
    return None


def check_draft(skill: SkillPackage, max_width_m: Optional[float] = 0.12) -> List[str]:
    """Problems with a video draft (empty list = meets the V1 contract). max_width_m: the widest
    gripper we target (the G2 OmniPicker opens 120 mm), None = don't check."""
    bad: List[str] = []
    sm, oa = skill.source_metadata, skill.object_abstraction
    verb = skill.skill_id.split("_")[0]
    if verb not in VERBS:
        bad.append(f"skill_id must start with a verb {VERBS}: {skill.skill_id}")
    if skill.skill_type != "manipulation" or skill.schema_version != "1.2.0":
        bad.append("a draft is a 1.2.0 manipulation skill")
    # 1. where it came from
    if not is_video_draft(skill):
        bad.append("video_uri must name the video (file://, dexycb://, ...), not handwritten://")
    if sm.depth_mode is None:
        bad.append("source_metadata.depth_mode: say where depth came from (rgbd / monocular_metric_depth / none)")
    if not sm.clip_window_sec[1] > sm.clip_window_sec[0]:
        bad.append("source_metadata.clip_window_sec: the seconds of the video the skill comes from")
    # 2. the object
    if oa is None:
        bad.append("object_abstraction is required")
        return bad
    if not oa.semantic_tags:
        bad.append("object_abstraction.semantic_tags: at least the item's name (retrieval is by tag)")
    need = DIMS.get(oa.primitive_type, set())
    if not need <= set(oa.dimensions_m):
        bad.append(f"dimensions_m for a {oa.primitive_type} needs {sorted(need)}")
    if not oa.physical_priors.prior_source.startswith("vid2sim"):
        bad.append("physical_priors.prior_source must say vid2sim:<how> (a guess from the video, not measured)")
    # 3. keypoints on the item
    if len(skill.keypoints) < 2:
        bad.append("at least 2 keypoints (the contacts)")
    for k in skill.keypoints:
        if k.name == "part_centre":  # a coarse what: the middle of the pinch, inside the item
            continue
        dist = surface_distance(skill, k.pos_obj_frame)
        if dist is not None and dist > SURFACE_TOL_M:
            bad.append(f"keypoint {k.name} is {dist * 1e3:.0f} mm off the object's surface")
        if not k.desc:
            bad.append(f"keypoint {k.name}: desc says what part of the item it is")
    # 4. grasps
    if verb == "pick" and not skill.grasps:
        bad.append("a pick draft needs at least one grasp")
    for g in skill.grasps:
        a = np.asarray(g.approach_obj_frame, float)
        if abs(np.linalg.norm(a) - 1.0) > 0.05:
            bad.append(f"grasp {g.name}: approach_obj_frame must be a unit vector")
        if g.kind == "pinch":
            if len(g.contacts) == 1:
                pass  # a coarse what (part + side): roplay/vid2sim/coarse.py expands it into pinch grasps
            elif len(g.contacts) != 2:
                bad.append(f"grasp {g.name}: a pinch names 2 contact keypoints (or 1 for a coarse what)")
            elif max_width_m is not None:
                w = float(np.linalg.norm(np.subtract(skill.keypoint(g.contacts[0]).pos_obj_frame,
                                                     skill.keypoint(g.contacts[1]).pos_obj_frame)))
                if w > max_width_m:
                    bad.append(f"grasp {g.name}: contacts {w * 1e3:.0f} mm apart, wider than the gripper")
    # 5. stages and end-state rules
    names = tuple(s.name for s in skill.stages)
    if verb == "pick":
        if names[:3] != PICK_STAGES:
            bad.append(f"a pick's stages start {PICK_STAGES}, got {names}")
        else:
            if not skill.stages[1].expect.holding:
                bad.append("close.expect.holding must be true")
            follows = [c for c in skill.stages[2].constraints if c.kind == "follow" and c.path]
            if not follows or follows[0].path[-1].pos[2] <= 0.0:
                bad.append("lift needs a follow constraint whose path goes up (from the object's track)")
    for s in skill.stages:
        for c in s.constraints:
            ts = [w.t for w in c.path]
            if ts != sorted(ts):
                bad.append(f"{s.name}: {c.kind} path times must increase")
    # 6. the object's path in the video
    ts = [w.t for w in skill.object_trajectory_6dof]
    if len(ts) < 2 or ts != sorted(ts):
        bad.append("object_trajectory_6dof: the item's track from the video (>= 2 waypoints, increasing t)")
    # 7. nothing about a robot
    if skill.verified_embodiments:
        bad.append("verified_embodiments must be empty in a draft (only the twin loop writes it)")
    return bad
