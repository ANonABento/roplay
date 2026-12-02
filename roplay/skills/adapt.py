"""Retrieve a skill for an item and adapt it to the live object (SkillPackage 1.2).

Rigid objects: a skill's keypoints were placed on its source object; on a live object of another
size they scale per axis with the object's extents (a taller cup -> pads higher up). Shapes that
don't match the source (mug vs soda cup) will need a learned keypoint matcher later (roadmap
stage 6); this is the primitive-shape version.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np

from roplay.storage.schemas import ObjectAbstraction, SkillPackage


def extents(oa: ObjectAbstraction) -> np.ndarray:
    """Full x / y / z size of a skill's source object."""
    d = oa.dimensions_m
    if oa.primitive_type == "cylinder":
        return np.array([2 * d["radius"], 2 * d["radius"], d["height"]])
    if oa.primitive_type in ("box", "deformable", "mesh"):  # a mesh: its bounding box (x, y, z)
        return np.array([d["x"], d["y"], d.get("z", 0.0)])
    if oa.primitive_type == "sphere":
        return np.full(3, 2 * d["radius"])
    raise ValueError(f"no extents for primitive {oa.primitive_type!r}")


FACE_ANCHOR = 0.45  # a keypoint closer than this fraction of the size to a face keeps its distance to it
#                     (only points near the middle scale: "3 cm below the top" of a 7.5 cm box is 40 %)


def _adapt_axis(p: float, lo: float, hi: float, lo2: float, hi2: float) -> float:
    """One axis: source span [lo, hi] -> live span [lo2, hi2]. Near a face ("3 cm below the
    top", "on the side face") the distance to that face is kept; in the middle it scales."""
    size = hi - lo
    if size < 1e-9:
        return p
    d_lo, d_hi = p - lo, hi - p
    if min(d_lo, d_hi) < FACE_ANCHOR * size:
        return lo2 + d_lo if d_lo <= d_hi else hi2 - d_hi
    return lo2 + (p - lo) * (hi2 - lo2) / size


def scaled_keypoints(skill: SkillPackage, live_extents: Optional[Sequence[float]] = None) -> Dict[str, np.ndarray]:
    """Keypoints (object frame) moved onto a live object of `live_extents` (x, y, z full size):
    per axis, ones near a face keep their distance to it, ones in the middle scale. Without
    extents, or for a skill with no object / a deformable, they stay as written."""
    pts = {k.name: np.asarray(k.pos_obj_frame, float) for k in skill.keypoints}
    oa = skill.object_abstraction
    if live_extents is None or oa is None or oa.primitive_type == "deformable":
        return pts
    src, live = extents(oa), np.asarray(live_extents, float)
    spans = [(-src[0] / 2, src[0] / 2, -live[0] / 2, live[0] / 2), (-src[1] / 2, src[1] / 2, -live[1] / 2, live[1] / 2),
             (0.0, src[2], 0.0, live[2])]
    return {n: np.array([_adapt_axis(p[i], *spans[i]) for i in range(3)]) for n, p in pts.items()}


def retrieve(library: Mapping[str, SkillPackage], label: str, verb: str = "pick") -> Optional[SkillPackage]:
    """The `verb` skill whose object tags best match `label` ("soda cup", "fry_carton", "cup").
    Exact tag match wins; otherwise the most shared words; None if nothing shares a word."""
    want = label.replace("_", " ").lower().strip()
    words = set(want.split())
    best, best_score = None, 0.0
    for s in library.values():
        if not s.skill_id.startswith(verb) or s.object_abstraction is None:
            continue
        tags = [t.lower() for t in s.object_abstraction.semantic_tags]
        score = 10.0 if want in tags else float(max((len(words & set(t.split())) for t in tags), default=0))
        if score > best_score:
            best, best_score = s, score
    return best
