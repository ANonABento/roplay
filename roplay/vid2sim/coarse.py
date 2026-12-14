"""A coarse "what" draft and its expansion into gripper grasps.

Ray-Ban takes can't place fingertips to the centimetre, but many takes agree on *what* was done:
which part of the item was taken (a point on it, the pinch centre), from which side the hand
came (a heading, with a cone), and roughly how steeply. A coarse draft keeps only that:

- keypoint `part_centre` (object frame) with a `desc` naming the part;
- one grasp `what` with that single contact, the voted approach heading and a tilt cone.

`expand()` turns it into concrete pinch grasps for a parallel gripper: pad lines through the part
centre at several angles around "square to the approach", each with its pads on the item's two
sides along the line (the item's fitted shape: cylinder / box / the mesh's bounding box), each
approached square to its line from the voted side. The twin's gate (`regress`) and the proposers
then keep the grasps that work. The video gives the what; the twin gives the how.
"""

from __future__ import annotations

import json
import math
from typing import List, Sequence

import numpy as np

from roplay.storage.schemas import SkillPackage

LINE_ANGLES_DEG = (-45.0, -20.0, 0.0, 20.0, 45.0)  # pad lines tried around square-to-the-approach


def coarse_from_draft(skill: SkillPackage, cone_deg: float = 30.0) -> SkillPackage:
    """Keep only the what of a (fine) draft: the pinch centre and the approach heading."""
    d = json.loads(skill.model_dump_json())
    kp = {k["name"]: np.array(k["pos_obj_frame"], float) for k in d["keypoints"]}
    c = (kp["contact_thumb"] + kp["contact_finger"]) / 2
    g = d["grasps"][0]
    desc = next(k["desc"] for k in d["keypoints"] if k["name"] == "contact_thumb").split(": ", 1)[-1]
    d["keypoints"] = [k for k in d["keypoints"] if k["name"] in ("top_center", "bottom_center")]
    d["keypoints"].append({"name": "part_centre", "pos_obj_frame": c.round(4).tolist(), "desc": f"where the hand took it: {desc}"})
    lo, hi = g["tilt_deg"]
    mid = (lo + hi) / 2
    d["grasps"] = [{"name": "what", "kind": "pinch", "contacts": ["part_centre"], "approach_obj_frame": g["approach_obj_frame"],
                    "tilt_deg": [max(0.0, mid - cone_deg), min(60.0, mid + cone_deg)], "pre_m": g.get("pre_m", 0.09)}]
    for st in d["stages"]:
        for con in st["constraints"]:
            if con["kind"] == "follow":
                con["keypoints"] = ["part_centre"]
    d["skill_id"] = d["skill_id"] + "_what"
    return SkillPackage.model_validate(d)


def _span(oa, c: np.ndarray, u: np.ndarray):
    """The two points where the line c + s u (horizontal) leaves the item's fitted body."""
    dm = oa.dimensions_m
    if oa.primitive_type == "cylinder" or "body_radius" in dm:
        r = float(dm.get("radius", dm.get("body_radius")))
        cx = np.array([float(dm.get("body_dx", 0.0)), 0.0])
        p = c[:2] - cx
        b, cc = float(p @ u[:2]), float(p @ p - r * r)
        disc = b * b - cc
        if disc <= 0:
            return None
        s1, s2 = -b - math.sqrt(disc), -b + math.sqrt(disc)
    else:
        half = np.array([dm["x"] / 2, dm["y"] / 2])
        ts = []
        for i in range(2):
            if abs(u[i]) > 1e-9:
                ts += [(-half[i] - c[i]) / u[i], (half[i] - c[i]) / u[i]]
        ts = sorted(ts)
        s1, s2 = ts[1], ts[2]  # the slab intersection
        if s2 <= s1:
            return None
    return np.r_[c[:2] + s1 * u[:2], c[2]], np.r_[c[:2] + s2 * u[:2], c[2]]


def expand(skill: SkillPackage, angles: Sequence[float] = LINE_ANGLES_DEG, max_width_m: float = 0.12) -> SkillPackage:
    """Coarse what -> pinch grasps (pads on the fitted body along lines through the part centre)."""
    d = json.loads(skill.model_dump_json())
    oa = skill.object_abstraction
    g = next(x for x in d["grasps"] if len(x["contacts"]) == 1)
    c = np.array(skill.keypoint(g["contacts"][0]).pos_obj_frame, float)
    a = np.array(g["approach_obj_frame"], float)
    from_above = abs(a[2]) >= 0.7
    h = np.array([1.0, 0.0, 0.0]) if from_above else np.r_[a[:2] / np.linalg.norm(a[:2]), 0.0]
    perp = np.array([-h[1], h[0], 0.0])  # square to the approach heading
    new_g: List[dict] = []
    dm = oa.dimensions_m
    if oa.primitive_type == "cylinder" or "body_radius" in dm:
        # a round body: a pinch only holds through its axis, so the lines pass there, at the part's height
        c = np.array([float(dm.get("body_dx", 0.0)), 0.0, c[2]])
    for ang in angles:
        t = math.radians(ang)
        u = np.array([perp[0] * math.cos(t) - perp[1] * math.sin(t), perp[0] * math.sin(t) + perp[1] * math.cos(t), 0.0])
        ends = _span(oa, c, u)
        if ends is None or np.linalg.norm(ends[1] - ends[0]) > max_width_m:
            continue
        na, nb = f"pad_a{ang:+.0f}", f"pad_b{ang:+.0f}"
        d["keypoints"] += [{"name": na, "pos_obj_frame": ends[0].round(4).tolist(), "desc": f"gripper pad, line {ang:+.0f} deg"},
                           {"name": nb, "pos_obj_frame": ends[1].round(4).tolist(), "desc": f"gripper pad, line {ang:+.0f} deg"}]
        ap = a if from_above else np.array([u[1], -u[0], 0.0]) * (1.0 if np.array([u[1], -u[0], 0.0]) @ h >= 0 else -1.0)
        new_g.append({"name": f"what{ang:+.0f}", "kind": "pinch", "contacts": [na, nb],
                      "approach_obj_frame": [round(float(x), 4) for x in ap], "tilt_deg": g["tilt_deg"], "pre_m": g["pre_m"]})
    if not new_g:
        raise ValueError("no pad line through the part centre fits the gripper")
    d["grasps"] = [x for x in d["grasps"] if x is not g] + new_g
    for st in d["stages"]:
        for con in st["constraints"]:
            if con["kind"] == "follow" and con["keypoints"] == [g["contacts"][0]]:
                con["keypoints"] = new_g[0]["contacts"]
    return SkillPackage.model_validate(d)


def apply_vlm_what(skill: SkillPackage, take: dict) -> SkillPackage:
    """Fold a video-language model's take label into a coarse draft: its item name into the tags,
    the part it names into the part's description, and "from above" into the approach. Geometry
    keeps the last word: the part centre and the side heading still come from the tracks."""
    d = json.loads(skill.model_dump_json())
    what = take.get("what") or {}
    item = (take.get("item") or "").strip().lower()
    if item:
        tags = d["object_abstraction"]["semantic_tags"]
        d["object_abstraction"]["semantic_tags"] = list(dict.fromkeys([item, item.split()[-1]] + tags))
    for k in d["keypoints"]:
        if k["name"] == "part_centre" and what.get("part"):
            k["desc"] = f"{what['part']} (video model); {k['desc']}"
    if "above" in str(what.get("approach", "")).lower():
        for g in d["grasps"]:
            if len(g["contacts"]) == 1:
                g["approach_obj_frame"], g["tilt_deg"] = [0.0, 0.0, -1.0], [0.0, 0.0]
    if take.get("label"):
        d["source_metadata"]["video_uri"] = d["source_metadata"]["video_uri"]  # unchanged; the label goes in the evidence
    return SkillPackage.model_validate(d)
