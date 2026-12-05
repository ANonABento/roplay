"""The coarse "what" of a take, and how well a draft got it: which part of the item the hand took,
from which side it came in, and which way the pinch closed. Ray-Ban takes are judged on these,
not on centimetre contacts (the gripper's exact pads come from the twin; see coarse.py).

All in the item's own frame at rest, so takes of the same item can be compared and voted on.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

PART_TOL_M = 0.03  # the right part: the pinch centre within 3 cm of the person's
APPROACH_TOL_DEG = 45.0  # the right side: approach headings within 45 deg
LINE_TOL_DEG = 30.0  # the right pinch: closing lines within 30 deg


def _ang(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def draft_what(draft) -> Dict:
    """World-frame what of a draft: pinch centre, approach heading (flat), closing line (flat)."""
    kc = draft.keypoints_cam()
    R, up = draft.to_cam[:3, :3], draft.to_cam[:3, 2]
    flat = lambda v: v - (v @ up) * up  # noqa: E731
    g = draft.skill.grasps[0]
    a = R @ np.asarray(g.approach_obj_frame, float)
    dm = draft.skill.object_abstraction.dimensions_m
    h = float(dm.get("height", dm.get("z", 0.0)))
    return {"centre": (kc["contact_thumb"] + kc["contact_finger"]) / 2, "approach": flat(a) if abs(a @ up) < 0.7 else -up,
            "line": flat(kc["pad_b"] - kc["pad_a"]), "up": up, "item": draft.to_cam[:3, 3] + up * h / 2}


def person_what(hand_seq: np.ndarray, t_contact: int, fps: float, contacts: Sequence[np.ndarray], up: np.ndarray,
                approach_s: float = 0.5) -> Dict:
    """The labelled hand's what: pinch centre (on the item), approach = palm path over the last
    approach_s before the grasp (flat), closing line (flat)."""
    palm = [0, 5, 9, 13, 17]
    w = int(round(approach_s * fps))
    ts = [t for t in range(max(0, t_contact - w), t_contact + 1) if not np.isnan(hand_seq[t]).any()]
    c = (np.asarray(contacts[0]) + np.asarray(contacts[1])) / 2
    a = c - hand_seq[ts[0]][palm].mean(0) if ts else np.zeros(3)
    flat = lambda v: v - (v @ up) * up  # noqa: E731
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, float(-(a @ up) / (np.linalg.norm(a) + 1e-12)))))) if np.linalg.norm(a) > 0 else 0.0
    line = flat(np.asarray(contacts[1]) - np.asarray(contacts[0]))
    lu = line / (np.linalg.norm(line) + 1e-12)
    a = flat(a)
    a = a - (a @ lu) * lu  # like a gripper's: square to its closing line
    return {"centre": c, "approach": a, "line": line, "up": up, "tilt_deg": tilt}


def compare(d: Dict, p: Dict, P0: Optional[np.ndarray] = None) -> Dict:
    """Part (centre distance, in the item's frame if P0 given, else world), side (approach angle),
    pinch (closing-line angle, no sign). If both carry "item" (where each thinks the item's centre
    is), the part is compared relative to it: where on the item, not where in the room (the robot
    finds the item itself at run time)."""
    dc, pc = d["centre"], p["centre"]
    if "item" in d and "item" in p:
        dc, pc = dc - d["item"] + p["item"], pc
    if P0 is not None:
        Pi = np.linalg.inv(P0)
        dc, pc = Pi[:3, :3] @ dc + Pi[:3, 3], Pi[:3, :3] @ pc + Pi[:3, 3]
    part = float(np.linalg.norm(dc - pc))
    app = _ang(d["approach"], p["approach"]) if np.linalg.norm(p["approach"]) > 1e-3 else float("nan")
    line = _ang(d["line"], p["line"])
    line = min(line, 180.0 - line)
    return {"part_m": round(part, 4), "part_ok": part <= PART_TOL_M, "approach_deg": round(app, 1),
            "approach_ok": bool(app <= APPROACH_TOL_DEG), "line_deg": round(line, 1), "line_ok": line <= LINE_TOL_DEG}


def vote(whats_in_item_frame: Sequence[Dict]) -> Dict:
    """Takes of the same item voting (item frame): the median pinch centre, and the approach and
    line directions closest to all the others (medoid). Robust to a few bad takes."""
    cs = np.array([w["centre"] for w in whats_in_item_frame])

    def medoid(vs, signless=False):
        vs = [np.asarray(v, float) / (np.linalg.norm(v) + 1e-12) for v in vs]
        cost = []
        for a in vs:
            c = 0.0
            for b in vs:
                ang = _ang(a, b)
                c += min(ang, 180 - ang) if signless else ang
            cost.append(c)
        return vs[int(np.argmin(cost))]

    return {"centre": np.median(cs, axis=0), "approach": medoid([w["approach"] for w in whats_in_item_frame]),
            "line": medoid([w["line"] for w in whats_in_item_frame], signless=True)}


def to_item_frame(w: Dict, P0: np.ndarray) -> Dict:
    Pi = np.linalg.inv(P0)
    return {"centre": Pi[:3, :3] @ w["centre"] + Pi[:3, 3], "approach": Pi[:3, :3] @ w["approach"],
            "line": Pi[:3, :3] @ w["line"]}
