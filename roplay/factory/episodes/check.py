"""The task's success check on the twin's state, the same for the teacher and a student (never a receipt).

Pick-and-place into the bin succeeds when, after the run (and a 0.3 s settle, as `rehearse` does):
- the item is in the bin (`SimSkills.in_bin`: inside the bin's footprint, lowest point below the rim; the
  check the teacher's drop uses), and
- nothing else was knocked: every other scene item is within KNOCK_M of where it stood when the run started
  and has not tipped more than KNOCK_TILT_DEG.

The teacher's own `ok` is stricter (its clearance gate also fails a run that came within 2 cm of something, or
didn't get home); both are kept in the episode meta, and the gate compares students and teacher on this check.

    world0 = item_poses(robot)            # at the start
    ...                                   # the run
    j = judge_state(robot, "cube_0", world0)   # {"ok", "in_bin", "knocked", "why", "item_end"}
"""

from __future__ import annotations

import math
import types
from typing import Any, Dict, List, Tuple

import numpy as np

KNOCK_M = 0.02  # m: another item moved more than this = knocked
KNOCK_TILT_DEG = 20.0  # deg: another item's up axis turned more than this = knocked over
Pose = Tuple[List[float], List[float]]  # (xyz, up axis)


def item_poses(robot) -> Dict[str, Pose]:
    """Every scene item's position and up axis now (sim truth)."""
    out: Dict[str, Pose] = {}
    for it in getattr(robot.scene, "items", []):
        try:
            b = robot.d.body(it.name)
        except KeyError:
            continue
        out[it.name] = ([float(x) for x in b.xpos], [float(x) for x in b.xmat.reshape(3, 3)[:, 2]])
    return out


def in_bin(robot, item: str) -> bool:
    """SimSkills.in_bin on a bare twin (read only; no skills object needed)."""
    from roplay.sim.skills import SimSkills

    return bool(SimSkills.in_bin(types.SimpleNamespace(r=robot), item))


def judge_state(robot, item: str, world0: Dict[str, Pose]) -> Dict[str, Any]:
    """The success check (module doc) on `robot`'s state now, against the start poses `world0`."""
    now = item_poses(robot)
    knocked = []
    cos_tilt = math.cos(math.radians(KNOCK_TILT_DEG))
    for name, (p0, up0) in world0.items():
        if name == item or name not in now:
            continue
        p1, up1 = now[name]
        moved = float(np.linalg.norm(np.subtract(p1, p0)))
        if moved > KNOCK_M or float(np.dot(up0, up1)) < cos_tilt:
            knocked.append(f"{name} ({moved * 100:.0f} cm)")
    ib = in_bin(robot, item)
    why = "in the bin, nothing else moved" if ib and not knocked else "; ".join(
        (["not in the bin"] if not ib else []) + (["knocked " + ", ".join(knocked)] if knocked else []))
    end = now.get(item, ([float("nan")] * 3, None))[0]
    return {"ok": bool(ib and not knocked), "in_bin": ib, "knocked": knocked, "why": why,
            "item_end": [round(x, 4) for x in end]}
