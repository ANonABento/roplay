"""Logged robot grasp tries, loaded for replay in the twin.

A try is one A1/A3 pick on the real robot: the scene the robot measured, the robot's joints just
before it, the grip it ran, the measured hand pose, every close step (commanded, settled width) and
what happened. Source: the Thor's /data/roplay/a1/<time>_<item>.json (copied to
data/robot/thor_logs/a1/), the joint snapshots live*_alljoints.json taken before each try
(data/robot/thor_logs/joints/, with mtimes.txt holding their Thor-local times).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from roplay.embodiment.profile import REPO_ROOT

LOG_DIR = REPO_ROOT / "data" / "robot" / "thor_logs"
# The robot's close changed at b6352f5 (2026-12-01 12:56 PST = 2026-12-02 04:56 on the Thor's clock,
# which the logs use): before, the fingers opened to the plan's width on the reach and snapped to
# 2 mm inside the item in one command; after, they pre-shape to item + 15 mm and walk in 1 mm steps.
SLOW_CLOSE_FROM = datetime(2026, 12, 2, 4, 56)


@dataclass
class Try:
    name: str  # log file stem, e.g. 20261201_121407_can_0
    t: datetime
    scene: dict  # TabletopMeas fields
    item: str
    kind: str
    mass: float
    arms: List[str]
    torso: bool
    joints: Optional[Dict[str, float]]  # robot joints before the try (nearest earlier snapshot)
    grip: Optional[str]  # grip the real arm ran
    grasp_err_m: Optional[float]  # measured hand vs grasp point
    steps: List[Tuple[float, float]] = field(default_factory=list)  # real (commanded, settled) widths
    held: Optional[bool] = None  # real outcome of the pick: True held through the lift, False slipped
    stage: Optional[str] = None  # where the real pick failed
    twin_logged: Optional[dict] = None  # what the twin said at the time (rehearsal pick data)

    @property
    def close(self) -> str:
        """How the robot closed on it: "snap" (one command) or "ramp" (pre-shape, 1 mm steps)."""
        return "ramp" if self.t >= SLOW_CLOSE_FROM else "snap"

    @property
    def stalled(self) -> bool:
        """The real fingers stopped on the item (settled wider than commanded)."""
        return any(got > cmd + 0.0005 for cmd, got in self.steps)


def _snapshots(log_dir: Path) -> List[Tuple[datetime, Path]]:
    jd = log_dir / "joints"
    out = []
    times = jd / "mtimes.txt"
    if not times.exists():
        return out
    for line in times.read_text().split("\n"):
        if line.strip():
            fn, ts = line.split()
            out.append((datetime.strptime(ts, "%Y%m%d_%H%M%S"), jd / fn))
    return sorted(out)


def _arm_joints(path: Path) -> Dict[str, float]:
    d = json.loads(path.read_text())
    d = d.get("joints", d)  # some snapshots wrap them
    return {k: float(v) for k, v in d.items() if isinstance(v, (int, float))}


def _pick_outcome(real: dict) -> Tuple[Optional[bool], Optional[str]]:
    """held / slipped from the real run's pick receipt; None when the fingers never closed on it
    (didn't reach, crashed before the pick) -- those say nothing about contact."""
    pick = real.get("pick") or {}
    steps = [s for g in real.get("grasp_log", []) if g.get("kind") == "grasp_steps" for s in g["steps"]]
    if pick.get("status") == "done":
        return True, None
    if pick.get("status") == "failed" and pick.get("stage") == "lift":
        return False, "lift"
    if pick.get("status") == "failed" and steps:
        return False, pick.get("stage")
    return None, pick.get("stage")


def load_tries(log_dir: Path = LOG_DIR, contact_only: bool = True) -> List[Try]:
    """Every logged real try, oldest first. contact_only: just the ones where the fingers closed
    on the item (the ones that test the grip)."""
    snaps = _snapshots(log_dir)
    out = []
    for f in sorted((log_dir / "a1").glob("*.json")):
        d = json.loads(f.read_text())
        real = d.get("real")
        if not real:
            continue
        held, stage = _pick_outcome(real)
        if contact_only and held is None:
            continue
        t = datetime.strptime(d["t"], "%Y-%m-%d %H:%M:%S") if d.get("t") else datetime.strptime(f.stem[:15], "%Y%m%d_%H%M%S")
        before = [p for ts, p in snaps if ts <= t]
        it = next(i for i in d["scene"]["items"] if i["name"] == d["item"])
        steps = [tuple(s) for g in real.get("grasp_log", []) if g.get("kind") == "grasp_steps" for s in g["steps"]]
        pose = [g for g in real.get("grasp_log", []) if g.get("kind") == "grasp_pose"]
        out.append(Try(name=f.stem, t=t, scene=d["scene"], item=d["item"], kind=it.get("kind", "?"),
                       mass=float(it.get("mass", 0.0)), arms=d.get("arms") or ["right"], torso=bool(d.get("torso")),
                       joints=_arm_joints(before[-1]) if before else None,
                       grip=((real.get("pick") or {}).get("data") or {}).get("grip"),
                       grasp_err_m=pose[-1]["err_m"] if pose else None, steps=steps, held=held, stage=stage,
                       twin_logged=((d.get("rehearsal") or {}).get("pick") or {}).get("data")))
    return out
