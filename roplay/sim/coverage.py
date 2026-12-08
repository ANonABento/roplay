"""The geometry the twin covers: where the robot stands at the table, how it is turned, where its head looks.

    from roplay.sim.coverage import coverage, sweep_stances, untested_geometry
    for st in sweep_stances(): meas = random_tabletop(seed, stance=st)   # the twin across the real range
    untested_geometry(meas, joints)                                      # S5: [] or what lies outside it

Audit 12-08 (SIM-26 / EYE-74 / SIM-19): the twin's tables only ever stood 0.42-0.52 m ahead, square to the robot,
seen at one head pitch; the 12-08 real look (0.554 m) was outside that, and the eyes' bug that dropped every item
passed the twin. The ranges and the real points come from configs/twin_coverage.yaml, each with its source.

A `Stance` is the robot's stance at the table as the twin builds it: in the robot's own frame (the frame every
scene is in), the table's near edge `near_x` ahead, turned by `yaw` (TableMeas.yaw: B1's contract), its centre
`y` to the side, its top `height` up; the head pitched `head_pitch` (idx13_head_joint3) for the look.
`Stance.turned(robot_yaw)`: the same table with the robot turned on the spot (the table swings round the robot).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import yaml

from roplay.embodiment.profile import REPO_ROOT

COVERAGE_FILE = REPO_ROOT / "configs" / "twin_coverage.yaml"
HEAD_PITCH_JOINT = "idx13_head_joint3"  # the head's pitch (+ = down), the profile's head group
# the depth of the table a stance assumes when it turns the robot on the spot (m): the twin's demo table
# (eyes/twin.demo_tabletop, 0.8 x 1.6 since A2); a TableMeas's own depth when one is given
STANCE_TABLE_DEPTH = 0.8


@dataclass(frozen=True)
class Range:
    lo: float
    hi: float
    source: str = ""

    def __contains__(self, v: float) -> bool:
        return self.lo - 1e-9 <= float(v) <= self.hi + 1e-9

    def draw(self, rng: np.random.Generator) -> float:
        return float(rng.uniform(self.lo, self.hi))


@dataclass(frozen=True)
class Coverage:
    ranges: Dict[str, Range]
    real: Dict[str, Any]
    source: str = str(COVERAGE_FILE)


@lru_cache(maxsize=4)
def coverage(path: Optional[str] = None) -> Coverage:
    """configs/twin_coverage.yaml, as Ranges (each with the comment's file as its source)."""
    p = Path(path) if path else COVERAGE_FILE
    raw = yaml.safe_load(p.read_text())
    rel = str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)
    ranges = {k: Range(float(v[0]), float(v[1]), f"{rel}: ranges.{k}") for k, v in (raw.get("ranges") or {}).items()}
    return Coverage(ranges=ranges, real=dict(raw.get("real") or {}), source=rel)


@dataclass(frozen=True)
class Stance:
    near_x: float  # m, base_link -> the table's near edge (TableMeas.near_x: the centre's x less half its depth)
    yaw: float = 0.0  # rad, the table turned in the robot's frame (TableMeas.yaw)
    head_pitch: float = 0.45  # rad, idx13_head_joint3 at the look
    height: float = 0.75  # m, the table top
    y: float = 0.0  # m, the table's centre sideways
    name: str = ""
    source: str = ""  # where these numbers come from (a real look, a sweep corner, a random draw)
    extra: Dict[str, Any] = field(default_factory=dict, compare=False)

    def turned(self, robot_yaw: float, depth: float = STANCE_TABLE_DEPTH) -> "Stance":
        """The robot turned on the spot by robot_yaw (rad, + = to its left): the table swings the other way round
        the robot (its centre rotates by -robot_yaw about the robot's origin, its yaw by -robot_yaw)."""
        cx, cy = self.near_x + depth / 2, self.y
        c, s = math.cos(-robot_yaw), math.sin(-robot_yaw)
        ncx, ncy = c * cx - s * cy, s * cx + c * cy
        return replace(self, near_x=ncx - depth / 2, y=ncy, yaw=self.yaw - robot_yaw,
                       name=f"{self.name or 'stance'} robot {math.degrees(robot_yaw):+.0f} deg",
                       source=f"{self.source}; robot turned {math.degrees(robot_yaw):+.1f} deg on the spot")

    def table_kw(self) -> Dict[str, float]:
        """TableMeas fields this stance fixes."""
        return dict(near_x=self.near_x, yaw=self.yaw, height=self.height, y=self.y)


def real_stance(cov: Optional[Coverage] = None) -> Stance:
    """The 12-08 real look's stance: near edge 0.554 m, the real look's head pitch, a real table height, square."""
    cov = cov or coverage()
    r = cov.real
    return Stance(near_x=float(max(r["near_x_m"])), yaw=0.0, head_pitch=float(r["look_head_pitch_rad"]),
                  height=float(np.mean(r["table_height_m"])), y=0.0, name="12-08 real",
                  source=f"{cov.source}: real.near_x_m (max, 12-08), real.look_head_pitch_rad, real.table_height_m")


def head_camera_xyz(head_pitch: float, snapshot: Optional[Path] = None) -> np.ndarray:
    """The head colour camera's position (floor frame) at the real looks' torso (real.torso_snapshot) with the head
    pitched `head_pitch`: FK of the G2 model (the eyes' own, perception/eyes/scene._Robot)."""
    import json

    from roplay.perception.eyes.scene import _Robot

    cov = coverage()
    snap = Path(snapshot) if snapshot else REPO_ROOT / cov.real["torso_snapshot"]
    joints = dict(json.loads(snap.read_text())["joints"])
    joints[HEAD_PITCH_JOINT] = float(head_pitch)
    R = _Robot.get()
    return R.to_floor(R.geo.image_pose("head_color", joints))[:3, 3].copy()


def head_to_near_edge(stance: "Stance") -> float:
    """m, straight line from the head colour camera to the middle of the table's near edge (where the robot's centre
    line meets it), at the stance's head pitch and the real looks' torso."""
    cam = head_camera_xyz(stance.head_pitch)
    c, s_ = math.cos(stance.yaw), math.sin(stance.yaw)
    cx = stance.near_x + STANCE_TABLE_DEPTH / 2
    # the near edge's line, in robot frame: through (cx - c d/2, y - s d/2) along (-s, c); its point at robot y = 0
    px, py = cx - c * STANCE_TABLE_DEPTH / 2, stance.y - s_ * STANCE_TABLE_DEPTH / 2
    k = -py / c if abs(c) > 1e-6 else 0.0
    edge = np.array([px - s_ * k, 0.0, stance.height])
    return float(np.linalg.norm(edge - cam))


def stance_at_head_range(range_m: float, base: "Stance") -> "Stance":
    """`base` moved straight back until its near edge is `range_m` from the head camera (square table)."""
    cam = head_camera_xyz(base.head_pitch)
    dz = cam[2] - base.height
    near = float(cam[0] + math.sqrt(max(range_m ** 2 - dz ** 2 - cam[1] ** 2, 0.0)))
    return replace(base, near_x=near, yaw=0.0, y=0.0, name=f"head {range_m:.2f} m from the near edge",
                   source=f"real.head_to_near_edge_m {range_m:g} (FK at head pitch {base.head_pitch:.3f})")


def sweep_stances(cov: Optional[Coverage] = None, yaw_deg: float = 8.0, eyes: bool = False) -> List[Stance]:
    """The stances every twin coverage test runs: the 12-08 real one, the range's near and far ends and the
    tape scenes' distance, the table turned +-yaw_deg, the robot turned on the spot +-yaw_deg, the head pitch at
    its range's ends, the table off to the side as in the real eyes scenes. Named; deterministic.
    eyes: also the stances only the eyes must read (no arm): the near edge at every real head range
    (real.head_to_near_edge_m, up to ranges.eyes_near_x_m) -- needs the G2 model (FK)."""
    cov = cov or coverage()
    rg, real = cov.ranges, real_stance(cov)
    y_real = max(float(v) for v in cov.real.get("table_y_m", [0.0]))
    yaw = math.radians(yaw_deg)
    out = [real,
           replace(real, near_x=rg["near_x_m"].lo, name="closest", source=rg["near_x_m"].source + " (lo)"),
           replace(real, near_x=float(min(cov.real["near_x_m"])), name="near edge at the chassis (12-01..12-05)",
                   source=f"{cov.source}: real.near_x_m (min)"),
           replace(real, near_x=rg["near_x_m"].hi, name="farthest", source=rg["near_x_m"].source + " (hi)"),
           replace(real, yaw=yaw, name=f"table +{yaw_deg:g} deg", source=f"table yaw +{yaw_deg:g} deg (SIM-19)"),
           replace(real, yaw=-yaw, name=f"table -{yaw_deg:g} deg", source=f"table yaw -{yaw_deg:g} deg (SIM-19)"),
           real.turned(yaw), real.turned(-yaw),
           replace(real, head_pitch=rg["head_pitch_rad"].lo, name="head pitch lo", source=rg["head_pitch_rad"].source),
           replace(real, head_pitch=rg["head_pitch_rad"].hi, name="head pitch hi", source=rg["head_pitch_rad"].source),
           replace(real, y=y_real, name="table off to the left", source=f"{cov.source}: real.table_y_m (max)"),
           replace(real, near_x=rg["near_x_m"].hi, yaw=math.radians(rg["table_yaw_deg"].hi),
                   name="farthest + most turned", source="ranges.near_x_m hi + ranges.table_yaw_deg hi")]
    if eyes:
        er = rg.get("eyes_near_x_m", rg["near_x_m"])
        for d in cov.real.get("head_to_near_edge_m") or []:
            st = stance_at_head_range(float(d), real)
            if st.near_x in er:
                out.append(st)
    return out


def draw_stance(rng: np.random.Generator, cov: Optional[Coverage] = None) -> Stance:
    """One stance drawn uniformly over the coverage ranges (a random twin eval table)."""
    cov = cov or coverage()
    rg = cov.ranges
    return Stance(near_x=rg["near_x_m"].draw(rng), yaw=math.radians(rg["table_yaw_deg"].draw(rng)),
                  head_pitch=rg["head_pitch_rad"].draw(rng), height=rg["table_height_m"].draw(rng),
                  y=float(np.clip(rng.normal(0.0, 0.15), rg["table_y_m"].lo, rg["table_y_m"].hi)),
                  name="drawn", source=f"{cov.source}: uniform over ranges")


def _table_of(meas_or_scene) -> Optional[Tuple[float, float, float, float]]:
    """(near_x, yaw, height, y) of a TabletopMeas's table, or a Scene's work table (its centre's x less half its
    depth, as TableMeas has it); None: no table."""
    t = getattr(meas_or_scene, "table", None)
    if t is not None and hasattr(t, "near_x"):
        return float(t.near_x), float(getattr(t, "yaw", 0.0) or 0.0), float(t.height), float(t.y)
    venue = getattr(meas_or_scene, "venue", None)
    tables = getattr(venue, "tables", None) or {}
    tb = tables.get("work") or next((v for v in tables.values() if not getattr(v, "is_shelf", False)), None)
    if tb is None:
        return None
    return float(tb.pose.x - tb.size[0] / 2), float(tb.pose.yaw), float(tb.height), float(tb.pose.y)


def head_pitch_of(meas_or_scene, joints: Optional[Mapping[str, float]] = None) -> Optional[float]:
    """The head pitch the scene was seen at: its first view's joints (TabletopMeas.views), else `joints`."""
    views = getattr(meas_or_scene, "views", None) or []
    for v in views:
        q = (getattr(v, "joints", None) or {}).get(HEAD_PITCH_JOINT)
        if q is not None:
            return float(q)
    if joints and HEAD_PITCH_JOINT in joints:
        return float(joints[HEAD_PITCH_JOINT])
    return None


def untested_geometry(meas_or_scene, joints: Optional[Mapping[str, float]] = None,
                      cov: Optional[Coverage] = None) -> List[Dict[str, Any]]:
    """S5 (audit 12-08): what of this scene's geometry lies outside what the twin's sweeps cover -- the table's
    near edge, its yaw, its height, its centre sideways, and the head pitch it was seen at. [] = all inside.
    Each: {what, value, range, source, say}. Read-only; the rehearsal's receipt carries it (logged, not refused)."""
    cov = cov or coverage()
    t = _table_of(meas_or_scene)
    out: List[Dict[str, Any]] = []
    if t is None:
        return out
    near_x, yaw, height, y = t
    rg = cov.ranges
    vals = [("near_x_m", near_x, "the table's near edge", "m"), ("table_yaw_deg", math.degrees(yaw), "the table's turn", "deg"),
            ("table_height_m", height, "the table's height", "m"), ("table_y_m", y, "the table's centre sideways", "m")]
    pitch = head_pitch_of(meas_or_scene, joints)
    if pitch is not None:
        vals.append(("head_pitch_rad", pitch, "the head's pitch at the look", "rad"))
    for key, v, what, unit in vals:
        r = rg.get(key)
        if r is None or v in r:
            continue
        out.append({"what": key, "value": round(float(v), 4), "range": [r.lo, r.hi], "source": r.source,
                    "say": f"{what} {v:.3f} {unit} is outside what the twin was tested on ({r.lo:g}-{r.hi:g} {unit})"})
    return out


__all__ = ["Coverage", "Range", "Stance", "coverage", "draw_stance", "head_pitch_of", "head_to_near_edge",
           "real_stance", "stance_at_head_range", "sweep_stances",
           "untested_geometry", "COVERAGE_FILE", "HEAD_PITCH_JOINT"]
