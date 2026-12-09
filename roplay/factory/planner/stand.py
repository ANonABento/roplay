"""Where else the robot could stand: a base step as scene data.

A planner skill stands still. When its rehearsal says no because the item (or the bin, with the item held) is out
of reach, the useful answer for whoever called it is not only "too far" but "from THERE it works". This module
holds the pieces for that answer; none of them moves anything:

    Step                 a base offset in the robot's frame now (m ahead, m to its left, rad turned left)
    seen_from(meas, s)   the same table as the robot would measure it after that step: the scene is in the
                         robot's own frame, so a stance is scene data (roplay.sim.coverage.Stance), and a twin
                         built from the shifted scene has the robot standing there
    covered(meas)        is that stance inside what the twin's sweeps cover (configs/twin_coverage.yaml)

A step is never commanded here. The registry's guard refuses a base command inside a skill, and the base's own
motion lives in the mobile layer; a suggestion is data in a refusal's receipt for that layer (or system 2) to act on.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class Step:
    """A base move, in the robot's frame before it: dx m ahead, dy m to its left, then turned dyaw rad to its left
    on the new spot."""
    dx: float = 0.0
    dy: float = 0.0
    dyaw: float = 0.0

    @property
    def dist_m(self) -> float:
        return math.hypot(self.dx, self.dy)

    def to_new(self, x: float, y: float) -> tuple:
        """A point of the old robot frame, in the frame after the step."""
        c, s = math.cos(self.dyaw), math.sin(self.dyaw)
        px, py = x - self.dx, y - self.dy
        return c * px + s * py, -s * px + c * py

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 4) for k, v in asdict(self).items()}

    @classmethod
    def of(cls, d: Mapping[str, Any]) -> "Step":
        return cls(float(d.get("dx", 0.0)), float(d.get("dy", 0.0)), float(d.get("dyaw", 0.0)))


def seen_from(meas, step: Step):
    """`meas` (a TabletopMeas, robot frame) as the robot would measure it after `step`: the table, the bin, the
    items, the obstacles and the views in the new frame. Nothing else changes (sizes, heights, physics). The seen
    obstacles are boxes square to the robot's frame, so a scene that has any can be shifted but not turned."""
    if step.dx == 0.0 and step.dy == 0.0 and step.dyaw == 0.0:
        return meas
    if step.dyaw and meas.obstacles:
        raise ValueError("a scene with seen obstacles (axis-aligned boxes) cannot be turned, only shifted")
    t = meas.table
    cx, cy = step.to_new(*t.centre())
    table = t.model_copy(update={"near_x": cx - t.depth / 2, "y": cy, "yaw": t.yaw - step.dyaw})

    def moved(o, yaw: bool = True):
        x, y = step.to_new(o.x, o.y)
        return o.model_copy(update={"x": x, "y": y, **({"yaw": o.yaw - step.dyaw} if yaw else {})})

    c, s = math.cos(step.dyaw), math.sin(step.dyaw)
    M = np.array([[c, s, 0.0, -(c * step.dx + s * step.dy)], [-s, c, 0.0, s * step.dx - c * step.dy],
                  [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    views = [v.model_copy(update={"T": (M @ np.asarray(v.T, float)).tolist()}) for v in meas.views]
    return meas.model_copy(update={"table": table, "bin": moved(meas.bin), "items": [moved(i) for i in meas.items],
                                   "obstacles": [moved(o, yaw=False) for o in meas.obstacles], "views": views})


def covered(meas, joints: Optional[Mapping[str, float]] = None) -> List[str]:
    """What of this stance lies outside the geometry the twin's sweeps cover (roplay.sim.coverage: the near edge's
    distance, the table's turn, height and offset), as sentences; [] = a stance the twin was tested at."""
    from roplay.sim.coverage import untested_geometry

    return [str(u["say"]) for u in untested_geometry(meas, joints)]


def item_place(meas, item: str) -> Dict[str, float]:
    """Where an item is for the robot at this stance: x ahead, y left, its distance and bearing from base_link's
    origin on the floor plane, the height of its top; and how much room the fingers have round it: the gap from
    its side to the bin's rim rectangle and to the nearest other item's side (m; under 0: they overlap as measured)."""
    from roplay.sim.grasp_bench import _to_rect
    from roplay.sim.tabletop import _height, _radius

    it, b = meas.item(item), meas.bin
    others = [math.hypot(it.x - o.x, it.y - o.y) - _radius(it) - _radius(o) for o in meas.items if o.name != item]
    to_bin = _to_rect(it.x, it.y, b.x, b.y, b.yaw, (b.size[0] / 2, b.size[1] / 2)) - _radius(it)
    return {"x": round(it.x, 4), "y": round(it.y, 4), "dist_m": round(math.hypot(it.x, it.y), 4),
            "bearing_deg": round(math.degrees(math.atan2(it.y, it.x)), 1),
            "top_m": round(meas.table.height + _height(it), 4), "bin_gap_m": round(to_bin, 4),
            "item_gap_m": round(min(others), 4) if others else None}


# --- why a rehearsal said no ------------------------------------------------------------------------------------
# Which limit bound, read from the rehearsal's own records (never from its sentence):
ITEM_REACH = "item_reach"  # no sampled grip's IK reaches the item from here (the grasp search's `move_closer`: item)
BIN_REACH = "bin_reach"  # grips reach the item, none of them reaches a drop over the bin with it held (`move_closer`: bin)
NO_CLEAR_GRIP = "no_clear_grip"  # grips reach, none passes the planner's own checks: the gripper's approach, the
#                                  finger fit, the arm's and torso's gap, the exact IK with collisions
TOO_WIDE = "too_wide"  # wider than the gripper opens
GRIP_HOLD = "grip_hold"  # a grip was planned and reached; the twin's physics lost the item (shut empty, slipped at lift)
CLEARANCE = "clearance"  # the rehearsed motion came within the gate's gap of something (which part, what, at which leg)
SPEED_CHECK = "speed_check"  # the twin's own safety check refused a planned command (a link faster than its cap)
DROP = "drop"  # held and carried; the drop or the way home failed
OTHER = "other"
BOUNDS = (ITEM_REACH, BIN_REACH, NO_CLEAR_GRIP, TOO_WIDE, GRIP_HOLD, CLEARANCE, SPEED_CHECK, DROP, OTHER)
REACH_BOUNDS = (ITEM_REACH, BIN_REACH)  # the two a closer stance answers by construction
SEARCH_COUNTS = ("sampled", "gripper_clear", "ik_grasp", "bin_reach")  # the grasp search's funnel, kept with a cause


def refusal_cause(out: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Why a rehearsal (rehearse_grips' result) did not pass, as data: {"bound": one of BOUNDS, "label": the
    bench's bucket, and what the records hold about it: "by_m" / "arm" (the grasp search's own estimate of how far
    out of reach, None = further than it looked), "search" (its funnel counts), "hit" (the first part|thing|leg the
    gate saw)}. None for a rehearsal that passed."""
    from roplay.sim.grasp_bench import reason

    if out.get("ok"):
        return None
    pick = out.get("pick") or {}
    data = pick.get("data") or {}
    search = data.get("search") or {}
    cause: Dict[str, Any] = {"bound": OTHER, "label": reason(dict(out))}
    if search:
        cause["search"] = {k: search.get(k) for k in SEARCH_COUNTS if k in search}
    closer = search.get("move_closer")
    hits = list(out.get("hits") or [])
    if out.get("safety_refused"):
        cause["bound"] = SPEED_CHECK
    elif hits:
        cause.update(bound=CLEARANCE, hit=str(hits[0]))
    elif pick.get("status") == "failed" and pick.get("stage") == "plan":
        if closer:
            cause.update(bound=ITEM_REACH if closer.get("what") == "item" else BIN_REACH, by_m=closer.get("by_m"),
                         arm=closer.get("arm"))
        elif "too wide" in str(pick.get("say", "")):
            cause["bound"] = TOO_WIDE
        else:
            notes = data.get("plan_notes") or []
            cause.update(bound=NO_CLEAR_GRIP, note=str(notes[-1])[:160] if notes else None)
    elif pick.get("status") == "failed":
        cause.update(bound=GRIP_HOLD, stage=pick.get("stage"), grip=data.get("grip"))
    elif pick:
        cause["bound"] = DROP
    return cause


# --- "stand here instead" ---------------------------------------------------------------------------------------
# How far apart the stances tried are (m). 5 cm: the resolution the upper-bound study probed at
# (docs/research/skill_factory_runner.md, "Reach refusals: causes, a base step, the suggestion"); the grasp search's
# own estimate of how far out of reach something is (`by_m`, 1-2 cm steps) is rounded up to it.
STAND_GRID_M = 0.05


def stand_tries_default() -> int:
    """Rehearsals a refusal may spend on finding a stance: as many as the planner spends on grips for one item
    (roplay.sim.rehearse.REHEARSE_TRIES), so a refusal with a suggestion costs at most about twice one without."""
    from roplay.sim.rehearse import REHEARSE_TRIES

    return REHEARSE_TRIES


def stand_max_default() -> float:
    """The furthest stance a suggestion may name (m): the base shift the planner's own stance chooser allows for
    one grab (roplay.motion.stance.MAX_SHIFT). Further than that is a drive to another place, not a step."""
    from roplay.motion.stance import MAX_SHIFT

    return MAX_SHIFT


def stand_candidates(meas, item: str, cause: Optional[Mapping[str, Any]], max_step_m: float,
                     grid_m: float = STAND_GRID_M) -> List[Step]:
    """The stances worth a rehearsal, most promising first, none further than max_step_m and none outside the
    twin's coverage. The robot steps straight toward what it could not reach: the bin when the drop was the limit
    (BIN_REACH), else the item. The first distance is the grasp search's own estimate (`by_m`) rounded up to the
    grid when it gave one, else one grid step; then further out, a grid step at a time."""
    cause = cause or {}
    target = meas.bin if cause.get("bound") == BIN_REACH else meas.item(item)
    d = math.hypot(target.x, target.y)
    if d < 1e-6:
        return []
    ux, uy = target.x / d, target.y / d
    first = max(1, math.ceil(float(cause.get("by_m") or 0.0) / grid_m - 1e-9))
    out = []
    for k in range(first, int(math.floor(max_step_m / grid_m + 1e-9)) + 1):
        s = Step(round(k * grid_m * ux, 4), round(k * grid_m * uy, 4))
        if not covered(seen_from(meas, s)):
            out.append(s)
    return out


def suggest_stand(meas, item: str, joints: Mapping[str, float], params, cause: Optional[Mapping[str, Any]], *,
                  tries: Optional[int] = None, max_step_m: Optional[float] = None,
                  rehearse: Optional[Callable[..., Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Where the robot should stand instead, after a rehearsal that did not pass: the nearest candidate stance
    (stand_candidates) at which the SAME skill's rehearsal passes, found by running it there, in a twin of the
    scene as measured from that stance, the robot's joints as they are now. Computed, never guessed: a stance is
    only named when its rehearsal passed.

    Returns data for the refusal's receipt:
        {"step": {"dx", "dy", "dyaw"} or None, "dist_m", "toward": "item" | "bin", "verified_by": ...,
         "grip": the grip that passed there, "tried": [{"step", "ok", "bound"}], "why": when no step is named}
    `step` is a base offset in the robot's frame now (m ahead, m to its left, rad). Acting on it is the caller's
    business (a mobile layer, system 2): look again from the new stance and call the skill again; nothing here
    moves the base, and the plan rehearsed at the stance is not kept.
    `params`: the skill's PlannerParams. `rehearse`: the rehearsal to use (default: the skill's own,
    roplay.factory.planner.skill.rehearsal)."""
    from roplay.sim.tabletop import TabletopMeas

    if rehearse is None:
        from roplay.factory.planner.skill import rehearsal as rehearse
    tries = stand_tries_default() if tries is None else int(tries)
    max_step_m = stand_max_default() if max_step_m is None else float(max_step_m)
    toward = "bin" if (cause or {}).get("bound") == BIN_REACH else "item"
    out: Dict[str, Any] = {"step": None, "toward": toward, "tried": []}
    if not isinstance(meas, TabletopMeas):
        return {**out, "why": "the scene was not given as a table measurement, so it cannot be seen from another stance"}
    cands = stand_candidates(meas, item, cause, max_step_m)
    for s in cands[:max(0, tries)]:
        res = rehearse(seen_from(meas, s), item, joints, params)
        ok = bool(res.get("ok"))
        out["tried"].append({"step": s.to_dict(), "ok": ok, "bound": None if ok else (refusal_cause(res) or {}).get("bound")})
        if ok:
            grip = ((res.get("pick") or {}).get("data") or {}).get("grip")
            return {**out, "step": s.to_dict(), "dist_m": round(s.dist_m, 3), "grip": grip,
                    "verified_by": "the skill's own twin rehearsal at that stance (same joints, the scene as "
                                   "measured from there)"}
    if not cands:
        why = f"no stance within {max_step_m * 100:.0f} cm toward the {toward} is inside what the twin covers"
    else:
        why = (f"the rehearsal passed at none of the {len(out['tried'])} stances tried "
               f"(up to {max(Step.of(t['step']).dist_m for t in out['tried']) * 100:.0f} cm toward the {toward})")
    return {**out, "why": why}


__all__ = ["Step", "seen_from", "covered", "item_place", "refusal_cause", "stand_candidates", "suggest_stand",
           "STAND_GRID_M", "BOUNDS", "REACH_BOUNDS", "ITEM_REACH",
           "BIN_REACH", "NO_CLEAR_GRIP", "TOO_WIDE", "GRIP_HOLD", "CLEARANCE", "SPEED_CHECK", "DROP", "OTHER"]
