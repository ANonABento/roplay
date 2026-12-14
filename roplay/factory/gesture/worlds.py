"""The twins a gesture is made, judged and characterised in: scenes and start poses, as data.

Two kinds of scene (`WORLDS`, each named and reusable; nothing here knows a gesture):

    generation   `open`: the robot alone, nothing within reach. (The twin's scene builder always has a table: it is
                 pushed out past the arm's reach, with its bin and items.) The gesture is retargeted here and must
                 replay whole here; this alone decides whether it registers.
    adaptation   obstacles added step by step, where the skill is expected to make the gesture smaller or to refuse
                 it cleanly, and never to touch anything:
                 `table`        the demo table in front, nothing on it
                 `table_items`  the table with the bin and a seed's items
                 `tight`        that, and a pillar SIDE_GAP_M outside each arm
                 `blocked`      deliberately impossible for an arm or a lean: pillars BLOCK_GAP_M outside each arm
                                and a shelf BLOCK_GAP_M over the forearms and hands. The right answer is a refusal

and the poses a replay starts from (`STARTS`), because a gesture has no home pose: the reference pose the tape
was made from (the demo crouch), that pose with head and waist turned (as after a look), the twin's own upright
ready pose, both arms lowered to the sides, and the right forearm raised as in a carry (empty hand).

    meas = table_meas("tight")               # the measured scene (a TabletopMeas): what the skill is handed
    r = build("tight", "reference")          # a SimRobot in it
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from roplay.factory.planner.skill import PROFILE  # the twin's embodiment, as the planner route names it

NEUTRAL_STANCE = "demo"  # the table kind whose stance is the tape's reference pose (roplay.factory.tables)
REACH_MARGIN_M = 0.5  # "out of reach" is the profile's arm reach plus this
# the pillars: SIDE_GAP_M outside the reference arm's outer side in `tight` (two hands' width: an arm that swings
# out sideways meets it, a small gesture does not), this thick, from the floor to above the head
SIDE_GAP_M, PILLAR_M, PILLAR_TOP_M = 0.20, 0.20, 1.8
# `blocked`: pillars and a shelf this close (a finger's width: nothing but a still arm fits); the shelf this thick,
# over the last SHELF_OVER_M of the arms (the forearms and hands), SHELF_WIDE_M past each arm's outer side
BLOCK_GAP_M, SHELF_M, SHELF_OVER_M, SHELF_WIDE_M = 0.03, 0.05, 0.45, 0.10
ARM_BODIES = ("arm_", "gripper_")  # (roplay.sim.robot.ROBOT_BODIES' arm part)
REFERENCE = "reference"


@dataclass(frozen=True)
class World:
    name: str
    summary: str
    table_in_reach: bool
    items: bool  # the bin and the seed's items on the table
    side_gap_m: Optional[float]  # pillars this far outside each arm (None: none)
    shelf: bool  # a shelf over the forearms
    starts: Tuple[str, ...]  # the start poses replayed in it
    constrained: bool  # an adaptation scene (the gesture may come out smaller or be refused; never a contact)


@dataclass(frozen=True)
class Start:
    name: str
    summary: str
    # None: the twin's own ready pose. Else: the reference pose plus these offsets (rad) on a profile joint group
    # ("head", "body") or arm ("arm:right"), in that group's joint order, clamped into the safe ranges
    offsets: Optional[Dict[str, Tuple[float, ...]]]


STARTS: Dict[str, Start] = {s.name: s for s in (
    Start(REFERENCE, "the reference pose (the demo crouch)", {}),
    # as a look leaves the robot: the head turned and tipped, the waist a little turned
    Start("turned", "the reference pose with the head turned 30 deg and tipped up 10, the waist turned 10",
          {"head": (0.52, 0.0, -0.17), "body": (0.0, 0.0, 0.0, 0.0, 0.17)}),
    Start("ready", "the twin's own ready pose (upright, arms forward)", None),
    # (the fourth arm joint is the elbow: opened 1.2 rad the forearm hangs, closed 0.5 more it is raised)
    Start("lowered", "both elbows opened 1.2 rad: the arms down at the sides",
          {"arm:left": (0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0), "arm:right": (0.0, 0.0, 0.0, 1.2, 0.0, 0.0, 0.0)}),
    Start("raised", "the right elbow closed 0.5 rad: the forearm raised as in a carry, hand empty",
          {"arm:right": (0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0)}),
)}
WORLDS: Dict[str, World] = {w.name: w for w in (
    World("open", "the robot alone, nothing within reach", False, False, None, False,
          (REFERENCE, "turned", "ready", "lowered", "raised"), False),
    World("table", "the demo table in front, nothing on it", True, False, None, False, (REFERENCE, "raised"), True),
    World("table_items", "the table with the bin and items", True, True, None, False, (REFERENCE, "turned"), True),
    World("tight", "the table with items and a pillar beside each arm", True, True, SIDE_GAP_M, False, (REFERENCE,), True),
    World("blocked", "boxed in: pillars and a shelf a finger's width from the arms", True, True, BLOCK_GAP_M, True,
          (REFERENCE,), True),
)}
GENERATION_WORLDS = ("open",)
ADAPTATION_WORLDS = ("table", "table_items", "tight", "blocked")
DEFAULT_WORLDS = GENERATION_WORLDS + ADAPTATION_WORLDS
# The whole gesture is made where nothing is in the way, and the skill fits it to the space it is run in. (Made at
# the table instead, the solver's collision limit keeps the arm out of the table by snapping round its edge: joint
# speeds of 20-45 rad/s on the source's clock against 6-12 in the open, measured 12-09 on three clips: a worse
# gesture everywhere to save one place.)
RETARGET_WORLD = "open"


def neutral_pose() -> Dict[str, float]:
    """The tape's reference pose: the robot's joints in the demo stance (the real crouch)."""
    from roplay.factory.tables import stance_for

    return dict(stance_for(NEUTRAL_STANCE)[0])


def _group(profile, key: str) -> List[str]:
    return list(profile.arms[key[4:]].joints) if key.startswith("arm:") else list(profile.groups[key])


def start_joints(start: str, profile) -> Optional[Dict[str, float]]:
    """The joints of a start pose (None: the twin's ready pose)."""
    from roplay.robot.safety import clamp_to_safe

    s = STARTS[start]
    if s.offsets is None:
        return None
    q = neutral_pose()
    for group, deltas in s.offsets.items():
        for j, dq in zip(_group(profile, group), deltas):
            q[j] = q[j] + dq
    return {**q, **clamp_to_safe(profile, {j: q[j] for g in s.offsets for j in _group(profile, g)})}


@lru_cache(maxsize=None)
def _arm_boxes() -> Tuple[Tuple[float, float, float, float], ...]:
    """Per arm at the reference pose, from the twin's own geometry: (x of its middle, x of its far end, the y of
    its outer side, its top z)."""
    import numpy as np

    r = build("open", REFERENCE)
    m, d = r.m, r.d
    out = []
    for sign in (1.0, -1.0):
        gs = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(ARM_BODIES)
              and sign * d.geom_xpos[g][1] > 0]
        out.append((float(np.mean([d.geom_xpos[g][0] for g in gs])),
                    float(max(d.geom_xpos[g][0] + m.geom_rbound[g] for g in gs)),
                    sign * float(max(sign * d.geom_xpos[g][1] + m.geom_rbound[g] for g in gs)),
                    float(max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in gs))))
    return tuple(out)


def table_meas(world: str, seed: int = 0):
    """The measured scene a world's twin is built from (a TabletopMeas): also what the skill is handed as the scene."""
    from roplay.embodiment.profile import load_profile
    from roplay.factory.tables import table_kind
    from roplay.sim.tabletop import BoxMeas

    w = WORLDS[world]
    kind = table_kind(NEUTRAL_STANCE)
    start, _ = kind.stance()
    meas = kind.build(seed, start, None)
    if not w.table_in_reach:
        dx = float(load_profile(PROFILE).speed_caps.arm_reach_m) + REACH_MARGIN_M
        meas = meas.model_copy(update={
            "table": meas.table.model_copy(update={"near_x": meas.table.near_x + dx}),
            "bin": meas.bin.model_copy(update={"x": meas.bin.x + dx}),
            "items": [it.model_copy(update={"x": it.x + dx}) for it in meas.items],
            "obstacles": [o.model_copy(update={"x": o.x + dx}) for o in meas.obstacles]})
    elif not w.items:  # (the bare table: the bin goes with the items, out of reach on the table's far side)
        far = float(load_profile(PROFILE).speed_caps.arm_reach_m) + REACH_MARGIN_M
        meas = meas.model_copy(update={"items": [], "bin": meas.bin.model_copy(update={"x": meas.bin.x + far})})
    boxes = []
    if w.side_gap_m is not None:
        for k, (x, _, y_out, _) in enumerate(_arm_boxes()):
            y = y_out + (1.0 if y_out > 0 else -1.0) * (w.side_gap_m + PILLAR_M / 2)
            boxes.append(BoxMeas(name=f"pillar_{k}", x=x, y=y, z=PILLAR_TOP_M / 2, size=(PILLAR_M, PILLAR_M, PILLAR_TOP_M)))
    if w.shelf:
        arms = _arm_boxes()
        x1 = max(a[1] for a in arms)
        wide = max(abs(a[2]) for a in arms) + SHELF_WIDE_M
        top = max(a[3] for a in arms)
        boxes.append(BoxMeas(name="shelf", x=x1 - SHELF_OVER_M / 2, y=0.0, z=top + BLOCK_GAP_M + SHELF_M / 2,
                             size=(SHELF_OVER_M, 2 * wide, SHELF_M)))
    if boxes:
        meas = meas.model_copy(update={"obstacles": list(meas.obstacles) + boxes})
    return meas


def twin(meas, joints: Optional[Dict[str, float]], profile=None):
    """A fresh twin of a measured scene with the robot at `joints` (None: its ready pose). profile: the profile it
    enforces (default: the robot's own file; roplay.factory.gesture.speeds.twin_profile for a faster class)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    return SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False, profile=profile or PROFILE)


def build(world: str, start: str = REFERENCE, seed: int = 0, profile=None):
    """A fresh twin of `world` with the robot at `start` (a SimRobot); `profile` as `twin`'s."""
    from roplay.embodiment.profile import load_profile

    if world not in WORLDS:
        raise KeyError(f"unknown gesture world {world!r} (worlds: {', '.join(WORLDS)})")
    return twin(table_meas(world, seed), start_joints(start, load_profile(PROFILE)), profile)


def cases(worlds: Sequence[str] = DEFAULT_WORLDS) -> List[Tuple[str, str]]:
    return [(w, s) for w in worlds for s in WORLDS[w].starts]
