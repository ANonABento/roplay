"""The twins a gesture is retargeted and gated in: where the robot stands, and the poses it may start from.

A gesture has no items, but the robot that makes it stands somewhere. The worlds are data (`WORLDS`):

    open    nothing within reach: the demo table pushed out past the arm's reach. The gesture is retargeted here
            (RETARGET_WORLD), and here it must replay whole (scale 1)
    table   the demo table and bin with a seed's items, the robot at it in its real crouch: where the demo robot
            stands
    tight   the same table, and a pillar beside each arm (SIDE_GAP_M from the neutral arm's outer side): a
            constrained space, where the skill is expected to make the gesture smaller rather than hit something

and so are the poses a replay starts from (`STARTS`): the neutral pose itself, the neutral pose with the head and
the waist left turned (as after a look), and the twin's own ready pose. Neutral is the stance of the demo table
kind (roplay.factory.tables: the real crouch).

    meas = table_meas("tight")               # the measured scene (a TabletopMeas): what the skill is handed
    r = build("tight", "neutral")            # a SimRobot in it
    cases(["open", "table", "tight"])        # [(world, start), ...] the gate replays
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from roplay.factory.planner.skill import PROFILE  # the twin's embodiment, as the planner route names it

NEUTRAL_STANCE = "demo"  # the table kind whose stance is the gesture's neutral pose (roplay.factory.tables)
REACH_MARGIN_M = 0.5  # "out of reach" is the profile's arm reach plus this
# the tight world's pillars: this far outside the neutral arm's outer side (two hands' width: an arm that swings out
# sideways meets it, the neutral arm and a small gesture do not), this thick, from the floor to above the head
SIDE_GAP_M, PILLAR_M, PILLAR_TOP_M = 0.20, 0.20, 1.8
ARM_BODIES = ("arm_", "gripper_")  # (roplay.sim.robot.ROBOT_BODIES' arm part)


@dataclass(frozen=True)
class World:
    name: str
    summary: str
    table_in_reach: bool
    pillars: bool
    starts: Tuple[str, ...]  # the start poses replayed in it
    constrained: bool  # the gesture may come out smaller here (the gate reports the scale; open: scale 1 expected)


@dataclass(frozen=True)
class Start:
    name: str
    summary: str
    # None: the twin's own ready pose. Else: neutral plus these offsets (rad) on a profile joint group, in the
    # group's joint order, clamped into the safe ranges
    offsets: Optional[Dict[str, Tuple[float, ...]]]


WORLDS: Dict[str, World] = {w.name: w for w in (
    World("open", "nothing within reach", False, False, ("neutral", "turned", "ready"), False),
    World("table", "at the demo table, in the real crouch", True, False, ("neutral", "turned"), True),
    World("tight", "at the demo table with a pillar beside each arm", True, True, ("neutral",), True),
)}
STARTS: Dict[str, Start] = {s.name: s for s in (
    Start("neutral", "the neutral pose", {}),
    # as a look leaves the robot: the head turned and tipped, the waist a little turned
    Start("turned", "neutral with the head turned 30 deg and tipped up 10, the waist turned 10",
          {"head": (0.52, 0.0, -0.17), "body": (0.0, 0.0, 0.0, 0.0, 0.17)}),
    Start("ready", "the twin's own ready pose (upright, arms forward)", None),
)}
DEFAULT_WORLDS = ("open", "table", "tight")
# The whole gesture is made where nothing is in the way, and the skill fits it to the space it is run in. (Made at
# the table instead, the solver's collision limit keeps the arm out of the table by snapping round its edge: joint
# speeds of 20-45 rad/s on the source's clock against 6-12 in the open, measured 12-09 on three clips: a worse
# gesture everywhere to save one place.)
RETARGET_WORLD = "open"


def neutral_pose() -> Dict[str, float]:
    """The gesture neutral: the robot's joints in the demo stance (the real crouch)."""
    from roplay.factory.tables import stance_for

    return dict(stance_for(NEUTRAL_STANCE)[0])


def start_joints(start: str, profile) -> Optional[Dict[str, float]]:
    """The joints of a start pose (None: the twin's ready pose)."""
    from roplay.robot.safety import clamp_to_safe

    s = STARTS[start]
    if s.offsets is None:
        return None
    q = neutral_pose()
    for group, deltas in s.offsets.items():
        for j, dq in zip(profile.groups[group], deltas):
            q[j] = q[j] + dq
    return {**q, **clamp_to_safe(profile, {j: q[j] for g in s.offsets for j in profile.groups[g]})}


@lru_cache(maxsize=None)
def _arm_sides() -> Tuple[Tuple[float, float], ...]:
    """Per arm at the neutral pose: (x of its middle, the y of its outer side), from the twin's own geometry."""
    import numpy as np

    r = build("open", "neutral")
    m, d = r.m, r.d
    out = []
    for sign in (1.0, -1.0):
        gs = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(ARM_BODIES)
              and sign * d.geom_xpos[g][1] > 0]
        ys = [sign * d.geom_xpos[g][1] + m.geom_rbound[g] for g in gs]
        out.append((float(np.mean([d.geom_xpos[g][0] for g in gs])), sign * float(max(ys))))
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
    if w.pillars:
        pillars = []
        for k, (x, y_out) in enumerate(_arm_sides()):
            y = y_out + (1.0 if y_out > 0 else -1.0) * (SIDE_GAP_M + PILLAR_M / 2)
            pillars.append(BoxMeas(name=f"pillar_{k}", x=x, y=y, z=PILLAR_TOP_M / 2, size=(PILLAR_M, PILLAR_M, PILLAR_TOP_M)))
        meas = meas.model_copy(update={"obstacles": list(meas.obstacles) + pillars})
    return meas


def twin(meas, joints: Optional[Dict[str, float]]):
    """A fresh twin of a measured scene with the robot at `joints` (None: its ready pose)."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    return SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)


def build(world: str, start: str = "neutral", seed: int = 0):
    """A fresh twin of `world` with the robot at `start` (a SimRobot)."""
    from roplay.embodiment.profile import load_profile

    if world not in WORLDS:
        raise KeyError(f"unknown gesture world {world!r} (worlds: {', '.join(WORLDS)})")
    return twin(table_meas(world, seed), start_joints(start, load_profile(PROFILE)))


def cases(worlds: Sequence[str] = DEFAULT_WORLDS) -> List[Tuple[str, str]]:
    return [(w, s) for w in worlds for s in WORLDS[w].starts]
