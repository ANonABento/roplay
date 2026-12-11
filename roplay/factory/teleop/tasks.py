"""Learned tasks as data: what a task taught by teleoperation is, in the twin and on the robot.

A learned task names its task line (what the policy is told), the item, the twin world a case starts from, the
success check on the twin's state, and in words how the same thing is checked on the real robot. The teleop
stages (stages.py) and the synthetic operator (twin.py) pick one by name (`stage_options.student.task`); a new
task is one entry in TASKS plus its world and check.

    t = task("close_box")
    robot, kind, words = t.world(seed, t.item)      # a fresh twin, the box open on the demo table
    ...                                             # a policy, or the scripted operator (t.operator)
    t.check(robot, t.item, world0)                  # {"ok", "why", "lid_deg", ...}

close_box: close the lid of the burger clamshell. The planner route has no way to do it (its tools pick a rigid
item and put it in the bin; perception and the planner treat the clamshell as a closed box of fixed size), and the
OmniPicker can: a closed gripper pushes the open lid over its hinge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from roplay.factory.episodes.check import KNOCK_M, Pose, item_poses, knocked_items

# --- close_box ----------------------------------------------------------------------------------------------------
BOX_ASSET = "clamshell_burger_creased"  # configs/items: the demo-2 clamshell with a crease that holds the lid
BOX_KIND = "burger box"
BOX_ITEM = "burger_box_0"  # roplay.vid2sim.twin.mesh_table's name for the first item of that kind
BOX_WORDS = "Close the lid of the burger box."
# Where the box stands for the robot in its demo crouch (m ahead, m to its left), its hinge toward the robot
# (yaw pi) so the open lid leans toward the robot and closing is a push away from it. The band is at the far end
# of the demo table's reach band (docs/research/skill_factory_runner.md: picks succeed 0.58-0.78 m ahead), clear of
# where the hands rest. The scripted operator (twin.py) closed the lid on 7 of layouts 0-9 (12-09); on the three
# furthest (box centre beyond about 0.75 m) its last press was out of reach and the lid stayed 11-18 deg open:
# those tries are kept, marked not done, as a person's failed tries are.
BOX_X_M = (0.72, 0.76)
BOX_Y_M = (-0.15, -0.09)
BOX_YAW_SPREAD_RAD = 0.12  # the hinge is turned up to this much away from facing the robot squarely
LID_OPEN_DEG = (100.0, 115.0)  # how far open the lid starts (past upright, held by the crease)
CLOSED_TOL_DEG = 5.0  # roplay.sim.articulated.is_closed's own tolerance
SETTLE_S = 0.5  # the twin settles this long after the lid is set open, before a case starts


@dataclass(frozen=True)
class LearnedTask:
    name: str
    words: str  # the task line (the dataset's `task`, the policy's instruction)
    item: str  # the item's name in the twin world
    kind: str
    world: Callable[[int, str], Tuple[Any, str, str]]  # (seed, item) -> (robot, kind, words): roplay.factory.gate.World
    check: Callable[[Any, str, Dict[str, Pose]], Dict[str, Any]]  # the twin's state check, as episodes.check's
    operator: Optional[Callable[..., None]]  # a scripted stand-in for the human in the twin (twin.py), or None
    real_check: str  # how the same success is read on the real robot (words: nothing here runs on it)
    summary: str  # the skill's one line in a manifest


def box_layout(seed: int) -> Dict[str, float]:
    """The box's place, turn and lid angle for a seed (one seed = one layout, the same every time)."""
    rng = np.random.default_rng(seed)
    return {"x": float(rng.uniform(*BOX_X_M)), "y": float(rng.uniform(*BOX_Y_M)),
            "yaw": math.pi + float(rng.uniform(-BOX_YAW_SPREAD_RAD, BOX_YAW_SPREAD_RAD)),
            "lid_deg": float(rng.uniform(*LID_OPEN_DEG))}


def box_world(seed: int, item: str = BOX_ITEM):
    """A fresh twin of the demo table with the clamshell on it, its lid open, the robot in the demo crouch."""
    from roplay.sim.articulated import set_lid
    from roplay.sim.robot import SimRobot
    from roplay.vid2sim.twin import demo_start, mesh_table

    lay = box_layout(seed)
    r = SimRobot(scene=mesh_table(BOX_ASSET, BOX_KIND, x=lay["x"], y=lay["y"], yaw=lay["yaw"]),
                 start_joints=demo_start(), sensor_noise=False)
    if item not in [i.name for i in r.scene.items]:
        raise KeyError(f"the close_box world has no item {item!r} (its box is {BOX_ITEM})")
    set_lid(r.m, r.d, item, math.radians(lay["lid_deg"]))
    r._step(int(round(SETTLE_S / r.m.opt.timestep)))
    return r, BOX_KIND, BOX_WORDS


def judge_closed(robot, item: str, world0: Dict[str, Pose]) -> Dict[str, Any]:
    """close_box's success check on the twin's state: the lid is shut (within CLOSED_TOL_DEG), the box still
    stands where it stood (not pushed more than KNOCK_M, not tipped more than KNOCK_TILT_DEG: the knock rule of
    episodes.check, applied to the box itself), and nothing else was knocked."""
    from roplay.sim.articulated import lid_angle

    now = item_poses(robot)
    deg = math.degrees(lid_angle(robot.m, robot.d, item))
    closed = deg < CLOSED_TOL_DEG
    shoved = knocked_items(now, "", {item: world0[item]}) if item in world0 and item in now else [f"{item} (gone)"]
    knocked = knocked_items(now, item, world0)
    why = "; ".join(([f"lid still {deg:.0f} deg open"] if not closed else [])
                    + ([f"pushed the box: {shoved[0]}"] if shoved else [])
                    + (["knocked " + ", ".join(knocked)] if knocked else [])) or "lid shut, the box where it stood"
    end = now.get(item, ([float("nan")] * 3, None))[0]
    return {"ok": bool(closed and not shoved and not knocked), "closed": bool(closed), "lid_deg": round(deg, 1),
            "shoved": shoved, "knocked": knocked, "why": why, "item_end": [round(x, 4) for x in end]}


def _close_box_operator(*a: Any, **kw: Any) -> None:
    from roplay.factory.teleop.twin import push_lid_closed

    return push_lid_closed(*a, **kw)


TASKS: Dict[str, LearnedTask] = {
    "close_box": LearnedTask(
        name="close_box", words=BOX_WORDS, item=BOX_ITEM, kind=BOX_KIND, world=box_world, check=judge_closed,
        operator=_close_box_operator,
        real_check=("a fresh look after the run: the box reads as one closed box (about 12.5 x 12.5 x 7.5 cm, no lid "
                    "standing or lying beside it) at the place it started, within "
                    f"{KNOCK_M * 100:.0f} cm; the operator confirms each trial"),
        summary="Close the lid of an open burger box on the table (learned from teleoperation)."),
}


def task(name: str) -> LearnedTask:
    if name not in TASKS:
        raise KeyError(f"no learned task {name!r} (tasks: {', '.join(TASKS)})")
    return TASKS[name]
