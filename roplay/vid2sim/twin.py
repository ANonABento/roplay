"""Run skills in the twin with a library of our choosing (the hand-written packages, drafts, or
both), on demo 1's table: look -> pick -> drop in the bin -> home, touching nothing but the item.

Same as `roplay.sim.rehearse.rehearse` except the SimSkills library is given, so a draft can be
rehearsed without putting it in configs/skills/ (where every other session's bench would pick it up).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

from roplay.storage.schemas import SkillPackage


def rehearse_with(meas, item: str, library: Optional[Mapping[str, SkillPackage]], start_joints=None,
                  arms: Optional[Sequence[str]] = ("right",), torso: bool = False) -> Dict:
    """library None = no skills at all (shape-only grips for every item)."""
    from roplay.sim.rehearse import run_pick_place
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, to_scene
    from roplay.skills import load_library

    scene = to_scene(meas) if isinstance(meas, TabletopMeas) else meas
    r = SimRobot(scene=scene, start_joints=start_joints, sensor_noise=False)
    hits: set = set()

    def watch(_t):
        for b in r.bumps():
            part, thing = b.split("|")
            if not (thing == item and part.startswith("gripper_")):
                hits.add(b)
        return None

    r.reflex = watch
    lib = dict(library) if library is not None else {}
    if "drop_in_bin" not in lib:  # the drop at the end is a skill too; keep the hand-written one
        lib["drop_in_bin"] = load_library()["drop_in_bin"]
    sk = SimSkills(r, library=lib, stationary=True, allow_torso=torso, arms=list(arms) if arms else None)
    arm_joints = [j for a in r.profile.arms.values() for j in a.joints]
    home = dict(zip(arm_joints, r.joint_positions(arm_joints), strict=True))
    out = run_pick_place(r, sk, item, home)
    out["hits"] = sorted(hits)
    if hits:
        out["ok"] = False
        out["why"] = f"touched {', '.join(sorted(hits))}"
    out["skill"] = ((out.get("pick") or {}).get("data") or {}).get("skill")
    out["grip"] = ((out.get("pick") or {}).get("data") or {}).get("grip")
    return out


def demo_start():
    """The real robot's crouch at the demo table (A4 snapshot)."""
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

    return _snapshot_joints(SNAPSHOT)


def one_item_table(kind: str, shape: str, dims, x: float = 0.60, y: float = -0.12, yaw: float = 0.0,
                   mass: float = 0.05):
    """Demo 1's real table and bin with one item on it."""
    from roplay.sim.grasp_bench import DEMO
    from roplay.sim.tabletop import ItemMeas, load

    base = load(DEMO)
    it = ItemMeas(name=f"{kind.replace(' ', '_')}_0", kind=kind, shape=shape, dims=list(dims), x=x, y=y, yaw=yaw, mass=mass)
    return base.model_copy(update={"items": [it]})
