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
    after_pick: Dict = {}
    pick0 = sk.pick

    def pick(obj):  # note where the two fingers and the item are right after the pick
        rc = pick0(obj)
        try:
            after_pick.update(fingers=[r.d.body(f"gripper_r_{s}_link4").xpos.round(4).tolist() for s in ("inner", "outer")],
                              item_pos=r.d.body(item).xpos.round(4).tolist(),
                              item_xmat=r.d.xmat[r.m.body(item).id].round(4).tolist())
        except Exception:  # noqa: BLE001 -- another gripper model: no note
            pass
        return rc

    sk.pick = pick
    arm_joints = [j for a in r.profile.arms.values() for j in a.joints]
    home = dict(zip(arm_joints, r.joint_positions(arm_joints), strict=True))
    out = run_pick_place(r, sk, item, home)
    out["hits"] = sorted(hits)
    if hits:
        out["ok"] = False
        out["why"] = f"touched {', '.join(sorted(hits))}"
    out["after_pick"] = after_pick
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


def mesh_table(asset: str, kind: str, x: float = 0.62, y: float = -0.12, yaw: float = 0.0, mass: Optional[float] = None,
               friction: float = 0.6, others: Sequence = ()):
    """Demo 1's real table and bin with one mesh item (an asset in configs/items/, e.g. "ycb_mug") on it,
    plus `others` (ItemMeas). Returns a Scene (tabletop's measurements only know boxes and cylinders)."""
    from roplay.sim.grasp_bench import DEMO
    from roplay.sim.mesh_items import asset as load_asset, size
    from roplay.sim.scene import Item
    from roplay.sim.tabletop import load, to_scene

    base = load(DEMO).model_copy(update={"items": list(others)})
    scene = to_scene(base)
    dims = size(asset)
    m = mass if mass is not None else float(load_asset(asset)["info"].get("mass_kg", 0.2))
    it = Item(name=f"{kind.replace(' ', '_')}_0", kind=kind, station="table", shape="mesh", mesh=asset, dims=dims,
              mass=m, friction=friction, pos=(x, y, base.table.height + dims[2] / 2 + 0.002), yaw=yaw,
              rgba=[0.8, 0.15, 0.1, 1.0], graspable=True)
    scene.items.append(it)
    return scene
