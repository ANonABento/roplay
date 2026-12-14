"""Replay logged robot grasp tries in the twin and score how often the twin agrees with the robot.

    python -m roplay.sim.calib.replay                    # the twin as it is
    python -m roplay.sim.calib.replay --pads cad --mu 0.8

Each try runs the twin's own rehearsal (the same planner and step-close the robot ran) from the
robot's joints before that try, with the given gripper contact settings. The twin's verdict on
the pick (held through the lift or not) is compared with the robot's.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.sim.calib.tries import Try, load_tries
from roplay.sim.g2_model import DEFAULT_GRIP, GripContact


@dataclass
class Replay:
    name: str
    kind: str
    mass: float
    real_held: bool
    real_steps: list
    twin_held: Optional[bool]  # None: the twin never closed on it (couldn't plan / reach)
    twin_steps: list
    twin_grip: Optional[str]
    real_grip: Optional[str]
    twin_say: str
    item_shift_m: Optional[float] = None  # how far the twin's item moved while the fingers closed
    close: str = ""

    @property
    def agree(self) -> Optional[bool]:
        return None if self.twin_held is None else self.twin_held == self.real_held


def _scene_with(t: Try, mass: Optional[float]) -> dict:
    sc = json.loads(json.dumps(t.scene))
    if mass is not None:
        for it in sc["items"]:
            if it["name"] == t.item:
                it["mass"] = mass
    return sc


def _pick_pinned(t: Try, mass: Optional[float], offset: Sequence[float] = (0.0, 0.0)) -> dict:
    """look + pick as the robot ran it (roplay.sim.rehearse.run_pick_place up to the pick), the grip
    pinned to the robot's. offset (x, y m): the item really sits this far from where the robot saw
    it (the head camera's error); the robot plans for where it saw it."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import TabletopMeas, to_scene

    r = SimRobot(scene=to_scene(TabletopMeas(**_scene_with(t, mass))), start_joints=t.joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=t.torso, arms=t.arms)
    sk.only_grip = t.grip
    sk.at = "table"
    _, objs = sk.look("table")
    obj = next((o for o in objs if o.object_id == t.item), None)
    if obj is None:
        return {"why": f"{t.item} not seen"}
    if any(offset):
        # plan for where it was seen; as the hand starts its last straight move in, the item is
        # where it really is (offset away)
        qa = r.m.jnt_qposadr[r.m.body(t.item).jntadr[0]]
        moved = []

        def shift(_t):
            if not moved and sk.activity.startswith("pick:grasp"):
                r.d.qpos[qa:qa + 2] += np.asarray(offset[:2])
                moved.append(1)
            return None

        r.reflex = shift
    start = np.array(r.d.body(t.item).xpos) if _has_body(r, t.item) else None
    pick = sk.pick(obj)
    out = {"pick": pick.model_dump(),
           "grasp_log": [dict(kind=e.kind, **e.data) for e in r.log if e.kind in ("grasp_pose", "grasp_steps")]}
    if start is not None:
        out["item_moved_m"] = float(np.linalg.norm(np.array(r.d.body(t.item).xpos) - start))
    return out


_CLOSE_ORIG: dict = {}


def _close_as(mode: str) -> None:
    """Make the twin's gripper close the way the robot's did on that try (this process only)."""
    from roplay.embodiment.end_effector import ParallelGripper

    if not _CLOSE_ORIG:
        _CLOSE_ORIG.update(pre_shape=ParallelGripper.pre_shape, _ramp_to=ParallelGripper._ramp_to)
    if mode == "snap":
        ParallelGripper.pre_shape = lambda self, w: None
        ParallelGripper._ramp_to = lambda self, w: None
    else:
        ParallelGripper.pre_shape = _CLOSE_ORIG["pre_shape"]
        ParallelGripper._ramp_to = _CLOSE_ORIG["_ramp_to"]


def _has_body(r, name: str) -> bool:
    try:
        r.d.body(name)
        return True
    except KeyError:
        return False


def replay_one(t: Try, gc: GripContact = DEFAULT_GRIP, mass: Optional[float] = None,
               offset: Sequence[float] = (0.0, 0.0)) -> Replay:
    import os
    import tempfile

    from roplay.sim.g2_model import use_grip_contact

    os.environ["ROPLAY_DATA"] = tempfile.mkdtemp(prefix="calib_")  # the twin's grip log: not shared between replays
    _close_as(t.close)
    with use_grip_contact(gc):
        out = _pick_pinned(t, mass, offset)
    pick = out.get("pick") or {}
    data = pick.get("data") or {}
    steps = [tuple(s) for g in out.get("grasp_log", []) if g.get("kind") == "grasp_steps" for s in g["steps"]]
    if pick.get("status") == "done":
        held = True
    elif steps:
        held = False
    else:
        held = None
    return Replay(t.name, t.kind, t.mass, bool(t.held), t.steps, held, steps, data.get("grip"), t.grip,
                  pick.get("say", "") or out.get("why", ""), out.get("item_moved_m"), t.close)


def _job(args):
    t, gc, mass = args
    try:
        return replay_one(t, gc, mass)
    except Exception as e:  # noqa: BLE001 -- one broken replay shouldn't kill a sweep
        return Replay(t.name, t.kind, t.mass, bool(t.held), t.steps, None, [], None, t.grip, f"error: {e!r}")


def warm_reach_maps(gc: GripContact, arms: Sequence[str]) -> None:
    """The planner's reach map is cached per model geometry (the pad shape changes it, friction and
    drive don't); build it once here, not once per worker (~1-2 min each)."""
    from roplay.embodiment.profile import load_profile
    from roplay.motion.reach import ReachMap
    from roplay.sim.g2_model import use_grip_contact

    profile = load_profile("agibot_g2_omnipicker")
    with use_grip_contact(gc):
        for arm in arms:
            ReachMap.load(profile, arm)


def replay_all(tries: Sequence[Try], gc: GripContact = DEFAULT_GRIP, workers: int = 8) -> List[Replay]:
    warm_reach_maps(gc, sorted({a for t in tries for a in t.arms}))
    jobs = [(t, gc, None) for t in tries]
    if workers <= 1:
        return [_job(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs))


def score(rs: Sequence[Replay]) -> Dict[str, float]:
    """agree: twin verdict == robot over the tries the twin closed on; false_ok: twin held, robot
    didn't (the dangerous kind); closed: tries the twin closed on at all."""
    closed = [r for r in rs if r.twin_held is not None]
    n = max(1, len(closed))
    return dict(n=len(rs), closed=len(closed), agree=sum(bool(r.agree) for r in closed) / n,
                false_ok=sum(r.twin_held and not r.real_held for r in closed) / n,
                false_miss=sum((not r.twin_held) and r.real_held for r in closed) / n)


def table(rs: Sequence[Replay]) -> str:
    def st(steps):
        return " ".join(f"{a * 1e3:.0f}>{b * 1e3:.0f}" for a, b in steps[:6]) or "-"

    lines = [f"{'try':24} {'item':9} {'kg':>5} {'robot':7} {'twin':7} {'':5} robot steps | twin steps   [grip, close]"]
    for r in rs:
        tw = "-" if r.twin_held is None else ("held" if r.twin_held else "slip")
        mark = "" if r.agree is None else ("ok" if r.agree else "WRONG")
        grip = r.twin_grip if r.twin_grip == r.real_grip else f"{r.twin_grip} (robot {r.real_grip})"
        lines.append(f"{r.name:24} {r.kind:9} {r.mass:5.3f} {'held' if r.real_held else 'slip':7} {tw:7} {mark:5} "
                     f"{st(r.real_steps)} | {st(r.twin_steps)}   [{grip}, {r.close}]")
        if r.twin_held is None:
            lines.append(f"{'':24} twin: {r.twin_say[:110]}")
    s = score(rs)
    lines.append(f"agreement {s['agree']:.0%} over {s['closed']}/{s['n']} the twin closed on; "
                 f"twin said held when the robot slipped: {s['false_ok']:.0%}; twin slipped when the robot held: {s['false_miss']:.0%}")
    return "\n".join(lines)


def grip_from_args(a) -> GripContact:
    kw = {}
    for f in dataclasses.fields(GripContact):
        v = getattr(a, f.name, None)
        if v is not None:
            kw[f.name] = v
    if getattr(a, "pad_soft", None) is not None:
        kw["pad_solref"] = (a.pad_soft, 1.0)
    if getattr(a, "finger_soft", None) is not None:
        kw["finger_solref"] = (a.finger_soft, 1.0)
    return dataclasses.replace(DEFAULT_GRIP, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pads", dest="pad_mesh", choices=("hull", "cad"))
    ap.add_argument("--mu", dest="pad_mu", type=float)
    ap.add_argument("--torque", dest="grip_torque_nm", type=float)
    ap.add_argument("--damping", dest="grip_damping", type=float)
    ap.add_argument("--priority", dest="pad_priority", type=int)
    ap.add_argument("--pad-soft", type=float, help="pad contact time constant (s): larger = softer")
    ap.add_argument("--finger-soft", type=float, help="finger linkage time constant (s): larger = the fingers flex")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", help="substring of the try names to run")
    a = ap.parse_args(argv)
    tries = [t for t in load_tries() if not a.only or a.only in t.name]
    rs = replay_all(tries, grip_from_args(a), a.workers)
    print(table(rs))


if __name__ == "__main__":
    main()
