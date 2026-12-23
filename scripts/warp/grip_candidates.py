"""Step 3 (CPU half): every grip candidate for one saved look, both arms, through the CPU twin one by one.

For the look (scene.yaml + the robot's joints), the grip planner's candidates are collected (the options
that pass the finger fit, both arms); each is then picked with the grip pinned (SimSkills.only_grip) in a
fresh twin and carried to the bin, and its close -> lift -> carry segment recorded (roplay.sim.grip_draws).
Wall time is split into planning (GrabPlanner.plan) and physics (SimRobot._step). The rehearsal itself
(rehearse_grips, the sequential path the robot runs) is timed the same way.

    $PY scripts/warp/grip_candidates.py --look data/robot/a1/cube_right_1641 --item obj_2 --out results/warp/grip_segments.pkl
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
import time
from pathlib import Path

import yaml

os.environ.setdefault("ROPLAY_DATA", tempfile.mkdtemp(prefix="warp_grips_"))  # the twin's grip log goes there

PROF = {"plan_s": 0.0, "step_s": 0.0, "steps": 0}


def _instrument():
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.robot import SimRobot

    o_step, o_plan = SimRobot._step, GrabPlanner.plan

    def step(self, n):
        t0 = time.perf_counter()
        try:
            return o_step(self, n)
        finally:
            PROF["step_s"] += time.perf_counter() - t0
            PROF["steps"] += n

    def plan(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return o_plan(self, *a, **k)
        finally:
            PROF["plan_s"] += time.perf_counter() - t0

    SimRobot._step, GrabPlanner.plan = step, plan


def _load(look: Path):
    from roplay.sim.tabletop import TabletopMeas

    meas = TabletopMeas(**yaml.safe_load((look / "scene.yaml").read_text()))
    j = look / "start_joints.json"
    return meas, (json.loads(j.read_text()) if j.exists() else None)


def candidates(meas, joints, item):
    """The grip options the planner considers for `item` (both arms) after the finger fit, in its order."""
    from roplay.motion.stance import GrabPlanner
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds, to_scene

    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False)
    sk.pose_std = pose_stds(meas)
    sk.at = "table"
    names = []
    o = GrabPlanner.plan_with

    class Stop(Exception):
        pass

    def spy(self, qpos, options, *a, **k):
        names.extend(x.name for x in options if x.name not in names)
        return o(self, qpos, options, *a, **k)

    def stop_plan(*a, **k):
        res = o_plan(*a, **k)
        raise Stop(res)

    GrabPlanner.plan_with = spy
    o_plan = sk.gp.plan
    sk.gp.plan = stop_plan
    try:
        _, objs = sk.look("table")
        obj = next(x for x in objs if x.object_id == item)
        try:
            sk.pick(obj)
        except Stop:
            pass
    finally:
        GrabPlanner.plan_with = o
    return names


def pinned(meas, joints, item, grip):
    """One candidate, pinned, through the CPU twin: pick + carry to the bin, segment recorded."""
    from roplay.sim.grip_draws import SegmentRecorder
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds, to_scene

    p0 = dict(PROF)
    t0 = time.perf_counter()
    r = SimRobot(scene=to_scene(meas), start_joints=joints, sensor_noise=False)
    sk = SimSkills(r, stationary=True, allow_torso=False)
    sk.pose_std = pose_stds(meas)
    sk.at = "table"
    rec = SegmentRecorder(r, sk, item).attach()
    _, objs = sk.look("table")
    obj = next(x for x in objs if x.object_id == item)
    sk.only_grip = grip
    pick = sk.pick(obj)
    out = {"grip": grip, "pick": pick.status, "stage": pick.stage, "say": (pick.say or "")[:200],
           "grip_used": (pick.data or {}).get("grip")}
    if pick.ok:
        drop = sk.discard(obj)
        out["drop"] = drop.status
    rec.detach()
    seg = rec.segment(out)
    out.update(wall_s=time.perf_counter() - t0, plan_s=PROF["plan_s"] - p0["plan_s"], step_s=PROF["step_s"] - p0["step_s"],
               steps=PROF["steps"] - p0["steps"], seg_steps=None if seg is None else len(seg.ctrl),
               seg_marks=None if seg is None else seg.marks)
    return seg, out


def rehearsal(meas, joints, item):
    from roplay.sim.rehearse import rehearse_grips

    p0 = dict(PROF)
    t0 = time.perf_counter()
    out = rehearse_grips(meas, item, joints)
    return {"ok": out.get("ok"), "why": str(out.get("why"))[:200], "tries": out.get("tries"),
            "grip": ((out.get("pick") or {}).get("data") or {}).get("grip"), "t_sim_s": out.get("t_sim_s"),
            "wall_s": time.perf_counter() - t0, "plan_s": PROF["plan_s"] - p0["plan_s"],
            "step_s": PROF["step_s"] - p0["step_s"], "steps": PROF["steps"] - p0["steps"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default="data/robot/a1/cube_right_1641")
    ap.add_argument("--item", default="obj_2")
    ap.add_argument("--max", type=int, default=40)
    ap.add_argument("--out", default="results/warp/grip_segments.pkl")
    a = ap.parse_args()
    _instrument()
    meas, joints = _load(Path(a.look))
    reh = rehearsal(meas, joints, a.item)
    print("rehearsal:", json.dumps(reh, default=str), flush=True)
    names = candidates(meas, joints, a.item)
    print(f"{len(names)} candidates: {names}", flush=True)
    segs, rows = [], []
    for g in names[:a.max]:
        seg, row = pinned(meas, joints, a.item, g)
        print(json.dumps(row, default=str), flush=True)
        rows.append(row)
        if seg is not None:
            segs.append(seg)  # (MjModel / MjData pickle)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"look": a.look, "item": a.item, "rehearsal": reh, "candidates": names, "rows": rows, "segments": segs}, f)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"look": a.look, "item": a.item, "rehearsal": reh, "candidates": names,
                                                            "rows": rows}, indent=1, default=str))


if __name__ == "__main__":
    main()
