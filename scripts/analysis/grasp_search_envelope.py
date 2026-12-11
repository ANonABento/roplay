"""Reach envelope: how far out a clean pick plan exists, hand-made grip families vs the grasp search. TWIN ONLY.

The item of a recorded look (default: the 12-08 red can, 16:00 look) is moved along x on a few lines of y, and the
pick planner (GrabPlanner.plan: grips, finger fit, ghost sweep, arm IK with collisions, the dry-run reach, the
straight lines, unseen space -- no physics) is asked for a plan from the look's start pose, with the item's own
pose spread (or --sigma). The farthest x with a plan, per line and mode, is the envelope. --bin also asks the
search for a drop over the bin (the legacy planner never checks it at pick time).

    .venv/bin/python scripts/analysis/grasp_search_envelope.py --out results/grasp_search/envelope
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def run(look: str, item: str, ys, xs, search: bool, arms, sigma, with_bin: bool):
    os.environ["ROPLAY_GRASP_SEARCH"] = "1" if search else "0"
    from roplay.motion.grasp_search import bin_spots_of
    from roplay.sim.keepout import KeepOut
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import load, pose_stds, to_scene

    meas0 = load(ROOT / "data" / "robot" / "a1" / look / "scene.yaml")
    sig = pose_stds(meas0).get(item) if sigma is None else sigma
    rows = []
    for y in ys:
        for x in xs:
            items = []
            for it in meas0.items:
                if it.name == item:
                    items.append(it.model_copy(update={"x": float(x), "y": float(y)}))
                elif np.hypot(it.x - x, it.y - y) > 0.12:  # (neighbours the moved item would stand in: left out)
                    items.append(it)
            meas = meas0.model_copy(update={"items": items})
            r = SimRobot(scene=to_scene(meas), start_joints=dict(meas.views[0].joints), sensor_noise=False)
            sk = SimSkills(r, stationary=True, allow_torso=False, arms=arms)
            sk.gp.keepout = KeepOut.from_meas(meas, r.m)
            if sk.gp.search is not None:
                sk.gp.search.bin_spots = bin_spots_of(r) if with_bin else None
            obj = next(o for o in sk.perceive("table") if o.object_id == item)
            yaw = None if obj.shape == "cylinder" else obj.pose[3]
            ex = obj.extents
            t = time.perf_counter()
            plan = sk.gp.plan(r.d.qpos.copy(), item, np.array(obj.pose[:3]), ex[2], min(ex[0], ex[1]), yaw,
                              r.base_pose(), r.venue, arm_q=sk._arm_q(), torso_now=sk._torso_q(),
                              footprint=None if yaw is None else ex[:2], kind=obj.label, pose_std=sig)
            row = {"search": search, "y": round(float(y), 3), "x": round(float(x), 3), "ok": bool(plan.ok),
                   "grip": plan.option.name if plan.ok else None, "plan_s": round(time.perf_counter() - t, 2),
                   "why": None if plan.ok else (plan.notes[-1] if plan.notes else "")[:200]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", default="can_1208_155643")
    ap.add_argument("--item", default="obj_8")
    ap.add_argument("--ys", type=float, nargs="+", default=[-0.25, -0.15, -0.05, 0.05])
    ap.add_argument("--xs", type=float, nargs="+", default=[round(v, 3) for v in np.arange(0.60, 0.951, 0.025)])
    ap.add_argument("--arms", nargs="+", default=["right"])
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--bin", action="store_true", help="the search also checks the drop over the bin")
    ap.add_argument("--modes", nargs="+", default=["off", "on"], choices=("off", "on"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in a.modes:
        rows += run(a.look, a.item, a.ys, a.xs, mode == "on", a.arms, a.sigma, a.bin)
        (out / "rows.json").write_text(json.dumps(rows, indent=1))
    env = {}
    for mode in a.modes:
        for y in a.ys:
            ok = [r["x"] for r in rows if r["search"] == (mode == "on") and r["y"] == round(y, 3) and r["ok"]]
            env[f"{mode} y={y:+.2f}"] = max(ok) if ok else None
    (out / "envelope.json").write_text(json.dumps(env, indent=1))
    print(json.dumps(env, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
