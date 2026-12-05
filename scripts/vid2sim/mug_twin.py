"""The mug (a YCB mesh with its handle) in the twin: the video draft vs the shape-only planner.

Each case: demo 1's table with the mug at one spot and one turn of its handle; look -> pick -> drop in
the bin -> home, touching nothing else. Also reports where the fingers closed relative to the
handle (the angle between the gripper's closing line and the handle direction, 0 = across the
handle, 90 = square to it) and whether a finger touched the handle part of the mug.

    python scripts/vid2sim/mug_twin.py configs/skill_drafts/dexycb/pick_mug_video_perception.json
"""

import argparse
import itertools
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPOTS = [(0.60, -0.14), (0.66, -0.05), (0.70, -0.20)]
YAWS_DEG = [0, 45, 90, 135, 180, -45, -90, -135]


def run(args):
    path, x, y, yaw_deg, mode = args
    from roplay.skills import load_skill
    from roplay.vid2sim.twin import demo_start, mesh_table, rehearse_with

    lib = None
    if mode == "draft":
        s = load_skill(path)
        lib = {s.skill_id: s}
    yaw = math.radians(yaw_deg)
    out = rehearse_with(mesh_table("ycb_mug", "mug", x=x, y=y, yaw=yaw), "mug_0", lib, start_joints=demo_start())
    row = {"x": x, "y": y, "yaw_deg": yaw_deg, "mode": mode, "ok": bool(out.get("ok")),
           "why": str(out.get("why"))[:90], "grip": out.get("grip"), "skill": out.get("skill")}
    # the gripper's closing line right after the pick vs the handle (in the mug's own frame)
    ap = out.get("after_pick") or {}
    if ap.get("fingers") and (out.get("pick") or {}).get("status") == "done":
        f = np.subtract(*ap["fingers"])
        Rm = np.asarray(ap["item_xmat"]).reshape(3, 3)
        fl = Rm.T @ f
        row["close_vs_handle_deg"] = round(math.degrees(math.acos(min(1.0, abs(fl[0]) / (np.linalg.norm(fl[:2]) + 1e-9)))), 1)
        mid = Rm.T @ (np.mean(ap["fingers"], axis=0) - np.asarray(ap["item_pos"]))
        row["fingers_mid_obj"] = mid.round(3).tolist()  # item frame, from the bounding box centre (handle at +x)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    jobs = [(a.draft, x, y, yd, m) for (x, y), yd, m in itertools.product(SPOTS, YAWS_DEG, ("draft", "shape"))]
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(run, jobs))
    for r in rows:
        print(json.dumps(r))
    for m in ("draft", "shape"):
        rs = [r for r in rows if r["mode"] == m]
        print(f"{m}: {sum(r['ok'] for r in rs)}/{len(rs)}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
