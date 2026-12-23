"""Labelled grips from the twin for the grip-success scorer (Track D).

    python scripts/learn/twin_grip_data.py --seeds 20-59 --tries 3 --jobs 6 --out twin_grips.jsonl

Demo-1 tables as in grasp_bench (real table + bin, 3-6 random items, real crouch, right arm). Each
item is rehearsed up to `--tries` times in a fresh twin; every try avoids the grip families the
earlier tries used, so one item yields several different grips with their outcomes. One JSON line
per try: item kind / dims / place, grip name, pick stage reached, outcome:
  held     the pick lifted it (pick receipt not failed)
  missed / slipped / no_reach   the grip ran and failed (close shut empty / lost at lift / grasp point not reached)
  touched  something else was hit
  no_plan  no grip planned (not a grip outcome: no label)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("ROPLAY_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))


def outcome(out) -> str:
    pick = out.get("pick") or {}
    if out.get("hits"):
        return "touched"
    if pick.get("status") == "failed":
        return {"plan": "no_plan", "grasp": "no_reach", "close": "missed", "lift": "slipped"}.get(pick.get("stage"), "failed_" + str(pick.get("stage")))
    return "held" if pick else "no_plan"


def run_seed(seed: int, tries: int):
    from roplay.motion.grip_log import grip_key
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.grasp_bench import demo_table
    from roplay.sim.rehearse import rehearse

    start = _snapshot_joints(SNAPSHOT)
    meas = demo_table(seed, start)
    rows = []
    for it in meas.items:
        avoid = []
        for k in range(tries):
            t0 = time.time()
            try:
                out = rehearse(meas, it.name, start_joints=start, arms=["right"], avoid=tuple(avoid))
                grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
                oc = outcome(out)
                stage = (out.get("pick") or {}).get("stage")
                gap = ((out.get("pick") or {}).get("data") or {}).get("gap_m")
            except Exception as e:  # noqa: BLE001
                grip, oc, stage, gap = None, f"crash:{type(e).__name__}", None, None
            rows.append({"seed": seed, "item": it.name, "kind": it.kind, "shape": it.shape, "dims": [round(d, 4) for d in it.dims],
                         "x": round(it.x, 3), "y": round(it.y, 3), "yaw": round(it.yaw, 3), "table_h": meas.table.height,
                         "near_x": meas.table.near_x, "try": k, "avoid": list(avoid), "grip": grip, "outcome": oc,
                         "stage": stage, "gap_m": gap, "pick_ok": bool(out.get("ok")) if oc != "crash" else False,
                         "wall_s": round(time.time() - t0, 1)})
            if not grip:
                break
            avoid.append(grip_key(grip))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="20-59")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    with ProcessPoolExecutor(a.jobs) as ex, open(a.out, "a") as fo:
        for rows in ex.map(run_seed, seeds, [a.tries] * len(seeds)):
            for r in rows:
                fo.write(json.dumps(r) + "\n")
            fo.flush()
            print(rows[0]["seed"] if rows else "-", [(r["item"], r["grip"], r["outcome"]) for r in rows], flush=True)


if __name__ == "__main__":
    main()
