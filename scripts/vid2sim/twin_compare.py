"""Rehearse a draft pick package vs the shape-only planner on demo 1's table, same items.

    python scripts/vid2sim/twin_compare.py configs/skill_drafts/pick_can_handmade_video.json --kind can --seeds 0-19
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def run_seed(args):
    seed, path, kind = args
    from roplay.sim.grasp_bench import demo_table
    from roplay.skills import load_skill
    from roplay.vid2sim.twin import demo_start, rehearse_with

    start = demo_start()
    meas = demo_table(seed, start)
    draft = load_skill(path)
    rows = []
    for it in meas.items:
        if it.kind != kind:
            continue
        row = {"seed": seed, "item": it.name, "x": round(it.x, 3), "y": round(it.y, 3)}
        for tag, lib in (("draft", {draft.skill_id: draft}), ("shape", None)):
            try:
                out = rehearse_with(meas, it.name, lib, start_joints=start)
                row[tag] = {"ok": bool(out.get("ok")), "why": str(out.get("why"))[:90], "grip": out.get("grip"),
                            "skill": out.get("skill")}
            except Exception as e:  # noqa: BLE001
                row[tag] = {"ok": False, "why": f"crash {type(e).__name__}: {e}"[:90]}
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("draft")
    ap.add_argument("--kind", default="can")
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-")
    seeds = range(int(lo), int(hi or lo) + 1)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(run_seed, [(s, a.draft, a.kind) for s in seeds]):
            for r in res:
                print(json.dumps(r), flush=True)
            rows += res
    n = len(rows)
    for tag in ("draft", "shape"):
        k = sum(r[tag]["ok"] for r in rows)
        print(f"{tag}: {k}/{n}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
