"""A3's twin test: pick-and-place on random tables (3-6 items), every item, with a reason per failure.

Each item runs the full rehearsal (`roplay.sim.rehearse`) in a fresh twin of its table: look ->
pick -> drop in the bin -> home, touching nothing but the item. The bar: >= 80 % of items.

    python -m roplay.sim.grasp_bench --seeds 0-9                 # demo 1: the real table + bin, random items
    python -m roplay.sim.grasp_bench --seeds 0-9 --tables random # anything goes (floor bins, far tables)

`demo` tables: the real table and bin (data/robot/a4/demo_table.yaml), 3-6 random items placed at
random in the robot's half of the table, the robot in its real crouch, right arm (as on the G2).
`random` tables (`random_tabletop`) move the table and put the bin anywhere, even on the floor
beside it: a robot that stands still with its torso fixed can't reach those, so they test the
planner's limits, not demo 1.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional


def reason(out: Dict) -> str:
    """One short bucket for why a run failed."""
    if out.get("ok"):
        return "ok"
    why = str(out.get("why", ""))
    pick = out.get("pick") or {}
    if out.get("hits"):
        return "touched " + ",".join(sorted({h.split("|")[1].split("_")[0] for h in out["hits"]}))
    if pick.get("status") == "failed":
        st = pick.get("stage")
        if st == "plan":
            return "plan: too wide" if "too wide" in pick.get("say", "") else "plan: no reachable grip"
        return {"grasp": "grasp point not reached", "close": "missed (shut empty)", "lift": "slipped at lift"}.get(st, f"pick {st}")
    if "drop" in why:
        return "drop failed"
    if "start pose" in why or out.get("home_ok") is False:
        return "couldn't get home"
    return re.sub(r"\s+", " ", why)[:60]


DEMO = Path(__file__).resolve().parents[2] / "data" / "robot" / "a4" / "demo_table.yaml"
WORK_X = (0.10, 0.40)  # m in from the table's near edge where demo items go
WORK_Y = (-0.30, 0.22)  # m (robot frame): right of centre is the arm's side; the bin is further right
GAP = 0.04  # m between items' footprints
ARM_GAP = 0.06  # m: items stay this far (sideways) from the parked arm's low parts (the operator would)


def _parked_arm_xy(base, start):
    """x / y of every robot arm / gripper part (box corners) below the table top + 30 cm at the start pose."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    from roplay.runtime.navigation.posture import _arm_geoms, _corners

    r = SimRobot(scene=to_scene(base.model_copy(update={"items": []})), start_joints=start, sensor_noise=False)
    # every arm / gripper part's bounding-box corners, not just the bodies' origins: a wrist link's
    # origin can sit 6 cm from an item its housing touches (seeds 3, 13 spawned items against the hand)
    pts = _corners(r.m, r.d, _arm_geoms(r.m))
    return [(float(p[0]), float(p[1])) for p in pts if p[2] < base.table.height + 0.30]


def demo_table(seed: int, start=None):
    """The real table and bin with 3-6 random items (kinds and sizes from random_tabletop) at random
    spots in the work area, not overlapping each other."""
    import numpy as np

    from roplay.sim.tabletop import load, random_tabletop

    base, kinds = load(DEMO), random_tabletop(seed)
    arm = _parked_arm_xy(base, start) if start is not None else []
    rng = np.random.default_rng(1000 + seed)
    r = lambda it: it.dims[0] if it.shape == "cylinder" else 0.5 * float(np.hypot(*it.dims[:2]))  # noqa: E731
    placed = []
    for it in kinds.items:
        for _ in range(200):
            x = base.table.near_x + rng.uniform(*WORK_X)
            y = rng.uniform(*WORK_Y)
            if all(np.hypot(x - p.x, y - p.y) > r(it) + r(p) + GAP for p in placed) and \
                    all(np.hypot(x - ax, y - ay) > r(it) + ARM_GAP for ax, ay in arm):
                placed.append(it.model_copy(update={"x": float(x), "y": float(y)}))
                break
    return base.model_copy(update={"items": placed})


def run_table(seed: int, arms: Optional[List[str]] = None, tables: str = "demo", torso: bool = False,
              prior: str = "") -> List[Dict]:
    from roplay.sim.rehearse import rehearse
    from roplay.sim.tabletop import random_tabletop

    start = None
    if tables == "demo":
        from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints

        start = _snapshot_joints(SNAPSHOT)
        meas, arms = demo_table(seed, start), arms or ["right"]
    else:
        meas = random_tabletop(seed)
    rows = []
    for it in meas.items:
        t0 = time.time()
        try:
            out = rehearse(meas, it.name, start_joints=start, arms=arms, torso=torso,
                           **({"prior": _prior(prior)} if prior else {}))
            r = reason(out)
            grip = ((out.get("pick") or {}).get("data") or {}).get("grip")
            grips = out.get("grips", [])
        except Exception as e:  # noqa: BLE001 -- a crash is a failure with its reason, the bench carries on
            r, grip, grips = f"crash: {type(e).__name__}: {e}"[:80], None, []
        rows.append({"grips": [dict(g, seed=seed, bench_result=r) for g in grips],
                     "seed": seed, "x": round(it.x, 3), "y": round(it.y, 3), "item": it.name, "kind": it.kind, "shape": it.shape,
                     "dims": [round(d, 3) for d in it.dims], "ok": r == "ok", "reason": r, "grip": grip,
                     "wall_s": round(time.time() - t0, 1)})
    return rows


_PRIORS: Dict[str, object] = {}


def _prior(path: str):
    """A grip prior (Track D's `roplay.learn.grip_prior.GripPrior`) loaded once per worker, or None."""
    if not path:
        return None
    if path not in _PRIORS:
        from roplay.learn.grip_prior import GripPrior

        _PRIORS[path] = GripPrior.load(path)
    return _PRIORS[path]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--arms", default="", help="e.g. right (default: right on demo tables, both on random)")
    ap.add_argument("--tables", default="demo", choices=("demo", "random"))
    ap.add_argument("--torso", action="store_true", help="let the torso lean / change its crouch per item")
    ap.add_argument("--prior", default="", help="rank grips by a grip prior JSON (roplay.learn.grip_prior), e.g. "
                                                "roplay/learn/data/grip_prior_g2.json")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--grip-log", default="", help="append every grip tried (grip_log records + the bench's verdict) as JSONL")
    a = ap.parse_args(argv)
    lo, _, hi = a.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    arms = [x for x in a.arms.split(",") if x] or None
    rows: List[Dict] = []
    with ProcessPoolExecutor(a.jobs) as ex:
        for res in ex.map(run_table, seeds, [arms] * len(seeds), [a.tables] * len(seeds), [a.torso] * len(seeds),
                           [a.prior] * len(seeds)):
            for r in res:
                print(f"seed {r['seed']:2d} {r['item']:16s} ({r['x']:.2f},{r['y']:+.2f}) {'PASS' if r['ok'] else 'FAIL'}  {r['reason']}"
                      f"{'  [' + r['grip'] + ']' if r['grip'] else ''}", flush=True)
            rows += res
    n_ok = sum(r["ok"] for r in rows)
    print(f"\nA3 twin ({a.tables} tables{', torso free' if a.torso else ''}): {n_ok}/{len(rows)} items ({100 * n_ok / max(1, len(rows)):.0f} %), bar 80 %")
    per_kind = Counter((r["kind"], r["ok"]) for r in rows)
    for k in sorted({r["kind"] for r in rows}):
        print(f"  {k:14s} {per_kind[(k, True)]}/{per_kind[(k, True)] + per_kind[(k, False)]}")
    print("failures:", dict(Counter(r["reason"] for r in rows if not r["ok"]).most_common()))
    if a.grip_log:
        Path(a.grip_log).parent.mkdir(parents=True, exist_ok=True)
        with open(a.grip_log, "a") as f:
            for r in rows:
                for g in r["grips"]:
                    f.write(json.dumps(g, default=str) + "\n")
    for r in rows:
        r.pop("grips", None)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0 if n_ok >= 0.8 * len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
