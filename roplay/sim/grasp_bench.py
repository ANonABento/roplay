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
import math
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


PARKED_BAND = 0.30  # m above the table top: arm parts lower than this are in an item's way at the start pose


def _parked_arm_xy(base, start, band: float = PARKED_BAND):
    """x / y of every robot arm / gripper part (box corners) below the table top + `band` at the start pose."""
    from roplay.sim.robot import SimRobot
    from roplay.sim.tabletop import to_scene

    from roplay.runtime.navigation.posture import _arm_geoms, _corners

    r = SimRobot(scene=to_scene(base.model_copy(update={"items": []})), start_joints=start, sensor_noise=False)
    # every arm / gripper part's bounding-box corners, not just the bodies' origins: a wrist link's
    # origin can sit 6 cm from an item its housing touches (seeds 3, 13 spawned items against the hand)
    pts = _corners(r.m, r.d, _arm_geoms(r.m))
    return [(float(p[0]), float(p[1])) for p in pts if p[2] < base.table.height + band]


def demo_table(seed: int, start=None):
    """The real table and bin with 3-6 random items (kinds and sizes from random_tabletop) at random
    spots in the work area, not overlapping each other. Always drawn from the twin's own kinds: a seed's demo table
    is the same table in every job, also while a job has measured kinds in KINDS."""
    import numpy as np

    from roplay.sim.tabletop import builtin_kinds, load, random_tabletop

    base, kinds = load(DEMO), random_tabletop(seed, kinds=builtin_kinds())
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


# --- the "stationary" table: the demo recipe, varied ------------------------------------------------------------
# What a robot that stands still can be asked: the real crouch, the real table's size and the real bin, with the table
# where the twin's coverage ranges put it (configs/twin_coverage.yaml through roplay.sim.coverage.draw_stance: the
# near edge 0.35-0.70 m ahead, turned up to 15 deg, the real heights, off to the side) and the items and the bin
# where they are on the demo table IN THE ROBOT'S FRAME: a person sets the work up in front of the robot, wherever
# the table's edge happens to be. Unlike random_tabletop: never a bin on the floor or beside the parked hand, never an
# item under the parked arm (docs/research/skill_factory_runner.md, "Reach refusals": 22 of 30 random tables had one).
STATIONARY_STREAM = 2608_1209  # this generator's own random stream per seed (demo_table's is 1000 + seed)
STANCE_TRIES = 50  # stances drawn until one holds the bin and some work area on the table (else: no such table)
ITEM_TRIES = 300  # spots tried per table (random_tabletop's stance layout tries as many)
N_ITEMS = (3, 6)  # items per table: random_tabletop's and demo_table's own
SIZE_JITTER = (0.92, 1.08)  # each item's size against its kind's nominal: random_tabletop's own spread
BOX_TURN = 0.6  # rad either way a box item is turned on the table: random_tabletop's own
# rad either way an item is turned, by shape (a cylinder is not turned). A mesh item has no symmetry to rely on (a
# mug's handle may point anywhere), so every turn is drawn
ITEM_TURN = {"box": BOX_TURN, "mesh": math.pi}
FAR_MARGIN = 0.05  # m an item's centre keeps from the table's far and side edges (random_tabletop: depth - 0.05)
WORK_SPAN_MIN = 0.10  # m of work area (along x) a stance must leave on the table, or it is drawn again: room for
#                       one item row; less is a table the robot was not stood at to work


def _to_rect(x: float, y: float, cx: float, cy: float, yaw: float, half) -> float:
    """Distance (m) from point (x, y) to a rectangle of half sizes `half` centred (cx, cy), turned by yaw; 0 inside."""
    import math

    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = x - cx, y - cy
    u, v = c * dx + s * dy, -s * dx + c * dy
    return math.hypot(max(abs(u) - half[0], 0.0), max(abs(v) - half[1], 0.0))


def stationary_table(seed: int, start=None, kinds: Optional[List[str]] = None):
    """A table for a skill that stands still (see above): the demo table's size and bin at a stance drawn over the
    twin's coverage ranges, 3-6 items of `kinds` (default: every twin kind) at random in the demo work area, as the
    robot sees it, that lies on the table: one of each kind first, in a shuffled order (so a task's every kind is
    on its tables when it fits), then more at random. Items keep GAP from each other and from the bin, ARM_GAP from the parked
    arm (`start`: the robot's joints, e.g. the real crouch), ITEM_U's near-edge margin and FAR_MARGIN from the other
    edges; the bin stands on the table, ARM_GAP clear of the parked arm. Deterministic per (seed, kinds)."""
    import numpy as np

    from roplay.sim.coverage import draw_stance
    from roplay.sim.tabletop import COLORS, ITEM_U, KINDS, ItemMeas, _radius, load

    demo = load(DEMO)
    rng = np.random.default_rng([seed, STATIONARY_STREAM])
    work_x = (demo.table.near_x + WORK_X[0], demo.table.near_x + WORK_X[1])  # the demo work area, robot frame
    half_bin = (demo.bin.size[0] / 2, demo.bin.size[1] / 2)
    base = arm = None
    for _ in range(STANCE_TRIES):
        st = draw_stance(rng)
        t = demo.table.model_copy(update=st.table_kw())
        b = demo.bin.model_copy(update={"z": t.height, "yaw": t.yaw})
        c, s = np.cos(t.yaw), np.sin(t.yaw)
        corners = [(b.x + c * u - s * v, b.y + s * u + c * v) for u in (-half_bin[0], half_bin[0])
                   for v in (-half_bin[1], half_bin[1])]
        near = t.near_x + ITEM_U[0]  # (square-on; a turned table's edge is checked per spot below)
        if not all(t.contains(x, y) for x, y in corners) or work_x[1] - max(work_x[0], near) < WORK_SPAN_MIN:
            continue
        cand = demo.model_copy(update={"table": t, "bin": b, "items": []})
        # the arm parts at the bin's own height (up to ARM_GAP over its rim) must be ARM_GAP beside it; parts
        # higher up may reach over it, as the real crouch does over the real bin
        low = _parked_arm_xy(cand, start, band=b.size[2] + ARM_GAP) if start is not None else []
        if all(_to_rect(ax, ay, b.x, b.y, t.yaw, half_bin) > ARM_GAP for ax, ay in low):
            base, arm = cand, (_parked_arm_xy(cand, start) if start is not None else [])
            break
    if base is None:
        raise RuntimeError(f"stationary_table({seed}): no stance in {STANCE_TRIES} draws holds the bin on the table")
    t, b = base.table, base.bin
    kinds = list(kinds) if kinds else list(KINDS)
    want = int(rng.integers(N_ITEMS[0], N_ITEMS[1] + 1))
    placed: List = []
    counts: Dict[str, int] = {}
    first = [kinds[int(k)] for k in rng.permutation(len(kinds))]  # one of each kind before any second one
    tried: Dict[str, int] = {}
    share = ITEM_TRIES // (2 * len(kinds))  # spots a kind gets to be placed once; one that never fits is passed over
    for _ in range(ITEM_TRIES):
        if len(placed) >= want:
            break
        missing = [k for k in first if k not in counts and tried.get(k, 0) < share]
        kind = missing[0] if missing else kinds[int(rng.integers(len(kinds)))]
        tried[kind] = tried.get(kind, 0) + 1
        shape, dims, _ = KINDS[kind]
        dims = [float(d * rng.uniform(*SIZE_JITTER)) for d in dims]
        x, y = float(rng.uniform(*work_x)), float(rng.uniform(*WORK_Y))
        it = ItemMeas(name="_", kind=kind, shape=shape, dims=dims, x=x, y=y)
        r = _radius(it)
        u, _v = t.to_table(x, y)  # (u from the table's centre along its depth)
        if u + t.depth / 2 < ITEM_U[0] or not t.contains(x, y, margin=-FAR_MARGIN):
            continue
        if _to_rect(x, y, b.x, b.y, t.yaw, half_bin) < r + GAP:
            continue
        if any(np.hypot(x - p.x, y - p.y) < r + _radius(p) + GAP for p in placed):
            continue
        if any(np.hypot(x - ax, y - ay) < r + ARM_GAP for ax, ay in arm):
            continue
        n = counts[kind] = counts.get(kind, 0) + 1
        placed.append(it.model_copy(update={
            "name": f"{kind.replace(' ', '_')}_{n - 1}", "rgba": COLORS[int(rng.integers(len(COLORS)))],
            "yaw": float(rng.uniform(-ITEM_TURN[shape], ITEM_TURN[shape])) if shape in ITEM_TURN else 0.0}))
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
