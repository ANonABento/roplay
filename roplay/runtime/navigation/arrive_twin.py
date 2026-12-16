"""Arriving near furniture in the twin (nav4 step `arrive`): a MuJoCo room with one piece of furniture of random size
and tilt, the fake vendor sensing it (ray-cast LiDAR) with the vendor planner's goal margin ("No valid path" inside
arrive.VENDOR_GOAL_CLEAR, as on the robot 12-15), `real_nav.go_to` on top. The robot's whole code path: vendor_nav ->
real_nav (normal_navi to the stand-off, our plain-mode final approach, the LiDAR dock) -> graded on the truth.

Families (each trial picks one; the bar is the user's 12-15: within 3 cm / 2 deg of the true stand spot 9/10, no
contact):
- `counter`: a solid counter (a face in the LiDAR band), its place from the eyes (`PlaceMap.add_table` on a box with
  the eyes' error: N5_SPOT_SIGMA / N5_YAW_SIGMA), one of its four spots. The dock fits the face.
- `table`: a table on legs (no face in the band: the dock can't fit it), the place taught by pose at a spot near its
  edge (the step pad, as the 12-15 places), its stand-off worked out from the LiDAR when taught.
- `nopath`: as `table`, but taught without a stand-off (the 12-15 `home`): the vendor refuses, the stand-off comes
  from the LiDAR on the way. The furniture may be ahead of, beside or behind the spot.
- `replay`: the 12-15 case itself: home at the origin facing +x, a table edge 0.57 m from it.
`--mode direct` runs today's go_to (normal_navi to the place itself) for the before numbers.

    python -m roplay.runtime.navigation.arrive_twin --trials 10 --out results/nav_twin/arrive.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from roplay.runtime.navigation.arrive import (ARRIVE_ENV, ARRIVE_FINE_POS, ARRIVE_FINE_YAW, STANDOFF_CLEAR,
                                              STANDOFF_MAX_BACK)
from roplay.runtime.navigation.places import EDGE, SPOTS, STANDOFF, PlaceMap, TableBox, table_spots, wrap

SPEEDUP = 4.0  # sim seconds per wall second (explore_twin.SPEEDUP: the LiDAR casts keep up)
ROOM = (-3.5, 3.5, -3.5, 3.5)  # m, the room's interior (x0, x1, y0, y1)
DEPTH = (0.5, 1.0)  # m, the furniture's depth range (a side table .. a dining table)
LENGTH = (0.8, 2.0)  # m, its length range
TILT = math.radians(30)  # rad: its yaw is uniform in +-TILT (the map axes mean nothing to furniture)
OFFSET = 0.5  # m: its centre within +-OFFSET of the room's middle (>= 1.5 m of floor round it to every wall)
COUNTER_H, TABLE_H, TOP_T = 0.90, 0.75, 0.03  # m: a counter's height, a table's top height and thickness
LEG_R = 0.03  # m, a table leg's half size (house_twin._legs)
N5_SPOT_SIGMA = 0.02  # m, 1 sigma of the eyes' table centre (N5 twin 12-13: spots 0-3 cm off)
N5_YAW_SIGMA = math.radians(1.0)  # rad, same
TAUGHT_GAP = (0.46, 0.60)  # m from the edge a taught spot stands at (the booths' 0.46 .. the 12-15 home's 0.57)
START_MIN = 1.2  # m: a start this far from the furniture at least
START_LINE_CLEAR = 0.55  # m: the straight way from the start to the stand-off keeps this clear (the fake drives straight
#                          lines: the vendor's planner goes round things, the fake's doesn't)
REPLAY_EDGE = 0.57  # m, home -> the table edge on the robot (12-15)
CONTACT_DT = 0.05  # s of sim time between contact checks (explore_twin.CONTACT_DT)
TEACH_SETTLE_S = 0.3  # s after setting the base down before the LiDAR is read (3 sweeps)
PUT_SETTLE_S = 1.2  # s after setting the base down at the start: the pose history's speed windows (real_nav
#                     SPEED_FIT_S 1.0 s + a poll) must not span the jump, or the drive reads it as overspeed
FAMILIES = ("counter", "table", "nopath")


def _furniture(kind: str, cx: float, cy: float, yaw: float, depth: float, length: float):
    from roplay.runtime.navigation.house_twin import Solid

    if kind == "counter":
        return [Solid("counter", cx, cy, depth / 2, length / 2, 0.0, COUNTER_H, yaw, label="counter")]
    S = [Solid("table_top", cx, cy, depth / 2, length / 2, TABLE_H - TOP_T, TABLE_H, yaw, label="table", group="table")]
    c, s = math.cos(yaw), math.sin(yaw)
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        u, v = sx * (depth / 2 - 2 * LEG_R), sy * (length / 2 - 2 * LEG_R)
        S.append(Solid(f"table_leg{i}", cx + c * u - s * v, cy + s * u + c * v, LEG_R, LEG_R, 0.0, TABLE_H - TOP_T, yaw,
                       label="table", group="table"))
    return S


def _house(furn):
    from roplay.runtime.navigation.house_twin import WALL_H, WALL_RGBA, WALL_T, House, Solid

    x0, x1, y0, y1 = ROOM
    t = WALL_T
    walls = [Solid("wall_s", (x0 + x1) / 2, y0 - t / 2, (x1 - x0) / 2 + t, t / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
             Solid("wall_n", (x0 + x1) / 2, y1 + t / 2, (x1 - x0) / 2 + t, t / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
             Solid("wall_w", x0 - t / 2, (y0 + y1) / 2, t / 2, (y1 - y0) / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA),
             Solid("wall_e", x1 + t / 2, (y0 + y1) / 2, t / 2, (y1 - y0) / 2, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA)]
    return House([ROOM], walls + furn, [], (0.0, 0.0, 0.0), {})


def _start(rng, house, goal, tries: int = 400, end_skip: float = 0.0):
    """A start pose on open floor with a clear straight way to `goal` (map = world here), its last `end_skip` m
    excepted (a goal inside the furniture's margin: the vendor refuses there, as it should)."""
    x0, x1, y0, y1 = ROOM
    for _ in range(tries):
        x, y = rng.uniform(x0 + 0.6, x1 - 0.6), rng.uniform(y0 + 0.6, y1 - 0.6)
        if house.clearance(np.array([x]), np.array([y]))[0] < START_MIN:
            continue
        d = math.hypot(goal[0] - x, goal[1] - y)
        if d <= end_skip + START_MIN / 2:
            continue
        f = np.linspace(0.0, 1.0 - end_skip / d, 40)
        lx, ly = x + f * (goal[0] - x), y + f * (goal[1] - y)
        if house.clearance(lx, ly).min() < START_LINE_CLEAR:
            continue
        return (x, y, rng.uniform(-math.pi, math.pi))
    return None


def trial(seed: int, family: str, mode: str, speedup: float = SPEEDUP, log=lambda s: None) -> Dict:
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver
    from roplay.runtime.navigation.house_twin import HouseSim

    rng = np.random.default_rng(seed)
    out: Dict = {"seed": seed, "family": family, "mode": mode}
    if family == "replay":  # home at the origin facing +x; a table whose edge is REPLAY_EDGE ahead of it
        depth, length, yaw = 0.8, 1.2, 0.0
        cx, cy = REPLAY_EDGE + depth / 2, 0.0
        kind = "table"
    else:
        depth, length = rng.uniform(*DEPTH), rng.uniform(*LENGTH)
        yaw = rng.uniform(-TILT, TILT)
        cx, cy = rng.uniform(-OFFSET, OFFSET), rng.uniform(-OFFSET, OFFSET)
        kind = "counter" if family == "counter" else "table"
    truth = TableBox(cx, cy, yaw, depth, length)
    house = _house(_furniture(kind, cx, cy, yaw, depth, length))
    sim = HouseSim(house, seed=seed)
    w = FakeWorld(speedup=speedup, seed=seed)  # (the map frame = the world: start (0, 0, 0))
    w.scene = sim
    w.start()
    d, _, gate = fake_driver(w, supervised=True, log=log)
    pm = PlaceMap("twin")
    spot = rng.choice(SPOTS)
    if family == "counter":
        belief = TableBox(cx + rng.normal(0, N5_SPOT_SIGMA), cy + rng.normal(0, N5_SPOT_SIGMA),
                          yaw + rng.normal(0, N5_YAW_SIGMA), depth, length)
        places = {p.anchor["spot"]: p for p in pm.add_table("counter", belief)}
        place = places[spot]
        true_spot = table_spots(truth)[spot]
    elif family == "replay":
        true_spot = (0.0, 0.0, 0.0)
        place = pm.teach("home", true_spot)
        spot = "home"
    else:
        gap = rng.uniform(*TAUGHT_GAP)
        sp = table_spots(truth, gap)[spot]
        if family == "nopath":  # the furniture ahead, beside or behind the taught heading
            sp = (sp[0], sp[1], wrap(sp[2] + rng.choice([0.0, math.pi / 2, -math.pi / 2, math.pi])))
        true_spot = sp
        so = None
        if family == "table":  # taught at the spot: the LiDAR there gives its stand-off
            w.put(sp)
            w.wait(threading.Event(), TEACH_SETTLE_S)
            so = d.standoff_for(sp)
        place = pm.teach("spot", sp, standoff=so)
        out["gap_m"] = round(gap, 3)
    target = place.standoff or place.pose
    skip = STANDOFF_MAX_BACK if place.standoff is None and family != "counter" else 0.0
    start = (-2.0, 0.6, 0.3) if family == "replay" else _start(rng, house, target, end_skip=skip)
    if start is None:
        d.close(), w.close(), sim.close()
        return {**out, "skipped": "no start with a clear straight way"}
    w.put(start)
    w.wait(threading.Event(), PUT_SETTLE_S)
    clear_min, contacts, stop = [math.inf], [0], threading.Event()

    def watch_contacts():
        last = -1.0
        while not stop.is_set():
            t = w.clock()
            if t - last >= CONTACT_DT:
                last = t
                c = house.footprint_clearance(w.true)
                clear_min[0] = min(clear_min[0], c)
                contacts[0] += c <= 0
            time.sleep(CONTACT_DT / speedup / 2)
    th = threading.Thread(target=watch_contacts, daemon=True)
    th.start()
    os.environ[ARRIVE_ENV] = mode
    t_wall = time.perf_counter()
    try:
        r = d.go_to(place.pose, threading.Event(), place=place)
    finally:
        stop.set()
        th.join(1.0)
    true = w.true
    off_m = math.dist(true[:2], true_spot[:2])
    off_deg = math.degrees(abs(wrap(true[2] - true_spot[2])))
    ok = r.status == "done" and off_m <= ARRIVE_FINE_POS and math.radians(off_deg) <= ARRIVE_FINE_YAW
    out.update(kind=kind, spot=str(spot), table={"depth": round(depth, 2), "length": round(length, 2),
                                                  "yaw_deg": round(math.degrees(yaw), 1)},
               status=r.status, why=r.why, off_true_m=round(off_m, 4), off_true_deg=round(off_deg, 2),
               standoff_m=None if place.standoff is None else round(math.dist(place.standoff[:2], place.pose[:2]), 3),
               contacts=int(contacts[0]), min_clearance_m=round(clear_min[0], 3), sim_s=round(r.t, 1),
               wall_s=round(time.perf_counter() - t_wall, 1), events=[e for e in r.events if "dock" in e or "no path" in e
                                                                       or "refused" in e][:6],
               pass_=bool(ok and contacts[0] == 0))
    d.close(), w.close(), sim.close()
    return out


def summary(runs: List[Dict]) -> Dict:
    by: Dict[str, Dict] = {}
    for r in runs:
        if "skipped" in r:
            continue
        b = by.setdefault(f"{r['mode']}/{r['family']}", {"n": 0, "pass": 0, "contacts": 0, "off_cm": [], "off_deg": [],
                                                         "status": {}})
        b["n"] += 1
        b["pass"] += r["pass_"]
        b["contacts"] += r["contacts"] > 0
        b["status"][r["status"]] = b["status"].get(r["status"], 0) + 1
        if r["status"] == "done":
            b["off_cm"].append(r["off_true_m"] * 100)
            b["off_deg"].append(r["off_true_deg"])
    for b in by.values():
        for k in ("off_cm", "off_deg"):
            v = b.pop(k)
            b[k] = {"p50": round(float(np.median(v)), 2), "max": round(float(np.max(v)), 2)} if v else None
    return by


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10, help="per family")
    ap.add_argument("--families", default=",".join(FAMILIES) + ",replay")
    ap.add_argument("--modes", default="standoff,direct")
    ap.add_argument("--speedup", type=float, default=SPEEDUP)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    runs = []
    for mode in a.modes.split(","):
        for fam in a.families.split(","):
            n = 1 if fam == "replay" else a.trials
            for k in range(n):
                r = trial(1000 * FAMILIES.index(fam) + k if fam in FAMILIES else k, fam, mode, a.speedup)
                print(json.dumps({x: r.get(x) for x in ("mode", "family", "seed", "status", "off_true_m", "off_true_deg",
                                                        "contacts", "min_clearance_m", "standoff_m", "why", "skipped")}),
                      flush=True)
                runs.append(r)
    s = summary(runs)
    print(json.dumps(s, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"bar": {"pos_m": ARRIVE_FINE_POS, "yaw_deg": math.degrees(ARRIVE_FINE_YAW),
                                                   "standoff_clear_m": STANDOFF_CLEAR, "stand_m": STANDOFF},
                                           "summary": s, "runs": runs}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
