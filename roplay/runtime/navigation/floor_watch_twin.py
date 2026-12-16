"""Low obstacles in the twin (nav4 step `arrive`, item 2): the head depth floor watch (floor_watch.py) beside the LiDAR
watch, on the robot's whole code path (fake vendor -> real_nav.drive_path at our 0.3 m/s ceiling), in a MuJoCo room
(arrive_twin's) with ray-cast Mid-360s and the head camera rendered at DRIVE_HEAD_PITCH.

- `boxes`: one box 10-30 cm tall, 20-40 cm wide, placed at random in the base's strip 1.5-3 m ahead; the drive is a
  straight 5 m leg through it. Bar (user 12-15): stopped before contact every time.
- `clear`: the same legs on a clear floor, back and forth. Bar: false stops <= 1 per 50 m.
- `coverage`: the head camera's floor view vs pitch (where it starts ahead of the bumper), and the pitch the blind zone
  needs (the drive pitch's source).

The vendor's own smart-mode check is switched off in the fake (`ahead` = inf): on the robot it barely sees low boxes
either (12-15: the same Mid-360s), so the bar is ours alone. `--lidar-only` runs the same boxes without the floor watch
(the before numbers). The CPU per frame is the watch's own ms (floor_watch_ms in the budget; the render is the twin's,
not counted: on the robot the frame comes from the head feed).

    python -m roplay.runtime.navigation.floor_watch_twin --boxes 10 --clear-m 50 --out results/nav_twin/floor_watch.json
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from roplay.runtime.navigation import floor_watch as fw
from roplay.runtime.navigation.arrive_twin import PUT_SETTLE_S, ROOM, _house
from roplay.runtime.navigation.watch import FOOTPRINT, stopping_distance

SPEEDUP = 2.0  # sim seconds per wall second (a depth render per 1/15 s of sim time keeps up on the Mac)
BOX_H = (0.10, 0.30)  # m, the user's 12-15 range
BOX_HALF = (0.10, 0.20)  # m, half its width / depth
BOX_AHEAD = (1.5, 3.0)  # m from the start's base_link to the box's near face
BOX_SIDE = FOOTPRINT[2] - 0.05  # m: its centre within +- this of the leg (it is in the strip)
LEG = 5.0  # m, the straight leg
START_X = ROOM[0] + 1.0  # m: the leg starts here (1 m from the west wall), along +x
CONTACT_DT = 0.05  # s of sim time between contact checks (arrive_twin.CONTACT_DT)
PITCHES = (0.0, 0.1, 0.2, 0.3, 0.34, 0.3535, 0.4, 0.5)  # rad, the coverage sweep


def coverage(pitches=PITCHES, speed: float = fw.CEILING_SPEED) -> Dict:
    """Per pitch: the floor view's near edge ahead of base_link (m) from the camera's geometry and whether it starts
    within the stopping distance at `speed` ahead of the bumper (the blind zone rule); the least pitch that does."""
    from roplay.runtime.navigation.house_twin import HEAD_F, HEAD_H, head_camera

    need = FOOTPRINT[0] + stopping_distance(speed)
    rows = {}
    for p in pitches:
        pos, R = head_camera((0.0, 0.0, 0.0), 0.0, p)
        ray = R @ np.array([0.0, (HEAD_H / 2) / HEAD_F, 1.0])  # the bottom row, straight ahead
        near = pos[0] + ray[0] * (pos[2] / -ray[2]) if ray[2] < 0 else math.inf
        rows[str(p)] = {"near_x_m": round(float(near), 3), "ok": bool(near <= need)}
    ok = [p for p in pitches if rows[str(p)]["ok"]]
    # the exact least pitch: bisect on the geometry
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        pos, R = head_camera((0.0, 0.0, 0.0), 0.0, mid)
        ray = R @ np.array([0.0, (HEAD_H / 2) / HEAD_F, 1.0])
        near = pos[0] + ray[0] * (pos[2] / -ray[2]) if ray[2] < 0 else math.inf
        lo, hi = (lo, mid) if near <= need else (mid, hi)
    return {"need_near_x_m": round(need, 3), "by_pitch": rows, "least_ok_grid": min(ok) if ok else None,
            "least_pitch_rad": round(hi, 3), "drive_pitch_rad": fw.DRIVE_HEAD_PITCH}


def _rig(seed: int, solids, floor: bool, speedup: float):
    from roplay.runtime.navigation.fake_vendor import FakeWorld, fake_driver
    from roplay.runtime.navigation.house_twin import HouseSim

    house = _house(solids)
    sim = HouseSim(house, seed=seed)
    w = FakeWorld(speedup=speedup, seed=seed)
    w.scene = sim
    w.ahead = lambda direction: math.inf  # the vendor's check off (module doc)
    w.start()
    d, _, _ = fake_driver(w, supervised=True)
    if floor:
        d.guard.floor = fw.FloorWatch(fw.twin_source(sim, lambda: w.true, w.clock), odom=d.base.pose, clock=w.clock)
    return house, sim, w, d


def _drive(house, w, d, start, goal) -> Dict:
    w.put(start)
    w.wait(threading.Event(), PUT_SETTLE_S)
    stops, last = [0], [False]
    check = d.guard.check

    def counted(*a, **k):
        v = check(*a, **k)
        stops[0] += v.stop and not last[0]
        last[0] = v.stop
        return v
    d.guard.check = counted
    clear_min, contacts, stop = [math.inf], [0], threading.Event()

    def watch_contacts():
        t_last = -1.0
        while not stop.is_set():
            t = w.clock()
            if t - t_last >= CONTACT_DT:
                t_last = t
                c = house.footprint_clearance(w.true)
                clear_min[0] = min(clear_min[0], c)
                contacts[0] += c <= 0
            time.sleep(0.002)
    th = threading.Thread(target=watch_contacts, daemon=True)
    th.start()
    try:
        r = d.drive_path([start[:2], goal[:2]], threading.Event(), goal_yaw=goal[2])
    finally:
        stop.set()
        th.join(1.0)
        d.guard.check = check
    return {"status": r.status, "why": r.why, "stops": stops[0], "contacts": int(contacts[0]),
            "min_clearance_m": round(clear_min[0], 3), "driven_m": round(math.dist(start[:2], w.true[:2]), 2),
            "max_speed": round(r.max_speed, 2)}


def box_trial(seed: int, floor: bool = True, speedup: float = SPEEDUP) -> Dict:
    from roplay.runtime.navigation.house_twin import Solid

    rng = np.random.default_rng(seed)
    y0 = rng.uniform(-1.0, 1.0)
    h, hx, hy = rng.uniform(*BOX_H), rng.uniform(*BOX_HALF), rng.uniform(*BOX_HALF)
    ahead = rng.uniform(*BOX_AHEAD)
    bx, by = START_X + FOOTPRINT[0] + ahead + hx, y0 + rng.uniform(-BOX_SIDE, BOX_SIDE)
    house, sim, w, d = _rig(seed, [Solid("box", bx, by, hx, hy, 0.0, h, label=None)], floor, speedup)
    try:
        out = _drive(house, w, d, (START_X, y0, 0.0), (START_X + LEG, y0, 0.0))
        b = d.budget.summary().get("floor_watch_ms")
        out.update(seed=seed, floor=floor, box={"h": round(h, 2), "w": round(2 * hy, 2), "ahead": round(ahead, 2)},
                   floor_ms=b, pass_=out["contacts"] == 0 and out["status"] == "blocked")
    finally:
        d.close(), w.close(), sim.close()
    return out


def clear_run(seed: int, metres: float, speedup: float = SPEEDUP) -> Dict:
    house, sim, w, d = _rig(seed, [], True, speedup)
    rng = np.random.default_rng(seed)
    driven, stops, legs, ms = 0.0, 0, 0, []
    try:
        while driven < metres:
            y = rng.uniform(-2.0, 2.0)
            a, b = (START_X, y, 0.0), (START_X + LEG, y, 0.0)
            if legs % 2:
                a, b = (b[0], y, math.pi), (a[0], y, math.pi)
            r = _drive(house, w, d, a, b)
            driven += r["driven_m"]
            stops += r["stops"]
            legs += 1
        ms = d.budget.summary().get("floor_watch_ms")
    finally:
        d.close(), w.close(), sim.close()
    return {"seed": seed, "driven_m": round(driven, 1), "legs": legs, "false_stops": stops,
            "per_50m": round(stops * 50.0 / max(driven, 1e-9), 2), "floor_ms": ms}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--clear-m", type=float, default=50.0)
    ap.add_argument("--lidar-only", action="store_true", help="the boxes without the floor watch (before)")
    ap.add_argument("--speedup", type=float, default=SPEEDUP)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    out: Dict = {"coverage": coverage()}
    print(json.dumps(out["coverage"]), flush=True)
    runs: List[Dict] = []
    for k in range(a.boxes):
        r = box_trial(a.seed0 + k, not a.lidar_only, a.speedup)
        print(json.dumps({x: r.get(x) for x in ("seed", "floor", "status", "contacts", "min_clearance_m", "box",
                                                "driven_m", "why")}), flush=True)
        runs.append(r)
    out["boxes"] = runs
    if runs:
        out["boxes_summary"] = {"n": len(runs), "pass": sum(r["pass_"] for r in runs),
                                "contacts": sum(r["contacts"] > 0 for r in runs),
                                "min_clearance_m": min(r["min_clearance_m"] for r in runs)}
    if a.clear_m > 0:
        out["clear"] = clear_run(a.seed0 + 100, a.clear_m, a.speedup)
        print(json.dumps(out["clear"]), flush=True)
    print(json.dumps(out.get("boxes_summary")))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
