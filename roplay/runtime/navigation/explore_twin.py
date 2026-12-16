"""Exploration in the twin: the two-room MuJoCo house (house_twin), the fake vendor GDK sensing it (ray-cast LiDAR,
its own collision check on the house), `real_nav`'s RealNavDriver on that fake, and the Explorer on top. The robot's
whole code path: vendor_nav -> real_nav.drive_path (velocity mode at 0.3 m/s, our watch, the gate) -> explore.

Bars (user 12-15): >= 90 % of the free floor seen (known free on our grid, against the house's truth free floor),
0 contacts (the footprint's clearance to every solid, sampled every SIM_DT of the true pose), home within 10 cm.
Also: ms per planning cycle (and per sweep integrated), measured here; `--cpu N` pins the process to N cores (a
Thor-like CPU share: the Thor's Neoverse cores are ~2-3x slower per thread than this desktop's, nav2 report).

    python -m roplay.runtime.navigation.explore_twin --seeds 0-2 --out results/nav_twin/explore.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from roplay.runtime.navigation.explore import Explorer, OccGrid

SPEEDUP = 4.0  # sim seconds per wall second (the sim thread, the LiDAR casts and the map builder keep up at 4x)
BOUND_MARGIN = 0.5  # m round the house's outer walls: the room bound given to the explorer
COVER_BAR, HOME_BAR = 0.90, 0.10
EDGE_M = 0.10  # m: the graded floor keeps this far from solids (2 grid cells: one for the wall's own cell, one for the
#                LiDAR's 2 cm range noise and the pose's few mm spilling hits into the next)
CONTACT_DT = 0.05  # s of sim time between two contact checks
CONTACT_KEEP = 40  # contact samples kept in the result (where, how fast)


def coverage(grid: OccGrid, house, edge: float = 0.0) -> float:
    """The fraction of the house's truth free floor our grid knows as free (the map frame = the world here: mapping
    started at the house's home, the world origin). `edge`: only floor farther than this from any solid counts (a
    5 cm cell touching a wall holds the wall's hits: the boundary can't be free on any grid, EDGE_M)."""
    truth, xs, ys = house.floor_free(grid.res)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    if edge > 0:
        truth &= house.clearance(gx, gy) > edge
    ij = grid.cell(np.c_[gx.ravel(), gy.ravel()])
    ok = grid.inside(ij)
    free, _, _ = grid.classes()
    known = np.zeros(len(ij), bool)
    known[ok] = free[ij[ok, 0], ij[ok, 1]]
    t = truth.ravel()
    return float((known & t).sum() / max(1, t.sum()))


def run(seed: int = 0, speedup: float = SPEEDUP, budget_s: float = 600.0, rig=None, log=lambda s: None,
        keep: bool = False) -> Dict:
    """One exploration of the house. `rig(sim, world, driver)` -> a LandmarkRig to attach (landmarks_twin), or None.
    `keep`: the sim, world and driver stay open in the result (`_sim`, `_world`, `_driver`: find_twin goes on)."""
    from roplay.runtime.navigation.fake_vendor import BASE_Z, FakeWorld, fake_driver
    from roplay.runtime.navigation.house_twin import HouseSim
    from roplay.runtime.navigation.real_nav import gdk_scans

    sim = HouseSim(seed=seed)
    house = sim.house
    w = FakeWorld(speedup=speedup, start=house.home, seed=seed)
    w.scene = sim
    w.start()
    d, _, gate = fake_driver(w, supervised=False, log=log)
    contacts: List[float] = []
    contact_at: List[Dict] = []
    clear_min = [math.inf]
    stop = threading.Event()

    def watch_contacts():
        last = -1.0
        while not stop.is_set():
            t = w.clock()
            if t - last >= CONTACT_DT:
                last = t
                c = house.footprint_clearance(w.true)
                clear_min[0] = min(clear_min[0], c)
                if c <= 0:
                    contacts.append(t)
                    if len(contact_at) < CONTACT_KEEP:
                        contact_at.append({"t": round(t, 2), "pose": [round(v, 3) for v in w.true],
                                           "clear": round(c, 3), "v": round(w.vx, 3), "wz": round(w.wz, 3)})
            time.sleep(CONTACT_DT / speedup / 2)
    th = threading.Thread(target=watch_contacts, daemon=True)
    th.start()
    try:
        d.v.start_mapping()
        bx0, bx1, by0, by1 = house.bounds
        ex = Explorer(d, gdk_scans(d.v), w.profile(), BASE_Z,
                      (bx0 - BOUND_MARGIN, bx1 + BOUND_MARGIN, by0 - BOUND_MARGIN, by1 + BOUND_MARGIN),
                      budget_s=budget_s, clock=w.clock, wait=w.wait, log=log)
        the_rig = rig(sim, w, d) if rig is not None else None
        if the_rig is not None:
            the_rig.attach(ex, d)
        cancel = threading.Event()
        t_wall = time.perf_counter()
        res = ex.run(cancel)
        wall = time.perf_counter() - t_wall
        d.v.stop_mapping()
        cov = coverage(ex.grid, house, EDGE_M)
        cov_raw = coverage(ex.grid, house)
        home_true = math.dist(w.true[:2], house.home[:2])
        out = {"seed": seed, "status": res.status, "why": res.why, "sim_s": round(res.t, 1), "wall_s": round(wall, 1),
               "legs": res.legs, "travelled_m": round(res.travelled, 2), "coverage": round(cov, 4), "coverage_raw": round(cov_raw, 4),
               "contacts": len(contacts), "contact_at": contact_at, "min_clearance_m": round(clear_min[0], 3),
               "home_off_m": round(home_true, 3), "home_off_map_m": None if res.home_off is None else round(res.home_off, 3),
               "plan_ms": _stats(res.plan_ms), "integrate_ms": _stats(res.integrate_ms),
               "watch_ms": d.budget.summary().get("watch_ms"), "grid": ex.grid.known_area(),
               "pass": bool(cov >= COVER_BAR and not contacts and home_true <= HOME_BAR), "events": res.events[-20:]}
        out["_explorer"] = ex
        out["_rig"] = the_rig
        if the_rig is not None:
            the_rig.wait_idle()
        if keep:
            out.update(_sim=sim, _world=w, _driver=d)
        return out
    finally:
        stop.set()
        if not keep:
            d.close()
            w.close()
            sim.close()


def _stats(v: List[float]) -> Optional[Dict[str, float]]:
    if not v:
        return None
    a = np.asarray(v)
    return {"n": int(len(a)), "p50": round(float(np.median(a)), 2), "p95": round(float(np.quantile(a, 0.95)), 2),
            "max": round(float(a.max()), 2)}


def _seeds(text: str) -> List[int]:
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--speedup", type=float, default=SPEEDUP)
    ap.add_argument("--cpu", type=int, default=0, help="pin to this many cores (0: all)")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.cpu:
        os.sched_setaffinity(0, set(range(a.cpu)))
    runs = []
    for s in _seeds(a.seeds):
        r = run(s, a.speedup, log=print if a.verbose else (lambda s: None))
        r.pop("_explorer", None)
        print(json.dumps({k: v for k, v in r.items() if k != "events"}))
        runs.append(r)
    summary = {"runs": runs, "pass": all(r["pass"] for r in runs),
               "coverage_min": min(r["coverage"] for r in runs), "contacts": sum(r["contacts"] for r in runs),
               "home_off_max_m": max(r["home_off_m"] for r in runs), "cpu": a.cpu or os.cpu_count()}
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
