"""find(object) in the twin: the house explored once with the landmark rig looking (explore_twin + landmarks_twin),
its suggestions accepted as the operator would (places), then hidden-item trials.

One trial: an item (house_twin.ITEMS) put at a random spot on one of 4 places (ping pong table, counter, shelf's middle
deck, dining table), the robot at a random spot it can stand and turn on, the object memory set to one of four
conditions, then `Finder.find(item)` through the robot's code path (GridNav -> real_nav.drive_path on the fake
vendor; looks by the LandmarkRig with the head's move and the detector's Thor time waited in sim time):
- `none`: never seen;
- `stale`: seen at the right spot 2 h ago (not fresh: the places step goes there first);
- `moved`: seen 10 min ago somewhere else (fresh, and wrong: the look there misses, then the search goes on);
- `usual`: no sighting, but 'usually at' the right place.
The person, asked last, knows the place P_HUMAN_KNOWS of the time. Found = the reported spot within FOUND_M of the item.
Bar (user 12-15): 20 trials across 4 places, found >= 16, median time < 60 s.

    python -m roplay.runtime.navigation.find_twin --seed 0 --trials 20 --out results/nav_twin/find.json
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

CONDITIONS = ("none", "stale", "moved", "usual")
SURFACES = ("ping pong table", "counter", "shelf", "table")
P_HUMAN_KNOWS = 0.85  # the person knows where it is (twin guess)
ASK_S = 6.0  # s: the question said and the answer heard (TTS + ASR, a short exchange)
FOUND_M = 0.30  # m: the reported spot this near the item = found (a pick's approach looks again from there)
EDGE_IN = 0.10  # m: an item is put at least this far inside its surface's edge
STALE_S, MOVED_S = 7200.0, 600.0  # s: the memory conditions' ages
FOUND_BAR, TIME_BAR_S = 0.8, 60.0
POSE_FEED_S = 0.1  # s of sim time between two poses fed to the rig while find drives (its looks on the way)


def _place_names(store_items) -> Dict[str, str]:
    """label -> the accepted place's name (the first of each label)."""
    out: Dict[str, str] = {}
    for o in store_items:
        if o["status"] == "accepted" and o["label"] not in out:
            out[o["label"]] = o["name"]
    return out


def run(seed: int = 0, trials: int = 20, every_m: float = 1.5, speedup: float = 4.0, log=lambda s: None) -> Dict:
    from roplay.runtime.navigation import explore_twin
    from roplay.runtime.navigation.explore import INFLATE, GridNav, Planner, standable
    from roplay.runtime.navigation.find import Finder
    from roplay.runtime.navigation.find_words import ItemWords
    from roplay.runtime.navigation.landmarks import LandmarkStore
    from roplay.runtime.navigation.landmarks_twin import rig_factory
    from roplay.runtime.navigation.object_memory import ObjectMemory
    from roplay.runtime.navigation.places import PlaceMap

    rng = np.random.default_rng(seed)
    mem = ObjectMemory("house")
    places = PlaceMap("house")
    r = explore_twin.run(seed, speedup, rig=rig_factory(every_m, seed, memory=mem), log=log, keep=True)
    ex, rig, sim, w, d = r.pop("_explorer"), r.pop("_rig"), r.pop("_sim"), r.pop("_world"), r.pop("_driver")
    house = sim.house
    try:
        with w.lock:  # the operator puts it on the home tape (explore's own home error is in its result) ...
            w.true = house.home
        w.wait(threading.Event(), 0.5)
        d.v.relocalise(house.home)  # ... and it relocalises on the new map there (the runbook's reloc stage)
        stand_ok = standable(ex.grid)
        store = LandmarkStore("house")
        for o in store.update(rig.lmap.suggestions(stand_ok)):
            store.accept(o["id"], places)  # the operator accepts every suggestion (the bench's operator)
        names = _place_names(store.items)

        def place_of(x: float, y: float) -> Optional[str]:
            for o in store.items:
                if o["status"] != "accepted":
                    continue
                c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
                u, v = c * (x - o["x"]) + s * (y - o["y"]), -s * (x - o["x"]) + c * (y - o["y"])
                if abs(u) <= o["depth"] / 2 + 0.15 and abs(v) <= o["length"] / 2 + 0.15:
                    return o["name"]
            return None
        rig.place_of = place_of

        def label_of(name: str) -> Optional[str]:  # a place made from a suggestion -> its landmark's label
            p = places.places.get(name)
            if p is None:
                return None
            for o in store.items:
                if o["status"] == "accepted" and (p.name == o["name"] or p.name.startswith(o["name"] + " ")):
                    return o["label"]
            return None
        nav = GridNav(Planner(ex.grid), d)
        asked: List[str] = []
        truth_place = {"name": None}

        def ask(q: str) -> Optional[str]:
            asked.append(q)
            w.wait(threading.Event(), ASK_S)
            return truth_place["name"] if rng.random() < P_HUMAN_KNOWS else None

        def turn(yaw: float, cancel: threading.Event) -> str:
            p = d.pose()
            return d.drive_path([p[:2]], cancel, goal_yaw=yaw).status

        feed_stop = threading.Event()

        def feed():  # the rig's looks while find drives (one in flight, as while exploring)
            while not feed_stop.is_set():
                p = d.poses.pose()
                if p is not None and d.mode == "smart":
                    rig.on_pose(p)
                w.wait(feed_stop, POSE_FEED_S)
        threading.Thread(target=feed, daemon=True).start()
        finder = Finder(mem, places, nav.go, rig.look_now, d.pose, ask=ask, turn=turn, clock=w.clock, log=log,
                        place_of=place_of, can_stand=standable(ex.grid, INFLATE), label_of=label_of,
                        words=ItemWords(lambda: rig.words))
        free, _, _ = ex.grid.classes()
        cand = np.argwhere(free)
        out = []
        conds = [CONDITIONS[i % len(CONDITIONS)] for i in range(trials)]
        surfs = [SURFACES[i % len(SURFACES)] for i in range(trials)]
        rng.shuffle(conds)
        clear_min = [math.inf]
        for k in range(trials):
            item = sim.items[list(sim.items)[int(rng.integers(len(sim.items)))]].label
            surf = surfs[k]
            sx, sy, hx, hy, sz = house.surfaces[surf]
            at = (sx + rng.uniform(-hx + EDGE_IN, hx - EDGE_IN), sy + rng.uniform(-hy + EDGE_IN, hy - EDGE_IN), sz)
            for other in sim.items:
                sim.place_item(other, None)
            sim.place_item(item, at)
            truth_place["name"] = names.get(surf)
            # the memory's condition (this item only)
            mem.forget(item)
            mem.usual.pop(item, None)
            now = w.clock()
            if conds[k] == "stale" and truth_place["name"]:
                mem.record(item, at, now - STALE_S, 0.9, truth_place["name"])
            elif conds[k] == "moved":
                wrong = [s for s in SURFACES if s != surf and s in names]
                ws = wrong[int(rng.integers(len(wrong)))]
                wx, wy, whx, why_, wz = house.surfaces[ws]
                mem.record(item, (wx, wy, wz), now - MOVED_S, 0.9, names[ws])
            elif conds[k] == "usual" and truth_place["name"]:
                mem.usual[item] = {truth_place["name"]: 3}
            # the robot somewhere it can stand and turn, facing a random way
            for _ in range(200):
                i, j = cand[int(rng.integers(len(cand)))]
                xy = tuple(ex.grid.centre((i, j)))
                start = (xy[0], xy[1], float(rng.uniform(-math.pi, math.pi)))
                if stand_ok(start) and house.footprint_clearance(start) > 0.15:
                    break
            with w.lock:
                w.true = start  # (teleported between trials: the map frame is the world's here)
                w.vx = w.vy = w.wz = 0.0
            w.wait(threading.Event(), 0.5)
            asked.clear()
            t0 = w.clock()
            stop = threading.Event()

            def watch():
                while not stop.is_set():
                    clear_min[0] = min(clear_min[0], house.footprint_clearance(w.true))
                    time.sleep(0.01)
            th = threading.Thread(target=watch, daemon=True)
            th.start()
            res = finder.find(item)
            stop.set()
            th.join()
            err = math.dist(res.pose[:2], at[:2]) if res.pose is not None else None
            found = res.status == "found" and err is not None and err <= FOUND_M
            out.append({"trial": k, "item": item, "surface": surf, "condition": conds[k], "status": res.status,
                        "found": bool(found), "err_m": None if err is None else round(err, 3), "how": res.how,
                        "t_s": round(w.clock() - t0, 1), "looks": res.looks, "asked": bool(asked),
                        "steps": res.steps, "say": res.say})
            log(json.dumps(out[-1]))
        feed_stop.set()
        n_found = sum(o["found"] for o in out)
        ts = [o["t_s"] for o in out]
        return {"seed": seed, "explore": {k: r[k] for k in ("status", "coverage", "contacts", "home_off_m")},
                "places": places.names(), "accepted": names, "trials": out, "n_found": n_found, "n": trials,
                "median_s": float(np.median(ts)), "p90_s": float(np.quantile(ts, 0.9)),
                "min_clearance_m": round(clear_min[0], 3),
                "by_condition": {c: f"{sum(o['found'] for o in out if o['condition'] == c)}/"
                                    f"{sum(1 for o in out if o['condition'] == c)}" for c in CONDITIONS},
                "pass": bool(n_found >= FOUND_BAR * trials and float(np.median(ts)) < TIME_BAR_S
                             and clear_min[0] > 0)}
    finally:
        d.close()
        w.close()
        sim.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--speedup", type=float, default=4.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    res = run(a.seed, a.trials, speedup=a.speedup, log=print if a.verbose else (lambda s: None))
    print(json.dumps({k: v for k, v in res.items() if k != "trials"}))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
