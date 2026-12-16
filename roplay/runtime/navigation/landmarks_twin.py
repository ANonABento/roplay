"""Landmarks in the twin: the exploration run of explore_twin with the LandmarkRig looking as it drives (one head
look every LOOK_EVERY_M or after a turn, on its own thread), the TwinDetector's masks (exact outlines + the modelled
misses and confusions, detect.py) lifted with the robot's believed map pose, merged, and graded against the house.

Bar (user 12-15): >= 4 of 5 venue landmarks suggested within 20 cm, <= 1 false one. The house has 6 (ping pong table,
table, shelf, counter, bin, door) and 3 distractors the detector may mistake for one (cabinet -> counter, sofa ->
table, armchair -> bin). Also measured: looks taken / skipped (one in flight), ms per look on this desktop, and the
look's GPU share on the Thor as modelled (LOOK_GPU_S per look over the drive time).

    python -m roplay.runtime.navigation.landmarks_twin --seeds 0-2 --every 1.5,2.5,3.5 --out results/nav_twin/landmarks.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from roplay.runtime.navigation.detect import ITEM_WORDS, LANDMARKS, TwinDetector
from roplay.runtime.navigation.landmarks import (DENSE, LOOK_EVERY_M, LOOK_MODES, LOOK_PITCH, ON_REQUEST, LandmarkRig, grade,
                                                 look_gpu_s)

from roplay.perception.eyes.sweep import HEAD_VEL, SETTLE_S as HEAD_SETTLE_S  # noqa: E402  (the head's sweep speed)

FOUND_BAR, FALSE_BAR = 4 / 5, 1
ARRIVAL_YAWS = (0.0, 0.6, -0.6)  # rad: on_request's looks on arrival (table_eyes.PEOPLE_YAWS: ahead, left, right)


def rig_factory(every_m: float, seed: int, memory=None, detector=None, mode: str = DENSE):
    """A rig for explore_twin.run: looks from the twin's true pose, lifted with the driver's map pose; the detector's
    Thor time is waited in sim time (the look worker is busy that long: looks never pile up)."""
    def make(sim, world, driver):
        det = detector or TwinDetector(sim.labels, seed=seed)
        words = LANDMARKS + ITEM_WORDS
        busy_s = look_gpu_s(len(words))

        head = {"yaw": 0.0}
        # every render on one thread: a CGL context (macOS) stays locked to the thread that first made it current,
        # and the rig's looks run on a new thread each (12-15 on the Mac: the second look hung in CGLLockContext)
        render = ThreadPoolExecutor(1, thread_name_prefix="twin-render")

        def grab(yaw: float = 0.0, pitch: float = LOOK_PITCH):
            pose = driver.poses.pose()
            if pose is None:
                return None
            move_s = abs(yaw - head["yaw"]) / HEAD_VEL + (HEAD_SETTLE_S if yaw != head["yaw"] else 0.0)
            head["yaw"] = yaw
            view = render.submit(sim.look, world.true, yaw, pitch).result()
            world.wait(threading.Event(), move_s + busy_s)  # the head's move and the detector's time on the Thor
            return view, pose
        rig = LandmarkRig(grab, det, memory, words, every_m, clock=world.clock, mode=mode)
        rig.render = render  # (the sim is closed on it too: run)
        return rig
    return make


def run(seed: int, every_m: float = LOOK_EVERY_M, speedup: float = 4.0, log=lambda s: None, mode: str = DENSE) -> Dict:
    from roplay.runtime.navigation import explore_twin
    from roplay.runtime.navigation.explore import standable
    from roplay.runtime.navigation.house_twin import House

    r = explore_twin.run(seed, speedup, rig=rig_factory(every_m, seed, mode=mode), log=log, keep=True)
    ex, rig = r.pop("_explorer"), r.pop("_rig")
    try:
        if mode == ON_REQUEST:  # the look on arrival (home): ahead and to both sides (find's look yaws)
            for yaw in ARRIVAL_YAWS:
                rig.look_now(yaw)
    finally:
        r.pop("_driver").close(), r.pop("_world").close()
        sim = r.pop("_sim")
        rig.render.submit(sim.close).result()
        rig.render.shutdown()
    sugg = rig.lmap.suggestions(standable(ex.grid))
    g = grade(sugg, House.two_rooms().landmarks)
    busy = rig.looks * look_gpu_s(len(rig.words))
    return {"seed": seed, "every_m": every_m, "mode": mode, "explore": {k: r[k] for k in ("status", "coverage", "contacts",
                                                                             "home_off_m", "sim_s")},
            "looks": rig.looks, "skipped_busy": rig.skipped, "look_ms": _p(rig.ms), "errors": rig.errors[:5],
            "gpu_share_thor": round(busy / max(1e-9, r["sim_s"]), 3), **g,
            "suggestions": [{"label": s.label, "x": round(s.x, 2), "y": round(s.y, 2), "hits": s.hits,
                             "misses": s.misses, "stand": [round(v, 2) for v in s.stand]} for s in sugg],
            "entries": [{"label": e.label, "hits": e.hits, "misses": e.misses} for e in rig.lmap.entries],
            "pass": bool(g["n_found"] >= FOUND_BAR * g["n_truth"] and g["n_false"] <= FALSE_BAR)}


def _p(v: List[float]) -> Optional[Dict[str, float]]:
    if not v:
        return None
    a = np.asarray(v)
    return {"n": len(a), "p50": round(float(np.median(a)), 1), "p95": round(float(np.quantile(a, 0.95)), 1)}


def main() -> None:
    from roplay.runtime.navigation.explore_twin import _seeds

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--every", default=str(LOOK_EVERY_M))
    ap.add_argument("--speedup", type=float, default=4.0)
    ap.add_argument("--modes", default=DENSE, help=f"comma list of {LOOK_MODES}")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    runs = []
    for every, mode in [(float(x), m) for x in a.every.split(",") for m in a.modes.split(",")]:
        for s in _seeds(a.seeds):
            r = run(s, every, a.speedup, mode=mode)
            print(json.dumps({k: v for k, v in r.items() if k not in ("suggestions", "entries")}), flush=True)
            runs.append(r)
    by = {}
    for r in runs:
        b = by.setdefault(f"{r['mode']}@{r['every_m']}", {"found": [], "false": [], "pass": [], "gpu": []})
        b["found"].append(r["n_found"])
        b["false"].append(r["n_false"])
        b["pass"].append(r["pass"])
        b["gpu"].append(r["gpu_share_thor"])
    summary = {"by_every_m": {k: {"found": v["found"], "found_min": min(v["found"]), "false_max": max(v["false"]), "all_pass": all(v["pass"]),
                                  "gpu_share_mean": round(float(np.mean(v["gpu"])), 3)} for k, v in by.items()},
               "runs": runs}
    print(json.dumps(summary["by_every_m"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
