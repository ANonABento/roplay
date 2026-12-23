"""go_to through a door: today's go_to (normal_navi + arrive) vs ours (ROPLAY_NAV_OWN=1, plain mode), sim2-ownnav.

The bench's doorway task drives drive_path (not go_to) and is mostly skipped on the new worlds; this puts the base
1.1-1.6 m before a door of a generated room (0.75-0.90 m, the generator's), aimed 0-20 deg off, and asks go_to for a
pose 1.4 m beyond it. Same seeds, same poses for both variants. The fake vendor's door rule (vendor_pad.door_side) is
a GUESS from its config: today's numbers are only as good as the fake.

    python scripts/own_nav_doors.py --sources proc,proc2,office --seeds 0-5 --workers 2 --out results/.../doors.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA_DIR = ROOT / "data" / "procthor10k"
CACHE_DIR = ROOT / "data" / "nav_simbench_cache"
START_CLEAR = 0.45  # m truth clearance at the start / end (the bench's 0.62 skipped every corridor door)


def _start(sc, rng):
    """(door, start pose, goal pose) in the world frame, or None: the first door with a free run-up both ways."""
    from roplay.runtime.navigation.simbench_rooms import Occ

    occ = Occ(sc.house, skip=lambda s: s.group == "walker")
    for k in rng.permutation(len(sc.doors)):
        dr = sc.doors[int(k)]
        n = (1.0, 0.0) if dr.along == "y" else (0.0, 1.0)
        ang = math.radians(float(rng.uniform(-20, 20)))
        for sgn in (1, -1):
            for back in (1.6, 1.3, 1.1, 0.9):
                th = math.atan2(-sgn * n[1], -sgn * n[0])
                sx, sy = dr.x + sgn * n[0] * back, dr.y + sgn * n[1] * back
                ex, ey = dr.x - sgn * n[0] * 1.4, dr.y - sgn * n[1] * 1.4
                if min(occ.at(sx, sy), occ.at(ex, ey)) >= START_CLEAR:
                    return dr, (sx, sy, th + ang), (ex, ey, th), sgn, n
    return None


def run(job):
    import numpy as np

    from roplay.runtime.navigation import vendor_pad
    from roplay.runtime.navigation.simbench_rooms import scenario
    from roplay.runtime.navigation.simbench_world import Knobs, Rig

    src, seed, own = job
    os.environ.pop("ROPLAY_NAV_OWN", None)
    os.environ.pop(vendor_pad.PLAIN_ENV, None)
    if own:
        os.environ["ROPLAY_NAV_OWN"] = "1"
        os.environ[vendor_pad.PLAIN_ENV] = "1"
    row = {"source": src, "seed": seed, "variant": "own" if own else "today"}
    rig = None
    try:
        sc = scenario(src, seed, DATA_DIR, CACHE_DIR)
        if not sc.doors:
            return {**row, "status": "skipped", "why": "no door"}
        got = _start(sc, np.random.default_rng(seed))
        if got is None:
            return {**row, "status": "skipped", "why": "no free run-up"}
        dr, start, end, sgn, n = got
        rig = Rig(sc, Knobs(plain=own, speedup=1.0), seed=seed)
        rig.put(start)
        rig.mon.segment()
        r = rig.d.go_to(rig.pose_to_map(end), threading.Event())
        seg = rig.mon.segment()
        p = rig.w.true
        past = ((p[0] - dr.x) * -sgn * n[0] + (p[1] - dr.y) * -sgn * n[1]) > 0.6
        return {**row, "door_w": round(dr.width, 3), "status": r.status, "why": r.why[:160], "passed": int(past),
                "success": int(past and seg.contacts == 0), "contacts": seg.contacts, "min_clear": seg.min_clear,
                "t": seg.t, "events": list(r.events)[-6:]}
    except Exception as e:  # noqa: BLE001 -- a bench error is a row, not a crash
        return {**row, "status": "error", "why": f"{type(e).__name__}: {e}"[:300]}
    finally:
        if rig is not None:
            rig.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sources", default="proc,proc2,office")
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    jobs = [(s, k, own) for s in a.sources.split(",") for k in range(lo, hi + 1) for own in (False, True)]
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, 3))) as ex:
        rows = list(ex.map(run, jobs))
    for r in rows:
        print(json.dumps(r, default=str), flush=True)
    for v in ("today", "own"):
        rs = [r for r in rows if r["variant"] == v and r.get("success") is not None]
        print(v, f"passed {sum(r['passed'] for r in rs)}/{len(rs)}, contacts {sum(r['contacts'] for r in rs)}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
