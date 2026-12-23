"""The rolling 3-D map (roplay.runtime.navigation.local_map3d) over the robot's own watchrec recordings
(local_map3d_replay's module doc: overhangs the 2-D watch misses, the table top's coverage, depth-only columns and the
certain phantoms, the insert time). Mac CPU is shared: --workers 3 at most.

    python scripts/local_map3d_replay.py --out results/nav_simbench/sim2-ownnav/map3d_real.json [--only selfmask]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = os.environ.get("ROPLAY_DATA_ROBOT", str(ROOT / "data" / "robot"))
if not Path(DATA).exists() or not any(Path(DATA).glob("**/*_watchrec_*")):  # (a worktree: the main checkout's data)
    DATA = str(ROOT.parents[2] / "data" / "robot") if (ROOT.parents[2] / "data" / "robot").exists() else DATA
OFFSETS = ROOT / "results" / "nav_floor" / "offsets.json"  # the floor scorecard's recording clock offsets


def _one(job):
    from roplay.runtime.navigation.local_map3d_replay import replay

    rec, nav, off, every = job
    return replay(rec, nav, every=every, offset=off, log=lambda s: print(f"[{os.path.basename(rec)}] {s}", flush=True))


def main(argv=None) -> int:
    from roplay.runtime.navigation.floor_card import pair_runs
    from roplay.runtime.navigation.local_map3d_replay import save

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=os.path.join(DATA, "nav_1217"))
    ap.add_argument("--only", default="", help="recordings whose name contains this")
    ap.add_argument("--every", type=int, default=1, help="every n-th tick")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    offs = json.loads(OFFSETS.read_text()) if OFFSETS.exists() else {}
    jobs = [(r, n, offs.get(os.path.basename(r)), a.every) for r, n in pair_runs(a.root) if a.only in r]
    print(f"{len(jobs)} recordings", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, min(a.workers, 3))) as ex:
        res = list(ex.map(_one, jobs))
    for r in res:
        print(json.dumps({k: v for k, v in r.items() if k != "rows_sample"}))
    if a.out:
        save(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
