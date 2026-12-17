"""The person watch as the sensors stage runs it (WatchProc: one process per source, the empty-scene capture in each
child before READY), on a recorded watch run served at its recorded times, polled like the stage's "clear" phase.

    ROPLAY_TWIN_STALE_OK=1 ROPLAY_WATCH_GPU=1 python scripts/watch_proc_check.py --run DIR [--secs 30] [--capture-s 5]

Prints the share of polls with a point < 1.1 m from the shoulder (false_person_frac), why (the fail-closed reasons:
"no <src>", "watch process silent ..."), each source's processing ms, and the children's errors.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--secs", type=float, default=30.0)
    ap.add_argument("--capture-s", type=float, default=5.0)
    ap.add_argument("--replay-secs", type=float, default=12.0, help="seconds of the recording held and looped")
    a = ap.parse_args(argv)
    from roplay.rally.robot_rig import paddle_geometry
    from roplay.rally.sense_procs import WatchProc
    from roplay.rally.watch_replay import meta_table

    meta = json.loads((Path(a.run) / "meta.json").read_text())
    table = meta_table(meta)
    _, _, gate = paddle_geometry(meta["joints"], table)
    t0 = time.monotonic()
    now = lambda: time.monotonic() - t0  # noqa: E731
    wp = WatchProc({"sensors": "roplay.rally.sense_procs:replay_sensors",
                    "sensors_kw": {"run": a.run, "secs": a.replay_secs},
                    "table": (table.R.tolist(), table.t.tolist()), "keep_s": None,
                    "sources": ["head_depth", "lidar_front", "lidar_rear"], "capture_s": a.capture_s},
                   gate.shoulder_table, now)
    wp.start()
    print("scene mask:", wp.scene_mask, flush=True)
    near, why = [], collections.Counter()
    try:
        t_end = now() + a.secs
        while now() < t_end:
            time.sleep(0.1)
            pts = wp.points(now())
            d = min([float(np.linalg.norm(p.pos_table_m - wp.shoulder)) for p in pts] or [9.9])
            near.append(d)
            if d < 1.1:
                why[next((p.name for p in pts if float(np.linalg.norm(p.pos_table_m - wp.shoulder)) == d), "?")] += 1
        out = {"polls": len(near), "false_person_frac": round(float(np.mean(np.array(near) < 1.1)), 3),
               "nearest_min_m": round(min(near), 2), "why": dict(why.most_common(8)),
               "summary": wp.summary(), "errors": wp.errors[:10]}
    finally:
        wp.stop()
    print(json.dumps(out, default=str, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
