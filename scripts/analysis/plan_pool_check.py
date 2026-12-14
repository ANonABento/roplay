"""The planner pool (roplay.rally.plan_pool) against the one-process planner on the same recorded jobs: the same plans,
and how long each takes.

Records the jobs of a twin dry run on the robot code path (play_rally_robot <stage> --twin --twin-charge-latency: the
deterministic worker), then runs every job twice -- one process, then the pool -- from the same planner state, and
compares the outcome (plan or not, the re-aim offset) and the plan (contact time, push, the arm at contact).
Usage: ROPLAY_DATA=out/... OMP_NUM_THREADS=1 python scripts/analysis/plan_pool_check.py --points 6 --out check.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def _sig(res):
    """A job's outcome in numbers: ('plan', t_contact, push, q at contact) / ('off', q offset at its end) / ('none',)."""
    from roplay.rally.swing import SwingPlan

    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], str):  # an update job: (what, value)
        what, val = res
    else:  # a first-plan job: (plan or None, why)
        what, val = ("plan", res[0]) if res[0] is not None else ("none", None)
    if what == "plan" and isinstance(val, SwingPlan):
        q = val.at(val.t_contact, None)
        return ("plan", float(val.t_contact), float(val.push), np.array(list(q.values()) if isinstance(q, dict) else q, float))
    if what == "off" and val is not None:
        return ("off", np.array(list(val.b.values()), float))
    return ("none",)


def same(a, b, tol=1e-6) -> bool:
    if a[0] != b[0]:
        return False
    return all(np.allclose(x, y, atol=tol) for x, y in zip(a[1:], b[1:]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="returns", choices=["shadow", "returns", "rally"])
    ap.add_argument("--points", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--procs", type=int, default=None)
    ap.add_argument("--no-checks", dest="checks", action="store_false", help="keep check_plan in the worker thread")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from plan_async_probe import record

    from roplay.rally.plan_pool import POOL_PROCS, PlanPool

    rally, jobs = record(a.stage, a.points, a.seed)
    lc = rally.planner._obj if hasattr(rally.planner, "_obj") else rally.planner
    pool = PlanPool(lc, a.procs or POOL_PROCS)
    rows = []
    try:
        for kind, t_apply, fn in jobs:
            last = getattr(lc, "_last", None)
            t = time.perf_counter()
            r1 = fn(t_apply)
            w1 = time.perf_counter() - t
            lc._last = last
            pool.attach()
            if a.checks:
                pool.attach_checks(rally)
            t = time.perf_counter()
            r2 = fn(t_apply)
            w2 = time.perf_counter() - t
            lc.pool = None
            rally.check_pool = None
            lc._last = last
            s1, s2 = _sig(r1), _sig(r2)
            rows.append({"kind": kind, "one": s1[0], "pool": s2[0], "same": same(s1, s2), "ms_one": w1 * 1e3,
                         "ms_pool": w2 * 1e3})
    finally:
        pool.close()
    one, par = np.array([r["ms_one"] for r in rows]), np.array([r["ms_pool"] for r in rows])
    pct = lambda x: {"p50": round(float(np.median(x)), 1), "p90": round(float(np.percentile(x, 90)), 1),  # noqa: E731
                     "max": round(float(x.max()), 1)}
    out = {"stage": a.stage, "jobs": len(rows), "procs": pool.procs or (a.procs or POOL_PROCS),
           "same_outcome_and_plan": int(sum(r["same"] for r in rows)),
           "different": [r for r in rows if not r["same"]][:10],
           "plans_one": int(sum(r["one"] == "plan" for r in rows)), "plans_pool": int(sum(r["pool"] == "plan" for r in rows)),
           "ms_one_process": pct(one), "ms_pool": pct(par), "pool_start_s": round(pool.start_s, 1)}
    print(json.dumps(out, indent=1, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
