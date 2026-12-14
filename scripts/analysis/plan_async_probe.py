"""Does the control loop keep its 100 Hz while the planner works beside it (roplay.rally.plan_async, "thread")?

The twin's clock is simulated, so a twin run can't show the interpreter lock's effect on a real-time loop. This probe:
1. records the planner jobs of a twin dry run on the robot code path (play_rally_robot <stage> --twin, the "fixed"
   worker): each job is a closure over its own predictor snapshot, so it can be run again;
2. replays them on a real clock: a 100 Hz loop (sleep to each tick, then a tick's work: the rally's per-tick watch --
   two paddle FKs and the clearance math -- plus a stand-in for the rest) while a PlanWorker thread runs the jobs
   back to back; and the same loop with no worker, and the jobs alone.
Reports the loop's tick gaps (max / p99 / ticks over the HAL watchdog's 15 ms) and the jobs' wall time alone and
under the loop. Usage:
    ROPLAY_DATA=out/... OMP_NUM_THREADS=1 python scripts/analysis/plan_async_probe.py --points 4 --out probe.json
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

RATE_HZ = 100.0  # the rally's control rate (RallyConfig.rate)
WATCHDOG_S = 0.015  # the HAL's motor watchdog: no command for this long stops the arm (pp_robot_REPORT.md)
TICK_EXTRA_S = 0.0005  # the rest of a tick's work besides the clearance watch (EKF update, Drive.go, PointLog: the
# dry run's PointLog tick p99 is ~0.01 ms; the EKF / Drive part is an ASSUMED stand-in, busy-waited)


def record(stage: str, points: int, seed: int):
    from roplay.rally import plan_async

    jobs, holder = [], {}
    sub0 = plan_async.PlanWorker.submit

    def submit(self, kind, version, t_req, fn):
        jobs.append((kind, t_req + self.budget_s, fn))
        return sub0(self, kind, version, t_req, fn)

    inst0 = plan_async.install

    def install(rally, *a, **k):
        holder["rally"] = rally
        return inst0(rally, *a, **k)

    plan_async.PlanWorker.submit = submit
    plan_async.install = install
    import play_rally_robot as M

    M.main([stage, "--twin", "--points", str(points), "--seed", str(seed), "--twin-charge-latency"])
    plan_async.PlanWorker.submit, plan_async.install = sub0, inst0
    return holder["rally"], jobs


def loop(rally, secs: float, worker=None, jobs=()):
    """A real-time 100 Hz loop for `secs` s; with a worker, it feeds it the jobs back to back (as the rally would)."""
    from roplay.rally.rally_play import _clearance_at

    names = rally.names
    q0 = rally._q_cmd()
    dt = 1.0 / RATE_HZ
    t0 = time.perf_counter()
    nxt, last, gaps, k, done = t0 + dt, None, [], 0, 0
    while True:
        now = time.perf_counter()
        if now - t0 > secs:
            break
        if nxt > now:
            time.sleep(nxt - now)
        t = time.perf_counter()
        if last is not None:
            gaps.append(t - last)
        last = t
        nxt += dt
        # a tick's work: the clearance watch on the measured and the planned pose (rally_play._check_stop)
        q = {j: q0[j] + 0.01 * np.sin(0.1 * k + i) for i, j in enumerate(names)}
        _clearance_at(rally, q)
        _clearance_at(rally, q0)
        end = time.perf_counter() + TICK_EXTRA_S
        while time.perf_counter() < end:
            pass
        k += 1
        if worker is not None and jobs:
            j = worker.job
            if j is not None and j.future is not None and j.future.done():
                worker.job = None
                done += 1
            if worker.job is None:
                kind, t_apply, fn = jobs[done % len(jobs)]
                worker.submit(kind, 0, t_apply - worker.budget_s, fn)
    g = np.array(gaps) * 1e3
    return {"ticks": int(g.size), "gap_ms_p50": round(float(np.median(g)), 2), "gap_ms_p99": round(float(np.percentile(g, 99)), 2),
            "gap_ms_max": round(float(g.max()), 2), "over_watchdog": int((g > WATCHDOG_S * 1e3).sum()), "jobs_done": done}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="returns", choices=["shadow", "returns", "rally"])
    ap.add_argument("--points", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--secs", type=float, default=20.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from roplay.rally import plan_async
    from roplay.rally.robot_play import _warm_jit

    rally, jobs = record(a.stage, a.points, a.seed)
    _warm_jit()
    alone = []
    for kind, t_apply, fn in jobs:  # the jobs alone, back to back (no loop)
        t = time.perf_counter()
        fn(t_apply)
        alone.append((time.perf_counter() - t) * 1e3)
    base = loop(rally, a.secs)
    w = plan_async.PlanWorker(plan_async.PLAN_BUDGET_S, "thread")
    w.stats.wall_ms.clear()
    w.stats.kind_ms.clear()
    try:
        busy = loop(rally, a.secs, w, jobs)
        w.wait_idle()
    finally:
        w.close()
    under = np.array(w.stats.wall_ms)
    al = np.array(alone)
    out = {"stage": a.stage, "jobs_recorded": len(jobs), "rate_hz": RATE_HZ, "watchdog_ms": WATCHDOG_S * 1e3,
           "switch_interval_s": plan_async.LOOP_SWITCH_S, "tick_extra_ms": TICK_EXTRA_S * 1e3,
           "loop_alone": base, "loop_with_worker": busy,
           "job_ms_alone": {"p50": round(float(np.median(al)), 1), "p90": round(float(np.percentile(al, 90)), 1),
                            "max": round(float(al.max()), 1)},
           "job_ms_beside_loop": {"n": int(under.size), "p50": round(float(np.median(under)), 1),
                                  "p90": round(float(np.percentile(under, 90)), 1), "max": round(float(under.max()), 1)}
           if under.size else {}}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
