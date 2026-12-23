"""The ping pong CPU budget run (12-16): everything the play stages run, at once, measured against named bars.

`play_rally_robot.py budget` (robot: GDK; Mac: `--replay-watch` / `--replay-stereo` recordings) builds:
- the tracker process and the watch process (roplay.rally.sense_procs) on the real sensors;
- the planner: jobs recorded from a twin dry run (scripts/analysis/plan_async_probe.record), run back to back by a
  PlanWorker thread with the planner pool at each `--plan-procs` count -- the worst case (a rally asks a first plan and
  a few re-plans per ball, with gaps between balls);
- the control loop stand-in: 100 Hz, each tick the reads the rally makes (the watch's points through the gate's person
  rule, the tracker's poll) plus the per-tick clearance FKs (plan_async_probe.loop's tick).

Over each window it measures per-process CPU (roplay.rally.cpu_budget), cores 11-13 busy and everything else allowed
on them (the vendor's processes), and the timings, against BARS. Nothing moves; the motion gate isn't touched.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from roplay.rally import cpu_budget as CB

RATE_HZ = 100.0  # the rally's control rate (RallyConfig.rate)
WATCHDOG_MS = 15.0  # the HAL motor watchdog: no command for this long stops the arm (pp_robot_REPORT.md)
TICK_EXTRA_S = 0.0005  # plan_async_probe's stand-in for the rest of a tick (EKF, Drive, PointLog): ASSUMED, busy-waited
OUR_CORES = {11, 12, 13}  # vendor perfguard: user.slice AllowedCPUs=11-13 (12-15)

# the bars, each with its source
BARS = {
    "track_ms_p90": 25.0,       # PASS["track_ms_p90"] (play_rally_robot): the twin assumes 50 ms for the whole pipeline
    "pairs_per_s": 25.0,        # PASS["pairs_per_s"]: the stream is 30 fps
    "watch_ms_p90": 100.0,      # PASS["watch_ms_p90"]
    "watch_stale_frac": 0.01,   # ticks whose watch read was a stop for age (a source older than keep_s, or the
    #                             process silent / dead): each one holds the arm, so a tick in 100 at most
    "watch_handoff_ms_p90": 12.0,  # child send -> the control loop's read: one tick (10 ms) + 2 ms; the pipe itself
    #                                is ~0.07 ms p90 (measure_pipe, Mac 12-16)
    "plan_ms_p90": 50.0,        # plan_async.PLAN_BUDGET_S (--plan-budget overrides): a job over it is dropped
    "loop_over_watchdog": 0,    # control ticks more than WATCHDOG_MS apart
    "cores_busy_pct": 90.0,     # cores 11-13 busy on average (Linux): above this the next burst queues
}


def control_loop(rally, secs: float, watch=None, tracker=None, worker=None, jobs=(), now: Optional[Callable] = None,
                 keep_s: Optional[float] = None) -> Dict[str, Any]:
    """A real-time 100 Hz loop for `secs`: the rally's per-tick reads and clearance FKs; with a worker, the jobs back
    to back. Returns tick gaps, the watch's stale reads and per-source age, tracker observations, jobs done."""
    from roplay.rally.rally_play import _clearance_at

    now = now or time.monotonic
    names = rally.names
    q0 = rally._q_cmd()
    dt = 1.0 / RATE_HZ
    t0 = time.perf_counter()
    nxt, last, gaps, k, done = t0 + dt, None, [], 0, 0
    stale, reads, obs, read_ms = 0, 0, 0, []
    age: Dict[str, List[float]] = {}
    while True:
        t = time.perf_counter()
        if t - t0 > secs:
            break
        if nxt > t:
            time.sleep(nxt - t)
        t = time.perf_counter()
        if last is not None:
            gaps.append(t - last)
        last = t
        nxt += dt
        tr = time.perf_counter()
        n = now()
        if watch is not None:
            pts = watch.points(n)
            reads += 1
            if any(p.name.startswith("no ") or p.name.startswith("watch process") for p in pts):
                stale += 1
            rally.gate.person(pts)
            if k % 10 == 0:
                for src, (st, _) in watch.latest.items():
                    age.setdefault(src, []).append(n - st)
        if tracker is not None:
            obs += len(tracker.poll(n))
        read_ms.append((time.perf_counter() - tr) * 1e3)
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
    fin = {s: [a for a in v if np.isfinite(a)] for s, v in age.items()}
    return {"ticks": int(g.size), "gap_ms_p50": round(float(np.median(g)), 2), "gap_ms_p99": round(float(np.percentile(g, 99)), 2),
            "gap_ms_max": round(float(g.max()), 2), "over_watchdog": int((g > WATCHDOG_MS).sum()), "jobs_done": done,
            "watch_reads": reads, "watch_stale_frac": round(stale / reads, 4) if reads else None,
            "watch_age_s_p90": {s: (round(float(np.percentile(v, 90)), 3) if v else None) for s, v in fin.items()},
            "watch_age_s_p99": {s: (round(float(np.percentile(v, 99)), 3) if v else None) for s, v in fin.items()},
            "tracker_obs": obs, "reads_ms_p99": round(float(np.percentile(read_ms, 99)), 3) if read_ms else None}


def window(rally, secs: float, watch, tracker, lc, jobs, procs: int, budget_s: float, now: Callable,
           cores=OUR_CORES, loop_rt: bool = False) -> Dict[str, Any]:
    """One measured window with the planner pool at `procs` (0: the worker thread alone). loop_rt (pp7): the control
    loop on its own core, everything else on the rest (roplay.rally.loop_rt.isolate), released at the window's end."""
    import os

    from roplay.rally import loop_rt as LR
    from roplay.rally import plan_async
    from roplay.rally.plan_pool import PlanPool, PoolError

    pool, pool_err = None, None
    if procs > 0 and lc is not None:
        try:
            pool = PlanPool(lc, procs).attach().attach_checks(rally)
        except PoolError as e:
            pool_err = str(e)
    w = plan_async.PlanWorker(budget_s, "thread")
    pids = {"control": os.getpid()}
    if watch is not None and hasattr(watch, "pids"):  # one process per watch source (sense_procs.watch_groups)
        pids.update(watch.pids())
    elif watch is not None and watch.child is not None:
        pids["watch"] = watch.child.proc.pid
    if tracker is not None and tracker.child is not None:
        pids["tracker"] = tracker.child.proc.pid
    for i, p in enumerate(pool._procs if pool else []):
        pids[f"plan{i + 1}"] = p.pid
    rt_info = None
    try:
        if loop_rt:
            rt_info = LR.isolate([p for k, p in pids.items() if k != "control"], enable=True)
        for x in (watch, tracker):
            if x is not None:
                x.reset_stats()
        f0 = tracker.frames if tracker is not None else 0
        cpu = CB.Window(pids, set(cores)).start()
        loop = control_loop(rally, secs, watch, tracker, w, jobs, now)
        res = cpu.end()
        w.wait_idle()
    finally:
        w.close()
        if loop_rt:
            LR.release()
        if pool is not None:
            pool.close()
        if lc is not None:
            lc.pool = None
        rally.check_pool = None
    jm = np.array(w.stats.wall_ms)
    out = {"plan_procs": procs, "loop_rt": rt_info, "pool_error": pool_err, "cpu": res, "loop": loop,
           "plan_ms": {"n": int(jm.size), "p50": round(float(np.median(jm)), 1) if jm.size else None,
                       "p90": round(float(np.percentile(jm, 90)), 1) if jm.size else None,
                       "max": round(float(jm.max()), 1) if jm.size else None}}
    if watch is not None:
        out["watch"] = watch.summary()
    if tracker is not None:
        out["tracker"] = tracker.summary()
        out["tracker"]["pairs_per_s"] = round((tracker.frames - f0) / max(secs, 1e-6), 1)
    return out


def lines(res: Dict[str, Any], budget_s: float, line: Callable) -> Dict[str, dict]:
    """The window's pass lines against BARS (line: play_rally_robot.line)."""
    out: Dict[str, dict] = {}
    p = res["plan_procs"]
    tag = f"[{p} plan procs{', loop rt' if res.get('loop_rt') else ''}] "
    tr, wa, lp = res.get("tracker") or {}, res.get("watch") or {}, res["loop"]
    if tr:
        v = tr.get("track_ms_p90")
        out[tag + "track_ms_p90"] = line(v, f"<= {BARS['track_ms_p90']}", v is not None and v <= BARS["track_ms_p90"])
        v = tr.get("pairs_per_s")
        out[tag + "pairs_per_s"] = line(v, f">= {BARS['pairs_per_s']}", v is not None and v >= BARS["pairs_per_s"])
    if wa:
        v = wa.get("watch_ms_p90")
        out[tag + "watch_ms_p90"] = line(v, f"<= {BARS['watch_ms_p90']}", v is not None and v <= BARS["watch_ms_p90"])
        v = lp.get("watch_stale_frac")
        out[tag + "watch_fresh"] = line({"stale_frac": v, "age_s_p90": lp.get("watch_age_s_p90")},
                                        f"stale reads <= {BARS['watch_stale_frac']} of ticks",
                                        v is not None and v <= BARS["watch_stale_frac"])
        v = wa.get("handoff_ms_p90")
        out[tag + "watch_handoff_ms_p90"] = line(v, f"<= {BARS['watch_handoff_ms_p90']} (one tick + 2 ms)",
                                                 v is not None and v <= BARS["watch_handoff_ms_p90"])
    v = res["plan_ms"]["p90"]
    bud = budget_s * 1e3
    out[tag + "plan_ms_p90"] = line(res["plan_ms"], f"p90 <= {bud:.0f} ms (the plan budget)", v is not None and v <= bud)
    out[tag + "loop_watchdog"] = line({k: lp[k] for k in ("gap_ms_p99", "gap_ms_max", "over_watchdog")},
                                      f"0 ticks over {WATCHDOG_MS:.0f} ms", lp["over_watchdog"] <= BARS["loop_over_watchdog"])
    cb = res["cpu"].get("core_busy_pct")
    if cb:
        m = float(np.mean(list(cb.values())))
        out[tag + "cores_busy_pct"] = line(cb, f"mean <= {BARS['cores_busy_pct']}", m <= BARS["cores_busy_pct"])
    return out


def table(res: Dict[str, Any]) -> str:
    """The per-process CPU and timing table, as printed."""
    c = res["cpu"]
    rt = res.get("loop_rt")
    rows = [f"plan procs {res['plan_procs']}: window {c['secs']} s"
            + (f", loop rt: control cores {rt.get('control_core')} ({rt.get('scope')}), rest {rt.get('rest')}, gc frozen "
               f"{(rt.get('gc') or {}).get('frozen')}" if rt else "")]
    for name, v in c["ours_pct_core"].items():
        rows.append(f"  {name:<10} {v if v is not None else '?':>7} % of a core")
    rows.append(f"  {'ours':<10} {c['ours_total_pct_core']:>7} %")
    if "others_total_pct_core" in c:
        rows.append(f"  {'others':<10} {c['others_total_pct_core']:>7} % (every other process allowed on cores "
                    f"{','.join(map(str, sorted(OUR_CORES)))})")
        for r in c["others_on_cores"][:8]:
            rows.append(f"      {r['pct_core']:>6} %  cpus {r['cpus']:<8} {r['cmd'][:70]}")
        rows.append(f"  cores busy {c.get('core_busy_pct')}")
    tr, wa, lp, pm = res.get("tracker") or {}, res.get("watch") or {}, res["loop"], res["plan_ms"]
    if tr:
        rows.append(f"  tracker p50/p90 {tr['track_ms_p50']}/{tr['track_ms_p90']} ms, {tr.get('pairs_per_s')} pairs/s "
                    f"(bars {BARS['track_ms_p90']} ms, {BARS['pairs_per_s']}/s)")
    if wa:
        rows.append(f"  watch p50/p90 {wa['watch_ms_p50']}/{wa['watch_ms_p90']} ms, handoff p90 {wa['handoff_ms_p90']} ms, "
                    f"stale {lp['watch_stale_frac']} (bars {BARS['watch_ms_p90']} ms, {BARS['watch_handoff_ms_p90']} ms, "
                    f"{BARS['watch_stale_frac']})")
    rows.append(f"  plan p50/p90 {pm['p50']}/{pm['p90']} ms over {pm['n']} jobs; loop gap p99 {lp['gap_ms_p99']} ms, "
                f"{lp['over_watchdog']} over {WATCHDOG_MS:.0f} ms")
    return "\n".join(rows)
