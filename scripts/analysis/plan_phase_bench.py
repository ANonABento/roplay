"""Where a rally plan job's time goes (pp7, 12-16): the recorded plan jobs of a twin dry run, replayed with a per-phase
timer, and every job's outcome kept so two code versions can be compared plan for plan.

The jobs are the `budget` stage's (play_rally_robot.py budget: scripts/analysis/plan_async_probe.record, a twin
<stage> dry run on the robot code path, "fixed" worker): each is a closure over its own predictor snapshot, so it can be
run again. Every job is run --reps times back to back (the first pass is the cold one: the Jacobian cache and the
numba / MuJoCo state as a fresh session has them); per phase, the job's own time in that phase (exclusive: a phase
nested in another counts only in the inner one), then p50 / p90 / p99 over the jobs.

Phases (the functions each one times):
  flight      the ball-flight prediction: the predictor's path / state_at (numba flight model)
  candidates  LowCapStroke._candidates (the contact candidates along the path, minus the flight)
  lookup      SwingLibrary.lookup (the library's reach table: trilinear pose per contact x face)
  jacobian    LowCapStroke._task_jac (the blade Jacobian, MuJoCo)
  rubber      ball_physics.impact + landing (the return of every (contact, face, push) row)
  screen      the rest of LowCapStroke._screen / _evaluate (the rows' bookkeeping and scores)
  ik          PaddleKin.solve (the exact contact pose: mink + daqp)
  build       LowCapStroke._build (the stroke's quintics)
  check_gate  SafetyGate.pose (paddle box vs table / net) inside check_plan
  check_body  arm-body gap (Rally.body_gap / min_gap) inside check_plan
  check       the rest of check_plan (plan sampling, joint limits)
  reach       lowcap.plan_reach (run 6's paddle reach rule)
  reaim       rally_play._correct (the across-the-face re-aim), minus the phases above it calls
  other       the job's time outside every phase

Usage (Mac / desktop / Thor):
    OMP_NUM_THREADS=1 python scripts/analysis/plan_phase_bench.py --reps 3 --out bench.json [--sig-out sig.json]
    ... --sig-ref sig.json     # the same jobs' outcomes against an earlier run's (plans identical?)
    ... --procs 2              # the planner pool (plan_pool) at 2 processes: the worker thread's side
                               # (POOL_PHASES: waiting for the screen / an exact / the checks, its own build, ...)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "analysis")]

PHASES = ("flight", "candidates", "lookup", "jacobian", "rubber", "screen", "ik", "build", "check_gate", "check_body",
          "check", "reach", "reaim", "other")


class PhaseTimer:
    """Exclusive time per phase of the current job: wrap(obj, attr, phase) times every call of obj.attr."""

    def __init__(self):
        self.stack: List[list] = []  # [phase, t0, child time]
        self.job: Dict[str, float] = defaultdict(float)
        self._undo = []

    def wrap(self, obj, attr: str, phase: str) -> None:
        fn = getattr(obj, attr)
        timer = self

        def timed(*a, **k):
            t0 = time.perf_counter()
            timer.stack.append([phase, t0, 0.0])
            try:
                return fn(*a, **k)
            finally:
                _, t0, child = timer.stack.pop()
                dt = time.perf_counter() - t0
                timer.job[phase] += dt - child
                if timer.stack:
                    timer.stack[-1][2] += dt

        timed.__wrapped__ = fn
        setattr(obj, attr, timed)
        self._undo.append((obj, attr, fn))

    def undo(self) -> None:
        for obj, attr, fn in reversed(self._undo):
            setattr(obj, attr, fn)
        self._undo.clear()


def instrument(timer: PhaseTimer, rally) -> None:
    import roplay.rally.rally_play as rp
    import roplay.rally.swing as sw
    from roplay.rally import ball_physics as bp
    from roplay.rally import lowcap
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.safety_gate import SafetyGate
    from roplay.rally.spin_fit import SpinAwareEKF
    from roplay.rally.swing_lib import SwingLibrary

    for cls in {SpinAwareEKF, type(getattr(rally, "live_ekf", None) or SpinAwareEKF)}:
        for m in ("path", "state_at"):
            if hasattr(cls, m):
                timer.wrap(cls, m, "flight")
    timer.wrap(lowcap.LowCapStroke, "_candidates", "candidates")
    timer.wrap(SwingLibrary, "lookup", "lookup")
    timer.wrap(lowcap.LowCapStroke, "_task_jac", "jacobian")
    for cls, m, ph in ((SwingLibrary, "lookup_many", "lookup"), (PaddleKin, "jacobian_pos", "jacobian"),
                       (lowcap.LowCapStroke, "_screen_fast", "screen"), (lowcap.LowCapStroke, "_best", "screen")):
        if hasattr(cls, m):  # (pp7's fast screen; absent on older code)
            timer.wrap(cls, m, ph)
    timer.wrap(bp, "impact", "rubber")
    timer.wrap(bp, "landing", "rubber")
    timer.wrap(lowcap.LowCapStroke, "_screen", "screen")
    timer.wrap(lowcap.LowCapStroke, "_evaluate", "screen")
    timer.wrap(PaddleKin, "solve", "ik")
    timer.wrap(lowcap.LowCapStroke, "_build", "build")
    timer.wrap(SafetyGate, "pose", "check_gate")
    timer.wrap(type(rally), "body_gap", "check_body")
    timer.wrap(sw, "check_plan", "check")
    timer.wrap(lowcap, "check_plan", "check")  # (lowcap imported the name)
    timer.wrap(lowcap, "plan_reach", "reach")
    timer.wrap(rp, "_correct", "reaim")


POOL_PHASES = ("pool_screen", "pool_exact_wait", "pool_check", "build", "check", "reach", "reaim", "other")


def instrument_pool(timer: PhaseTimer) -> None:
    """pp9: the job's time with the planner pool, from the worker thread's side: waiting for the processes' screen
    (pool_screen: send + compute + merge), for an exact result (pool_exact_wait: _collect / _take, blocking), for check_plan's
    samples (pool_check), and the worker's own build / check sampling / reach / re-aim."""
    import roplay.rally.rally_play as rp
    import roplay.rally.swing as sw
    from roplay.rally import lowcap
    from roplay.rally.plan_pool import PlanPool

    timer.wrap(PlanPool, "options", "pool_screen")
    timer.wrap(PlanPool, "_collect", "pool_exact_wait")
    timer.wrap(PlanPool, "_take", "pool_exact_wait")
    timer.wrap(PlanPool, "check_samples", "pool_check")
    timer.wrap(lowcap.LowCapStroke, "_build", "build")
    timer.wrap(sw, "check_plan", "check")
    timer.wrap(lowcap, "check_plan", "check")
    timer.wrap(lowcap, "plan_reach", "reach")
    timer.wrap(rp, "_correct", "reaim")


def _ab_check_fast(lc, on: bool) -> None:
    from roplay.rally import swing_check

    swing_check.ENABLED = on


def _ab_learned(lc, on: bool) -> None:
    from roplay.rally import lowcap_fast

    if on and getattr(lc, "fast", None) is None:
        lowcap_fast.install_from_env(lc)
    elif not on:
        lowcap_fast.uninstall(lc)


def _ab_pool_take(lc, on: bool) -> None:
    from roplay.rally import lowcap_fast

    lowcap_fast.POOL_TAKE = on


AB_MODES = {"check_fast": _ab_check_fast, "learned": _ab_learned, "pool_take": _ab_pool_take}


def check_equiv(rally, jobs, perturb: int, seed: int) -> Dict:
    """12-22 (pp-learnplan2): ROPLAY_CHECK_FAST against the original on the plans these jobs check (module doc)."""
    import roplay.rally.swing as sw
    from roplay.rally import lowcap
    from roplay.rally import swing_check as sc

    kept, orig = [], sw.check_plan

    def keep(plan, rally_, lim, body=True):
        kept.append((plan, lim))
        return orig(plan, rally_, lim, body)

    was = sc.ENABLED
    sc.ENABLED, lowcap.check_plan = False, keep
    try:
        for _, t_apply, fn in jobs:
            fn(t_apply)
    finally:
        lowcap.check_plan = orig
    sc.ENABLED = True
    out = {"usable": sc.usable(rally), "jit": sc.JIT, "plans": _equiv_plans(rally, kept, sc),
           "samples": _equiv_samples(rally, kept, perturb, seed)}
    sc.ENABLED = was
    return out


def _equiv_plans(rally, kept, sc) -> Dict:
    """Every kept plan checked with the fast body check off and on: ok, reason, detail, both clearances equal."""
    from roplay.rally.swing import check_plan

    same, oks, ms = 0, 0, {False: [], True: []}
    for plan, lim in kept:
        out = {}
        for flag in (False, True):
            sc.ENABLED = flag
            t = time.perf_counter()
            g = check_plan(plan, rally, lim)
            ms[flag].append((time.perf_counter() - t) * 1e3)
            out[flag] = (bool(g.ok), g.reason, g.detail, float(g.table_clearance), float(g.net_clearance))
        same += out[False] == out[True]
        oks += out[False][0]
    return {"plans": len(kept), "same": same, "ok": oks,
            "ms_off": {"p50": pct(ms[False], 50), "p90": pct(ms[False], 90)},
            "ms_on": {"p50": pct(ms[True], 50), "p90": pct(ms[True], 90)}}


def _equiv_samples(rally, kept, perturb: int, seed: int) -> Dict:
    """The body verdict on every sample of every kept plan and `perturb` noisy copies (0.02 / 0.1 rad, alternating),
    at need SWING_BODY_GAP, the sample's own exact gap and a hair either side: body_ok vs Rally.body_gap."""
    from roplay.rally import swing_check as sc
    from roplay.rally.swing import SWING_BODY_GAP

    rng = np.random.default_rng(seed)
    kin, names = rally.kin, rally.names
    n = bad = under = 0
    calls = {"n": 0, "fell": 0}

    def counted(q):
        calls["n"] += 1
        return rally.body_gap(q)

    for plan, _ in kept:
        t = plan.t_start
        while t <= plan.t_end + 1e-9:
            q0 = plan.at(t, names)
            x0 = np.array([q0[j] for j in names])
            for k in range(perturb + 1):
                q = dict(zip(names, (x0 if k == 0 else x0 + rng.normal(0, 0.02 if k % 2 else 0.1, len(x0))).tolist()))
                g = rally.body_gap(q)
                for need in (SWING_BODY_GAP, g, g - 1e-12, g + 1e-12):
                    kin.fk(q)
                    c0 = calls["n"]
                    got = sc.body_ok(kin, counted, q, need)
                    calls["fell"] += calls["n"] > c0
                    want = None if g >= need else g
                    n, under, bad = n + 1, under + (want is not None), bad + (got != want)
            t += 0.005
    return {"verdicts": n, "mismatches": bad, "under_need": under, "fell_back_to_original": calls["fell"]}


def _bits(x, y) -> bool:
    """Two job outcomes (plan_pool_check._sig) equal bit for bit."""
    return x[0] == y[0] and all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(x[1:], y[1:]))


def pct(v, q):
    return round(float(np.percentile(v, q)), 2) if len(v) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="shadow", choices=["shadow", "returns", "rally"], help="the twin dry run the "
                    "jobs are recorded from (the budget stage's default: shadow)")
    ap.add_argument("--points", type=int, default=3, help="its points (the budget stage's default: 3)")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3, help="passes over the jobs (the first is cold)")
    ap.add_argument("--procs", type=int, default=0, help="planner pool processes (0: the planner in this thread, with "
                    "the per-phase timer; > 0: the pool's phases, POOL_PHASES)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sig-out", default=None, help="write every job's outcome (plan / re-aim / none and its numbers)")
    ap.add_argument("--sig-ref", default=None, help="compare every job's outcome with this --sig-out file")
    ap.add_argument("--compare", action="store_true", help="pp7: after the timed passes, one pass on the per-row "
                    "reference screen (ROPLAY_PLAN_FAST=0's path) and every job's outcome compared, exactly and to 1e-6")
    ap.add_argument("--cprofile", type=int, default=0, help="also print the top N functions (cProfile, cold pass)")
    ap.add_argument("--stats", action="store_true", help="also print the planner's notes (why options were dropped)")
    ap.add_argument("--ab", default=None, choices=sorted(AB_MODES), help="12-22: warm passes alternate A / B on the "
                    "same jobs (pass 0 cold A, then A B A B ...): check_fast = swing_check.ENABLED off / on; learned = "
                    "the full planner / the fast path (lowcap_fast); pool_take = the fast path on the pool, IK only / a "
                    "whole option per process (plan_pool_take; needs --procs). Summaries warm_a / warm_b and every job's outcome "
                    "compared bit for bit")
    ap.add_argument("--equiv", type=int, default=None, help="12-22: after the timed passes, check_plan with "
                    "ROPLAY_CHECK_FAST off vs on on every plan the jobs check, and the body verdict on every sample "
                    "plus N perturbed copies of it (roplay.rally.swing_check)")
    a = ap.parse_args(argv)

    from plan_async_probe import record
    from plan_pool_check import _sig, same

    from roplay.rally.robot_play import _warm_jit

    t0 = time.perf_counter()
    rally, jobs = record(a.stage, a.points, a.seed)
    rec_s = time.perf_counter() - t0
    lc = rally.planner._obj if hasattr(rally.planner, "_obj") else rally.planner
    warm_s = _warm_jit()
    pool = None
    if a.procs > 0:
        from roplay.rally.plan_pool import PlanPool

        pool = PlanPool(lc, a.procs).attach().attach_checks(rally)
    timer = PhaseTimer()
    if pool is None:
        instrument(timer, rally)
    else:
        instrument_pool(timer)
    phases = PHASES if pool is None else POOL_PHASES
    passes = []
    sigs = []
    prof, notes = None, {}
    if a.cprofile:
        import cProfile

        prof = cProfile.Profile()
    lc.stats.clear()
    try:
        ab_sigs = {"a": None, "b": None}
        for rep in range(a.reps):
            if prof is not None and rep == 0:
                prof.enable()
            side = "b" if a.ab and rep > 0 and rep % 2 == 0 else "a"
            if a.ab:
                AB_MODES[a.ab](lc, side == "b")
            rows = []
            for i, (kind, t_apply, fn) in enumerate(jobs):
                timer.job = defaultdict(float)
                timer.stack.clear()
                c0, t = time.process_time(), time.perf_counter()
                res = fn(t_apply)
                wall = (time.perf_counter() - t) * 1e3
                cpu = (time.process_time() - c0) * 1e3
                ph = {k: v * 1e3 for k, v in timer.job.items()}
                ph["other"] = max(0.0, wall - sum(ph.values()))
                rows.append({"kind": kind, "wall_ms": wall, "cpu_ms": cpu, "phases": ph, "outcome": _sig(res)[0],
                             "side": side})
                if rep == 0:
                    sigs.append(_sig(res))
                if a.ab and rep > 0 and ab_sigs[side] is None:
                    ab_sigs.setdefault(side + "_rows", []).append(_sig(res))
            if a.ab and rep > 0 and ab_sigs[side] is None:
                ab_sigs[side] = ab_sigs.pop(side + "_rows")
            passes.append(rows)
            if rep == 0:
                notes = dict(lc.stats)
                if prof is not None:
                    prof.disable()
        if a.compare:  # the reference path on the same jobs, from the same planner state (results equal -> state equal)
            lc.fast_screen = False
            ref_sigs = [_sig(fn(t_apply)) for _, t_apply, fn in jobs]
            lc.fast_screen = True
        if a.ab:
            AB_MODES[a.ab](lc, False)
        equiv = check_equiv(rally, jobs, a.equiv, a.seed) if a.equiv is not None else None
    finally:
        timer.undo()
        if pool is not None:
            pool.close()

    def summ(rows):
        w = [r["wall_ms"] for r in rows]
        out = {"n": len(rows), "wall_ms": {"p50": pct(w, 50), "p90": pct(w, 90), "p99": pct(w, 99), "max": round(max(w), 2)},
               "cpu_ms_p50": pct([r["cpu_ms"] for r in rows], 50)}
        out["phase_ms"] = {p: {"mean": round(float(np.mean([r["phases"].get(p, 0.0) for r in rows])), 2),
                               "p50": pct([r["phases"].get(p, 0.0) for r in rows], 50),
                               "p90": pct([r["phases"].get(p, 0.0) for r in rows], 90)} for p in phases}
        # the slowest 10 % of jobs: where their time goes (the p90 is what the budget sees)
        k = max(1, len(rows) // 10)
        slow = sorted(rows, key=lambda r: -r["wall_ms"])[:k]
        out["slowest_10pct_phase_mean_ms"] = {p: round(float(np.mean([r["phases"].get(p, 0.0) for r in slow])), 2)
                                              for p in phases}
        by = defaultdict(list)
        for r in rows:
            by[r["kind"]].append(r["wall_ms"])
        out["by_kind"] = {k: {"n": len(v), "p50": pct(v, 50), "p90": pct(v, 90)} for k, v in by.items()}
        # pp9: a job that ends with nothing (no plan, no re-aim) loses nothing when it is late; the budget is for the rest
        by = defaultdict(list)
        for r in rows:
            by[r["outcome"]].append(r["wall_ms"])
        out["by_outcome"] = {k: {"n": len(v), "p50": pct(v, 50), "p90": pct(v, 90)} for k, v in by.items()}
        return out

    res = {"stage": a.stage, "points": a.points, "seed": a.seed, "jobs": len(jobs), "procs": a.procs,
           "record_s": round(rec_s, 1), "jit_warm_s": warm_s, "host": os.uname().nodename, "cpus": os.cpu_count(),
           "cold": summ(passes[0]), "warm": summ([r for p in passes[1:] for r in p]) if len(passes) > 1 else None}
    if a.ab:
        warm = [r for p in passes[1:] for r in p]
        res["ab"] = a.ab
        res["warm_a"] = summ([r for r in warm if r["side"] == "a"])
        res["warm_b"] = summ([r for r in warm if r["side"] == "b"]) if any(r["side"] == "b" for r in warm) else None
        if ab_sigs["a"] is not None and ab_sigs["b"] is not None:
            diff = [i for i, (x, y) in enumerate(zip(ab_sigs["a"], ab_sigs["b"])) if not _bits(x, y)]
            res["ab_outcomes"] = {"jobs": len(ab_sigs["a"]), "bit_identical": len(ab_sigs["a"]) - len(diff),
                                  "different": diff[:20], "plans_a": sum(x[0] == "plan" for x in ab_sigs["a"]),
                                  "plans_b": sum(x[0] == "plan" for x in ab_sigs["b"])}
    if equiv is not None:
        res["equiv"] = equiv
    if a.compare:
        exact = [i for i, (x, y) in enumerate(zip(sigs, ref_sigs)) if not _bits(x, y)]
        close = [i for i, (x, y) in enumerate(zip(sigs, ref_sigs)) if not same(x, y)]
        res["compare_reference"] = {"jobs": len(sigs), "bit_identical": len(sigs) - len(exact), "within_1e-6": len(sigs) - len(close),
                                    "different": close[:20], "last_bit_only": [i for i in exact if i not in close][:20]}
    if a.sig_out:
        Path(a.sig_out).write_text(json.dumps([[s[0]] + [np.asarray(x).tolist() for x in s[1:]] for s in sigs]))
    if a.sig_ref:
        ref = json.loads(Path(a.sig_ref).read_text())
        ref = [tuple([r[0]] + [np.asarray(x) for x in r[1:]]) for r in ref]
        n = min(len(ref), len(sigs))
        diff = [i for i in range(n) if not same(ref[i], sigs[i])]
        exact = [i for i in range(n) if not _bits(ref[i], sigs[i])]
        res["sig_compare"] = {"jobs": n, "same": n - len(diff), "bit_identical": n - len(exact), "different": diff[:20],
                              "count_ref": len(ref), "count_now": len(sigs)}
    if a.stats:
        res["planner_notes_cold"] = notes
    print(json.dumps(res, indent=1))
    if prof is not None:
        import pstats

        pstats.Stats(prof).sort_stats("tottime").print_stats(a.cprofile)
        pstats.Stats(prof).sort_stats("cumulative").print_stats(a.cprofile)
    rows = []
    for name in ("cold", "warm", "warm_a", "warm_b"):
        s = res.get(name)
        if not s:
            continue
        rows.append(f"{name}: {s['n']} jobs, wall p50/p90/p99 {s['wall_ms']['p50']}/{s['wall_ms']['p90']}/"
                    f"{s['wall_ms']['p99']} ms, cpu p50 {s['cpu_ms_p50']} ms; by outcome "
                    + ", ".join(f"{k} {v['n']}: p50/p90 {v['p50']}/{v['p90']}" for k, v in s["by_outcome"].items()))
        if "phase_ms" in s:
            rows.append("  phase            mean    p50    p90   slowest10%")
            for p in phases:
                v = s["phase_ms"][p]
                rows.append(f"  {p:<15} {v['mean']:>6} {v['p50']:>6} {v['p90']:>6} {s['slowest_10pct_phase_mean_ms'][p]:>8}")
    print("\n".join(rows))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
