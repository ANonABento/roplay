"""The fast plan path (roplay.rally.lowcap_fast) against the planner on the same recorded jobs (12-22, pp-learnplan).

Records the plan jobs of one twin seed (scripts/rally_eval.py lowcap, --plan-async: the deterministic worker; the eval's
own arguments after `--`), then replays every job: the planner (cold pass, then warm), then the fast path (warm), each
from the planner state the job was asked in. Per job: the outcome (plan / re-aim / none), whether the two agree, and the
wall time; summary: agreement, plans lost / gained, wall p50 / p90 per outcome and for both paths.

    ROPLAY_DATA=... OMP_NUM_THREADS=1 python scripts/analysis/plan_fast_check.py --out check.json -- <rally_eval args>

(rally_eval.py is run as a file -- runpy -- for its twin setup: its one_seed_lowcap runs here, in this process, so the
jobs' closures can be replayed.)
"""

from __future__ import annotations

import argparse
import json
import runpy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _sig(res):
    """A job's outcome in numbers: ('plan', t_contact, push, q at contact) / ('off', offset at its end) / ('none',)."""
    from roplay.rally.swing import SwingPlan

    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], str):
        what, val = res
    else:
        what, val = ("plan", res[0]) if res[0] is not None else ("none", None)
    if what == "plan" and isinstance(val, SwingPlan):
        q = val.at(val.t_contact, None)
        return ("plan", float(val.t_contact), float(val.push), np.array(list(q.values()), float))
    if what == "off" and val is not None:
        return ("off", np.array(list(val.b.values()), float))
    return ("none",)


def _same(a, b, tol=1e-6) -> bool:
    return a[0] == b[0] and all(np.allclose(x, y, atol=tol) for x, y in zip(a[1:], b[1:]))


def record(eval_args):
    """(lc, jobs): jobs = [(kind, t_apply, fn, lc._last at the ask)] of one seed of rally_eval lowcap."""
    from roplay.rally import lowcap, plan_async

    jobs, held = [], {}
    sub0, inst0 = plan_async.PlanWorker.submit, lowcap.LowCapStroke.install

    def submit(self, kind, version, t_req, fn):
        lc = held.get("lc")
        jobs.append((kind, t_req + self.budgets.get(kind, self.budget_s), fn, getattr(lc, "_last", None)))
        return sub0(self, kind, version, t_req, fn)

    def install(self):
        held["lc"] = self
        return inst0(self)

    plan_async.PlanWorker.submit, lowcap.LowCapStroke.install = submit, install
    G = runpy.run_path(str(ROOT / "scripts" / "rally_eval.py"), run_name="rally_eval_check")
    main = G["main"]
    main.__globals__["main_lowcap"] = lambda a: main.__globals__["one_seed_lowcap"]((a["seeds"][0], a))
    argv0 = sys.argv
    sys.argv = ["rally_eval.py"] + list(eval_args) + ["--out", "/dev/null"]
    try:
        main()
    except (TypeError, KeyError, AttributeError) as e:  # (main's summary after our one seed: not needed)
        print(f"(rally_eval main after the seed: {type(e).__name__}: {e})")
    finally:
        sys.argv = argv0
        plan_async.PlanWorker.submit, lowcap.LowCapStroke.install = sub0, inst0
    return held["lc"], jobs


def _run(lc, job):
    kind, t_apply, fn, last = job
    lc._last = last
    t = time.perf_counter()
    r = fn(t_apply)
    return r, (time.perf_counter() - t) * 1e3


def _margins(lc, jobs, rows, spec, pose):
    """Plans lost / time per pre-check margin pair, against the planner's outcomes in rows."""
    from roplay.rally import lowcap_fast as LF

    res = []
    for pair in spec.split(","):
        pv, pa = (float(x) for x in pair.split(":"))
        lost, diff, ms = 0, 0, []
        for job, row in zip(jobs, rows):
            LF.install(lc, pose=pose, pre_vel=pv, pre_acc=pa)
            r, w = _run(lc, job)
            lc.fast = None
            s = _sig(r)[0]
            lost += row["full"] == "plan" and s != "plan"
            diff += row["full"] != s
            ms.append(w)
        res.append({"pre_vel": pv, "pre_acc": pa, "lost": lost, "outcome_diff": diff, "ms_mean": round(float(np.mean(ms)), 2),
                    "ms_p90": pct(ms, 90)})
        print(json.dumps(res[-1]), flush=True)
    return res


def pct(v, q):
    return round(float(np.percentile(v, q)), 2) if len(v) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    ap.add_argument("--pre-vel", type=float, default=None)
    ap.add_argument("--pre-acc", type=float, default=None)
    ap.add_argument("--pose", default=None, help="the pose net (.npz, roplay.rally.plan_pose); none: the library pose")
    ap.add_argument("--margins", default=None, help="also replay the fast path at these pre-check margins: "
                    "'vel:acc,vel:acc,...' (one line each)")
    ap.add_argument("eval_args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    from roplay.rally import lowcap_fast as LF

    ev = [x for x in a.eval_args if x != "--"]
    lc, jobs = record(ev)
    lc.fast = None
    for job in jobs:  # cold pass (the Jacobian cache as a session starts)
        _run(lc, job)
    kw = {k: v for k, v in (("pre_vel", a.pre_vel), ("pre_acc", a.pre_acc)) if v is not None}
    if a.pose:
        from roplay.rally.plan_pose import PoseNet

        kw["pose"] = PoseNet.load(a.pose)
    rows = []
    for job in jobs:
        lc.fast = None
        r1, w1 = _run(lc, job)
        fp = LF.install(lc, **kw)
        r2, w2 = _run(lc, job)
        lc.fast = None
        s1, s2 = _sig(r1), _sig(r2)
        rows.append({"kind": job[0], "full": s1[0], "fast": s2[0], "same": _same(s1, s2), "ms_full": round(w1, 2),
                     "ms_fast": round(w2, 2), "fast_stats": dict(fp.stats)})
    agree = sum(r["same"] for r in rows)
    lost = sum(r["full"] == "plan" and r["fast"] != "plan" for r in rows)
    gained = sum(r["fast"] == "plan" and r["full"] != "plan" for r in rows)
    out = {"jobs": len(rows), "agree": agree, "plans_full": sum(r["full"] == "plan" for r in rows),
           "plans_fast": sum(r["fast"] == "plan" for r in rows), "plans_lost": lost, "plans_gained": gained,
           "other_diff": len(rows) - agree - lost - gained}
    for key in ("ms_full", "ms_fast"):
        v = [r[key] for r in rows]
        out[key] = {"p50": pct(v, 50), "p90": pct(v, 90), "p99": pct(v, 99), "max": pct(v, 100), "mean": round(float(np.mean(v)), 2)}
        for oc in ("plan", "off", "none"):
            w = [r[key] for r in rows if r["full"] == oc]
            out[key][oc] = {"n": len(w), "p50": pct(w, 50), "p90": pct(w, 90)}
    tot = {}
    for r in rows:
        for k, v in r["fast_stats"].items():
            tot[k] = tot.get(k, 0) + v
    out["fast_stats"] = tot
    if a.margins:
        out["margins"] = _margins(lc, jobs, rows, a.margins, kw.get("pose"))
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": out, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
