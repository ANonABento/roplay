"""Run-3 stage 0: how close do planned swings come to the robot's own body (the IK's body model,
`Rally.body_gap`, scaled units like the route rule BODY_GAP_M)?

Runs the low-cap rallies (rally_eval's lowcap seed function, any of its options) with check_plan wrapped:
every plan check_plan accepts gets its body gap sampled every 5 ms along the plan (and at the stop pose
check_plan itself checks); the measured arm's body gap is sampled every 4th tick. Writes a JSON with the
per-plan minima and the worst plans' joint samples (a test fixture: tests/data/rally_swing_body_case.json).

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/swing_body_gap_probe.py --cap 1.0 --ready docs/research/ping_pong_run2_1206/ready_p2_c1.0.json \
        --spin-prior dm --out out/ping_pong/simv2/body_gap_c1.0.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))


def one(args):
    seed, a = args
    import numpy as np

    import rally_eval as re_
    import roplay.rally.lowcap as lc_mod
    import roplay.rally.swing as sw
    from roplay.rally.twin import RallyTwin

    rec = {"plans": [], "measured_min": [], "worst": None}
    orig = sw.check_plan
    keep_body = a.get("old_rule", False)

    def wrapped(plan, rally, lim):
        g = orig(plan, rally, lim)
        if g.ok:
            gaps, qs = [], []
            t = plan.t_start
            while t <= plan.t_end + 1e-9:
                q = plan.at(t, rally.names)
                gaps.append(rally.body_gap(q))
                qs.append([q[j] for j in rally.names])
                t += 0.005
            k = int(np.argmin(gaps))
            row = {"min_gap": round(float(gaps[k]), 4), "at_s": round(k * 0.005, 3), "dur_s": round(plan.t_end - plan.t_start, 3),
                   "where": "contact->end" if plan.t_start + k * 0.005 > plan.t_contact else "run-up",
                   "kind": plan.kind}
            rec["plans"].append(row)
            if rec["worst"] is None or row["min_gap"] < rec["worst"]["min_gap"]:
                rec["worst"] = {**row, "seed": seed, "names": list(rally.names), "dt": 0.005,
                                "t_contact_rel": round(plan.t_contact - plan.t_start, 4),
                                "q": np.round(qs, 5).tolist(), "lim": [lim.vel, lim.acc, lim.jerk]}
        return g

    sw.check_plan = wrapped
    lc_mod.check_plan = wrapped
    import roplay.rally.block as blk

    blk.check_plan = wrapped
    # the measured arm, every 4th tick
    RallyTwin_init = RallyTwin.__init__
    out = {"seed": seed}

    def patched_init(self, *x, **kw):
        RallyTwin_init(self, *x, **kw)
        r = self.rally
        if keep_body:  # the run-2 rule (no body check along swings): the cost study's baseline
            r._study_no_body_check = True
        tick0 = r.on_tick
        cnt = {"n": 0, "min": 1.0}

        def tick(now):
            tick0(now)
            cnt["n"] += 1
            if cnt["n"] % 4 == 0:
                q = dict(zip(r.names, r.robot.joint_positions(r.names)))
                cnt["min"] = min(cnt["min"], r.body_gap(q))

        r.on_tick = tick
        out["cnt"] = cnt

    RallyTwin.__init__ = patched_init
    res = re_.one_seed_lowcap((seed, a))
    return {"seed": seed, "return_rate": round(sum(b["returned"] for b in res["balls"]) / max(1, len(res["balls"])), 3),
            "faults": res["faults"], "planner_stats": res["planner_stats"], "plans": rec["plans"], "worst": rec["worst"],
            "measured_min_gap": round(out["cnt"]["min"], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11])
    ap.add_argument("--balls", type=int, default=30)
    ap.add_argument("--ready", default=None)
    ap.add_argument("--spin-prior", default=None)
    ap.add_argument("--camera-hz", type=float, default=None)
    ap.add_argument("--shots", default="gentle")
    ap.add_argument("--dm", default="data/pingpong/rallies.json")
    ap.add_argument("--old-rule", action="store_true", help="run 2's check_plan (no body check): the baseline")
    ap.add_argument("--eye", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = {"cap": a.cap, "spread": 0.15, "shots": a.shots, "planner": "lowcap", "balls": a.balls, "plan_frac": 0.93,
           "push_use": 0.8, "ready_dy": 0.0, "no_replan": False, "spin_prior": a.spin_prior, "eye": a.eye,
           "old_rule": a.old_rule,
           "camera_hz": a.camera_hz, "lc_stand": None, "ready": a.ready, "contact": "published", "predictor": "spin",
           "params": None, "lever": None, "max_hits": 8, "acc": 25.0, "jerk": 600.0, "dm": a.dm}
    with mp.Pool(len(a.seeds)) as pool:
        res = pool.map(one, [(s, cfg) for s in a.seeds])
    gaps = sorted(p["min_gap"] for r in res for p in r["plans"])
    worst = min((r["worst"] for r in res if r["worst"]), key=lambda w: w["min_gap"], default=None)
    summ = {"cap": a.cap, "camera_hz": a.camera_hz, "plans": len(gaps),
            "below_0": sum(g < 0 for g in gaps), "below_0.01": sum(g < 0.01 for g in gaps),
            "min_planned": gaps[0] if gaps else None, "p05": gaps[len(gaps) // 20] if gaps else None,
            "measured_min": min(r["measured_min_gap"] for r in res),
            "where_below_0.01": {w: sum(1 for r in res for p in r["plans"] if p["min_gap"] < 0.01 and p["where"] == w)
                                 for w in ("run-up", "contact->end")},
            "return_rate": {r["seed"]: r["return_rate"] for r in res}, "faults": [f for r in res for f in r["faults"]]}
    print(json.dumps(summ))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "seeds": res, "worst": worst}, indent=1))


if __name__ == "__main__":
    main()
