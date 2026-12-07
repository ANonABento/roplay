"""Step 1 check: the scripted policy (today's planner strokes, as the CPU twin commanded them) gives the same
touches and returns on the Warp stroke env as in the CPU RallyTwin; and the rebuilder's zero action reproduces the
recorded commands exactly (docs/research/stroke_learning_warp.md).

    $PY scripts/warp/stroke_check.py --bank 'out/strokes/bank/natural_chain/*.pkl' --out results/warp/stroke_check.json
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import warp as wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="out/strokes/bank/natural_chain/*.pkl")
    ap.add_argument("--config", default="natural_chain")
    ap.add_argument("--rebuild", type=int, default=40, help="records to check the rebuilder on (zero + random actions)")
    ap.add_argument("--out", default="results/warp/stroke_check.json")
    a = ap.parse_args()
    wp.config.quiet = True
    from roplay.rally.stroke_residual import Rebuilder, make_lowcap
    from roplay.sim.warp_stroke_env import StrokeEnv, load_bank

    files = sorted(glob.glob(a.bank))
    bank = load_bank(files)
    out = {"files": len(files), "records": len(bank), "per_cap": {}}
    tw, _ = make_lowcap(2.0, a.config)
    for cap in sorted({r["cap"] for r in bank}):
        B = [r for r in bank if r["cap"] == cap]
        env = StrokeEnv(tw, n=len(B), bank=B, cap=cap)
        env.reset(np.arange(len(B)))
        t0 = time.perf_counter()
        res = env.run()
        wall = time.perf_counter() - t0
        cpu_t = np.array([r["cpu"]["touched"] for r in B])
        cpu_r = np.array([r["cpu"]["returned"] for r in B])
        has_plan = np.array([r["plan"] is not None for r in B])
        row = {"balls": len(B), "with_plan": int(has_plan.sum()),
               "cpu_touched": int(cpu_t.sum()), "warp_touched": int(res["touched"].sum()),
               "cpu_returned": int(cpu_r.sum()), "warp_returned": int(res["returned"].sum()),
               "same_touched": int((cpu_t == res["touched"]).sum()), "same_returned": int((cpu_r == res["returned"]).sum()),
               "cpu_return_rate": round(float(cpu_r.mean()), 3), "warp_return_rate": round(float(res["returned"].mean()), 3),
               "clipped_ticks_total": int(res["clipped"].sum()), "wall_s": round(wall, 2),
               "by_shots": {}}
        for sh in sorted({r["shots"] for r in B}):
            m = np.array([r["shots"] == sh for r in B])
            row["by_shots"][sh] = {"balls": int(m.sum()), "cpu_returned": int(cpu_r[m].sum()), "warp_returned": int(res["returned"][m].sum()),
                                   "same_returned": int((cpu_r == res["returned"])[m].sum())}
        bad = np.flatnonzero(cpu_r != res["returned"])
        row["disagree"] = [{"src": Path(B[i]["src"]).name, "t0": round(B[i]["t0"], 2), "cpu": B[i]["cpu"],
                            "warp_touched": bool(res["touched"][i]), "warp_land": np.round(res["land"][i], 3).tolist()} for i in bad[:20]]
        out["per_cap"][str(cap)] = row
        print(json.dumps({k: v for k, v in row.items() if k != "disagree"}), flush=True)
        del env
    # the rebuilder: zero action == recorded commands; random actions: how many pass build + check_plan
    for cap in sorted({r["cap"] for r in bank}):
        B = [r for r in bank if r["cap"] == cap and r["plan"] is not None][: a.rebuild]
        rb = Rebuilder(cap, a.config)
        rng = np.random.default_rng(0)
        dz, why, used, t_rb = [], Counter(), 0, []
        for i, r in enumerate(B):
            c, inf = rb.commands(i, r, np.zeros(7))
            dz.append(float(np.abs(c - r["cmd"]).max()))
            t1 = time.perf_counter()
            c2, inf2 = rb.commands(i, r, rng.uniform(-1, 1, 7))
            t_rb.append(time.perf_counter() - t1)
            used += inf2["used"]
            why[inf2["why"] or "used"] += 1
        out["per_cap"][str(cap)]["rebuild"] = {"n": len(B), "zero_action_max_cmd_diff": max(dz) if dz else None,
                                               "random_action_used": used, "why": dict(why),
                                               "s_per_rebuild_median": float(np.median(t_rb)) if t_rb else None}
        print(json.dumps(out["per_cap"][str(cap)]["rebuild"]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
