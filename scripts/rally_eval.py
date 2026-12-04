"""Rallies in the twin with per-ball metrics (return rate by shot kind, speed, spin, placement), the ball
scene's contact model, the predictor, and the arm's speed cap as options. Twin only: the robot's profile
stays at 0.3 rad/s.

    .venv/bin/python scripts/rally_eval.py --contact published --predictor spin --shots mixed --out out/ping_pong/eval_pub_spin.json
    .venv/bin/python scripts/rally_eval.py --vel 1.0 --spread 0.15 --out out/ping_pong/eval_cap1.0.json   # a lower cap
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path


def one_seed(args):
    seed, a = args
    import roplay.rally.rally_play as rp
    from roplay.rally import ball_physics as bp
    from roplay.rally.metrics import ball_rows
    from roplay.rally.sim_launcher import MIXED
    from roplay.rally.swing import Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=seed, vel_override=a["cap"], stand_name="rally_stand", contact=a["contact"],
                   shots=MIXED if a["shots"] == "mixed" else None)
    tw.rally_mode, tw.rally_spread = True, a["spread"]
    tw.rally.swing_lib = SwingLibrary.build_or_load(tw.rally, rp.ready_pose(tw.rally))
    if a["predictor"] == "spin":
        tw.rally.predictor = "spin"
        tw.rally.ball_prm = bp.BallParams.load(a["params"]) if a["params"] else (tw.scene.air or bp.BallParams())
    if a["lever"] is not None:
        import roplay.rally.swing as sw

        sw.LEVER = a["lever"]
    tw.rally.plan_stats = {}
    lim = Limits(a["vel"], a["acc"], a["jerk"])
    rallies = []
    for _ in range(a["rallies"]):
        r = rp.play_rally(tw.rally, lim, max_hits=a["max_hits"])
        rallies.append({"outcome": r.outcome, "returns": r.rally_hits, "notes": r.notes[:80]})
    return {"seed": seed, "rallies": rallies, "balls": ball_rows(tw.truths, float(tw.rally.zones["middle"][1])),
            "faults": tw.robot.health(), "min_table_clear_m": tw.min_table_clear, "plan_rejections": tw.rally.plan_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rallies", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11])
    ap.add_argument("--vel", type=float, default=2.5, help="swing speed limit, rad/s (twin only)")
    ap.add_argument("--acc", type=float, default=25.0)
    ap.add_argument("--jerk", type=float, default=600.0)
    ap.add_argument("--cap", type=float, default=3.6, help="twin-only command cap")
    ap.add_argument("--spread", type=float, default=0.45)
    ap.add_argument("--shots", choices=["gentle", "mixed"], default="gentle")
    ap.add_argument("--contact", choices=["soft", "published"], default="soft")
    ap.add_argument("--predictor", choices=["ekf", "spin"], default="ekf")
    ap.add_argument("--params", default=None, help="BallParams JSON for the spin predictor")
    ap.add_argument("--lever", type=float, default=None, help="planner push pre-screen, m/s per rad/s (swing.LEVER, default 0.6)")
    ap.add_argument("--max-hits", type=int, default=8)
    ap.add_argument("--workers", type=int, default=3, help="processes (the Mac is shared: <= 3)")
    ap.add_argument("--out", default="out/ping_pong/rally_eval.json")
    a = vars(ap.parse_args())
    from roplay.rally.metrics import breakdown

    t0 = time.time()
    with mp.Pool(min(a["workers"], 3, len(a["seeds"]))) as pool:
        res = pool.map(one_seed, [(s, a) for s in a["seeds"]])
    rallies = [r for s in res for r in s["rallies"]]
    balls = [b for s in res for b in s["balls"]]
    returns = sum(r["returns"] for r in rallies)
    n_balls = returns + len(rallies)
    summary = {"balls": n_balls, "returns": returns, "return_rate": round(returns / max(1, n_balls), 3),
               "longest_rally": max(r["returns"] for r in rallies),
               "ends": dict(Counter(r["outcome"] for r in rallies)),
               "per_ball": breakdown(balls), "faults": [f for s in res for f in s["faults"]],
               "min_table_clear_m": round(min(s["min_table_clear_m"] for s in res), 3), "wall_s": round(time.time() - t0, 1)}
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps({"args": a, "summary": summary, "seeds": res}, indent=1, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != "per_ball"}))
    for dim, bins in summary["per_ball"].items():
        print(" ", dim, bins)


if __name__ == "__main__":
    main()
