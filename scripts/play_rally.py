"""Rallies (rung 2, returns) in the twin: return rate, rally lengths, why swings weren't found, and the
safety invariants. Twin only: the arm speed is a twin parameter; the robot's profile stays at 0.3.

    .venv/bin/python scripts/play_rally.py --rallies 16 --seeds 2 7 11            # person places shots +-0.45 m
    .venv/bin/python scripts/play_rally.py --rallies 16 --seeds 2 7 11 --spread 0.15   # feeding the forehand
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def one_seed(args):
    seed, a = args
    from roplay.rally.rally_play import play_rally
    from roplay.rally.swing import Limits
    from roplay.rally.sim_launcher import MIXED
    from roplay.rally.twin import RallyTwin

    lim = Limits(a["vel"], a["acc"], a["jerk"])
    tw = RallyTwin(seed=seed, vel_override=a["cap"], camera_hz=a["camera_hz"], standoff=a["standoff"], stand_name="rally_stand",
                   shots=MIXED if a["shots"] == "mixed" else None, table_var=a["table_var"])
    tw.rally_mode, tw.rally_spread = True, a["spread"]
    if a["intent"] is not None:
        tw.read_intent(sigma=a["intent"])
    plan_ms = []
    if a["swing_lib"]:
        import time as _t

        import roplay.rally.rally_play as rp
        from roplay.rally.swing_lib import SwingLibrary

        tw.rally.swing_lib = SwingLibrary.build_or_load(tw.rally, rp.ready_pose(tw.rally))
    import roplay.rally.rally_play as rp
    import time as _t
    _orig = rp.plan_swing

    def _timed(*x, **k):
        t = _t.perf_counter()
        r = _orig(*x, **k)
        plan_ms.append((_t.perf_counter() - t) * 1e3)
        return r

    rp.plan_swing = _timed
    tw.rally.plan_stats = {}
    others = tw.robot.profile.groups["body"] + tw.robot.profile.groups["head"] + tw.robot.profile.arms["left"].joints
    untouched = tw.robot.commanded_positions(others)
    rows = []
    for _ in range(a["rallies"]):
        r = play_rally(tw.rally, lim, max_hits=a["max_hits"])
        rows.append({"outcome": r.outcome, "returns": r.rally_hits, "reason": r.abort_reason, "notes": r.notes[:80],
                     "last_shot": tw.truths[-1].shot.kind if tw.truths and tw.truths[-1].shot else None})
    return {"seed": seed, "rallies": rows, "plan_rejections": tw.rally.plan_stats, "faults": tw.robot.health(),
            "min_table_clear_m": tw.min_table_clear, "min_net_clear_m": tw.min_net_clear,
            "others_untouched": tw.robot.commanded_positions(others) == untouched,
            "corrections": getattr(tw.rally, "corrections", 0),
            "plan_ms": [round(float(x), 1) for x in plan_ms]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rallies", type=int, default=16)
    ap.add_argument("--seeds", type=int, nargs="+", default=[2, 7, 11])
    ap.add_argument("--vel", type=float, default=2.5)
    ap.add_argument("--acc", type=float, default=25.0)
    ap.add_argument("--jerk", type=float, default=600.0)
    ap.add_argument("--cap", type=float, default=3.6, help="twin-only command cap (vendor's lowest arm joint)")
    ap.add_argument("--spread", type=float, default=0.45)
    ap.add_argument("--standoff", type=float, default=None, help="twin stand: base this far behind the end line (venue rally_stand: 0.60)")
    ap.add_argument("--intent", type=float, default=None, help="robot reads the person's aim 250 ms early, +-this m (twin)")
    ap.add_argument("--swing-lib", action="store_true", help="plan with the precomputed swing library as a warm start (~20 ms a plan; the robot path)")
    ap.add_argument("--workers", type=int, default=3, help="processes (the Mac is shared: keep it small)")
    ap.add_argument("--shots", choices=["gentle", "mixed"], default="gentle", help="the twin person's repertoire")
    ap.add_argument("--table-var", action="store_true", help="vary the table's bounce / grip per seed")
    ap.add_argument("--camera-hz", type=float, default=None, help="twin-only camera rate (the G2's head is 30)")
    ap.add_argument("--max-hits", type=int, default=8)
    ap.add_argument("--out", default="out/ping_pong/rally.json")
    a = vars(ap.parse_args())
    t0 = time.time()
    with mp.Pool(min(a["workers"], len(a["seeds"]))) as pool:
        res = pool.map(one_seed, [(s, a) for s in a["seeds"]])
    rallies = [r for s in res for r in s["rallies"]]
    returns = sum(r["returns"] for r in rallies)
    balls = returns + len(rallies)  # every rally ends on one ball that wasn't returned (or the cap)
    ends = Counter(f"{r['outcome']}: {r['notes'].split(':')[0]}" if r["outcome"] != "returned" else "returned (cap)"
                   for r in rallies)
    rej = Counter()
    for s in res:
        rej.update(s["plan_rejections"])
    summary = {
        "balls": balls, "returns": returns, "return_rate": round(returns / max(1, balls), 3),
        "longest_rally": max(r["returns"] for r in rallies), "rally_lengths": dict(Counter(r["returns"] for r in rallies)),
        "ends": dict(ends),
        "no_swing_per_ball": dict(Counter(r["notes"].split("no swing: ")[1].split(" (")[0].split(" |")[0].split(";")[0]
                                          for r in rallies if "no swing: " in r["notes"])),
        "why_no_swing_top": rej.most_common(6),  # per candidate contact point tried (a ball tries several)
        "faults": [f for s in res for f in s["faults"]],
        "min_table_clear_m": round(min(s["min_table_clear_m"] for s in res), 3),
        "min_net_clear_m": round(min(s["min_net_clear_m"] for s in res), 3),
        "others_untouched": all(s["others_untouched"] for s in res),
        "corrections": sum(s["corrections"] for s in res), "wall_s": round(time.time() - t0, 1),
        "plan_ms_median_p90_max": [round(float(f(sum((s["plan_ms"] for s in res), []) or [0])), 1)
                                   for f in (np.median, lambda x: np.percentile(x, 90), np.max)],
    }
    out = Path(a["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": a, "summary": summary, "seeds": res}, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
