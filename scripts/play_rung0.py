"""Ping pong rung 0 ("hold the line") in the twin: N points, random zones, the person aiming at the
called zone; outcomes vs the physics, and the safety invariants. Twin only.

    .venv/bin/python scripts/play_rung0.py --points 100 --aim 0.03 --miss 0.1
    .venv/bin/python scripts/play_rung0.py --vel 1.2      # a faster simulated arm (twin only)
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.rally.schemas import RallyPhase
from roplay.rally.twin import RallyTwin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--aim", type=float, default=0.03, help="person's aim error, m (1 sigma)")
    ap.add_argument("--miss", type=float, default=0.1, help="share of shots the person messes up")
    ap.add_argument("--vel", type=float, default=None, help="twin-only joint speed override, rad/s")
    ap.add_argument("--out", default="out/ping_pong/rung0.json")
    a = ap.parse_args()

    t0 = time.time()
    tw = RallyTwin(seed=a.seed, aim_sigma=a.aim, miss_rate=a.miss, vel_override=a.vel)
    rng = np.random.default_rng(a.seed)
    others = tw.robot.profile.groups["body"] + tw.robot.profile.groups["head"] + tw.robot.profile.arms["left"].joints
    untouched = tw.robot.commanded_positions(others)
    moved_in_point = [0]
    last = [None]

    def watch(now):
        tw.tick(now)
        if tw.rally.phase == RallyPhase.POINT:
            q = tuple(tw.robot.commanded_positions(tw.rally.names))
            if last[0] is not None and q != last[0]:
                moved_in_point[0] += 1
            last[0] = q
        else:
            last[0] = None

    tw.rally.on_tick = watch
    rows = []
    for i in range(a.points):
        zone = str(rng.choice(list(tw.rally.zones)))
        t_sim = tw.robot.now()
        r = tw.rally.play_point(zone)
        tr = tw.truth
        hit = any(g in ("blade", "handle") for _, g in tr.touches)
        rows.append({"zone": zone, "outcome": r.outcome, "reason": r.abort_reason, "shot": tr.shot.kind if tr.shot else None,
                     "physics_hit": hit, "offset_est": r.contact_offset_m,
                     "offset_true": None if tr.paddle_contact is None else
                     float(np.linalg.norm((tr.paddle_contact - tr.blade_centre)[1:])),
                     "sim_s": round(tw.robot.now() - t_sim, 2)})
        print(f"{i:3d} {zone:9s} {r.outcome:12s} {rows[-1]['shot']:6s} physics_hit={hit}", flush=True)

    c = Counter(x["outcome"] for x in rows)
    aimed = [x for x in rows if x["shot"] == "aimed"]
    summary = {
        "points": len(rows), "outcomes": dict(c),
        "blocked_of_aimed": sum(x["outcome"] == "blocked" for x in aimed) / max(1, len(aimed)),
        # aimed shots only: a long ball may clip the paddle and is still the person's miss
        "agrees_with_physics": sum((x["outcome"] == "blocked") == x["physics_hit"] for x in aimed) / max(1, len(aimed)),
        "misses_called_right": sum(x["outcome"] == "human_missed" for x in rows if x["shot"] in ("net", "long"))
                               / max(1, sum(x["shot"] in ("net", "long") for x in rows)),
        "faults": tw.robot.health(),
        # over the table (the gate's 12 cm rule); "never over the table" when no corner went over it (the zones
        # sit just behind the end line): then the paddle's closest approach to the table's body is the number
        "min_table_clear_m": round(tw.min_table_clear, 3) if np.isfinite(tw.min_table_clear) else "never over the table",
        "min_table_distance_m": round(tw.min_table_distance, 3), "clearance_samples": tw.clear_samples,
        "min_net_clear_m": round(tw.min_net_clear, 3), "arm_moved_in_a_point_ticks": moved_in_point[0],
        "others_untouched": tw.robot.commanded_positions(others) == untouched,
        "vel_rad_s": tw.rally.vel, "zones": {k: v.round(3).tolist() for k, v in tw.rally.zones.items()},
        "sim_s_per_point": round(float(np.mean([x["sim_s"] for x in rows])), 2), "wall_s": round(time.time() - t0, 1),
    }
    off = [(x["offset_est"], x["offset_true"]) for x in rows if x["offset_est"] is not None and x["offset_true"] is not None]
    if off:
        summary["offset_err_m_median"] = round(float(np.median([abs(e - t) for e, t in off])), 3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"args": vars(a), "summary": summary, "points": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
