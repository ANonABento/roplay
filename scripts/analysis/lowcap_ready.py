"""P2 lever: a ready pose for the low-cap stroke that puts the arm nearer the strokes it will need.

At 1.0 rad/s (a twin parameter) most low-cap plans are refused with "run-up: not enough time at this cap":
the arm can't get from the ready pose to the stroke's backswing pose in the ~0.3-0.5 s the ball leaves.
This script samples the gentle feed (the twin person's rally-mode targets), plans each ball with the
low-cap planner on the TRUE flight (perfect prediction: the pose the stroke wants, not eye noise), and
collects each stroke's backswing pose x_pre. It then picks the ready pose that most strokes reach in time:
the joint-space point minimising the run-up (max-joint distance to x_pre, at the cap's min-time profile)
needed past the time each ball leaves, among the backswing poses themselves and their median (all of one
arm family: the swing library's). The pick must pass the rally gate with FAST_MARGIN, the robot's
position rules and the arm-to-body gap. Twin only; the robot's profile stays at 0.3 rad/s.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/analysis/lowcap_ready.py --cap 1.0 --out out/ping_pong/p2_1206/ready_c1.0.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")


class TrueTrack:
    """The EKF interface the low-cap planner reads (t, path, path_spin), from the true flight."""

    def __init__(self, shot, prm):
        from roplay.rally import ball_physics as bp

        self.t = 0.0
        w0 = np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)
        self.ts, self.ps, self.vs, self.ws, self.b = bp.fly(shot.start, shot.vel, w0, 1.6, prm, max_bounces=2)
        self.path_spin = None

    def path(self, T):
        k = int(np.searchsorted(self.ts, T))
        self.path_spin = self.ws[:k]
        return self.ts[:k], self.ps[:k], self.vs[:k], [i for i in self.b if i < k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1.0, help="twin cap, rad/s (the robot's profile is untouched)")
    ap.add_argument("--plan-frac", type=float, default=0.93)
    ap.add_argument("--balls", type=int, default=80)
    ap.add_argument("--spread", type=float, default=0.15)
    ap.add_argument("--first-plan-s", type=float, default=0.17, help="s after the hit of the first plan (3 frames + latency)")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default="out/ping_pong/p2_1206/ready_c1.0.json")
    a = ap.parse_args()

    import roplay.rally.rally_play as rp
    from roplay.rally import lowcap as L
    from roplay.rally.swing import FAST_MARGIN, RHOS, Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin
    from roplay.robot.safety import position_violations

    tw = RallyTwin(seed=a.seed, vel_override=a.cap if a.cap > 0.3 else None, stand_name="rally_stand", contact="published")
    tw.rally_spread = a.spread
    r = tw.rally
    q_ready0 = rp.ready_pose(r)
    r.swing_lib = SwingLibrary.build_or_load(r, q_ready0)
    r.ball_prm = tw.scene.air
    lim = Limits(a.cap * a.plan_frac, 25.0, 600.0)
    lc = L.LowCapStroke(r)
    names = r.names
    rows = []
    for k in range(a.balls):
        shot = tw.human.shot_at(tw._rally_target())
        trk = TrueTrack(shot, tw.scene.air)
        now = a.first_plan_s
        cands, why = lc._candidates(trk, now, rp.LAG_S, False)
        if cands is None:
            rows.append({"ok": False, "why": why})
            continue
        opts = lc._options(cands, lim)
        ex = None
        for ch in opts[:L.MAX_EXACT]:
            ex = lc._exact(ch, cands, lim, q_ready0)
            if ex is not None:
                break
        if ex is None:
            rows.append({"ok": False, "why": "no landing option"})
            continue
        xh = np.array([ex.q_hit[j] for j in names])
        x1 = xh - ex.dq * L.CRUISE_S
        V = float(np.abs(ex.dq).max())
        Tr = max(L.RAMP_S, 1.5 * V / lim.acc * 1.2)
        x_pre = x1 - ex.dq * Tr / 2
        T = (ex.t_c - L.CRUISE_S) - (now + rp.LAG_S)  # time from the stroke's start to the cruise
        rows.append({"ok": True, "x_pre": x_pre.tolist(), "T_avail": float(T - Tr), "t_c": float(ex.t_c),
                     "p": np.round(ex.p_ball, 3).tolist()})
    good = [x for x in rows if x["ok"]]
    X = np.array([x["x_pre"] for x in good])
    Tav = np.array([x["T_avail"] for x in good])

    def need(q):  # per ball: time the run-up needs from q (cruise profile at the plan speed), minus what the ball leaves
        D = np.abs(X - np.asarray(q)[None]).max(1)
        t = np.array([min(lim.min_time(d, rho) for rho in RHOS if rho is not None) for d in D])
        return t - Tav

    def score(q):
        s = need(q)
        return float((s <= 0).mean()), float(np.median(s))

    def admissible(q):
        qd = dict(zip(names, np.asarray(q, float).tolist()))
        return not position_violations(r.kin.profile, qd) and r.gate.pose(qd, FAST_MARGIN).ok and r.body_gap(qd) >= 0.01

    x0 = np.array([q_ready0[j] for j in names])
    cands = [("default", x0), ("median", np.median(X, 0))] + [(f"stroke{i}", X[i]) for i in range(len(X))]
    for w in (0.25, 0.5, 0.75):  # the default ready pose pulled toward the median backswing
        cands.append((f"blend{w}", (1 - w) * x0 + w * np.median(X, 0)))
    scored = []
    for name, q in cands:
        if not admissible(q):
            continue
        scored.append((score(q), name, q))
    scored.sort(key=lambda s: (-s[0][0], s[0][1]))
    base = score(x0)
    best = scored[0]
    qb = dict(zip(names, best[2].tolist()))
    p, R = r.kin.fk(qb)
    out = {"cap": a.cap, "balls": a.balls, "planned": len(good), "default_reach_in_time": base[0],
           "default_median_slack_s": base[1], "pick": best[1], "pick_reach_in_time": best[0][0],
           "pick_median_slack_s": best[0][1], "q": qb, "blade_table": np.round(r.table.to_table(p), 3).tolist(),
           "face_table": np.round(r.table.R @ R[:, 2], 3).tolist(),
           "blade_default": np.round(r.table.to_table(r.kin.fk(q_ready0)[0]), 3).tolist(),
           "top5": [(n, s) for s, n, _ in scored[:5]],
           "contacts": [x["p"] for x in good]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "contacts"}, indent=1))


if __name__ == "__main__":
    main()
