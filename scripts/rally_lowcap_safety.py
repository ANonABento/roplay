"""The safety case for the low-cap stroke at a twin cap (default 1.0 rad/s): twin only, nothing on the robot.

1. Strokes: low-cap rallies in the twin (published contact, middle feed); every accepted plan kept.
2. Stop from anywhere in a stroke at an *assumed* deceleration (the G2's real decel / jerk limits are
   unknown): per plan, every 10 ms, the pose a stop at `a` rad/s^2 per joint reaches (q + qd|qd| / 2a),
   cleared by the rally gate with and without FAST_MARGIN -> how many strokes would be refused / how
   close the paddle gets, and the blade's stopping distance.
3. Stops measured in the twin: a stop word, and a person point inside the reach rule, injected when the
   paddle is at its fastest in a stroke -> measured stop time, blade travel after the trigger, clearances,
   faults (rally_play's smooth stop at the plan's acceleration limit, then hold).
4. Reach vs the person rule: the farthest paddle corner from the shoulder over every stroke vs
   `person_reach_m`, and how far the blade travels in the watch's latency / source-silence timeouts.

    .venv/bin/python scripts/rally_lowcap_safety.py --cap 1.0 --balls 20 --out out/ping_pong/lowcap/safety_c1.0.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1.0, help="twin cap, rad/s (the robot's profile is untouched)")
    ap.add_argument("--balls", type=int, default=20)
    ap.add_argument("--stops", type=int, default=8, help="stop events of each kind injected")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--decels", type=float, nargs="+", default=[2.0, 5.0, 10.0, 25.0])
    ap.add_argument("--out", default="out/ping_pong/lowcap/safety.json")
    ap.add_argument("--ready", default=None, help="ready pose JSON ({'q': ...}, scripts/analysis/lowcap_ready.py)")
    ap.add_argument("--spin-prior", default=None, help="SpinAwareEKF prior (flat / dm / ...)")
    a = ap.parse_args()

    import roplay.rally.rally_play as rp
    from roplay.rally.geometry import clearances, paddle_corners
    from roplay.rally.lowcap import LowCapStroke
    from roplay.rally.metrics import ball_rows
    from roplay.rally.swing import FAST_MARGIN, Limits
    from roplay.rally.swing_lib import SwingLibrary
    from roplay.rally.twin import RallyTwin

    cap = a.cap
    tw = RallyTwin(seed=a.seed, vel_override=None if cap <= 0.3 else cap, stand_name="rally_stand", contact="published")
    tw.rally_mode, tw.rally_spread = True, 0.15
    r = tw.rally
    if a.spin_prior:
        r.spin_prior_kind = a.spin_prior
    if a.ready:  # the P2 ready pose (scripts/analysis/lowcap_ready.py), cleared by the gate as rally_eval does
        from roplay.robot.safety import position_violations

        q_r = {k: float(v) for k, v in json.loads(Path(a.ready).read_text())["q"].items()}
        if position_violations(r.kin.profile, q_r) or not r.gate.pose(q_r, FAST_MARGIN).ok:
            raise SystemExit(f"--ready {a.ready}: refused by the gate / position rules")
        r._q_rally_ready = q_r
    r.swing_lib = SwingLibrary.build_or_load(r, rp.ready_pose(r))
    r.predictor, r.ball_prm = "spin", tw.scene.air
    lc = LowCapStroke(r).install()
    lim = Limits(0.93 * cap, 25.0, 600.0)
    names = r.names
    plans = []
    first, refine = lc.__call__, lc.refine

    def planner(*x, **k):
        p, why = LowCapStroke.__call__(lc, *x, **k)
        if p is not None:
            plans.append(p)
        return p, why

    def refine2(*x, **k):
        p = refine(*x, **k)
        if p is not None:
            plans.append(p)
        return p

    r.planner, r.refine = planner, refine2
    shoulder = np.asarray(r.gate.shoulder_table, float)
    reach = {"max_corner_from_shoulder_m": 0.0}
    tick0 = r.on_tick
    speed = {"v": 0.0}

    def tick(now):
        tick0(now)
        c = paddle_corners(tw.blade, tw.blade_R, r.cfg)
        reach["max_corner_from_shoulder_m"] = max(reach["max_corner_from_shoulder_m"], float(np.linalg.norm(c - shoulder, axis=1).max()))
        if tw.blade_prev is not None:
            speed["v"] = float(np.linalg.norm(tw.blade - tw.blade_prev) * r.rate)

    r.on_tick = tick

    # 1. strokes
    while len(ball_rows(tw.truths)) < a.balls:
        rp.play_rally(r, lim, max_hits=6)
    rows = ball_rows(tw.truths)
    played = {"balls": len(rows), "returned": sum(x["returned"] for x in rows), "plans": len(plans),
              "faults": tw.robot.health(), "min_table_clear_m": tw.min_table_clear, "min_net_clear_m": tw.min_net_clear,
              "paddle_peak_in_play_ms": tw.paddle_peak_play}

    # 2. a stop from anywhere in each stroke at an assumed deceleration
    def blade(q):
        return r.table.to_table(r.kin.fk(q)[0])

    stop_tab = {}
    for dec in a.decels:
        worst_tc, worst_nc, refused, refused_m, dist, joint_travel = np.inf, np.inf, 0, 0, [], []
        for p in plans:
            bad = bad_m = False
            t = max(p.t_start, p.t_contact - 0.6)
            while t <= p.t_end:
                qa, qb = p.at(t - 0.005, names), p.at(t + 0.005, names)
                qd = {j: (qb[j] - qa[j]) / 0.01 for j in names}
                q = p.at(t, names)
                q_stop = {j: q[j] + qd[j] * abs(qd[j]) / (2 * dec) for j in names}
                g0, gm = r.gate.pose(q_stop), r.gate.pose(q_stop, FAST_MARGIN)
                bad |= not g0.ok
                bad_m |= not gm.ok
                worst_tc, worst_nc = min(worst_tc, g0.table_clearance), min(worst_nc, g0.net_clearance)
                dist.append(float(np.linalg.norm(blade(q_stop) - blade(q))))
                joint_travel.append(max(abs(q_stop[j] - q[j]) for j in names))
                t += 0.01
            refused += bad
            refused_m += bad_m
        stop_tab[dec] = {"stop_time_s_at_plan_speed": round(lim.vel / dec, 3),
                         "blade_stop_dist_m_max": round(max(dist), 3), "blade_stop_dist_m_p90": round(float(np.percentile(dist, 90)), 3),
                         "joint_travel_rad_max": round(max(joint_travel), 3),
                         "strokes_breaking_gate": refused, "strokes_breaking_gate_plus_fast_margin": refused_m,
                         "worst_table_clear_m": round(worst_tc, 3) if np.isfinite(worst_tc) else None,
                         "worst_net_clear_m": round(worst_nc, 3) if np.isfinite(worst_nc) else None, "strokes": len(plans)}

    # 3. stops measured in the twin, injected at the stroke's speed
    events = []
    for kind in ("stop_word", "person"):
        n = 0
        tries = 0
        while n < a.stops and tries < 6 * a.stops:
            tries += 1
            st = {"armed": True, "t": None}
            base_reflex = r.reflex

            def reflex(now, st=st):
                if st["armed"] and speed["v"] > 0.6 * 1.86 * cap:  # most of the blade's top speed at this cap
                    st["armed"], st["t"] = False, now
                    st["blade"] = tw.blade.copy()
                    st["v"] = speed["v"]
                    if kind == "person":  # a hand 0.9 m from the shoulder (inside the 1.1 m rule), 0.5 s
                        tw.persons.script = [(now, now + 0.5, shoulder + np.array([0.7, -0.5, 0.2]))]
                        return None
                    return "stop (injected)"
                return base_reflex(now) if kind == "person" or st["armed"] else None

            r.reflex = reflex
            log = []
            tick1 = r.on_tick

            def tick2(now, log=log):
                tick1(now)
                log.append((now, tw.blade.copy(), speed["v"], tw.min_table_clear, tw.min_net_clear))

            r.on_tick = tick2
            mt0, mn0 = tw.min_table_clear, tw.min_net_clear
            rec = rp.play_rally(r, lim, max_hits=2)
            r.on_tick, r.reflex = tick1, base_reflex
            tw.persons.script = []
            r._hold_ticks(r._q_cmd(), 0.6)
            if st["t"] is None:
                continue
            n += 1
            after = [x for x in log if x[0] >= st["t"]]
            still = next((x for x in after if x[2] < 0.01), after[-1])
            events.append({"kind": kind, "outcome": rec.outcome, "reason": rec.abort_reason, "blade_speed_at_trigger_ms": round(st["v"], 2),
                           "stop_s": round(still[0] - st["t"], 3), "blade_travel_after_trigger_m": round(float(np.linalg.norm(still[1] - st["blade"])), 3),
                           "max_blade_dev_m": round(max(float(np.linalg.norm(x[1] - st["blade"])) for x in after), 3),
                           "notes": rec.notes[:90]})
    played["faults_after_stops"] = tw.robot.health()
    played["min_table_clear_m_all"] = tw.min_table_clear
    played["min_net_clear_m_all"] = tw.min_net_clear

    # 4. reach vs the person rule, and travel inside the watch's latency / silence timeouts
    vb = 1.86 * cap  # blade top speed at the cap (rally doc section 4.1: 1.86 m/s per rad/s at the ready pose; window max 2.75)
    lat = {f"{s}s": {"blade_m_at_top_speed": round(vb * s, 3), "plus_stop_at_25_rad_s2_m": round(vb * s + stop_tab.get(25.0, {}).get("blade_stop_dist_m_max", 0), 3)}
           for s in (0.1, 0.2, 0.5)}
    out = {"cap_rad_s": cap, "plan_vel_rad_s": lim.vel, "assumed_acc_rad_s2": lim.acc, "played": played,
           "stop_from_stroke_at_assumed_decel": stop_tab, "measured_stops": events,
           "reach": {**reach, "person_reach_m": r.cfg.person_reach_m,
                     "margin_m": round(r.cfg.person_reach_m - reach["max_corner_from_shoulder_m"], 3)},
           "travel_in_latency": lat}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
