"""Ball prediction accuracy in the twin: the 6-state EKF (no spin) vs the spin-aware fit
(roplay.rally.spin_fit), on the person's shots flown in the ball scene, seen by the twin's 30 Hz eyes.

For each shot and each commit time (s after the person's hit), predict where and when the ball crosses
the contact plane (x = --plane, after its bounce on the robot's half) and compare with the scene.

    .venv/bin/python scripts/rally_predict_eval.py --n 40 --contact published
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

KINDS = {"gentle": 0.4, "topspin_drive": 0.2, "backspin_push": 0.2, "sidespin": 0.2}


def truth_flight(scene, shot, t_end=1.6, dt=0.002):
    scene.launch(shot.start, shot.vel, shot.spin)
    scene.clear_touches()
    t0 = scene.now()
    ts, ps = [0.0], [scene.ball_pos()]
    t = 0.0
    while t < t_end:
        scene.step(dt)
        t += dt
        ts.append(t)
        ps.append(scene.ball_pos())
        if ps[-1][2] < -0.2:
            break
    return np.array(ts), np.array(ps), [(t - t0, g) for t, g in scene.touches]


def crossing(ts, ps, plane, after_t):
    for i in range(1, len(ts)):
        if ts[i] > after_t and ps[i - 1][0] > plane >= ps[i][0]:
            a = (ps[i - 1][0] - plane) / (ps[i - 1][0] - ps[i][0])
            return ts[i - 1] + a * (ts[i] - ts[i - 1]), ps[i - 1] + a * (ps[i] - ps[i - 1])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contact", choices=["soft", "published"], default="published")
    ap.add_argument("--plane", type=float, default=-1.75, help="contact plane x (table frame)")
    ap.add_argument("--commits", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.45])
    ap.add_argument("--params", default=None, help="BallParams JSON for the spin-aware fit (e.g. from rally_calibrate.py)")
    ap.add_argument("--lead", action="store_true", help="--commits are s before contact, not after the hit")
    ap.add_argument("--noise", type=float, default=1.0, help="scale on the twin tracker's noise (0: perfect eyes)")
    ap.add_argument("--out", default="out/ping_pong/predict_eval.json")
    a = ap.parse_args()

    from roplay.rally import ball_physics as bp
    from roplay.rally.ekf import BallEKF
    from roplay.rally.schemas import BallObservation
    from roplay.rally.sim_launcher import SHOT_TYPES, aim
    from roplay.rally.spin_fit import SpinAwareEKF
    from roplay.sim.ping_pong_scene import PingPongScene

    rng = np.random.default_rng(a.seed)
    scene = PingPongScene(contact=a.contact)
    world = scene.air if scene.air is not None else bp.BallParams()  # what the person aims with
    prm = bp.BallParams.load(a.params) if a.params else world  # what the spin-aware fit predicts with
    head = np.array([-1.95, 0.30, 0.75])  # the head camera, table frame (rally stand, roughly)
    s0, k = 0.004, 0.003  # the twin tracker's noise: sigma = s0 + k range^2
    err = defaultdict(list)
    names, probs = list(KINDS), np.array(list(KINDS.values()))
    for _ in range(a.n):
        kind = names[int(rng.choice(len(names), p=probs / probs.sum()))]
        speeds, sk, mags, _ = SHOT_TYPES[kind]
        tgt = np.array([-1.42 + rng.uniform(0, 0.25), 0.30 + rng.uniform(-0.3, 0.3), 0.30])
        shot = aim(tgt, rng, speeds, spin_kind=sk, spin_mag=rng.uniform(*mags), kind=kind,
                   prm=world if a.contact == "published" else None)
        if shot is None:
            continue
        ts, ps, touches = truth_flight(scene, shot)
        bounce_t = next((t for t, g in touches if g == "table_top"), None)
        if bounce_t is None:
            continue
        tc = crossing(ts, ps, a.plane, bounce_t)
        if tc is None:
            continue
        phase = rng.uniform(0, 1 / 30)
        frames = []
        for t in np.arange(phase, tc[0], 1 / 30):
            p = ps[int(round(t / 0.002))]
            if p[2] < -0.05:
                continue
            s = (s0 + k * float(np.linalg.norm(p - head)) ** 2) * max(a.noise, 1e-3)
            frames.append(BallObservation(stamp_s=float(t), pos_table_m=p + rng.normal(0, s, 3), cov_m2=np.eye(3) * s * s,
                                          confidence=0.95, source="sim"))
        for commit in a.commits:
            if a.lead:  # commits are lead times before the ball reaches the contact plane
                commit = float(tc[0]) - commit
            seen = [f for f in frames if f.stamp_s <= commit]
            if len(seen) < 4 or commit >= tc[0] - 0.05 or commit <= 0:
                continue
            for name, ekf in (("ekf", BallEKF()), ("spin_fit", SpinAwareEKF(prm))):
                for f in seen:
                    ekf.update(f)
                pts, pps, _, _ = ekf.path(1.2)
                pc = crossing(pts + ekf.t, pps, a.plane, bounce_t - 0.1)
                key = f"{name}@{'lead ' if a.lead else ''}{(float(tc[0]) - commit) if a.lead else commit:.2f}"
                if pc is None:
                    err[key].append((kind, None, None))
                    continue
                err[key].append((kind, float(np.linalg.norm(pc[1][1:] - tc[1][1:])), float(pc[0] - tc[0])))
    summary = {}
    for key, rows in sorted(err.items()):
        ok = [r for r in rows if r[1] is not None]
        by = {}
        for kind in names:
            kr = [r[1] for r in ok if r[0] == kind]
            if kr:
                by[kind] = round(float(np.median(kr)) * 100, 1)
        summary[key] = {"n": len(rows), "no_crossing": len(rows) - len(ok),
                        "median_cm": round(float(np.median([r[1] for r in ok])) * 100, 1) if ok else None,
                        "p90_cm": round(float(np.percentile([r[1] for r in ok], 90)) * 100, 1) if ok else None,
                        "within_4cm": round(float(np.mean([r[1] <= 0.04 for r in ok])), 2) if ok else None,
                        "median_abs_dt_ms": round(float(np.median([abs(r[2]) for r in ok])) * 1e3, 1) if ok else None,
                        "median_cm_by_kind": by}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "summary": summary}, indent=1))
    for k_, v in summary.items():
        print(k_, v)


if __name__ == "__main__":
    main()
