"""Ball prediction accuracy in the twin: the 6-state EKF (no spin) vs the spin-aware fit
(roplay.rally.spin_fit) and its prior variants, on shots flown in the ball scene, seen by the twin's
30 Hz eyes.

For each shot and each commit time (s after the person's hit, or s before contact with --lead), predict
where and when the ball crosses the contact plane (x = --plane, after its bounce on the robot's half) and
compare with the scene. Shots: the scripted mix (KINDS) or DeepMind's real human hits (--shots dm,
flown from where they were measured; CC-BY 4.0, roplay.rally.shot_data).

    .venv/bin/python scripts/rally_predict_eval.py --n 40 --contact published
    .venv/bin/python scripts/rally_predict_eval.py --n 120 --shots dm --pred ekf spin_fit dm_ramp
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

KINDS = {"gentle": 0.4, "topspin_drive": 0.2, "backspin_push": 0.2, "sidespin": 0.2}
HEAD = np.array([-1.95, 0.30, 0.75])  # the head camera, table frame (rally stand, roughly)
S0, K_RANGE = 0.004, 0.003  # the twin tracker's noise: sigma = S0 + K_RANGE range^2
# predictor variants: name -> SpinAwareEKF kwargs (None = the plain EKF)
PREDICTORS = {
    "ekf": None,
    "spin_fit": {},  # sigma 120 rad/s, zero mean, 2 warm iterations (the original)
    "warm6": {"warm_iters": 6},
    "ramp": {"prior": "ramp"},
    "dm": {"prior": "dm"},
    "dm_ramp": {"prior": "dm_ramp"},
    "dm_ramp_w6": {"prior": "dm_ramp", "warm_iters": 6},
    "dm_wide": {"prior": "dm_wide"},
    "sig60": {"spin_sigma": 60.0},
}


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


def make_tracks(n, seed=0, contact="published", noise=1.0, plane=-1.75, shots="mixed", dm_path=None, scene=None):
    """Shots flown in the ball scene and seen by the twin's 30 Hz eyes: a list of {kind, frames:
    [BallObservation], tc: (t, point) where the ball crosses x = plane after its bounce, bounce_t, spin}.
    shots: "mixed" (the scripted KINDS, aimed at the robot's half) or "dm" (DeepMind hits as measured).
    Shots that can't be aimed, never bounce on the robot's half or never cross the plane are skipped."""
    from roplay.rally import ball_physics as bp
    from roplay.rally.schemas import BallObservation
    from roplay.rally.sim_launcher import SHOT_TYPES, aim
    from roplay.sim.ping_pong_scene import PingPongScene

    rng = np.random.default_rng(seed)
    scene = scene or PingPongScene(contact=contact)
    world = scene.air if scene.air is not None else bp.BallParams()
    names, probs = list(KINDS), np.array(list(KINDS.values()))
    dm = None
    if shots == "dm":
        from roplay.rally.shot_data import load_dm_shots, local_spin, spin_class

        dm = load_dm_shots(dm_path or Path(__file__).resolve().parents[1] / "data" / "pingpong" / "rallies.json")
        order = rng.permutation(len(dm))
    out = []
    for i in range(n):
        if dm is not None:
            shot = dm[int(order[i % len(order)])]
            kind = "dm_" + spin_class(local_spin(shot))
        else:
            kind = names[int(rng.choice(len(names), p=probs / probs.sum()))]
            speeds, sk, mags, _ = SHOT_TYPES[kind]
            tgt = np.array([-1.42 + rng.uniform(0, 0.25), 0.30 + rng.uniform(-0.3, 0.3), 0.30])
            shot = aim(tgt, rng, speeds, spin_kind=sk, spin_mag=rng.uniform(*mags), kind=kind,
                       prm=world if contact == "published" else None)
        if shot is None:
            continue
        ts, ps, touches = truth_flight(scene, shot)
        bounce_t = None
        for t, g in touches:
            if g == "table_top":
                k = min(int(round(t / 0.002)), len(ps) - 1)
                if ps[k][0] < 0:  # on the robot's half
                    bounce_t = t
                    break
        if bounce_t is None:
            continue
        tc = crossing(ts, ps, plane, bounce_t)
        if tc is None:
            continue
        phase = rng.uniform(0, 1 / 30)
        frames = []
        for t in np.arange(phase, tc[0], 1 / 30):
            p = ps[int(round(t / 0.002))]
            if p[2] < -0.05:
                continue
            s = (S0 + K_RANGE * float(np.linalg.norm(p - HEAD)) ** 2) * max(noise, 1e-3)
            frames.append(BallObservation(stamp_s=float(t), pos_table_m=p + rng.normal(0, s, 3), cov_m2=np.eye(3) * s * s,
                                          confidence=0.95, source="sim"))
        out.append({"kind": kind, "frames": frames, "tc": tc, "bounce_t": float(bounce_t),
                    "spin": np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)})
    return out


def _all(rows):
    return np.array([np.inf if r[1] is None else r[1] for r in rows])


def _cm(x):
    return None if not np.isfinite(x) else round(float(x) * 100, 1)


def make_predictor(name, prm):
    from roplay.rally.ekf import BallEKF
    from roplay.rally.spin_fit import SpinAwareEKF

    kw = PREDICTORS[name]
    return BallEKF() if kw is None else SpinAwareEKF(prm, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--contact", choices=["soft", "published"], default="published")
    ap.add_argument("--shots", choices=["mixed", "dm"], default="mixed", help="dm: DeepMind human hits (data/pingpong/rallies.json)")
    ap.add_argument("--dm", default=None, help="DeepMind rallies.json (default data/pingpong/rallies.json)")
    ap.add_argument("--plane", type=float, default=-1.75, help="contact plane x (table frame)")
    ap.add_argument("--commits", type=float, nargs="+", default=[0.15, 0.25, 0.35, 0.45])
    ap.add_argument("--params", default=None, help="BallParams JSON for the spin-aware fit (e.g. from rally_calibrate.py)")
    ap.add_argument("--lead", action="store_true", help="--commits are s before contact, not after the hit")
    ap.add_argument("--noise", type=float, default=1.0, help="scale on the twin tracker's noise (0: perfect eyes)")
    ap.add_argument("--pred", nargs="+", default=["ekf", "spin_fit"], choices=list(PREDICTORS))
    ap.add_argument("--out", default="out/ping_pong/predict_eval.json")
    a = ap.parse_args()

    from roplay.rally import ball_physics as bp
    from roplay.sim.ping_pong_scene import PingPongScene

    scene = PingPongScene(contact=a.contact)
    world = scene.air if scene.air is not None else bp.BallParams()  # what the person aims with
    prm = bp.BallParams.load(a.params) if a.params else world  # what the spin-aware fit predicts with
    err = defaultdict(list)
    ms = defaultdict(list)  # per predictor: ms per frame (update + path), every frame
    tracks = make_tracks(a.n, a.seed, a.contact, a.noise, a.plane, a.shots, a.dm, scene=scene)
    kinds = sorted({tr["kind"] for tr in tracks})
    for tr in tracks:
        kind, frames, tc, bounce_t = tr["kind"], tr["frames"], tr["tc"], tr["bounce_t"]
        for commit in a.commits:
            if a.lead:  # commits are lead times before the ball reaches the contact plane
                commit = float(tc[0]) - commit
            seen = [f for f in frames if f.stamp_s <= commit]
            if len(seen) < 4 or commit >= tc[0] - 0.05 or commit <= 0:
                continue
            for name in a.pred:
                ekf = make_predictor(name, prm)
                for f in seen:
                    t0 = time.perf_counter()
                    ekf.update(f)
                    pts, pps, _, _ = ekf.path(1.2)  # as the planner asks, every frame
                    ms[name].append((time.perf_counter() - t0) * 1e3)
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
        for kind in kinds:
            kr = [r[1] for r in ok if r[0] == kind]
            if kr:
                by[kind] = round(float(np.median(kr)) * 100, 1)
        summary[key] = {"n": len(rows), "no_crossing": len(rows) - len(ok),
                        "median_cm": round(float(np.median([r[1] for r in ok])) * 100, 1) if ok else None,
                        "p90_cm": round(float(np.percentile([r[1] for r in ok], 90)) * 100, 1) if ok else None,
                        "within_4cm": round(float(np.mean([r[1] <= 0.04 for r in ok])), 2) if ok else None,
                        "median_abs_dt_ms": round(float(np.median([abs(r[2]) for r in ok])) * 1e3, 1) if ok else None,
                        "median_cm_by_kind": by,
                        # over every commit (a path that never crosses the plane counts as a miss: fair
                        # between predictors that fail on different shots)
                        "median_cm_all": _cm(np.median(_all(rows))), "p90_cm_all": _cm(np.percentile(_all(rows), 90)),
                        "within_5cm_all": round(float(np.mean(_all(rows) <= 0.05)), 2),
                        "within_10cm_all": round(float(np.mean(_all(rows) <= 0.10)), 2)}
    timing = {k: {"frames": len(v), "median_ms": round(float(np.median(v)), 2), "p90_ms": round(float(np.percentile(v, 90)), 2),
                  "max_ms": round(float(np.max(v)), 2)} for k, v in ms.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"args": vars(a), "tracks": len(tracks), "kinds": {k: sum(t["kind"] == k for t in tracks) for k in kinds},
                                       "summary": summary, "timing_ms_per_frame": timing}, indent=1))
    print("tracks", len(tracks), {k: sum(t["kind"] == k for t in tracks) for k in kinds})
    for k_, v in summary.items():
        print(k_, v)
    for k_, v in timing.items():
        print("timing", k_, v)


if __name__ == "__main__":
    main()
