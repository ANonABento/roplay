"""Run 7 stage 2: fit the predictor's table bounce to the twin's published-contact table (twin only).

Random incoming balls over the in-play range (horizontal 3-8 m/s toward the robot, falling 0.5-3 m/s, topspin
-120..+220 rad/s, sidespin +-60) are flown ball-only in the twin's scene (MuJoCo soft table contact + Coulomb
friction constraint, ball_physics air) and by ball_physics.fly (instant rigid-ball impact). Error = the model's
position vs the twin's at 0.1 / 0.2 / 0.3 s after the bounce (the window the planner's contact sits in), median and
p90, on a held-out half. Parameter sets fitted (Nelder-Mead on the fit half):

  published  table_e0 0.98, e_slope 0.02, mu 0.25 (the predictor today)
  fit3       e0, e_slope, mu
  fit5       + table_k (the friction's spin coupling) + table_dz (the bounce plane under the radius: a soft
             contact's sink / delay)

Optionally checked on real launches too (`--launch-dirs`: rally_eval --pred-log pickles).

    python scripts/analysis/bounce_study.py --out results/ping_pong_run7_1208/bounce_study.json \
        --save-params results/ping_pong_run7_1208/ball_params_twin.json [--launch-dirs DIR ...]
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from roplay.rally import ball_physics as bp  # noqa: E402

NAMES5 = ("table_e0", "table_e_slope", "table_mu", "table_k", "table_dz")


def synth(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        vh = rng.uniform(3.0, 8.0)
        hd = np.radians(rng.uniform(-12, 12))
        v = np.array([-vh * np.cos(hd), vh * np.sin(hd), -rng.uniform(0.5, 3.0)])
        p = np.array([rng.uniform(-0.25, 0.05), rng.uniform(-0.4, 0.4), rng.uniform(0.15, 0.35)])
        h = np.array([v[0], v[1], 0.0]) / vh
        top_axis = np.cross([0, 0, 1.0], h)
        w = rng.uniform(-120, 220) * top_axis + np.array([0, 0, rng.uniform(-60, 60)]) + rng.uniform(-30, 30) * h
        out.append((p, v, w))
    return out


def twin_one(args):
    from pred_error import replay

    (p, v, w), air = args
    T, P, V, W = replay((None, 0.0, p, v, w), 0.75, air)
    ib = None
    for i in range(1, len(T) - 1):
        if V[i - 1][2] < -0.2 and V[i + 1][2] > 0.2 and P[i][2] < 0.05:
            ib = i
            break
    if ib is None or abs(P[ib][0]) > bp.TABLE_X or abs(P[ib][1]) > bp.TABLE_Y:
        return None
    return T - T[0], P, ib


def errs(sh, prm):
    T, P, ib = sh
    _, ps, _, _, _ = bp.fly(P[0], (P[1] - P[0]) * 0 + sh_v0(sh), sh_w0(sh), T[-1], prm, dt=0.002, max_bounces=2)
    out = []
    for dt in (0.1, 0.2, 0.3):
        i = ib + int(round(dt / 0.002))
        if i < len(P) and i < len(ps):
            out.append(float(np.linalg.norm(ps[i] - P[i])))
        else:
            out.append(np.nan)
    return out


_V0, _W0 = {}, {}


def sh_v0(sh):
    return _V0[id(sh)]


def sh_w0(sh):
    return _W0[id(sh)]


def table(shots, prm):
    E = np.array([errs(s, prm) for s in shots])
    res = {}
    for j, dt in enumerate((0.1, 0.2, 0.3)):
        x = E[:, j][~np.isnan(E[:, j])]
        res[f"post_{dt}"] = {"median_cm": round(100 * float(np.median(x)), 2), "p90_cm": round(100 * float(np.percentile(x, 90)), 2), "n": int(len(x))}
    return res, E


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-params", default=None)
    ap.add_argument("--launch-dirs", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-real", type=int, default=600)
    ap.add_argument("--fit-on", choices=["real", "synthetic"], default="real",
                    help="fit on half of the real launches (the in-play distribution; default) or the synthetic set")
    a = ap.parse_args()
    base = bp.BallParams()
    air = dict(base.__dict__)
    inc = synth(a.n, 7)
    real = []
    for f in sorted(x for d in a.launch_dirs for x in glob.glob(str(Path(d) / "*.pkl"))):
        d = pickle.load(open(f, "rb"))
        real += [(L[2], L[3], L[4]) for L in d["launches"]]
    if len(real) > a.max_real:
        rng = np.random.default_rng(1)
        real = [real[i] for i in sorted(rng.choice(len(real), a.max_real, replace=False))]
    with mp.Pool(a.workers) as pool:
        sims = pool.map(twin_one, [(x, air) for x in inc + real])
    shots, rshots = [], []
    for k, (x, s) in enumerate(zip(inc + real, sims)):
        if s is None:
            continue
        _V0[id(s)], _W0[id(s)] = x[1], x[2]
        (shots if k < len(inc) else rshots).append(s)
    if a.fit_on == "real" and len(rshots) >= 40:
        fit, rtest = rshots[: len(rshots) // 2], rshots[len(rshots) // 2:]
        test = shots  # the synthetic set: a wider-range check
    else:
        fit, test = shots[: len(shots) // 2], shots[len(shots) // 2:]
        rtest = rshots

    def cost(x, names, S):
        # robust: errors clipped at 10 cm (a ball the model sends into a second bounce / off the edge inside the window
        # shouldn't steer the fit), all three horizons
        prm = base.replace(**{n: float(v) for n, v in zip(names, x)})
        E = np.array([errs(s, prm) for s in S])
        return float(np.nanmean(np.minimum(E, 0.10) ** 2))

    from scipy.optimize import minimize

    res = {"synthetic_shots": len(shots), "real_launch_shots": len(rshots), "fit_on": a.fit_on, "fit": len(fit), "sets": {}}
    sets = {"published": (), "fit3": NAMES5[:3], "fit5": NAMES5}
    best = None
    for name, names in sets.items():
        if names:
            x0 = np.array([getattr(base, n) for n in names])
            opt = minimize(cost, x0, args=(names, fit[:200]), method="Nelder-Mead",
                           options={"xatol": 1e-4, "fatol": 1e-9, "maxiter": 600, "maxfev": 900})
            prm = base.replace(**{n: float(v) for n, v in zip(names, opt.x)})
        else:
            prm = base
        tt, _ = table(test, prm)
        row = {"params": {n: round(float(getattr(prm, n)), 5) for n in NAMES5}, "synthetic": tt}
        if rtest:
            row["real_launches_test"], _ = table(rtest, prm)
        res["sets"][name] = row
        best = prm
        print(name, json.dumps(row))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.save_params:
        best.save(a.save_params)


if __name__ == "__main__":
    main()
