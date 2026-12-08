"""Run 7 stage 2: the predictor's table bounce vs the twin's (published-contact scene), and a fit of the predictor's
table parameters (BallParams.table_e0 / table_e_slope / table_mu) to the twin's bounce. Twin only.

The twin's flight and paddle use ball_physics itself (the same air, the analytic rubber); its table contact is
MuJoCo's (a stiff soft contact + a Coulomb friction constraint), which the predictor models analytically. This
replays real incoming shots (launch records from `rally_eval --pred-log` pickles: the gentle feed and DeepMind
shots) ball-only in the scene, predicts each flight from its launch state with ball_physics, and measures the
position error before the bounce, at 0.1 / 0.2 / 0.3 s after it, and the post-bounce velocity / spin error. Then
it fits the three table numbers on half the shots (least squares on post-bounce positions) and checks the other
half.

    python scripts/analysis/bounce_fit.py DIR [DIR ...] --out results/ping_pong_run7_1208/bounce_fit.json \
        [--save-params results/ping_pong_run7_1208/ball_params_twin.json]
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np

from roplay.rally import ball_physics as bp


def twin_flight(launch, air, t_end=0.9):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from pred_error import replay

    lw = (None, 0.0, launch[0], launch[1], launch[2])
    return replay(lw, t_end, air)


def first_bounce(T, P, V):
    for i in range(1, len(T) - 1):
        if V[i - 1][2] < -0.2 and V[i + 1][2] > 0.2 and P[i][2] < 0.05 and abs(P[i][0]) <= bp.TABLE_X:
            return i
    return None


def errors(sh, prm):
    """Per shot: position error of the ball_physics flight from launch vs the twin's at bounce-relative times."""
    T, P, V, W, ib = sh
    tb = T[ib]
    _, ps, vs, ws, b = bp.fly(P[0], V[0], W[0], T[-1] - T[0], prm, dt=0.002, max_bounces=2)
    tm = np.arange(len(ps)) * 0.002
    out = {}
    for name, dt in (("pre_0.05", -0.05), ("post_0.1", 0.1), ("post_0.2", 0.2), ("post_0.3", 0.3)):
        t = tb + dt
        if t > T[-1] or t > tm[-1]:
            continue
        k = int(round(t / 0.002))
        out[name] = float(np.linalg.norm(ps[min(k, len(ps) - 1)] - P[min(int(round((t - T[0]) / 0.002)), len(P) - 1)]))
    if b:
        j = b[0] + 5  # 10 ms after the model's bounce
        i = ib + 8  # 16 ms after the twin's (its soft contact lasts a few ms)
        if j < len(vs) and i < len(V):
            out["dv_post"] = (vs[j] - V[i]).tolist()
            out["dw_post"] = (ws[j] - W[i]).tolist()
    return out


def load_shots(dirs, air_from=None):
    launches, air = [], None
    for f in sorted(x for d in dirs for x in glob.glob(str(Path(d) / "*.pkl"))):
        d = pickle.load(open(f, "rb"))
        air = air or d["air"]
        launches += [(L[2], L[3], L[4]) for L in d["launches"]]
    return launches, air


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-shots", type=int, default=400)
    ap.add_argument("--save-params", default=None)
    a = ap.parse_args()
    launches, air = load_shots(a.dirs)
    rng = np.random.default_rng(0)
    if len(launches) > a.max_shots:
        launches = [launches[i] for i in sorted(rng.choice(len(launches), a.max_shots, replace=False))]
    base = bp.BallParams(**air) if air else bp.BallParams()
    shots = []
    for L in launches:
        T, P, V, W = twin_flight(L, air)
        ib = first_bounce(T, P, V)
        if ib is None or P[ib][0] > 0:  # bounces on the robot's half only (the incoming balls)
            continue
        shots.append((T - T[0], P, V, W, ib))
    idx = rng.permutation(len(shots))
    fit_set, test_set = [shots[i] for i in idx[: len(idx) // 2]], [shots[i] for i in idx[len(idx) // 2:]]

    def table(prm, S):
        rows = [errors(s, prm) for s in S]
        res = {}
        for k in ("pre_0.05", "post_0.1", "post_0.2", "post_0.3"):
            xs = [r[k] for r in rows if k in r]
            res[k] = {"median_cm": round(100 * float(np.median(xs)), 2), "p90_cm": round(100 * float(np.percentile(xs, 90)), 2), "n": len(xs)}
        dv = np.array([r["dv_post"] for r in rows if "dv_post" in r])
        dw = np.array([r["dw_post"] for r in rows if "dw_post" in r])
        if len(dv):
            res["dv_post_mean"] = np.round(dv.mean(0), 3).tolist()
            res["dv_post_rms"] = np.round(np.sqrt((dv ** 2).mean(0)), 3).tolist()
            res["dw_post_rms"] = np.round(np.sqrt((dw ** 2).mean(0)), 1).tolist()
        return res

    def cost(x, S):
        prm = base.replace(table_e0=float(x[0]), table_e_slope=float(x[1]), table_mu=float(x[2]))
        e = [errors(s, prm) for s in S]
        return float(np.mean([r.get("post_0.1", 0) ** 2 + r.get("post_0.2", 0) ** 2 + r.get("post_0.3", 0) ** 2 for r in e]))

    from scipy.optimize import minimize

    x0 = np.array([base.table_e0, base.table_e_slope, base.table_mu])
    sub = fit_set[:120]
    opt = minimize(cost, x0, args=(sub,), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7, "maxiter": 200})
    fitted = base.replace(table_e0=float(opt.x[0]), table_e_slope=float(opt.x[1]), table_mu=float(opt.x[2]))
    res = {"shots": len(shots), "fit_shots": len(sub), "test_shots": len(test_set),
           "published": {"params": [base.table_e0, base.table_e_slope, base.table_mu], "test": table(base, test_set)},
           "fitted": {"params": [round(float(v), 4) for v in opt.x], "test": table(fitted, test_set), "cost": opt.fun,
                      "iters": int(opt.nit)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    if a.save_params:
        fitted.save(a.save_params)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
