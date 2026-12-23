"""How far was the planner's predicted contact (its last plan for the ball, made from the EKF track) from where the
ball really was at that instant? Per outcome of the recorded stroke (docs/research/stroke_learning_warp.md).

    $PY scripts/warp/stroke_pred_error.py --bank out/strokes/bank_natural_chain_c2.0.pkl --out results/warp/stroke_pred_error_c2.0.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import warp as wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    wp.config.quiet = True
    from roplay.rally.ball_physics import BallParams
    from roplay.sim.ping_pong_scene import PingPongScene
    from roplay.sim.warp_pingpong import WarpPingPong

    recs = [r for r in pickle.load(open(a.bank, "rb"))["records"] if r["plan"] is not None]
    n = len(recs)
    air = PingPongScene(contact="published").air or BallParams()
    w = WarpPingPong(n, contact="published", air=air)
    w.launch(np.array([r["pos"] for r in recs]), np.array([r["vel"] for r in recs]), np.array([r["spin"] for r in recs]))
    traj = []
    for _ in range(130):  # 10 ms samples (the ball alone: no paddle in this scene)
        traj.append(w.ball_pos())
        w.step(0.01)
    traj = np.stack(traj, 1)  # (n, 130, 3), sample k at k * 10 ms after the launch
    rows = []
    for i, r in enumerate(recs):
        ch = r["plan"]["ch"]
        t_launch = r["t0"] + 0.01 * r.get("delay", 0)
        s = (ch.t_c - t_launch) / 0.01
        k = int(np.clip(np.floor(s), 0, traj.shape[1] - 2))
        f = s - k
        true = (1 - f) * traj[i, k] + f * traj[i, k + 1]
        err = np.asarray(ch.p_ball) - true
        n_face = np.asarray(r["plan"].get("normal") if r["plan"].get("normal") is not None else [1, 0, 0], float)
        rows.append({"err": err, "along_face": float(err @ n_face), "lead": ch.t_c - r["plan"]["now"],
                     "returned": r["cpu"]["returned"], "touched": r["cpu"]["touched"], "shots": r["shots"]})
    out = {}
    for name, sel in (("returned", lambda x: x["returned"]), ("touched_not_returned", lambda x: x["touched"] and not x["returned"]),
                      ("missed", lambda x: not x["touched"]), ("all", lambda x: True)):
        R = [x for x in rows if sel(x)]
        if not R:
            continue
        e = np.array([np.linalg.norm(x["err"]) for x in R])
        out[name] = {"n": len(R), "pred_err_cm_median": round(float(np.median(e)) * 100, 2), "p75": round(float(np.percentile(e, 75)) * 100, 2),
                     "p90": round(float(np.percentile(e, 90)) * 100, 2),
                     "share_over_3cm": round(float(np.mean(e > 0.03)), 3),
                     "mean_err_xyz_cm": np.round(np.mean([x["err"] for x in R], 0) * 100, 2).tolist(),
                     "plan_lead_s_median": round(float(np.median([x["lead"] for x in R])), 3)}
    # outcome by prediction-error bin
    e = np.array([np.linalg.norm(x["err"]) for x in rows])
    ret = np.array([x["returned"] for x in rows])
    out["return_rate_by_err_cm"] = {f"[{lo},{hi})": [int(((e * 100 >= lo) & (e * 100 < hi)).sum()), round(float(ret[(e * 100 >= lo) & (e * 100 < hi)].mean()), 3) if ((e * 100 >= lo) & (e * 100 < hi)).any() else None]
                                    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 999))}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
