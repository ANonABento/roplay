"""Diagnostic (EVAL ONLY -- OpenTTGames is CC BY-NC-SA: nothing here is saved or shipped): is there landing
information in real hitters' body motion as the robot's head stereo would see it? Leave-one-video-out ridge
regression from the swing reader's features (same view, same keypoint noise) to the landing point, vs the
training videos' mean. If this beats the mean, the body carries the signal and the procedural hitter is what
fails to transfer; if not, these features / this view / these labels don't carry it either.

    PYTHONPATH=. python scripts/analysis/swing_read_real_cv.py --view stereo_up --t-last 0
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def main():
    from roplay.rally.human import load_clips
    from roplay.rally.swing_read import KeypointNoise, default_view, features, observe, pitched

    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="out/ping_pong/simv2/ttg/clips")
    ap.add_argument("--view", default="stereo_up", choices=["stereo", "stereo_up"])
    ap.add_argument("--t-last", type=float, default=0.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    view = pitched(default_view("stereo"), {"stereo": 0.0, "stereo_up": 0.18}[a.view])
    rng = np.random.default_rng(0)
    X, Y, G = [], [], []
    for f in sorted(glob.glob(str(Path(a.clips) / "*.json"))):
        if f.endswith(("_rows.json", "_cam.json", "report.json")):
            continue
        vid = Path(f).stem
        for c in load_clips(f[:-5]):
            land = c.outcome.get("land")
            if land is None or c.outcome.get("contact_err_px", 1e9) > 150:
                continue
            if not (land[0] < 0 and abs(land[0]) <= 1.45 and abs(land[1]) <= 0.85):
                continue
            for _ in range(a.reps):
                x = features(observe(c, view, a.t_last, KeypointNoise(), rng), view.size)
                X.append(np.nan_to_num(np.asarray(x, float).ravel()))
                Y.append(land[:2])
                G.append(vid)
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    vids = sorted(set(G))
    res = {}
    for lam in (1.0, 10.0, 100.0, 1000.0):
        pred, base = np.zeros_like(Y), np.zeros_like(Y)
        for v in vids:
            tr, te = G != v, G == v
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xt = (X[tr] - mu) / sd
            ym = Y[tr].mean(0)
            # ridge in the dual (n < d)
            Kt = Xt @ Xt.T
            alpha = np.linalg.solve(Kt + lam * len(Xt) / 100 * np.eye(len(Xt)), Y[tr] - ym)
            pred[te] = ((X[te] - mu) / sd) @ (Xt.T @ alpha) + ym
            base[te] = ym
        e, eb = np.linalg.norm(pred - Y, axis=1), np.linalg.norm(base - Y, axis=1)
        res[f"lambda {lam:g}"] = {"land_cm_med": float(np.median(e) * 100), "mean_cm_med": float(np.median(eb) * 100),
                                  "y_corr": float(np.corrcoef(pred[:, 1], Y[:, 1])[0, 1]),
                                  "x_corr": float(np.corrcoef(pred[:, 0], Y[:, 0])[0, 1]),
                                  "left_right_acc": float(np.mean(np.sign(pred[:, 1]) == np.sign(Y[:, 1])))}
    rep = {"view": a.view, "t_last": a.t_last, "strokes": len(Y) // a.reps, "videos": vids,
           "left_right_majority": float(max(np.mean(Y[:, 1] > 0), np.mean(Y[:, 1] <= 0))), "ridge_lovo": res,
           "licence": "OpenTTGames CC BY-NC-SA 4.0: eval only, nothing trained here is kept"}
    print(json.dumps(rep, indent=1))
    Path(a.out or f"out/ping_pong/simv2/read_real_cv_{a.view}_t{a.t_last:+.2f}.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
