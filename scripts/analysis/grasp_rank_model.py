"""A first tiny grip-ranking model on the proposer's labels (docs/research/grasp_proposer_warp_design.md). OFFLINE.
Not wired into the runtime: it only measures how much earlier the first stage-2 pass would come with a learned order.

    PYTHONPATH=. python scripts/analysis/grasp_rank_model.py --labels out/glab/run1 --out out/glab/run1/model.json

Inputs per grip: the grip's parameters (arm, tilt, turn off the bearing, finger direction, roll, height on the item and
over its half height, depth, top-down) and the item's (kind, shape, size, the eyes' spread, where it stands from the
robot, the bin's offset, the nearest other item). No scene crops yet (the design's 3-D conv trunk): this is the
"grip + item params only" baseline.

Target: the grip passes stage 1 (kept through its exact checks) AND stage 2 (_verify) -- what the runtime needs first.
Split by look (held-out looks never seen in training). Gradient-boosted trees (scikit-learn, BSD-3).

Measured on the held-out looks, today's hand order vs the model's:
- stage 1's lazy work: grips walked (grasp IKs solved, best first) before the first / the 12th stage-2-passing grip;
- stage 2: _verify calls (and their measured time) before the first pass, over the grips stage 1 keeps, in the hand's
  final order (the planner's sort) vs the model's.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

KINDS = ("can", "bottle", "cube", "sock roll")


def load(labels):
    sh = Path(labels) / "shards"
    out = []
    for p in sorted(sh.glob("*.json")):
        m = json.loads(p.read_text())
        if m.get("status") != "ok" or not m.get("n"):
            continue
        out.append((m, dict(np.load(p.with_suffix(".npz")))))
    return out


def features(m, z):
    n = m["n"]
    it = m.get("item_meas") or {}
    dims = list(it.get("dims") or [0, 0, 0])
    cyl = it.get("shape") == "cylinder"
    if cyl:
        sx = sy = 2 * dims[0]
        sz = dims[1]
    else:
        sx, sy, sz = (dims + [0, 0, 0])[:3]
    cb = z["center_b"].astype(float)
    dist = math.hypot(cb[0], cb[1])
    bear = math.atan2(cb[1], cb[0])
    binr = np.array(m.get("bin") or [np.nan, np.nan])
    tu = z["turn"].astype(float)
    ft = z["fturn"].astype(float)
    h = z["height"].astype(float)
    cols = {
        "arm_r": z["arm"], "tilt": z["tilt"], "top": z["top"], "height": h, "height_rel": h / max(sz / 2, 1e-3),
        "turn": tu, "turn_cos": np.cos(tu), "turn_sin": np.sin(tu), "fturn_cos": np.cos(ft), "fturn_sin": np.sin(ft),
        "roll": z["roll"], "depth": z["depth"], "lean": z["lean"],
        # (the turn as the arm sees it: mirrored for the left arm)
        "turn_arm": np.where(z["arm"] == 1, tu, -tu),
        "approach_z": z["approach_b"][:, 2],
        "item_x": np.full(n, cb[0]), "item_y": np.full(n, cb[1]), "item_z": np.full(n, cb[2]),
        "item_dist": np.full(n, dist), "item_bear": np.full(n, bear),
        "item_y_arm": np.where(z["arm"] == 1, -cb[1], cb[1]),  # (toward the arm's side: +)
        "size_x": np.full(n, sx), "size_y": np.full(n, sy), "size_z": np.full(n, sz), "round": np.full(n, float(cyl)),
        "width": np.full(n, min(sx, sy)), "sigma": np.full(n, float(it.get("sigma") or m.get("pose_std") or 0.0)),
        "clutter": np.full(n, float(m.get("clutter_min_m", 9.0))), "n_items": np.full(n, float(m.get("n_items", 1))),
        "bin_dx": np.full(n, binr[0] - it.get("x", np.nan)), "bin_dy": np.full(n, binr[1] - it.get("y", np.nan)),
    }
    for k in KINDS:
        cols[f"kind_{k}"] = np.full(n, float(m.get("kind") == k))
    names = list(cols)
    X = np.stack([np.asarray(cols[k], float) for k in names], 1)
    return X, names


def first_hit(order, y):
    """1-based position of the first positive in `order` (inf: none)."""
    hit = np.flatnonzero(y[order])
    return float(hit[0] + 1) if len(hit) else math.inf


def kth_hit(order, y, k):
    hit = np.flatnonzero(y[order])
    return float(hit[k - 1] + 1) if len(hit) >= k else math.inf


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    data = load(a.labels)
    rng = np.random.default_rng(a.seed)
    looks = [m["look"] for m, _ in data]
    gen = [i for i, l in enumerate(looks) if not l.startswith("look_")]
    test = set(rng.permutation(gen)[:int(round(a.test_frac * len(gen)))].tolist())
    test |= {i for i, l in enumerate(looks) if l.startswith("look_")}  # the robot days' looks: held out always
    Xs, ys, gs = [], [], []
    for i, (m, z) in enumerate(data):
        X, names = features(m, z)
        y = ((z["stage1"] == 0) & (z["stage2"] == 1)).astype(int)
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(len(y), i))
    X, y, g = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
    tr = ~np.isin(g, list(test))
    t0 = time.perf_counter()
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                         random_state=0)
    clf.fit(X[tr], y[tr])
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = clf.predict_proba(X)[:, 1]
    t_pred = (time.perf_counter() - t0) / len(X)
    res = {"n_train_grips": int(tr.sum()), "n_test_grips": int((~tr).sum()), "pos_rate_train": float(y[tr].mean()),
           "n_train_looks": len(data) - len(test), "n_test_looks": len(test), "fit_s": t_fit,
           "predict_us_per_grip": t_pred * 1e6, "features": names}
    try:
        res["auc_test"] = float(roc_auc_score(y[~tr], p[~tr]))
        pre_all = np.concatenate([z["pre_score"] for _, z in data])
        res["auc_test_hand_pre_score"] = float(roc_auc_score(y[~tr], pre_all[~tr]))
    except ValueError:
        pass
    rows = []
    for i in sorted(test):
        m, z = data[i]
        sel = g == i
        yi, pi = y[sel], p[sel]
        if not yi.any():
            rows.append({"look": m["look"], "pos": 0})
            continue
        n = len(yi)
        hand1 = np.argsort(-z["pre_score"], kind="stable")  # stage 1's pre-IK order today (the prior off)
        mod1 = np.argsort(-pi, kind="stable")
        # stage 2: the grips stage 1 keeps, hand's final order (the planner's sort) vs the model's
        kept = np.array(m["hand_order"], int)
        s2 = (z["stage2"][kept] == 1)
        ms = np.nan_to_num(z["stage2_ms"][kept].astype(float))
        mo = np.argsort(-pi[kept], kind="stable")

        def calls(order):
            hit = np.flatnonzero(s2[order])
            return (float(hit[0] + 1), float(ms[order][:hit[0] + 1].sum() / 1e3)) if len(hit) else (math.inf, math.inf)

        hc, ht = calls(np.arange(len(kept)))
        mc, mt = calls(mo)
        rows.append({"look": m["look"], "kind": m["kind"], "n": n, "pos": int(yi.sum()), "kept": int(len(kept)),
                     "s1_first_hand": first_hit(hand1, yi), "s1_first_model": first_hit(mod1, yi),
                     "s1_12th_hand": kth_hit(hand1, yi, 12), "s1_12th_model": kth_hit(mod1, yi, 12),
                     "s2_calls_hand": hc, "s2_calls_model": mc, "s2_s_hand": ht, "s2_s_model": mt})
    res["looks"] = rows
    ok = [r for r in rows if r.get("pos")]

    def med(k):
        v = np.array([r[k] for r in ok], float)
        v = v[np.isfinite(v)]
        return {"median": float(np.median(v)) if len(v) else None, "mean": float(v.mean()) if len(v) else None,
                "n": int(len(v))}

    res["summary"] = {k: med(k) for k in ("s1_first_hand", "s1_first_model", "s1_12th_hand", "s1_12th_model",
                                          "s2_calls_hand", "s2_calls_model", "s2_s_hand", "s2_s_model")}
    res["summary"]["looks_with_pass"] = len(ok)
    res["summary"]["s2_model_earlier"] = sum(r["s2_calls_model"] < r["s2_calls_hand"] for r in ok)
    res["summary"]["s2_model_later"] = sum(r["s2_calls_model"] > r["s2_calls_hand"] for r in ok)
    res["summary"]["s1_12th_within_256_hand"] = sum(r["s1_12th_hand"] <= 256 for r in ok)
    res["summary"]["s1_12th_within_256_model"] = sum(r["s1_12th_model"] <= 256 for r in ok)
    imp = None
    try:
        from sklearn.inspection import permutation_importance

        te = ~tr
        idx = np.flatnonzero(te)
        idx = idx[rng.permutation(len(idx))[:20000]]
        pi_ = permutation_importance(clf, X[idx], y[idx], scoring="roc_auc", n_repeats=3, random_state=0)
        imp = sorted(zip(names, pi_.importances_mean.tolist()), key=lambda t: -t[1])[:12]
    except Exception:  # noqa: BLE001
        pass
    res["importance_top"] = imp
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("looks", "features")}, indent=1))
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
