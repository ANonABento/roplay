"""Train and check the grip-success scorer (roplay.learn.grip_scorer).

    python scripts/learn/train_grip_scorer.py --twin twin_grips.jsonl [--agibot t87262_01.jsonl ...] \
        [--agibot-weight 0.2] [--out roplay/learn/data/grip_scorer.json]

Held-out check: seeds are split into 5 folds (a table never sits in train and test at once).
Reports accuracy, AUC and the base rate per fold, for twin-only and twin + AgiBot positives, then
fits the final model on everything.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.learn.grip_scorer import GripScorer, agibot_rows_to_x, auc, twin_rows_to_xy  # noqa: E402


def load(paths):
    return [json.loads(ln) for p in paths for ln in Path(p).read_text().splitlines() if ln.strip()]


def cv(X, y, g, Xa, wa, folds=5, l2=1.0):
    seeds = np.unique(g)
    rng = np.random.default_rng(0)
    rng.shuffle(seeds)
    parts = np.array_split(seeds, folds)
    P = np.zeros(len(y))
    for te in parts:
        m = np.isin(g, te)
        Xtr, ytr, sw = X[~m], y[~m], np.ones((~m).sum())
        if Xa is not None and len(Xa) and wa > 0:
            Xtr = np.vstack([Xtr, Xa])
            ytr = np.r_[ytr, np.ones(len(Xa))]
            sw = np.r_[sw, np.full(len(Xa), wa)]
        P[m] = GripScorer.fit(Xtr, ytr, sw, l2=l2).predict(X[m])
    return {"n": int(len(y)), "base_rate_held": round(float(y.mean()), 3),
            "acc@0.5": round(float(((P > 0.5) == y).mean()), 3),
            "acc_majority": round(float(max(y.mean(), 1 - y.mean())), 3),
            "auc": round(auc(y, P), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", nargs="+", required=True)
    ap.add_argument("--agibot", nargs="*", default=[])
    ap.add_argument("--agibot-weight", type=float, default=0.2)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    X, y, g = twin_rows_to_xy(load(a.twin))
    Xa = agibot_rows_to_x(load(a.agibot)) if a.agibot else None
    res = {"twin_only": cv(X, y, g, None, 0.0, l2=a.l2)}
    if Xa is not None:
        res[f"twin+agibot(w={a.agibot_weight})"] = cv(X, y, g, Xa, a.agibot_weight, l2=a.l2)
        res["agibot_positives"] = int(len(Xa))
    print(json.dumps(res, indent=1))
    if a.out:
        Xtr, ytr, sw = X, y, np.ones(len(y))
        if Xa is not None and a.agibot_weight > 0:
            Xtr, ytr, sw = np.vstack([X, Xa]), np.r_[y, np.ones(len(Xa))], np.r_[sw, np.full(len(Xa), a.agibot_weight)]
        sc = GripScorer.fit(Xtr, ytr, sw, l2=a.l2, meta={"cv": res, "twin_files": [Path(p).name for p in a.twin],
                                                          "agibot_files": [Path(p).name for p in a.agibot],
                                                          "agibot_weight": a.agibot_weight})
        print(sc.save(Path(a.out)))


if __name__ == "__main__":
    main()
