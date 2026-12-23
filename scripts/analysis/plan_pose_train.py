"""Train roplay.rally.plan_pose's net on plan_pose_data.py files (12-22, pp-learnplan).

    python scripts/analysis/plan_pose_train.py d1.npz d2.npz ... --out results/pp_1222/pp-learnplan/pose_net.npz
Prints the held-out error (max over joints, rad) of the net and of the library pose alone; --test files are scored only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load(paths):
    X, Y, R, names = [], [], [], None
    for p in paths:
        z = np.load(p)
        X.append(z["X"])
        Y.append(z["Y"])
        R.append(z["recorded"])
        names = [str(n) for n in z["names"]]
    return np.concatenate(X), np.concatenate(Y), np.concatenate(R), names


def _q(v):
    return {k: round(float(np.percentile(v, p)), 4) for k, p in (("p50", 50), ("p90", 90), ("p99", 99))}


def errs(net, X, Y):
    e = np.abs(net.predict(X) - Y).max(1)
    b = np.abs(X[:, 6:13] - Y).max(1)
    return {"n": int(len(e)), "net": _q(e), "library": _q(b)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", nargs="+")
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args(argv)
    from roplay.rally.plan_pose import train

    X, Y, R, names = load(a.data)
    print(f"train: {len(X)} rows ({int(R.sum())} from play)")
    net = train(X, Y, names, hidden=tuple(a.hidden), epochs=a.epochs)
    net.save(a.out)
    rep = {"train_rows": int(len(X)), "hidden": a.hidden, "epochs": a.epochs, "train": errs(net, X, Y)}
    if a.test:
        Xt, Yt, Rt, _ = load(a.test)
        rep["test"] = errs(net, Xt, Yt)
        if Rt.sum():
            rep["test_from_play"] = errs(net, Xt[Rt == 1], Yt[Rt == 1])
    print(json.dumps(rep, indent=1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
