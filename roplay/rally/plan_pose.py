"""The planner's exact contact pose, predicted (12-22, pp-learnplan): a small numpy MLP distilled from the planner's own
IK, for the fast plan path's pre-check (roplay.rally.lowcap_fast). Never a pose the arm is sent to: the plan is still
built from the IK's pose and checked by swing.check_plan; this only decides which options get that IK.

Why: the planner's exact pose (`LowCapStroke._exact`: LibrarySolver -> PaddleKin.solve, mink, 8 iterations x 2 rounds
from the library pose, pulled toward the arm's posture in the null space) is 0.03-0.38 rad (max joint) from the
library pose (12-22 recorded jobs), enough to decide whether the stroke fits in the time left. The library pose as a
proxy lost 5 of 12 plans at a 10 % / 30 % limit margin. This net predicts the IK's answer from what the IK sees:

    x = [target blade centre (base frame, 3), face normal (base, 3), library pose (7), the arm's posture (7)]
    y = (IK pose - library pose) / y_sd                (7)

Format (.npz): W0.., b0.. (tanh hidden layers, linear out), x_mu, x_sd, y_sd, names. Forward pass: numpy only (no
torch on the robot venv), ~20 us a row. Trainer: `train` (Adam, numpy), used by scripts/analysis/plan_pose_train.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def features(pb: np.ndarray, nb: np.ndarray, q_lib: np.ndarray, posture: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(pb, float), np.asarray(nb, float), np.asarray(q_lib, float),
                           np.asarray(posture, float)])


class PoseNet:
    def __init__(self, W: List[np.ndarray], b: List[np.ndarray], x_mu, x_sd, y_sd, names: Sequence[str]):
        self.W, self.b = [np.asarray(w, float) for w in W], [np.asarray(v, float) for v in b]
        self.x_mu, self.x_sd, self.y_sd = (np.asarray(v, float) for v in (x_mu, x_sd, y_sd))
        self.names = list(names)

    @classmethod
    def load(cls, path) -> "PoseNet":
        z = np.load(str(path), allow_pickle=False)
        k = sum(1 for n in z.files if n.startswith("W"))
        return cls([z[f"W{i}"] for i in range(k)], [z[f"b{i}"] for i in range(k)], z["x_mu"], z["x_sd"], z["y_sd"],
                   [str(n) for n in z["names"]])

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        arrs = {f"W{i}": w for i, w in enumerate(self.W)}
        arrs.update({f"b{i}": v for i, v in enumerate(self.b)})
        np.savez(str(path), x_mu=self.x_mu, x_sd=self.x_sd, y_sd=self.y_sd, names=np.array(self.names), **arrs)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Normalised outputs (k, 7) for raw features X (k, 20)."""
        h = (np.atleast_2d(X) - self.x_mu) / self.x_sd
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.tanh(h)
        return h

    def predict(self, X: np.ndarray) -> np.ndarray:
        """The predicted IK pose (k, 7): library pose + the net's correction."""
        X = np.atleast_2d(X)
        return X[:, 6:13] + self.forward(X) * self.y_sd

    def pose(self, lc, ch, posture: Dict[str, float]) -> Optional[Dict[str, float]]:
        """The predicted exact pose for a screened choice of LowCapStroke lc (its library pose ch.q_hit), from posture."""
        from roplay.rally.lowcap import BLADE_OFF

        r = lc.rally
        n = r.swing_lib.normals[ch.face]
        pb, nb = r.table.to_base(ch.p_ball - n * BLADE_OFF), r.table.dir_to_base(n)
        names = r.names
        x = features(pb, nb, [ch.q_hit[j] for j in names], [posture[j] for j in names])
        return dict(zip(names, self.predict(x)[0].tolist()))


def train(X: np.ndarray, Y: np.ndarray, names: Sequence[str], hidden=(128, 128), epochs: int = 60, batch: int = 256,
          lr: float = 2e-3, seed: int = 0, val: float = 0.1, log=print) -> PoseNet:
    """Fit a PoseNet to IK poses Y (k, 7) from features X (k, 20) (Y as absolute poses; the net learns Y - library)."""
    rng = np.random.default_rng(seed)
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    D = Y - X[:, 6:13]
    x_mu, x_sd = X.mean(0), X.std(0) + 1e-6
    y_sd = D.std(0) + 1e-6
    Xn, Dn = (X - x_mu) / x_sd, D / y_sd
    idx = rng.permutation(len(X))
    nv = int(len(X) * val)
    vi, ti = idx[:nv], idx[nv:]
    sizes = [X.shape[1], *hidden, Y.shape[1]]
    W = [rng.standard_normal((a, c)) * np.sqrt(1.0 / a) for a, c in zip(sizes[:-1], sizes[1:])]
    b = [np.zeros(c) for c in sizes[1:]]
    params = W + b
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    L = len(W)

    def fwd(x):
        hs = [x]
        for i in range(L):
            x = x @ W[i] + b[i]
            if i < L - 1:
                x = np.tanh(x)
            hs.append(x)
        return x, hs

    for ep in range(epochs):
        a_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))
        perm = rng.permutation(ti)
        for k in range(0, len(perm), batch):
            bi = perm[k:k + batch]
            out, hs = fwd(Xn[bi])
            g = 2 * (out - Dn[bi]) / len(bi)
            gW, gb = [None] * L, [None] * L
            for i in reversed(range(L)):
                gW[i] = hs[i].T @ g
                gb[i] = g.sum(0)
                if i:
                    g = (g @ W[i].T) * (1 - hs[i] ** 2)
            step += 1
            for j, gr in enumerate(gW + gb):
                m[j] = 0.9 * m[j] + 0.1 * gr
                v[j] = 0.999 * v[j] + 0.001 * gr * gr
                params[j] -= a_lr * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
        if ep % 10 == 9 or ep == epochs - 1:
            pv = fwd(Xn[vi])[0] * y_sd
            err = np.abs(pv - D[vi]).max(1)
            log(f"  epoch {ep + 1}: val max-joint error p50 {np.median(err):.4f} p90 {np.percentile(err, 90):.4f} "
                f"p99 {np.percentile(err, 99):.4f} rad (library pose alone: p50 {np.median(np.abs(D[vi]).max(1)):.4f})")
    return PoseNet(W, b, x_mu, x_sd, y_sd, names)
