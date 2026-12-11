"""Grip-success scorer, first version: P(the pick holds) from the grip's and the item's geometry.

Small on purpose: logistic regression over ~12 hand-made features, weights in a JSON file, numpy
only (microseconds per candidate; fine on the Thor next to the planner). It ranks the planner's
candidates through the same hook as the grip prior (`weight(option_name, kind, **item)`); the
motion gate and every planner check are unchanged.

Training data (scripts/learn/train_grip_scorer.py):
- twin rehearsals with their outcome (scripts/learn/twin_grip_data.py: several different grips per
  item; held = the pick lifted it without touching anything else);
- AgiBot World G2 teleop grips (roplay.learn.grip_stats records) as positives, weighted down:
  people's grips that worked. They have no failures, so they can only pull the scorer toward
  grips people use; they can't teach what fails.
- the robot's A3 grip log when we have a copy (same record shape as the twin's).

Features are things both sources have: tilt from vertical, where along the item's height the
grasp point sits, the item's height / width / roundness, how far it is from the shoulder.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from roplay.learn.grip_prior import tilt_from_vertical

DATA = Path(__file__).resolve().parent / "data" / "grip_scorer.json"
ROUND_KINDS = {"can", "bottle", "paper cup", "cup", "sock roll", "ball"}
MOUNT = np.array([0.09, -0.20])  # right shoulder, roughly, in base_link (m): for the reach distance
TOP_GRIP_DEPTH = 0.03  # planner's top-down grasp depth below the top (motion/stance.py)
NAMES = ["bias", "tilt", "tilt2", "hfrac", "hfrac2", "height", "width", "round", "dist", "tilt_x_round",
         "top", "raised"]


def features(tilt_deg: float, hfrac: float, height: float, width: float, round_: bool, dist: float,
             raised: bool = False) -> np.ndarray:
    t = tilt_deg / 90.0
    hf = float(np.clip(hfrac, -0.5, 2.0))
    return np.array([1.0, t, t * t, hf, hf * hf, height / 0.2, width / 0.1, float(round_), dist / 0.6,
                     t * float(round_), float(tilt_deg < 15.0), float(raised)])


def option_geometry(option_name: str, height: float) -> Dict:
    """Tilt and grasp-height fraction of a planner grip from its name (`sideT[@..][^dz]`, `topX`)."""
    n = re.sub(r"^[a-z]:", "", option_name or "")
    tilt = tilt_from_vertical(n)
    if tilt is None:
        tilt = 45.0
    m = re.search(r"\^(-?\d+)", n)
    dz = float(m.group(1)) / 1000 if m else 0.0
    if n.startswith("top"):
        hfrac = 1.0 - TOP_GRIP_DEPTH / max(height, 0.02)
    else:
        hfrac = 0.5 + dz / max(height, 0.02)
    return {"tilt": tilt, "hfrac": hfrac, "raised": dz > 0}


@dataclass
class GripScorer:
    w: np.ndarray = field(default_factory=lambda: np.zeros(len(NAMES)))
    mu: np.ndarray = field(default_factory=lambda: np.zeros(len(NAMES)))
    sd: np.ndarray = field(default_factory=lambda: np.ones(len(NAMES)))
    meta: Dict = field(default_factory=dict)

    # ---- inference
    def p(self, x: np.ndarray) -> float:
        z = (x - self.mu) / self.sd
        z[0] = 1.0
        return float(1.0 / (1.0 + math.exp(-float(z @ self.w))))

    def p_option(self, option_name: str, kind: str, height: float, width: float, center_base=None) -> float:
        g = option_geometry(option_name, height)
        dist = float(np.linalg.norm(np.asarray(center_base, float)[:2] - MOUNT)) if center_base is not None else 0.55
        return self.p(features(g["tilt"], g["hfrac"], height, width, kind in ROUND_KINDS, dist, g["raised"]))

    def weight_for_option(self, option_name: str, kind: str, height: Optional[float] = None,
                          width: Optional[float] = None, center_base=None) -> float:
        """The planner hook: a weight in [0.05, 1] (P(hold), floored)."""
        if height is None or width is None:
            from roplay.sim.tabletop import KINDS

            shape, dims, _ = KINDS.get(kind, ("cylinder", (0.035, 0.1), 0.0))
            height = dims[-1]
            width = 2 * dims[0] if shape == "cylinder" else min(dims[0], dims[1])
        return max(0.05, self.p_option(option_name, kind, height, width, center_base))

    weight = weight_for_option

    # ---- training
    @classmethod
    def fit(cls, X: np.ndarray, y: np.ndarray, sw: Optional[np.ndarray] = None, l2: float = 1.0,
            iters: int = 200, meta: Optional[Dict] = None) -> "GripScorer":
        sw = np.ones(len(y)) if sw is None else sw
        mu, sd = X.mean(0), X.std(0) + 1e-6
        mu[0], sd[0] = 0.0, 1.0
        Z = (X - mu) / sd
        w = np.zeros(X.shape[1])
        for _ in range(iters):  # Newton steps on the weighted, L2-regularised log loss
            p = 1.0 / (1.0 + np.exp(-(Z @ w)))
            g = Z.T @ (sw * (p - y)) + l2 * np.r_[0.0, w[1:]]
            H = (Z * (sw * p * (1 - p))[:, None]).T @ Z + l2 * np.diag(np.r_[1e-6, np.ones(len(w) - 1)])
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        return cls(w=w, mu=mu, sd=sd, meta=meta or {})

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        Z[:, 0] = 1.0
        return 1.0 / (1.0 + np.exp(-(Z @ self.w)))

    def save(self, path: Optional[Path] = None) -> Path:
        p = Path(path or DATA)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"names": NAMES, "w": self.w.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist(),
                                 "meta": self.meta}, indent=1))
        return p

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "GripScorer":
        d = json.loads(Path(path or DATA).read_text())
        return cls(w=np.array(d["w"]), mu=np.array(d["mu"]), sd=np.array(d["sd"]), meta=d.get("meta", {}))


def auc(y: Sequence[int], p: Sequence[float]) -> float:
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def twin_rows_to_xy(rows: List[Dict]):
    """twin_grip_data.py lines -> (X, y, groups). Unlabelled tries (no plan, crashes) are skipped."""
    X, y, g = [], [], []
    for r in rows:
        if not r.get("grip") or r["outcome"] in ("no_plan",) or r["outcome"].startswith("crash"):
            continue
        if r["outcome"] == "touched" and r.get("stage") is None:
            continue  # the pick itself went fine; something was hit later (carry / drop): not the grip's doing
        dims = r["dims"]
        if r["shape"] == "cylinder":
            width, height = 2 * dims[0], dims[1]
        else:
            width, height = min(dims[0], dims[1]), dims[2]
        geo = option_geometry(r["grip"], height)
        dist = float(np.hypot(r["x"] - MOUNT[0], r["y"] - MOUNT[1]))
        X.append(features(geo["tilt"], geo["hfrac"], height, width, r["shape"] == "cylinder", dist, geo["raised"]))
        y.append(1 if r["outcome"] == "held" else 0)
        g.append(r["seed"])
    return np.array(X), np.array(y), np.array(g)


AGIBOT_ROUND = {"bottle", "cup", "ball"}


def agibot_rows_to_x(rows: List[Dict]) -> np.ndarray:
    """grip_stats records with a measured item -> features (all positives)."""
    X = []
    for r in rows:
        it = r.get("item")
        if not r.get("ok") or not it or r.get("grasp_height_frac") is None:
            continue
        tcp = np.asarray(r["tcp"])
        # their robot stands differently: use the item's distance from the hand's arm base proxy
        # (the shoulders sit ~0.2 m to each side of the robot's centre line)
        side = -0.2 if r.get("arm") == "right" else 0.2
        dist = float(np.hypot(it["centre"][0] - 0.09, it["centre"][1] - side))
        X.append(features(r["tilt_deg"], r["grasp_height_frac"], it["height"], it["short"], r["kind"] in AGIBOT_ROUND,
                          dist, False))
    return np.array(X)
