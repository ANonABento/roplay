"""A split step for the low-cap stroke (run 6, twin only, opt-in): wait in the natural ready pose, and as soon as
the ball is read (the first fresh frames of an incoming track, before the settled first plan), glide toward the
backswing pose the predicted contact will want -- a person's split step. The low-cap stroke's main loss at a slow
cap is "run-up: not enough time" (the arm must get from the ready pose to the stroke's backswing pose x_pre); the
split step starts that move ~0.1 s earlier, from a guess.

The guess: the ready study (scripts/analysis/natural_ready.py) planned `--balls` gentle balls on the true flight and
kept each stroke's contact point and backswing pose. Here the track's first prediction gives the ball's point in the
contact window; the K nearest study contacts (y, z) give the pose: the per-joint median of their backswings (one
arm family: the library's), blended `share` of the way from the ready pose.

Safety: the glide is rest-to-rest (rally_play's Segment, as the intent drift) at the cap's min time, and it must
pass `Rally.leg` (the gate on every pose of the line, the table body distance, the arm's body gap incl. the rigid
paddle) and the position rules at the target; refused -> no split step. The stroke plan then starts where the glide
ends (rally_play: `start = max(..., glide.t1)`), through `check_plan` as always.

    SplitStep.from_ready_json(path).install(rally)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class SplitStep:
    def __init__(self, contacts: np.ndarray, poses: np.ndarray, names: List[str], k: int = 7, share: float = 1.0):
        self.P, self.X, self.names, self.k, self.share = np.asarray(contacts, float), np.asarray(poses, float), list(names), k, share
        self.stats: Dict[str, int] = {}

    @classmethod
    def from_ready_json(cls, path, k: int = 7, share: float = 1.0) -> "SplitStep":
        d = json.loads(Path(path).read_text())
        s = d["split_set"]
        return cls(np.array([r["p"] for r in s]), np.array([r["x_pre"] for r in s]), d["split_names"], k, share)

    def install(self, rally) -> "SplitStep":
        rally.split_step = self
        return self

    def _note(self, k: str) -> None:
        self.stats[k] = self.stats.get(k, 0) + 1

    def __call__(self, rally, ekf, now: float, hold: Dict[str, float]) -> Optional[Dict[str, float]]:
        from roplay.rally.lowcap import FWD
        from roplay.rally.swing import FAST_MARGIN
        from roplay.robot.safety import position_violations

        win = []
        try:
            ts, ps, vs, bounces = ekf.path(1.4)
            sx = float(rally.gate.shoulder_table[0])
            b0 = bounces[0] + 1 if bounces else 0
            win = [i for i in range(b0, len(ps)) if sx + FWD[0] <= ps[i][0] <= sx + FWD[1] and vs[i][0] < 0]
        except Exception:  # noqa: BLE001 -- a track too young to predict: the generic step
            pass
        if win:
            p = ps[win[len(win) // 2]]
            dist = np.linalg.norm(self.P[:, 1:] - p[1:], axis=1)
            x = np.median(self.X[np.argsort(dist)[: self.k]], axis=0)
            self._note("predicted")
        else:  # no usable prediction yet: toward the middle of every study backswing
            x = np.median(self.X, axis=0)
            self._note("generic")
        x0 = np.array([hold[j] for j in self.names])
        x = x0 + self.share * (x - x0)
        q = dict(zip(self.names, x.tolist()))
        if position_violations(rally.kin.profile, q):
            self._note("refused: position rules")
            return None
        g = rally.gate.pose(q, FAST_MARGIN)
        if not g.ok:
            self._note("refused: gate")
            return None
        leg = rally.leg(hold, q, FAST_MARGIN)
        if leg.ok:
            leg = rally.gate.path(hold, q, extra=FAST_MARGIN)
        if not leg.ok:
            self._note("refused: leg " + leg.reason)
            return None
        self._note("split step")
        return q
