"""Appearance re-id for follow's tracker (docs/research/navigation_plan_1212.md §5, built 12-22; nav_sim2_sim2-person.md).

The motion gate (person_tracker) can't tell two people apart when both are inside it -- a person crossing in front,
or ours hidden while someone else walks into where they were. With the detector on (ROPLAY_FOLLOW_DETECTOR=1) each
detection carries an OSNet x0.25 embedding (perception/person_det.OrtEmbedder; unit vectors, cosine = dot):

- **Enrol**: the template is the enrolled person's embedding; it follows slow appearance changes (turning round,
  light) by an EMA of LEARN on sightings that are clearly them (sim >= SAME_MIN), never on doubtful ones.
- **Choose** (`ReidGate.choose`): among the candidates in the gate the one with the best sim - DIST_W * dist / gate;
  a candidate below REJECT is not ours even if it is the only one there (a stranger in our spot). Candidates without
  an embedding (depth-rule-only points) score NO_EMB_SIM: they still win when nothing better is there.
- **Re-acquire**: lost for more than REACQ_S, someone in the gate is taken back only after REACQ_N looks whose mean
  sim reaches REACQUIRE, none under SAME_MIN (one look of a stranger can pass REJECT; three rarely all do).

Numbers (measured 12-22, real head-camera crops, OSNet x0.25 MSMT17: same person minutes apart sim mean 0.78, p5 0.56;
different people mean 0.47, p99 0.66; AUC 0.97 -- one player vs ten others, other camera/scene for the others: an
optimistic split, see the report).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

SAME_MIN = 0.56  # sim at or over which a sighting is clearly them (same-person p5): the template learns from it
REJECT = 0.42  # sim under which a candidate is not ours (different-people mean 0.47 - 0.5 sd; same-person p1 ~0.5)
LEARN = 0.1  # EMA weight of a clear sighting into the template
DIST_W = 0.3  # how much a gate's worth of distance costs against similarity
NO_EMB_SIM = 0.5  # a candidate without an embedding (the depth rule's point): neutral
REACQ_S = 0.5  # s unseen after which taking someone back needs more than one look (a stranger may stand in our spot)
REACQ_N = 3  # ... REACQ_N sightings in a row, each at least SAME_MIN ...
REACQUIRE = 0.62  # ... averaging at least this (3-look mean: a stranger passes ~1 % of windows, ours ~99.7 %)


class ReidGate:
    def __init__(self):
        self.template: Optional[np.ndarray] = None
        self.last_sim = math.nan
        self._reacq: list = []  # sims of the best candidate in the looks since the track was lost (REACQ_*)

    def enrol(self, emb: Optional[np.ndarray]) -> None:
        self.template = None if emb is None else _unit(emb)

    def sim(self, emb: Optional[np.ndarray]) -> float:
        if self.template is None or emb is None:
            return NO_EMB_SIM
        return float(np.dot(self.template, _unit(emb)))

    def learn(self, emb: Optional[np.ndarray]) -> None:
        if emb is None:
            return
        if self.template is None:
            self.enrol(emb)
            return
        if self.sim(emb) >= SAME_MIN:
            self.template = _unit((1 - LEARN) * self.template + LEARN * _unit(emb))

    def choose(self, cands: Sequence[Tuple[Tuple[float, float], Optional[np.ndarray]]], pred: Tuple[float, float],
               gate: float, unseen_s: float = 0.0) -> Optional[int]:
        """Index of ours among (xy, emb) candidates already inside the gate, or None (none is them). Unseen past
        REACQ_S, the pick must hold up over REACQ_N looks (mean sim >= REACQUIRE) before it is taken."""
        best, score = None, -math.inf
        for i, (xy, emb) in enumerate(cands):
            s = self.sim(emb)
            if emb is not None and self.template is not None and s < REJECT:
                continue
            v = s - DIST_W * math.dist(xy, pred) / max(gate, 1e-6)
            if v > score:
                best, score = i, v
        self.last_sim = self.sim(cands[best][1]) if best is not None else math.nan
        if unseen_s <= REACQ_S or best is None or cands[best][1] is None or self.template is None:
            self._reacq = [] if unseen_s <= REACQ_S else self._reacq
            return best
        self._reacq = (self._reacq + [self.last_sim])[-REACQ_N:]
        if len(self._reacq) == REACQ_N and float(np.mean(self._reacq)) >= REACQUIRE and min(self._reacq) >= SAME_MIN:
            self._reacq = []
            return best
        return None


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32).ravel()
    return v / max(float(np.linalg.norm(v)), 1e-9)
