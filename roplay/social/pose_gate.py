"""The pose watcher, demoted to the glance's gate (user decision 2026-12-10): it no longer answers waves and bows itself.

    pose frame -> Watcher (configs/social/watcher.yaml) -> GateView:
        person     someone in view (no person: no glance)
        triggers   early signs worth a glance at once instead of waiting for the period
                   (configs/social/glance_policy.yaml `triggers`): appeared, approached, hand_up (the waved rule's
                   start), head_down (the bowed rule's start), moved (a big motion of the nose or a wrist)
        notes      approached / left, for the brain's history (configs/social/responses.yaml notes); the watcher's
                   waved / bowed answers are off: the glance (the brain's sight turn) decides what to do

Pure: feed it PoseFrames in time order (the live lane from its pose source, the bench from cached keypoints).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from roplay.social.pose_source import PoseFrame
from roplay.social.responses import load_responses
from roplay.social.watcher import APPROACHED, LEFT, Watcher

APPEARED, HAND_UP, HEAD_DOWN, MOVED = "appeared", "hand_up", "head_down", "moved"
MOTION_POINTS = ("nose", "l_wri", "r_wri")  # what a big motion is measured on (against the shoulders' midpoint)
NOTE_EVENTS = (APPROACHED, LEFT)  # the watcher's events that still reach the brain, as notes


@dataclass
class GateView:
    t: float
    person: bool
    triggers: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    people: int = 0


class PoseGate:
    """The watcher's view per frame (module doc). `triggers`: the policy's `triggers` table; `persona`: whose notes."""

    def __init__(self, triggers: Dict, persona: str = "", watcher: Optional[Watcher] = None):
        self.cfg = dict(triggers or {})
        self.w = watcher or Watcher()
        self.notes_table = load_responses(persona)
        self.hist: Deque[Tuple[float, Dict[str, np.ndarray], float]] = deque(maxlen=64)  # (t, rel. keypoints, unit)

    def _on(self, kind: str) -> bool:
        return bool(self.cfg.get(kind, False))

    def _motion(self, pf: PoseFrame) -> float:
        """The largest move of the nose or a wrist against the shoulders' midpoint over the window, in torso lengths
        (the watcher's own standing torso length; NaN when not known)."""
        p = pf.main_person()
        unit = self.w._unit()
        ok = self.w.R["min_kp_conf"]
        if p is None or not (p.seen("l_sho", ok) and p.seen("r_sho", ok)) or not np.isfinite(unit) or unit <= 0:
            self.hist.clear()
            return float("nan")
        sh = 0.5 * (p.kp["l_sho"] + p.kp["r_sho"])
        rel = {n: (p.kp[n] - sh) for n in MOTION_POINTS if p.seen(n, ok)}
        self.hist.append((pf.t, rel, unit))
        win = float(self.cfg.get("motion_window_s", 0.5))
        best = 0.0
        for t0, old, _ in self.hist:
            if pf.t - t0 > win + 1e-9:
                continue
            for n, v in rel.items():
                if n in old:
                    best = max(best, float(np.linalg.norm(v - old[n])) / unit)
        return best

    def feed(self, pf: PoseFrame) -> GateView:
        w = self.w
        first_before, wave_before, bow_before = w.first_seen, w._wave_from, w._bow
        events = w.feed(pf)
        f = w.feats[-1]
        v = GateView(pf.t, bool(f.seen), people=len(pf.people))
        if f.seen and w.first_seen == pf.t and first_before != pf.t and self._on(APPEARED):
            v.triggers.append(APPEARED)
        for e in events:
            if e.kind == APPROACHED and self._on(APPROACHED):
                v.triggers.append(APPROACHED)
            if e.kind in NOTE_EVENTS:
                note = (self.notes_table.get(e.kind) or {}).get("note") or ""
                if note:
                    v.notes.append(note)
        if wave_before is None and w._wave_from is not None and self._on(HAND_UP):
            v.triggers.append(HAND_UP)
        if bow_before is None and w._bow is not None and self._on(HEAD_DOWN):
            v.triggers.append(HEAD_DOWN)
        m = self._motion(pf)
        if self._on(MOVED) and np.isfinite(m) and m >= float(self.cfg.get("motion_torso", np.inf)):
            v.triggers.append(MOVED)
        return v

    def interrupted(self, t: float) -> None:
        """The robot's own arms are in front of the camera: drop half-seen gestures (the watcher's rule)."""
        self.w.interrupted(t)
        self.hist.clear()
