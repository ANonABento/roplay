"""check_plan's per-sample body check, faster, with the same verdicts (12-22, pp-learnplan2). Default off:
``ROPLAY_CHECK_FAST=1`` (or ``swing_check.ENABLED = True``) turns it on.

Where check_plan's time went (recorded robot-path jobs, Mac): per 5 ms sample ~170 us, of which the body gap ~120
(`Rally.body_gap`: a second FK of the same pose, then `ik.min_gap` and `paddle_arm_gap`, each building the pairs'
bounding-sphere distances with fresh numpy indexing), the gate ~42 (FK + corners + clearances), the joint limits ~5.

The swing rule only asks "is the arm's body gap under `need` anywhere?"; the gap's value matters only for the refusal's
message. So, per sample, after the gate's own FK (the thread's MjData already posed at q -- the same state the second
FK would give):

1. every (arm geom, other geom) pair of min_gap's two groups and paddle_arm_gap's, flattened once (same pairs, same
   scales: 1 for the world, SELF_SCALE for the robot's own body and the paddle vs its arm);
2. a pair whose bounding spheres are at least `need + PRUNE_SLACK` apart (scaled) can't be under `need` (a geom lies
   inside its bounding sphere: its true distance is at least the spheres' gap). The rest get mj_geomDistance;
3. **clear pass** -- every measured pair at least `need + DECIDE_SLACK` -- passes; anything else (a pair under or
   near `need`) asks the original `Rally.body_gap` for its exact value and decides on that, as check_plan always has.

So a refusal is always the original's (same value, same message), and a pass is one where every pair is at least
PRUNE_SLACK / DECIDE_SLACK (0.1 mm, scaled) clear of `need` -- where the original's own value, the minimum over the same
pairs' mj_geomDistance (a convex solver accurate to ~1e-6 m), can't be under `need`. The only assumption is that solver
accuracy (far below 0.1 mm); tests/test_rally_check_fast.py checks the verdicts against the original on every sample
of recorded plans and on a large random pose set, and the whole check_plan result on recorded and perturbed plans.

Nothing else in check_plan changes: the joint limits, the gate (FAST_MARGIN, SWING_EDGE_M), the sample times, the order
of the checks and the stop-from-contact pose are the same code.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

try:  # optional (as roplay.rally.flight_jit): the pair cull below; without it, the numpy version
    if os.environ.get("ROPLAY_NO_JIT"):
        raise ImportError("ROPLAY_NO_JIT set")
    from numba import njit

    JIT = True
except ImportError:  # pragma: no cover
    JIT = False

    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]

ENV = "ROPLAY_CHECK_FAST"
ENABLED = os.environ.get(ENV, "0").strip().lower() not in ("", "0", "off", "false", "no")
PRUNE_SLACK = 1e-4  # scaled m: pairs pruned only this far beyond need (the solver's error is ~1e-6)
DECIDE_SLACK = 1e-4  # scaled m: a measured pair nearer need than this goes to the original body_gap


@njit(cache=True)
def _near(x, a, b, thr2, out):  # the pairs i with |x[a_i] - x[b_i]|^2 < thr2_i, in order: their count (in out[:n])
    n = 0
    for i in range(a.shape[0]):
        dx = x[a[i], 0] - x[b[i], 0]
        dy = x[a[i], 1] - x[b[i], 1]
        dz = x[a[i], 2] - x[b[i], 2]
        if dx * dx + dy * dy + dz * dz < thr2[i]:
            out[n] = i
            n += 1
    return n


class BodyPairs:
    """The flattened pairs of ik.min_gap(()) and kin.paddle_arm_gap for one PaddleKin (rebuilt when ik.held changes)."""

    def __init__(self, kin):
        from roplay.motion.ik import COLLISION_LOOK, SELF_SCALE

        ik = kin.ik
        self.kin, self.held = kin, tuple(ik.held)
        a, b, s = [], [], []
        for k, (mine, others) in enumerate(ik._pairs(())):
            mine, others = np.asarray(mine, int), np.asarray(others, int)
            if not len(mine) or not len(others):
                continue
            A, B = np.meshgrid(mine, others, indexing="ij")
            a.append(A.ravel())
            b.append(B.ravel())
            s.append(np.full(A.size, SELF_SCALE if k == 1 else 1.0))
        if getattr(kin, "paddle_geoms", None):
            pg, ag = kin._paddle_arm_pairs()
            if len(pg) and len(ag):
                A, B = np.meshgrid(pg, ag, indexing="ij")
                a.append(A.ravel())
                b.append(B.ravel())
                s.append(np.full(A.size, SELF_SCALE))
        m = ik.m
        self.a = np.ascontiguousarray(np.concatenate(a) if a else np.zeros(0), np.int64)
        self.b = np.ascontiguousarray(np.concatenate(b) if b else np.zeros(0), np.int64)
        self.scale = np.concatenate(s) if s else np.zeros(0)
        self.rb = m.geom_rbound[self.a] + m.geom_rbound[self.b]
        self.look = float(COLLISION_LOOK)
        self.m = m
        self.ft = np.zeros(6)
        self._need, self._thr2 = None, None
        self._out = np.zeros(len(self.a), np.int64)

    def clear(self, d, need: float) -> bool:
        """True: every pair clearly at least `need` (scaled) at the posed data d; False: maybe under (ask the original)."""
        import mujoco

        if not len(self.a):
            return need < self.look  # (the original's gap is COLLISION_LOOK with no pairs)
        # far = (centre distance - both bounding radii) x scale < need + PRUNE_SLACK, as squared centre distances
        # (the slack is ~1e12 x the rounding of either form)
        if self._need != need:
            self._need, self._thr2 = need, ((need + PRUNE_SLACK) / self.scale + self.rb) ** 2
        if JIT:
            idx = self._out[:_near(d.geom_xpos, self.a, self.b, self._thr2, self._out)]
        else:
            x = d.geom_xpos
            idx = np.flatnonzero(((x[self.a] - x[self.b]) ** 2).sum(axis=1) < self._thr2)
        for i in idx:
            g = self.scale[i] * mujoco.mj_geomDistance(self.m, d, int(self.a[i]), int(self.b[i]), self.look, self.ft)
            if g < need + DECIDE_SLACK:
                return False
        return need + DECIDE_SLACK <= self.look


def pairs_for(kin) -> Optional[BodyPairs]:
    """kin's BodyPairs (cached on kin), or None where the fast check doesn't apply (a hooked set_joints: fk takes the
    IK model's path; then check_plan runs as before)."""
    if not getattr(kin, "fast_ok", False):
        return None
    bp = kin.__dict__.get("_check_pairs")
    if bp is None or bp.held != tuple(kin.ik.held):
        bp = kin._check_pairs = BodyPairs(kin)
    return bp


def usable(rally) -> bool:
    """The fast body check applies: on, the gate poses rally.kin (so its FK leaves this thread's data at q), and
    body_gap is Rally's own (arm_body_gap on rally.kin)."""
    if not ENABLED:
        return False
    from roplay.rally.routine import Rally

    gate = getattr(rally, "gate", None)
    kin = getattr(rally, "kin", None)
    return kin is not None and getattr(gate, "kin", None) is kin and getattr(type(rally), "body_gap", None) is Rally.body_gap \
        and getattr(kin, "fast_ok", False)


def body_ok(kin, rally_body_gap, q, need: float) -> Optional[float]:
    """None: the gap at q is at least `need` (as the original says); else the original's exact gap (< need). Call right
    after the gate's FK of q on this thread (kin.fk(q)): its data is read as posed."""
    bp = pairs_for(kin)
    if bp is not None and bp.clear(kin._fk_local.d, need):
        return None
    g = rally_body_gap(q)
    return None if g >= need else g
