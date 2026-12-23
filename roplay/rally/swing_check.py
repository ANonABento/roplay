"""check_plan's sample loop, faster, with the same answer (12-22, pp-learnplan2). Default off: ``ROPLAY_CHECK_FAST=1``
(or ``swing_check.ENABLED = True``) turns it on; check_plan then runs `samples` here (not on the planner pool).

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

The gate (`samples`, per chunk of CHUNK samples): its FK stays MuJoCo's (the body rule reads the posed data), but the
corner math (corners, over-the-table clearance, net, distance to the table's body) runs batched for the chunk, widened by
GATE_EPS (1e-9 m; the two forms differ by ~1e-15). A sample those bounds clear on every rule passes the gate; any other
runs SafetyGate.pose itself (its exact result, reason and message). The worst sample (the result of a passing plan) is
SafetyGate.pose's on the candidates whose lower bound is under every sample's upper bound (and sample 0), taken first-
lowest in sample order as the loop does. Checks per sample in the loop's order: joint limits (position_violations,
unchanged), gate, body; the first failure in sample order is returned.

Nothing else in check_plan changes: the rules and their margins (FAST_MARGIN, SWING_EDGE_M, the body need), the sample
times, and the stop-from-contact pose are the same code.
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


def warm() -> None:
    """Compile / load the pair cull (numba, cached on disk) before play: its first call otherwise takes ~1-2 s inside a
    plan. robot_play._warm_jit calls it when the fast check is on (the robot process and every planner pool process)."""
    if JIT:
        _near(np.zeros((2, 3)), np.zeros(1, np.int64), np.ones(1, np.int64), np.ones(1), np.zeros(1, np.int64))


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


# --- the whole sample loop (12-22): the gate's corner math batched per chunk, exact where it could matter ---------------
CHUNK = 32  # samples per batch (a failing plan still stops within a chunk of its first failure)
GATE_EPS = 1e-9  # m: the batched corner math vs the gate's own (both ~1e-15 apart); bounds are widened by this


def _gate_bounds(gate, P: np.ndarray, R: np.ndarray, margin: float, edge: Optional[float]):
    """For samples with blade centres P (k, 3) and rotations R (k, 3, 3), base frame: (sure, lo, hi) -- sure[i]: the
    gate's rules certainly pass (SafetyGate.pose with `margin`, `edge`); lo / hi: bounds on its table clearance."""
    from roplay.rally.geometry import TABLE_X, TABLE_Y, paddle_corners

    cfg, tb = gate.cfg, gate.table
    key = id(cfg)
    if getattr(gate, "_fast_L", (None,))[0] != key:
        gate._fast_L = (key, paddle_corners(np.zeros(3), np.eye(3), cfg))  # the parts' corners in the blade frame
    L = gate._fast_L[1]
    C = P[:, None, :] + np.einsum("cj,kij->kci", L, R)  # (k, corners, 3), base frame
    C = C @ tb.R.T + tb.t  # table frame
    e = GATE_EPS
    ax, ay, z = np.abs(C[..., 0]), np.abs(C[..., 1]), C[..., 2]
    maybe = (ax <= TABLE_X + e) & (ay <= TABLE_Y + e)
    surely = (ax <= TABLE_X - e) & (ay <= TABLE_Y - e)
    lo = np.where(maybe, z, np.inf).min(axis=1) - e
    hi = np.where(surely, z, np.inf).min(axis=1) + e
    net = -C[..., 0].max(axis=1) - e
    sure = (lo >= cfg.table_clearance_m + margin) & (net >= cfg.net_clearance_m + margin)
    if edge is not None:
        lo3, hi3 = np.array([-TABLE_X, -TABLE_Y, -0.025]), np.array([TABLE_X, TABLE_Y, 0.0])
        td = np.linalg.norm(np.maximum(0.0, np.maximum(lo3 - C, C - hi3)), axis=2).min(axis=1) - e
        sure &= td >= edge
    return sure, lo, hi


def samples(plan, rally, need: Optional[float], margin: float, edge: Optional[float]):
    """check_plan's sample loop (joint limits, the gate, the body rule; every 5 ms from t_start, in order) with the
    same answer: (the first failure's GateResult or None, the worst sample's GateResult -- the first with the lowest
    table clearance, as check_plan's loop keeps it). The gate runs exactly (SafetyGate.pose) on every sample its
    batched bounds can't clear and on the candidates for the worst; the body rule through body_ok."""
    from roplay.rally.safety_gate import GateResult
    from roplay.robot.safety import position_violations

    kin, gate, names = rally.kin, rally.gate, rally.names
    ts, t = [], plan.t_start
    while t <= plan.t_end + 1e-9:
        ts.append(t)
        t += 0.005
    qs = [plan.at(t, names) for t in ts]
    los, his = [], []
    for c0 in range(0, len(qs), CHUNK):
        part = range(c0, min(c0 + CHUNK, len(qs)))
        P, R, body = [], [], []
        for k in part:
            pos, Rb = kin.fk(qs[k])
            P.append(pos)
            R.append(Rb)
            body.append(None if need is None else body_ok(kin, rally.body_gap, qs[k], need))
        sure, lo, hi = _gate_bounds(gate, np.array(P), np.array(R), margin, edge)
        for i, k in enumerate(part):
            bad = position_violations(kin.profile, qs[k])
            if bad:
                return GateResult(False, "out_of_reach", "swing passes a joint limit: " + bad[0]), None
            if not sure[i]:
                r = gate.pose(qs[k], margin, edge=edge)
                if not r.ok:
                    return r, None
            if body[i] is not None:
                g = body[i]
                return GateResult(False, "robot_refused", f"swing passes {g * 1e3:.0f} (IK units) from the robot's body "
                                  f"at +{ts[k] - plan.t_start:.2f} s ({'after' if ts[k] > plan.t_contact else 'before'} "
                                  "contact)"), None
        los.append(lo)
        his.append(hi)
    if not qs:
        return None, None
    lo, hi = np.concatenate(los), np.concatenate(his)
    # the worst: the exact minimum is among the samples whose lower bound is under every sample's upper bound (and
    # sample 0, the loop's pick when no corner is ever over the table)
    cands = sorted({0} | set(np.flatnonzero((lo <= hi.min()) & np.isfinite(lo)).tolist()))
    worst = None
    for k in cands:
        r = gate.pose(qs[k], margin, edge=edge)
        if worst is None or r.table_clearance < worst.table_clearance:
            worst = r
    return None, worst
