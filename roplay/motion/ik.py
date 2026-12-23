"""Arm IK: joint angles that put the gripper where we want it, with natural elbows.

Same idea as the rd-rrc teleop IK, rebuilt on the open-source `mink` library:
- reach: the gripper's TCP goes to a target position (+ orientation if given);
- natural elbows: the elbow is pulled low and a little out to the side, and the wrist toward the
  ready pose -- both only in the arm's null space, so they never drag the hand off its target;
- safety as hard constraints: the profile's safe ranges (limit margin + per-joint caps such as
  "elbow must not straighten") and the |a| + |b| wrist rules;
- no collisions: the arm keeps a gap to the torso, the other arm and anything else in the model
  (tables, items, walls), except geoms the caller lets it touch (the item being picked);
- only this arm moves; torso, head, base, the other arm and loose items are frozen.

The same code runs for the twin and the real robot: we solve, then stream joints.

    ik = ArmIK(profile, model, "right")
    ik.sync(d.qpos)                         # current state (sim data or real joint readings)
    res = ik.solve(pos, quat, frame="base") # target in base_link, quat (w, x, y, z)
    res.ok, res.q                           # arm joint name -> angle
"""

from __future__ import annotations

import copy
import os
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import mink
import mujoco
import numpy as np
from mink.limits.collision_avoidance_limit import compute_contact_normal_jacobian

from roplay.embodiment.profile import EmbodimentProfile
from roplay.motion.shared import IK_TOUCH_GAP_M, RULE_MARGIN_RAD
from roplay.robot.safety import position_violations, project_to_safe

ROBOT_PREFIXES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")

# Natural elbows: where we'd like the elbow relative to the shoulder (base frame), m.
ELBOW_DROP = 0.45  # well below the shoulder: the null-space pull goes as low as the hand allows
ELBOW_OUT = 0.06  # a little outside the shoulder
ELBOW_COST = 0.3
POSTURE_COST = 0.05
ELBOW_BEND = 0.5  # rad: preferred distance of the elbow from its "don't straighten" cap

from roplay.sim.gate import REHEARSE_GAP, SELF_GAP as GATE_SELF_GAP  # noqa: E402 -- what the rehearsal gate demands

PLAN_SLACK = 0.003  # m the planners keep over the gate's gaps (the twin's tracking and sag eat ~1-2 mm)
COLLISION_GAP = REHEARSE_GAP + PLAN_SLACK  # m kept between the arm and the world (tables, items, walls: perception error)
# m kept between the arm and the robot's own body / other arm. Known exactly (no perception error), so it
# could be as small as the gate's SELF_GAP (8 mm) + slack -- tried 2026-12-03 (9 and 12 mm): a hanging
# arm's link3 is no longer held 2 cm off the torso and more reaches stay straight lines, but the arms
# then retreat / park closer in: the live2 rehearsal's retreat swung link5 into the unseen space and the
# demo-2 burnout run parked the arm where the base LiDAR saw it (blocked 5 s). Kept at the world gap
# until those paths are planned against the unseen space / the LiDAR's band; the split stays (one knob).
# 2026-12-05: 12 mm. At 23 mm the left arm's top grip at the mirror of a passing right-arm spot was
# refused for link3 passing 21 mm from body_link5 (no left grip at all). The rehearsal gate now keeps
# out of the unseen space (a retreat into it fails the rehearsal) and the real run replays the rehearsed
# retreat. Re-checked the same day: the demo-2 scene's failure (all three personas, "no room to bring
# the arms in" / a cup on the floor) is the same at 23 and 12 mm -- the free hand at the ready pose rode
# a 0.3 rad base turn into a cup (stance.verify_in_scene now checks the riding arm on every base shift).
# The pose the arms drive / tuck in keeps posture.CARRY_SELF_GAP in plain metres (min_gap(scaled=False))
# and out of the base LiDAR's obstacle filter (posture.solve_carry), whatever this gap is.
SELF_GAP = 0.012
assert SELF_GAP >= GATE_SELF_GAP
GAP_TOL = 0.001  # m: a solve the QP left this much inside its gap still counts as clear
SELF_SCALE = COLLISION_GAP / SELF_GAP  # min_gap reports a robot-self distance scaled by this (see min_gap)
TOUCH_GAP = IK_TOUCH_GAP_M  # m kept between the item being picked and the non-pad parts of the gripper (shared: the ghost's + 1 mm)
TOUCH_REPORT_SHARE = 0.4  # a solve is refused for a non-pad gripper part only under this share of TOUCH_GAP (2 mm): the QP
#                           keeps the whole gap, round-off and the QP's slack eat the rest (A; was a bare 0.4)
W_TORSO_REF = 0.15  # the reference torso motion cost the profile's per-joint costs are relative to (= stance.W_TORSO)
COLLISION_LOOK = 0.10  # m: start caring at this distance

TORSO_DAMP = 3.0  # velocity damping on torso joints in a whole-body solve (x the profile's relative motion cost)
POS_TOL = 0.003  # m
STALL_STEP = 1e-12  # rad: an IK iteration that moves no joint more than this has converged (round-off from here on)
TRY_TIE = 1e-9  # m: two IK tries whose errors are this close are equally good (the earlier one is kept)
ROT_TOL = math.radians(2.0)
IK_RESTARTS = 6  # more starts (deterministic, RESTART_SEED) when a solve only misses its target (ArmIK.solve)
RESTART_SEED = 20261206
REACH_MARGIN = 0.002  # m: ArmIK.out_of_reach says out of reach only this far past its bound (round-off, model slop)
REACH_SWEEPS = 40  # reach_bound's coordinate-descent sweeps over the axis points
REACH_T_SPAN = 0.5  # m: how far along a joint's axis each sweep looks for its point
_REACH_BOUNDS: Dict[bytes, Dict] = {}  # ArmIK.reach_bound's, by the chain's kinematics


def reach_prune_on() -> bool:
    """The drop / place planning skips the IK for waypoints provably out of the arm's reach (ArmIK.out_of_reach,
    GrabPlanner.plan_with(prune_reach=True)); default on, $ROPLAY_REACH_PRUNE=0: off (every waypoint solved)."""
    return os.environ.get("ROPLAY_REACH_PRUNE", "1") != "0"


def _vel_margin() -> float:
    """configs/motion_timing.yaml vel_margin (env ROPLAY_VEL_MARGIN), clamped as timing.limits clamps it: one source
    for every planner's share of the joint speed cap (was a second literal 0.95 here)."""
    from roplay.motion import timing

    return min(float(timing._config().get("vel_margin", 0.95)), 0.97)


@dataclass
class IKResult:
    q: Dict[str, float]
    ok: bool
    pos_err: float  # m
    rot_err: float  # rad (0 if no orientation was asked for)
    iters: int
    problems: List[str] = field(default_factory=list)
    natural: bool = True  # False: only reachable by giving up the elbow / posture preference


IK_MEMO = 2048  # solves remembered per memo (ArmIK.solve: one per solver, or one shared by the tries of a look); cleared when full


def ik_memo_on() -> bool:
    """ArmIK.solve answers a solve it was asked before from its memo (default on; $ROPLAY_IK_MEMO=0: off, every
    solve run again)."""
    return os.environ.get("ROPLAY_IK_MEMO", "1") != "0"


def _copy_result(r: "IKResult") -> "IKResult":
    return IKResult(q=dict(r.q), ok=r.ok, pos_err=r.pos_err, rot_err=r.rot_err, iters=r.iters,
                    problems=list(r.problems), natural=r.natural)


class _NullSpace(mink.Task):
    """Wrap a task so it can only use motion that doesn't move the primary task (first order)."""

    def __init__(self, task: mink.Task, primary: mink.Task, free_dofs: np.ndarray, damping: float = 1e-6):
        super().__init__(cost=np.ones(1), gain=task.gain)
        self.task, self.primary, self.free, self.damping = task, primary, free_dofs, damping

    @property
    def cost(self):
        return self.task.cost

    @cost.setter
    def cost(self, value):  # set by Task.__init__; the wrapped task owns the real cost
        pass

    def compute_error(self, configuration):
        return self.task.compute_error(configuration)

    def compute_jacobian(self, configuration):
        return (self.task.compute_jacobian(configuration) * self.free) @ self._projector(configuration)

    def _projector(self, configuration) -> np.ndarray:
        """The primary's null-space projector at this configuration. The elbow and posture wrappers
        share the hand as their primary: worked out once per solver step (same inputs, same numbers)."""
        tgt = getattr(self.primary, "transform_target_to_world", None)
        key = (configuration.q.tobytes(), None if tgt is None else np.asarray(tgt.wxyz_xyz).tobytes(),
               np.asarray(self.primary.cost).tobytes(), self.free.tobytes(), self.damping)
        got = getattr(self.primary, "_null_projector", None)
        if got is not None and got[0] == key:
            return got[1]
        J1 = self.primary.compute_jacobian(configuration) * self.free
        J1 = J1 * np.asarray(self.primary.cost)[:, None]  # ignore axes the primary doesn't care about
        rows = np.abs(J1).sum(axis=1) > 0
        J1 = J1[rows]
        n = J1.shape[1]
        if len(J1):
            pinv = J1.T @ np.linalg.inv(J1 @ J1.T + self.damping * np.eye(len(J1)))
            N = np.eye(n) - pinv @ J1
        else:
            N = np.eye(n)
        N.flags.writeable = False
        self.primary._null_projector = (key, N)
        return N


class _SafetyLimit(mink.Limit):
    """The profile's safe ranges and |a| + |b| <= max rules as QP inequalities on dq."""

    def __init__(self, model: mujoco.MjModel, profile: EmbodimentProfile, joints: Sequence[str], gain: float = 0.95):
        self.gain = gain
        self.rows_G, self.box = [], []
        nv = model.nv
        self.dof = {j: model.jnt_dofadr[model.joint(j).id] for j in joints}
        self.qadr = {j: model.jnt_qposadr[model.joint(j).id] for j in joints}
        eps = RULE_MARGIN_RAD  # aim a hair inside, so the safety check never sees -0.1000001
        for j in joints:
            lo, hi = profile.safe_range(j)
            self.box.append((j, lo + eps, hi - eps))
        self.rules = [(r.joints, r.max) for r in profile.safety_rules.sum_abs_max
                      if all(j in self.dof for j in r.joints)]
        self.nv = nv

    def compute_qp_inequalities(self, configuration, dt):
        q = configuration.q
        if not hasattr(self, "_G"):  # the rows never change; only h does
            G, h_parts = [], []
            for j, lo, hi in self.box:
                row = np.zeros(self.nv)
                row[self.dof[j]] = 1.0
                G += [row, -row]
            for names, _mx in self.rules:
                for signs in np.ndindex(*(2,) * len(names)):
                    sg = [1.0 if s == 0 else -1.0 for s in signs]
                    row = np.zeros(self.nv)
                    for n, sgn in zip(names, sg, strict=True):
                        row[self.dof[n]] = sgn
                    G.append(row)
                    h_parts.append(sg)
            self._G = np.array(G)
            self._box_adr = np.array([self.qadr[j] for j, _, _ in self.box], int)
            self._box_lo = np.array([lo for _, lo, _ in self.box], float)
            self._box_hi = np.array([hi for _, _, hi in self.box], float)
            self._rule_rows = []  # per rule: (sign rows, qpos addresses, max)
            k = 0
            for names, mx in self.rules:
                m_ = 2 ** len(names)
                self._rule_rows.append((np.array(h_parts[k:k + m_], float), np.array([self.qadr[n] for n in names], int), mx))
                k += m_
        # h, the same arithmetic as row by row: gain * (hi - q), gain * (q - lo) per joint (interleaved),
        # then gain * (max - RULE_MARGIN_RAD - sum of sign * q, summed left to right) per rule and sign pattern
        qj = q[self._box_adr]
        hb = np.empty(2 * len(qj))
        hb[0::2] = self.gain * (self._box_hi - qj)
        hb[1::2] = self.gain * (qj - self._box_lo)
        parts = [hb]
        for S, adr, mx in self._rule_rows:
            acc = np.zeros(len(S))
            for c in range(len(adr)):
                acc = acc + S[:, c] * q[adr[c]]
            parts.append(self.gain * (mx - RULE_MARGIN_RAD - acc))
        return mink.Constraint(G=self._G, h=np.concatenate(parts))

    def rows_free(self, configuration, fi: np.ndarray):
        """(G, h) with only the columns `fi` (_solve_reduced): the same rows, G's columns cut once."""
        con = self.compute_qp_inequalities(configuration, None)
        Gf = self.__dict__.get("_Gf")
        if Gf is None or Gf[0] is not fi:
            Gf = self._Gf = (fi, np.ascontiguousarray(self._G[:, fi]))
        return Gf[1], con.h


_NEAR_ON = True
NEAR_REACH = 0.08  # m: the reduced QP's pair distances are measured this far past the detection distance ...
NEAR_SLACK = 1e-4  # m: ... and a pair whose bound keeps it this much past it isn't measured again (the narrowphase's
#                    own round-off is far below this)


class _CollisionLimit(mink.CollisionAvoidanceLimit):
    """mink's collision avoidance limit, handing the QP only the rows of pairs within the detection
    distance. mink returns a row for every geom pair (~1800 with the eyes' obstacles), all but a few
    with h = +inf (never binding); those rows only cost time to build, stack and skip. The rows kept
    are the very ones mink computes, in its order, so the QP's answer is the same to the last bit
    (tests/test_rehearsal_speed.py: IK solves and captured QPs compared bit for bit)."""

    def compute_qp_inequalities(self, configuration, dt):
        del dt  # unused (a displacement bound)
        model, data = self.model, configuration.data
        fromto, normal, jac1, jac2 = self._fromto, self._normal, self._jac1, self._jac2
        distmax = self.collision_detection_distance
        min_dist, gain, relaxation = self.minimum_distance_from_collisions, self.gain, self.bound_relaxation
        if self.broadphase and self.max_num_contacts >= self.broadphase_min_pairs:
            indices = np.sort(self._broadphase_survivors(data))  # mink's row order
        else:
            indices = range(self.max_num_contacts)
        rows, h = [], []
        for idx in indices:
            geom1_id, geom2_id = self.geom_id_pairs[idx]
            dist = mujoco.mj_geomDistance(model, data, geom1_id, geom2_id, distmax, fromto)
            if abs(dist - distmax) < 1e-12:
                continue
            row = compute_contact_normal_jacobian(model, data, geom1_id, geom2_id, fromto, normal, jac1, jac2)
            h.append(gain * (dist - min_dist) + relaxation if dist > min_dist else relaxation)
            rows.append((-1.0 if dist >= 0 else 1.0) * row)
        if not rows:
            return mink.Constraint(G=np.zeros((0, model.nv)), h=np.zeros(0))
        return mink.Constraint(G=np.array(rows), h=np.array(h))

    def _near_setup(self) -> None:
        """The pairs as a table: this limit's first geoms (A) x second geoms (B) -> pair index (-1: no pair); and
        whether any B geom can move with the solver's free joints (`free_jnt`, set by ArmIK; unknown: yes)."""
        pairs = np.array(self.geom_id_pairs, dtype=int).reshape(-1, 2)
        A, ia = np.unique(pairs[:, 0], return_inverse=True)
        B, ib = np.unique(pairs[:, 1], return_inverse=True)
        table = np.full((len(A), len(B)), -1, int)
        table[ia, ib] = np.arange(len(pairs))
        m = self.model
        rb = m.geom_rbound
        free_jnt = getattr(self, "free_jnt", None)
        b_moves = free_jnt is None
        if not b_moves:  # a B geom moves with a free joint when its body or an ancestor carries one
            for g in B.tolist():
                b = int(m.geom_bodyid[g])
                while b > 0 and not b_moves:
                    j0, nj = int(m.body_jntadr[b]), int(m.body_jntnum[b])
                    b_moves = any(j in free_jnt for j in range(j0, j0 + nj))
                    b = int(m.body_parentid[b])
                if b_moves:
                    break
        frozen_q = None
        if not b_moves:  # (the free joints are hinges / slides: one qpos each)
            free_q = {int(m.jnt_qposadr[j]) for j in free_jnt}
            frozen_q = np.array([i for i in range(m.nq) if i not in free_q], int)
        self._near = {"A": A, "B": B, "table": table, "rbA": rb[A], "rbB": rb[B],
                      "unbounded": (rb[A][:, None] <= 0) | (rb[B][None, :] <= 0), "has": table >= 0,
                      "epoch": None, "frozen_q": frozen_q}

    def _epoch(self, data, far: float) -> None:
        """Every pair's distance now, as a lower bound to carry forward: measured (capped at `far`) for the pairs
        whose bounding spheres come within `far`, the spheres' gap for the rest; and the geoms' poses now."""
        nr = self._near
        A, B, table = nr["A"], nr["B"], nr["table"]
        xpos, xmat = data.geom_xpos, data.geom_xmat
        pa, pb = xpos[A], xpos[B]
        sphere = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2) - nr["rbA"][:, None] - nr["rbB"][None, :]
        L = sphere.copy()
        ii, jj = np.nonzero(nr["has"] & (sphere < far))
        model, ft, dist_, pairs = self.model, self._fromto, mujoco.mj_geomDistance, self.geom_id_pairs
        for i, j in zip(ii.tolist(), jj.tolist()):
            g1, g2 = pairs[table[i, j]]
            L[i, j] = dist_(model, data, g1, g2, far, ft)
        L[nr["unbounded"]] = -np.inf  # (no bounding sphere: measured every time)
        L[~nr["has"]] = np.inf  # (no such pair)
        fq = nr["frozen_q"]
        nr["epoch"] = (L, pa.copy(), xmat[A].copy(), pb.copy(), xmat[B].copy(),
                       None if fq is None else data.qpos[fq].copy())

    def _near_pairs(self, data, distmax: float) -> np.ndarray:
        """The pair indices (mink's row order) that may be closer than distmax now -- all the others can only
        measure distmax, which mink skips. A pair at least L apart at the last epoch is still at least L - (how far
        any point of either geom has moved since) apart: a point of a geom moves at most |its origin's move| +
        rbound x |its rotation's change| (the Frobenius norm >= the spectral one). The pairs that bound keeps
        NEAR_SLACK or more past distmax are left out. Exact: the same pairs give rows, with the same distances (a
        new epoch when the geoms have moved more than NEAR_REACH / 2 since the last, keeping the bound tight).
        The B geoms (the world; the body and the other arm) haven't moved when no joint but the solver's own
        has: their part of the bound is 0 then."""
        if getattr(self, "_near", None) is None:
            self._near_setup()
        nr = self._near
        far = distmax + NEAR_REACH
        if nr["epoch"] is None:
            self._epoch(data, far)
        L, PA, RA, PB, RB, Q0 = nr["epoch"]
        xpos, xmat = data.geom_xpos, data.geom_xmat
        A, B = nr["A"], nr["B"]
        da, ra = xpos[A] - PA, xmat[A] - RA
        dA = np.sqrt(np.einsum("ij,ij->i", da, da)) + nr["rbA"] * np.sqrt(np.einsum("ij,ij->i", ra, ra))
        dB = None
        if Q0 is None or not np.array_equal(data.qpos[nr["frozen_q"]], Q0):
            db, rm = xpos[B] - PB, xmat[B] - RB
            dB = np.sqrt(np.einsum("ij,ij->i", db, db)) + nr["rbB"] * np.sqrt(np.einsum("ij,ij->i", rm, rm))
        if float(dA.max(initial=0.0)) + (0.0 if dB is None else float(dB.max(initial=0.0))) > NEAR_REACH / 2:
            self._epoch(data, far)
            cand = nr["epoch"][0] < distmax + NEAR_SLACK
        elif dB is None:
            cand = L < (distmax + NEAR_SLACK) + dA[:, None]
        else:
            cand = L - dA[:, None] - dB[None, :] < distmax + NEAR_SLACK
        return np.sort(nr["table"][cand])

    def rows_free(self, configuration, fi: np.ndarray):
        """(G, h) of compute_qp_inequalities with only the columns `fi` (the solver's free dofs): the same pairs,
        distances and rows (each row's other columns multiply a frozen dof's zero step)."""
        model, data = self.model, configuration.data
        fromto, normal, jac1, jac2 = self._fromto, self._normal, self._jac1, self._jac2
        distmax = self.collision_detection_distance
        min_dist, gain, relaxation = self.minimum_distance_from_collisions, self.gain, self.bound_relaxation
        if _NEAR_ON:
            indices = self._near_pairs(data, distmax).tolist()
        elif self.broadphase and self.max_num_contacts >= self.broadphase_min_pairs:
            indices = np.sort(self._broadphase_survivors(data))
        else:
            indices = range(self.max_num_contacts)
        pairs, dist_ = self.geom_id_pairs, mujoco.mj_geomDistance
        # measured out to a little past distmax: a pair closer than distmax gets the very same distance (the
        # narrowphase's answer doesn't depend on the cap), one past it is skipped as mink skips it
        far = distmax + NEAR_REACH
        rows, h = [], []
        for idx in indices:
            geom1_id, geom2_id = pairs[idx]
            dist = dist_(model, data, geom1_id, geom2_id, far, fromto)
            if dist > distmax - 1e-12:  # (= mink's skip: the distance capped at distmax, or within 1e-12 of it)
                continue
            row = compute_contact_normal_jacobian(model, data, geom1_id, geom2_id, fromto, normal, jac1, jac2)[fi]
            h.append(gain * (dist - min_dist) + relaxation if dist > min_dist else relaxation)
            rows.append(-row if dist >= 0 else row)
        if not rows:
            return None, None
        return np.array(rows), np.array(h)


def reduced_qp() -> bool:
    """ArmIK's QP over its free dofs only ($ROPLAY_IK_REDUCED, default on; 0: mink.solve_ik over the whole model)."""
    import os

    return os.environ.get("ROPLAY_IK_REDUCED", "1") != "0"


def _solve_reduced(ik: "ArmIK", tasks, dt: float, damping: float, limits) -> np.ndarray:
    """mink.solve_ik's step (the same tasks, limits and LM damping) as a QP over the solver's free dofs alone
    (this arm's joints, plus the torso in a whole-body solve). mink.solve_ik solves over every dof of the model
    (59 with three items on the table) with the other 52 held at 0 by equality rows (the DofFreezingTask); holding a
    dof's step at 0 and leaving it out are the same problem -- a strictly convex QP, so the same unique answer up
    to round-off (~1e-15 rad, tests/test_rehearsal_speed.py) -- at 7 variables instead of 59 + 52 equality rows.
    Every task's rows on the frozen dofs are zero there (the posture's identity, the null-space projector's frozen
    block), so they are left out too. Returns the velocity over every dof (0 on the frozen ones), as mink.solve_ik
    does; raises mink.NoSolutionFound as it does."""
    import daqp

    cfg = ik.cfg
    fi = ik._fi
    k = len(fi)
    Ws, es = [], []
    mu = 0.0
    hand_J = None  # (the hand's jacobian this step: the null-space wrappers' primary)
    proj = None  # (primary, cost, damping) -> its projector, shared by the wrappers of one primary
    for t in tasks:
        if type(t) is _NullSpace:
            prim = t.primary
            pc = np.asarray(prim.cost)
            if proj is None or proj[0] is not prim or proj[1] is not pc or proj[2] != t.damping:
                J1 = hand_J if (prim is ik.hand and hand_J is not None) else prim.compute_jacobian(cfg)[:, fi]
                proj = (prim, pc, t.damping, _projector_free(J1, pc, t.damping, k))
            N = proj[3]
            inner = t.task
            if type(inner) is mink.PostureTask and ik._posture_plain:
                err, J, cost = inner.compute_error(cfg)[fi], N, inner.cost[fi]  # (its jacobian: the identity)
            else:
                err, J, cost = inner.compute_error(cfg), inner.compute_jacobian(cfg)[:, fi] @ N, np.asarray(inner.cost)
            gain, lm = t.gain, t.lm_damping
        elif type(t) is mink.FrameTask:
            err, J = t._error_and_jacobian(cfg)
            J = J[:, fi]
            if t is ik.hand:
                hand_J = J
            cost, gain, lm = t.cost, t.gain, t.lm_damping
        elif isinstance(t, mink.PostureTask) and ik._posture_plain:  # (the torso's damping: identity rows too)
            err, J, cost, gain, lm = t.compute_error(cfg)[fi], np.eye(k), t.cost[fi], t.gain, t.lm_damping
        else:
            err, J = t.compute_error(cfg), t.compute_jacobian(cfg)[:, fi]
            cost, gain, lm = np.asarray(t.cost), t.gain, t.lm_damping
        we = cost * (-gain * err)
        Ws.append(cost[:, None] * J)
        es.append(we)
        if lm:
            mu += lm * float(we @ we)
    W = np.vstack(Ws) if len(Ws) > 1 else Ws[0]
    H = W.T @ W
    c = -(np.concatenate(es) @ W) if len(es) > 1 else -(es[0] @ W)
    H.flat[:: k + 1] += damping + mu
    Gs, hs = [], []
    for lim in limits:
        if hasattr(lim, "rows_free"):  # (ours: _CollisionLimit, _SafetyLimit)
            G, h = lim.rows_free(cfg, fi)
        else:
            con = lim.compute_qp_inequalities(cfg, dt)
            G, h = (None, None) if con.inactive else (con.G[:, fi], con.h)
        if G is not None and len(G):
            Gs.append(G)
            hs.append(h)
    if Gs:
        G, h = (np.vstack(Gs), np.concatenate(hs)) if len(Gs) > 1 else (Gs[0], hs[0])
        used = np.abs(G).sum(axis=1) > 0  # a row on frozen dofs only: 0 <= h (infeasible when h < 0, as in the full QP)
        if not used.all():
            if np.any(h[~used] < 0.0):
                raise mink.NoSolutionFound("daqp")
            G, h = G[used], h[used]
        G = np.ascontiguousarray(G)
        h = np.ascontiguousarray(h, float)
    else:
        G, h = np.zeros((0, k)), np.zeros(0)
    x, _obj, exitflag, _info = daqp.solve(H, c, G, h, np.full(len(h), -1e30), np.zeros(len(h), dtype=np.intc))
    if exitflag <= 0:
        raise mink.NoSolutionFound("daqp")
    v = np.zeros(cfg.model.nv)
    v[fi] = x / dt
    return v


def _projector_free(J1: np.ndarray, cost: np.ndarray, damping: float, k: int) -> np.ndarray:
    """_NullSpace._projector over the free dofs (J1: the primary's jacobian, free columns)."""
    J1 = J1 * cost[:, None]
    J1 = J1[np.abs(J1).sum(axis=1) > 0]
    if len(J1):
        pinv = J1.T @ np.linalg.inv(J1 @ J1.T + damping * np.eye(len(J1)))
        return np.eye(k) - pinv @ J1
    return np.eye(k)


# public names: the same two limits for other solvers on this robot model (roplay.factory.gesture.retarget)
SafetyLimit = _SafetyLimit
CollisionLimit = _CollisionLimit

SHOULDER_WEIGHT = 3.0  # shape_change: a change of an arm's first (shoulder) joint counts this many times


def shape_change(joints: Sequence[str], a: Dict[str, float], b: Dict[str, float]) -> float:
    """How far apart two arm shapes are (rad): the summed joint change, the arm's first joint (the shoulder's
    swing, which carries the whole arm through the room) weighted SHOULDER_WEIGHT. A person reaching for
    something keeps the arm's shape and moves it continuously; a flipped shoulder is a big number here."""
    w = [SHOULDER_WEIGHT if k == 0 else 1.0 for k in range(len(joints))]
    return float(sum(wk * abs(float(b[j]) - float(a[j])) for wk, j in zip(w, joints) if j in a and j in b))


def _quat_err(a_wxyz, b_wxyz) -> float:
    d = abs(float(np.dot(a_wxyz, b_wxyz)))
    return 2.0 * math.acos(min(1.0, d))


class ArmIK:
    restarts = IK_RESTARTS  # extra starts for a solve that only misses (0: none, the pre-12-06 solve)

    def __init__(self, profile: EmbodimentProfile, model: mujoco.MjModel, arm: str,
                 collisions: bool = True, elbow: bool = True, torso: Sequence[str] = ()):
        """torso: joints (the profile's body group) the solver may also move -- a whole-body reach
        used to find how far to lean; `torso_q()` reads them back. Default: the arm alone."""
        self.profile, self.arm = profile, arm
        spec = profile.arms[arm]
        self.joints = list(spec.joints)
        self.torso = list(torso)
        self.site = f"{spec.end_effector}_tcp"
        # own copy: every collision geom collides with everything (the twin turns robot-robot off)
        m = copy.deepcopy(model)
        coll = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        m.geom_contype[coll], m.geom_conaffinity[coll] = 1, 1
        self.m = m
        self.cfg = mink.Configuration(m)

        arm_dofs = np.array([m.jnt_dofadr[m.joint(j).id] for j in self.joints + self.torso])
        self.free = np.zeros(m.nv)
        self.free[arm_dofs] = 1.0
        self._fi = np.nonzero(self.free)[0]  # (the reduced QP's variables, _solve_reduced)
        self._free_jnt = {int(m.joint(j).id) for j in self.joints + self.torso}
        # every free dof a hinge / slide (no ball joint, no free joint): the posture task's rows there are the identity
        self._posture_plain = all(int(m.jnt_type[m.dof_jntid[i]]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                                  for i in self._fi)
        frozen = [i for i in range(m.nv) if not self.free[i]]
        self.freeze = mink.DofFreezingTask(m, dof_indices=frozen) if frozen else None

        self.hand = mink.FrameTask(self.site, "site", position_cost=1.0, orientation_cost=1.0, lm_damping=1.0)
        self.posture = mink.PostureTask(m, cost=POSTURE_COST)
        # elbow = body moved by the middle joint; shoulder = body of the first joint
        self.elbow_body = m.body(m.jnt_bodyid[m.joint(self.joints[len(self.joints) // 2]).id]).name
        self.shoulder_body = m.body(m.jnt_bodyid[m.joint(self.joints[0]).id]).name
        self.elbow_task = mink.FrameTask(self.elbow_body, "body", position_cost=[0.0, ELBOW_COST, ELBOW_COST],
                                         orientation_cost=0.0)
        self.use_elbow = elbow
        self.limits: List[mink.Limit] = [_SafetyLimit(m, profile, self.joints + self.torso)]
        self.torso_damp = None
        if self.torso:  # the torso moves only as much as the arm can't do alone (costlier joints less)
            cost = np.zeros(m.nv)
            for j in self.torso:
                cost[m.jnt_dofadr[m.joint(j).id]] = TORSO_DAMP * profile.torso_motion_cost.get(j, W_TORSO_REF) / W_TORSO_REF
            self.torso_damp = mink.DampingTask(m, cost=cost)
        # finger pads: the bodies carrying this gripper's fingertip sites (whole gripper if none)
        s_ = "r" if arm == "right" else "l"
        tips = [i for i in range(m.nsite) if m.site(i).name.startswith(f"gripper_{s_}_tip")]
        self.pad_bodies = {int(m.site_bodyid[i]) for i in tips} or {
            b for b in range(m.nbody) if m.body(b).name.startswith(f"gripper_{s_}_")}
        if not tips or not self.pad_bodies:  # (MOT-35: the G2's names; a renamed model must say so, not pass silently)
            import logging

            logging.getLogger(__name__).warning("%s arm: no gripper_%s_tip* sites (pads = %d whole-gripper bodies)",
                                                arm, s_, len(self.pad_bodies))
        # body-name prefixes of what this hand is holding: any part of the arm / gripper may touch
        # it (it sits between the fingers, against the palm); set by whoever grasps, cleared on release
        self.held: tuple = ()
        self.collision_pairs = self._pairs() if collisions else None
        self._ignore: tuple = ()

    # --- setup ---------------------------------------------------------------
    def _pairs(self, ignore: Sequence[str] = ()):
        """Geom groups the arm must keep clear of. `ignore`: body-name prefixes of things the
        finger pads may touch (the item being picked) -- the rest of the arm and gripper (palm,
        linkage, wrist) must still keep clear of them, so a grasp that needs the palm inside the
        item is rejected."""
        m, side = self.m, self.arm
        s = "r" if side == "right" else "l"
        bodyname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        coll = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        own = (f"arm_{s}_", f"gripper_{s}_")
        mine = [g for g in coll if bodyname(g).startswith(own)
                and not bodyname(g).endswith(("link1", "link2"))]  # shoulder sits on the torso
        rest = [g for g in coll if not bodyname(g).startswith(own)]
        free = tuple(ignore) + tuple(self.held)
        touched = [g for g in rest if any(bodyname(g).startswith(i) for i in free)]
        others = [g for g in rest if g not in touched]
        world = [g for g in others if not bodyname(g).startswith(ROBOT_PREFIXES)]
        robot = [g for g in others if bodyname(g).startswith(ROBOT_PREFIXES)]
        return [(mine, world), (mine, robot)]  # [world pairs (COLLISION_GAP), robot-self pairs (SELF_GAP)]

    def _touch_pairs(self, ignore: Sequence[str]):
        """The item being picked vs every part of the arm/gripper except the finger pads."""
        if not ignore:
            return []
        m = self.m
        bodyname = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        mine = self._pairs(())[0][0]
        coll = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
        touched = [g for g in coll if g not in mine and any(bodyname(g).startswith(i) for i in ignore)
                   and not any(bodyname(g).startswith(h) for h in self.held)]
        rest = [g for g in mine if m.geom_bodyid[g] not in self.pad_bodies]
        return [(rest, touched)] if touched and rest else []

    def _collision_limit(self, ignore: Sequence[str]):
        if self.collision_pairs is None:
            return []
        key = (tuple(ignore), tuple(self.held))
        if key != self._ignore or not hasattr(self, "_coll"):
            self._ignore = key
            world, robot = self._pairs(ignore)
            self._coll = [_CollisionLimit(
                self.m, [p], minimum_distance_from_collisions=gap, collision_detection_distance=COLLISION_LOOK)
                for p, gap in ((world, COLLISION_GAP), (robot, SELF_GAP)) if p[0] and p[1]]
            touch = self._touch_pairs(ignore)
            if touch:
                self._coll.append(_CollisionLimit(
                    self.m, touch, minimum_distance_from_collisions=TOUCH_GAP,
                    collision_detection_distance=COLLISION_LOOK / 2))
            for lim in self._coll:  # (the joints only this solver moves: _CollisionLimit._near_pairs)
                lim.free_jnt = self._free_jnt
        return list(self._coll)

    # --- state -----------------------------------------------------------------
    def sync(self, qpos: np.ndarray) -> None:
        """Copy the full state (same model layout) -- the twin's d.qpos."""
        self.cfg.update(np.array(qpos, dtype=float))

    def set_joints(self, q: Dict[str, float]) -> None:
        """Set some joints by name (e.g. real robot joint readings)."""
        qpos = self.cfg.q.copy()
        for n, v in q.items():
            qpos[self.m.jnt_qposadr[self.m.joint(n).id]] = v
        self.cfg.update(qpos)

    def arm_q(self) -> Dict[str, float]:
        return {j: float(self.cfg.q[self.m.jnt_qposadr[self.m.joint(j).id]]) for j in self.joints}

    def torso_q(self) -> Dict[str, float]:
        return {j: float(self.cfg.q[self.m.jnt_qposadr[self.m.joint(j).id]]) for j in self.torso}

    def _base(self) -> mink.SE3:
        return self.cfg.get_transform_frame_to_world(self.profile.base_frame, "body")

    def to_world(self, pos, quat_wxyz=None, frame: str = "world"):
        if frame == "world":
            return np.asarray(pos, float), (None if quat_wxyz is None else np.asarray(quat_wxyz, float))
        T = self._base()
        p = T.apply(np.asarray(pos, float))
        q = None if quat_wxyz is None else (T.rotation() @ mink.SO3(np.asarray(quat_wxyz, float))).wxyz
        return p, q

    def fk(self, q: Optional[Dict[str, float]] = None, frame: str = "world"):
        """TCP (pos, quat wxyz) for arm joints q (default: current)."""
        if q is not None:
            self.set_joints(q)
        T = self.cfg.get_transform_frame_to_world(self.site, "site")
        if frame == "base":
            T = self._base().inverse() @ T
        return T.translation(), T.rotation().wxyz

    def touch_gap(self, ignore: Sequence[str]) -> float:
        """Smallest distance from the picked item to anything but the finger pads."""
        best, ft = np.inf, np.zeros(6)
        for mine, others in self._touch_pairs(ignore):
            for a in mine:
                for b in others:
                    best = min(best, mujoco.mj_geomDistance(self.m, self.cfg.data, a, b, COLLISION_LOOK, ft))
        return float(best)

    def min_gap(self, ignore: Sequence[str] = (), scaled: bool = True, only: Optional[Sequence[int]] = None,
                below: Optional[float] = None, data=None) -> float:
        """Smallest distance from this arm to anything it must not touch (current state), up to
        COLLISION_LOOK, in world-gap units: a distance to the robot's own body / other arm counts
        SELF_SCALE times (it needs only SELF_GAP where the world needs COLLISION_GAP), so every
        threshold callers compare with (REACH_GAP, the planner's GAP, ...) means the same margin
        against perception error for the world and a proportionally smaller one against the robot
        itself. `scaled` False: plain metres for both (a pose rule that is about the body itself,
        e.g. the carry pose's CARRY_SELF_GAP, mustn't loosen when SELF_GAP does). Pairs whose
        bounding spheres are further apart than that are skipped (the exact distance is only
        computed for the few that could be close: the checks along a path call this hundreds of
        times). `only`: geom ids of this arm's to measure from (e.g. the fingers alone); None: all of them.
        `below`: for a caller that only asks "is it closer than `below`?" (jointplan's pose check): the first
        distance found under it is returned at once (a value < below; not the smallest). The answer to that
        question is the same: the pairs are measured in the same order as without it, and the smallest is
        under `below` exactly when one of them is. `data`: another MjData of this model already posed (e.g. by
        mj_kinematics: only the geoms' poses are read); default the solver's own."""
        key = (tuple(ignore), tuple(self.held))
        cache = getattr(self, "_gap_pairs", None)
        if cache is None or cache[0] != key:
            pairs = [(np.array(mine, int), np.array(others, int)) for mine, others in self._pairs(ignore)]
            self._gap_pairs = cache = (key, pairs)
        m, d = self.m, self.cfg.data if data is None else data
        best, ft = float(COLLISION_LOOK), np.zeros(6)
        for k, (mine, others) in enumerate(cache[1]):
            if only is not None:
                mine = mine[np.isin(mine, np.asarray(only, int))]
            if not len(mine) or not len(others):
                continue
            scale = SELF_SCALE if k == 1 and scaled else 1.0
            p1, p2 = d.geom_xpos[mine], d.geom_xpos[others]
            far = np.linalg.norm(p1[:, None, :] - p2[None, :, :], axis=2) - m.geom_rbound[mine][:, None] \
                - m.geom_rbound[others][None, :]
            for i, j in zip(*np.nonzero(far * scale < best)):
                best = min(best, scale * mujoco.mj_geomDistance(m, d, int(mine[i]), int(others[j]), COLLISION_LOOK, ft))
                if below is not None and best < below:
                    return float(best)
        return float(best)

    # --- reach bound -----------------------------------------------------------------
    def reach_bound(self) -> Optional[Dict]:
        """The arm's reach as a provable bound (made once per solver), or None when the arm isn't a plain chain.

        Take a point on each arm joint's axis (a_1 .. a_n). a_i and a_{i+1} are both fixed in joint i's body (a hinge
        doesn't move the points on its own axis), so |a_{i+1} - a_i| is the same in every arm pose, and so
        |a_n - a_1| <= L = the sum of those lengths, whatever the joints. a_n is fixed in the last link, as is the TCP
        (no joint between them): given the TCP's pose, a_n is where it must be. a_1 is fixed in the first joint's
        parent (the torso / shoulder mount), so with the torso and base held it doesn't move in a solve. The points
        along each axis are chosen to make L small (any choice is a valid bound; a smaller one is tighter).
        Returns {"L", "c_tcp" (a_n in the TCP frame), "a1" (a_1 in the first joint's parent body frame), "par"}."""
        if "_reach_bound" in self.__dict__:
            return self._reach_bound
        self._reach_bound = None
        m = self.m
        jids = [int(m.joint(j).id) for j in self.joints]
        bodies = [int(m.jnt_bodyid[j]) for j in jids]
        if self.torso or any(int(m.jnt_type[j]) != mujoco.mjtJoint.mjJNT_HINGE for j in jids):
            return None
        for k, b in enumerate(bodies):  # one hinge per body, each body the child of the one before
            if int(m.body_jntnum[b]) != 1 or (k and int(m.body_parentid[b]) != bodies[k - 1]):
                return None
        site = int(m.site(self.site).id)
        b = int(m.site_bodyid[site])
        rigid = [b]
        while b != bodies[-1]:  # the TCP rigid with the last link: no joint in between
            if b <= 0 or int(m.body_jntnum[b]) != 0:
                return None
            b = int(m.body_parentid[b])
            rigid.append(b)
        import hashlib

        # (a function of the chain's kinematics alone: kept per model make-up, not per solver -- every rehearsal
        # builds its own solvers on its own copy of the model)
        h = hashlib.sha1(repr((self.joints, self.site)).encode())
        chain = sorted(set(bodies + rigid + [int(m.body_parentid[bodies[0]])]))
        for a in (m.body_pos[chain], m.body_quat[chain], m.body_ipos[chain], m.jnt_pos[jids], m.jnt_axis[jids],
                  m.site_pos[site], m.site_quat[site]):
            h.update(np.ascontiguousarray(a, float).tobytes())
        key = h.digest()
        if key in _REACH_BOUNDS:
            self._reach_bound = _REACH_BOUNDS[key]
            return self._reach_bound
        d = mujoco.MjData(m)
        mujoco.mj_kinematics(m, d)
        P = [d.xanchor[j].copy() for j in jids]
        U = [d.xaxis[j] / np.linalg.norm(d.xaxis[j]) for j in jids]
        t = np.zeros(len(jids))

        def pt(i: int, ti: float) -> np.ndarray:
            return P[i] + ti * U[i]

        def local(i: int, ti: float) -> float:  # the two segments that move with t_i
            p = pt(i, ti)
            return (np.linalg.norm(p - pt(i - 1, t[i - 1])) if i else 0.0) + \
                (np.linalg.norm(pt(i + 1, t[i + 1]) - p) if i + 1 < len(jids) else 0.0)

        for _ in range(REACH_SWEEPS):  # coordinate descent (the sum of lengths is convex in t): deterministic
            for i in range(len(jids)):
                lo, hi = t[i] - REACH_T_SPAN, t[i] + REACH_T_SPAN
                for _ in range(60):  # ternary search on a convex function of t_i
                    m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
                    if local(i, m1) <= local(i, m2):
                        hi = m2
                    else:
                        lo = m1
                t[i] = 0.5 * (lo + hi)
        A = [pt(i, t[i]) for i in range(len(jids))]
        L = float(sum(np.linalg.norm(A[i + 1] - A[i]) for i in range(len(jids) - 1)))
        R = d.site_xmat[site].reshape(3, 3)
        c_tcp = R.T @ (A[-1] - d.site_xpos[site])
        par = int(m.body_parentid[bodies[0]])
        a1 = d.xmat[par].reshape(3, 3).T @ (A[0] - d.xpos[par])
        self._reach_bound = _REACH_BOUNDS[key] = {"L": L, "c_tcp": c_tcp, "a1": a1, "par": par}
        return self._reach_bound

    def out_of_reach(self, pos, quat_wxyz=None) -> Optional[str]:
        """Why no solve of this solver can reach the world target (pos, quat) within POS_TOL / ROT_TOL from its
        current state (torso and base as they are), or None when it might (reach_bound: the point the TCP pose
        fixes on the last joint's axis is further from the first joint's axis point than the arm can stretch, by
        more than the tolerances let the TCP stray, plus REACH_MARGIN). Conservative: a None says nothing."""
        rb = self.reach_bound()
        if rb is None:
            return None
        d = self.cfg.data
        a1 = d.xpos[rb["par"]] + d.xmat[rb["par"]].reshape(3, 3) @ rb["a1"]
        p = np.asarray(pos, float)
        r_c = float(np.linalg.norm(rb["c_tcp"]))
        if quat_wxyz is None:  # (any hand turn: the point is somewhere within r_c of the TCP)
            dist, slack = float(np.linalg.norm(p - a1)), POS_TOL + r_c
        else:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(quat_wxyz, float))
            dist = float(np.linalg.norm(p + R.reshape(3, 3) @ rb["c_tcp"] - a1))
            slack = POS_TOL + r_c * ROT_TOL  # (a turn by ROT_TOL moves that point at most r_c * ROT_TOL)
        over = dist - rb["L"] - slack - REACH_MARGIN
        if over <= 0.0:
            return None
        return f"out of the arm's reach by {over * 1e3:.0f} mm or more (the wrist point {dist * 1e3:.0f} mm from the " \
               f"shoulder, the arm stretches {rb['L'] * 1e3:.0f} mm)"

    # --- solving ------------------------------------------------------------------
    def _tasks(self, pos, quat, elbow: bool = True):
        T_now = self.cfg.get_transform_frame_to_world(self.site, "site")
        rot = mink.SO3(np.asarray(quat, float)) if quat is not None else T_now.rotation()
        self.hand.set_target(mink.SE3.from_rotation_and_translation(rot, np.asarray(pos, float)))
        self.hand.set_orientation_cost(1.0 if quat is not None else 0.0)
        tasks: List[mink.Task] = [self.hand]
        if self.use_elbow and elbow:
            base = self._base()
            sh = self.cfg.get_transform_frame_to_world(self.shoulder_body, "body").translation()
            sh_b = base.inverse().apply(sh)
            out = math.copysign(ELBOW_OUT, sh_b[1]) if abs(sh_b[1]) > 1e-3 else 0.0
            want = base.apply(sh_b + np.array([0.0, out, -ELBOW_DROP]))
            # elbow task works in world axes: express "low and out" there
            self.elbow_task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.identity(), want))
            R = base.rotation().as_matrix()
            side_axis = np.abs(R[:, 1])
            self.elbow_task.set_position_cost(ELBOW_COST * np.maximum(side_axis, np.array([0, 0, 1.0])))
            tasks.append(_NullSpace(self.elbow_task, self.hand, self.free))
        tasks.append(_NullSpace(self.posture, self.hand, self.free))
        return tasks

    def _integrate(self, v: np.ndarray, dt: float) -> None:
        """mink's Configuration.integrate_inplace without its mj_makeConstraint (the equality rows only an
        equality task reads; none here): the same positions and frames, a few us less per IK iteration."""
        m, d = self.m, self.cfg.data
        mujoco.mj_integratePos(m, d.qpos, v, dt)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        if m.ntendon > 0:
            mujoco.mj_tendon(m, d)

    def _errors(self, pos, quat):
        p, qw = self.fk()
        return float(np.linalg.norm(p - pos)), (0.0 if quat is None else _quat_err(qw, quat))

    def _bent(self, q: Dict[str, float], amount: float = ELBOW_BEND) -> Dict[str, float]:
        """q with the elbow (middle joint) moved `amount` rad away from its nearer safe limit."""
        j = self.joints[len(self.joints) // 2]
        lo, hi = self.profile.safe_range(j)
        v = q[j]
        out = dict(q)
        out[j] = max(v, lo + amount) if v - lo < hi - v else min(v, hi - amount)
        return out

    def solve(self, pos, quat_wxyz=None, frame: str = "world", seed: Optional[Dict[str, float]] = None,
              ignore: Sequence[str] = (), max_iters: int = 300, posture: Optional[Dict[str, float]] = None,
              natural: bool = True) -> IKResult:
        """Joint angles for the target. Starts from the current state (or `seed`); doesn't move
        the current state. `ignore`: body-name prefixes the arm may touch (the item being picked).

        If the first try fails it retries from the same start with the elbow bent: a straight
        elbow pinned at its safety cap is the usual dead end.

        A solve is a pure function of the solver's state (the whole scene's qpos, its model) and its arguments (its
        restarts draw from RESTART_SEED every call; the state is restored at the end): the same solve asked again on
        this solver (a drop's straight spots checked again among the turned ones; the same carry point over the bin at
        every level) is answered from `_solve_memo` (`ik_memo_on`), a copy of the very result. The memo may be shared
        by solvers of one look (roplay.sim.rehearse sets the same dict on every try's solvers): the key holds the
        solver's own make-up too (arm, torso joints, collisions, its joints' safe ranges)."""
        memo = self.__dict__.setdefault("_solve_memo", {}) if ik_memo_on() else None
        if memo is not None:
            key = self._solve_key(pos, quat_wxyz, frame, seed, ignore, max_iters, posture, natural)
            got = memo.get(key)
            if got is not None:
                return _copy_result(got)
        best = self._solve(pos, quat_wxyz, frame, seed, ignore, max_iters, posture, natural)
        if memo is not None:
            if len(memo) >= IK_MEMO:
                memo.clear()
            memo[key] = _copy_result(best)
        return best

    def _solve_key(self, pos, quat_wxyz, frame, seed, ignore, max_iters, posture, natural) -> bytes:
        """Everything solve's answer depends on: the solver's whole state (qpos, mocap), the model's geometry and
        collision filters, what the hand holds, the solver's settings, and every argument."""
        import hashlib

        m, d = self.m, self.cfg.data
        h = hashlib.sha1()
        for a in (d.qpos, d.mocap_pos, d.mocap_quat, m.geom_size, m.geom_pos, m.geom_quat, m.geom_rbound,
                  m.geom_contype, m.geom_conaffinity, m.body_pos, m.body_quat, m.jnt_range,
                  np.asarray(pos, float), np.zeros(0) if quat_wxyz is None else np.asarray(quat_wxyz, float)):
            h.update(np.ascontiguousarray(a).tobytes())
            h.update(b"|")
        h.update(repr((frame, quat_wxyz is None, sorted((str(j), float(v)) for j, v in (seed or {}).items()),
                       tuple(ignore), int(max_iters), sorted((str(j), float(v)) for j, v in (posture or {}).items()),
                       bool(natural), tuple(self.held), self.restarts, self.use_elbow, reduced_qp())).encode())
        ident = self.__dict__.get("_memo_ident")
        if ident is None:  # (the solver's make-up: fixed at construction)
            ident = self._memo_ident = repr((
                self.arm, tuple(self.joints), tuple(self.torso), self.site, self.collision_pairs is None,
                tuple(sorted(self._free_jnt)), tuple(self.profile.safe_range(j) for j in self.joints + self.torso),
                self.profile.control.max_joint_vel_rad_s)).encode()
        h.update(ident)
        return h.digest()

    def _solve(self, pos, quat_wxyz, frame, seed, ignore, max_iters, posture, natural) -> IKResult:
        """solve's work (no memo)."""
        saved = self.cfg.q.copy()
        if seed:
            self.set_joints(seed)
        start = self.arm_q()
        pos, quat = self.to_world(pos, quat_wxyz, frame)
        pref = self._bent({**start, **(posture or {})})  # posture: also keeps the elbow off its cap
        best = None
        tries = [(s, True) for s in (start, self._bent(start), self._bent(start, 2 * ELBOW_BEND))] if natural else []
        tries += [(start, False), (self._bent(start), False)]  # reach, never mind the elbow
        def run(tries):
            nonlocal best
            for s, shaped in tries:
                self.cfg.update(saved)
                self.set_joints(s)
                r = self._solve_once(pos, quat, ignore, max_iters, pref, shaped)
                # the better try wins; a tie (errors within TRY_TIE: tries that ended on the same miss, often
                # on different arm shapes) keeps the earlier one -- a round-off difference used to decide it
                if best is None or (r.ok and not best.ok) or (r.ok == best.ok and r.pos_err + r.rot_err * 0.1
                                                               < best.pos_err + best.rot_err * 0.1 - TRY_TIE):
                    best = r
                if r.ok:
                    return

        run(tries)
        if self.restarts and not best.ok and best.problems and all(p.startswith(("misses by", "rotated"))
                                                                     for p in best.problems):
            # only out of reach from these starts (nothing in the way, no rule broken): a local minimum is the
            # usual cause (the hand stalls short with the elbow on the wrong side). A few more starts across the
            # safe ranges, the same every time (RESTART_SEED: deterministic), natural first; the elbow and wrist
            # still pulled toward `pref`. Twin 12-06: a bin drop 35 mm short and a far reach 11 mm short found
            # this way, the rehearsal passed
            rng = np.random.default_rng(RESTART_SEED)
            lo = np.array([self.profile.safe_range(j)[0] for j in self.joints])
            hi = np.array([self.profile.safe_range(j)[1] for j in self.joints])
            # every restart is solved and, of those that reach, the arm shape nearest the start wins (shape_change:
            # the shoulder's first joint weighted most). The first that reached used to win: a random start often
            # lands on a flipped shoulder, and the move there swung joint 1 by 2-3 rad (natural_motion.md)
            fails, oks = best, []
            for _ in range(self.restarts):
                best = None
                run([(project_to_safe(self.profile, dict(zip(self.joints, map(float, rng.uniform(lo, hi)))),
                                      margin=0.01), natural)])
                if best.ok:
                    oks.append(best)
                elif fails is None or (not fails.ok and best.pos_err + best.rot_err * 0.1
                                       < fails.pos_err + fails.rot_err * 0.1 - TRY_TIE):
                    fails = best
            best = min(oks, key=lambda r: (not r.natural, shape_change(self.joints, start, r.q))) if oks else fails
        self.cfg.update(saved)
        return best

    def _solve_once(self, pos, quat, ignore, max_iters, pref: Dict[str, float], shaped: bool = True) -> IKResult:
        target = self.cfg.q.copy()
        for n, v in pref.items():
            target[self.m.jnt_qposadr[self.m.joint(n).id]] = v
        self.posture.set_target(target)
        tasks = self._tasks(pos, quat) if shaped else self._tasks(pos, quat)[:1]
        extra = [self.torso_damp] if self.torso_damp is not None else []
        tasks = tasks + extra
        limits = self.limits + self._collision_limit(ignore)
        constraints = [self.freeze] if self.freeze else []
        reduced = reduced_qp()
        it = 0

        def run(task_list, n, settle):
            nonlocal it
            dt = 0.05
            for k in range(n):
                it += 1
                try:
                    v = _solve_reduced(self, task_list, dt, 1e-3, limits) if reduced else \
                        mink.solve_ik(self.cfg, task_list, dt, "daqp", damping=1e-3, limits=limits, constraints=constraints)
                except mink.NoSolutionFound:  # the constraints can't all hold from here: stop, report the miss
                    return
                step = v * dt
                big = np.abs(step).max()
                if big > 0.2:  # keep each iteration small so the linearisation holds
                    step *= 0.2 / big
                self._integrate(step / dt, dt)
                pe, re = self._errors(pos, quat)
                if pe < POS_TOL * 0.3 and re < ROT_TOL * 0.3 and big < settle:
                    return
                if big < STALL_STEP:
                    # stuck: the solver is at its fixed point short of the target (the shaping tasks
                    # balanced against the hand a few mm off, as on nearly every natural line: ~105 of
                    # its 120 iterations were steps of 1e-15 rad, round-off). What's left would move
                    # nothing; the count stays what running them gave.
                    it += n - k - 1
                    return

        # 1) reach while shaping the arm (elbow low, wrist near the posture) in the null space
        run(tasks, max_iters, settle=2e-3)
        # 2) polish on the hand alone: the damped null-space projection leaks a little near a
        #    straight elbow, so the shaping tasks step aside for the last bit
        run([self.hand] + extra, 60, settle=1e-4)
        pe, re = self._errors(pos, quat)
        q = {**self.arm_q(), **self.torso_q()}  # a whole-body solver returns its torso too
        problems = position_violations(self.profile, q)
        if pe > POS_TOL:
            problems.append(f"misses by {pe * 1e3:.1f} mm")
        if re > ROT_TOL:
            problems.append(f"rotated {math.degrees(re):.1f} deg off")
        if self.collision_pairs is not None:
            gap = self.min_gap(ignore)
            if gap < COLLISION_GAP - GAP_TOL:  # (the gate fails the rehearsal under REHEARSE_GAP)
                problems.append(f"arm {gap * 1e3:.0f} mm from something")
            tg = self.touch_gap(ignore)
            if tg < TOUCH_GAP * TOUCH_REPORT_SHARE:
                problems.append(f"gripper body {tg * 1e3:.0f} mm from the item (only the pads may touch)")
        return IKResult(q=q, ok=not problems, pos_err=pe, rot_err=re, iters=it, problems=problems,
                        natural=shaped)

    def step(self, pos, quat_wxyz=None, frame: str = "world", dt: float = 0.01,
             ignore: Sequence[str] = (), posture_q: Optional[Dict[str, float]] = None,
             orientation_cost: float = 1.0) -> Dict[str, float]:
        """One streaming tick toward the target, at most max_joint_vel per joint. Advances the
        internal state; returns the arm joints to send this tick. Keeps the arm's current shape
        (no elbow pull) -- or drifts toward `posture_q` (arm joints) in the null space, e.g. a
        rehearsed solution, so the streamed path ends on the arm shape the plan checked.
        `orientation_cost`: the weight of 1 rad of turn error against 1 m of position error (1.0: as every
        planner solves; teleop gives the position the say, roplay.teleop.controller)."""
        pos, quat = self.to_world(pos, quat_wxyz, frame)
        target = self.cfg.q.copy()
        for n, v in (posture_q or {}).items():
            target[self.m.jnt_qposadr[self.m.joint(n).id]] = v
        self.posture.set_target(target)
        tasks = self._tasks(pos, quat, elbow=False)
        if quat is not None and orientation_cost != 1.0:
            self.hand.set_orientation_cost(float(orientation_cost))  # (_tasks sets it again on every call)
        if getattr(self, "_vmargin", None) is None:  # (read once per solver: step runs every servo tick)
            self._vmargin = _vel_margin()
        vmax = self.profile.control.max_joint_vel_rad_s * self._vmargin  # under vel_margin x the cap (MOT-32)
        limits = self.limits + self._collision_limit(ignore) + [
            mink.VelocityLimit(self.m, {j: vmax for j in self.joints})]
        constraints = [self.freeze] if self.freeze else []
        try:
            v = _solve_reduced(self, tasks, dt, 1e-3, limits) if reduced_qp() else \
                mink.solve_ik(self.cfg, tasks, dt, "daqp", damping=1e-3, limits=limits, constraints=constraints)
        except mink.NoSolutionFound:  # no step keeps every limit: hold this tick (the caller sees the error)
            return self.arm_q()
        self._integrate(v, dt)
        return self.arm_q()
