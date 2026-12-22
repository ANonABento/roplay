"""Batched kinematics and IK of one arm (and the torso under it) from the MuJoCo model, in numpy: ArmChain and its
rotation helpers (moved from roplay/motion/grasp_search.py, which still offers every name). This module never
imports grasp_search.py."""

from __future__ import annotations

import hashlib
import math
from typing import Dict, Optional

import mujoco
import numpy as np

from roplay.motion.grasp_search_common import (ELBOW_GAIN, IK_DAMP, IK_ITERS, IK_WORK, NULL_GAIN, ROT_W, ROW_MEMO,
                                               STALL_EVERY, STALL_FAR, STALL_GAIN, STEP_MAX, row_memo_on)
from roplay.motion.shared import RULE_MARGIN_RAD

# =========================================================================================================
# Batched kinematics of one arm (and the torso under it) from the MuJoCo model
# =========================================================================================================
def _quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def _rot_axis(axis: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotations about a fixed unit axis by angles (N,)."""
    k = np.asarray(axis, float)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3)[None] + s * K[None] + (1 - c) * (K @ K)[None]


def _rotvec(R: np.ndarray) -> np.ndarray:
    """(N, 3) rotation vectors of (N, 3, 3) rotations."""
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)
    ang = np.arccos(tr)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    s = np.sin(ang)
    small = s < 1e-6
    k = np.where(small, 0.5, ang / np.where(small, 1.0, 2 * s))
    out = v * k[:, None]
    near_pi = small & (ang > 1.0)
    if near_pi.any():  # (rare after a warm start) axis from the diagonal
        Rn = R[near_pi]
        ax = np.sqrt(np.clip((np.diagonal(Rn, axis1=1, axis2=2) + 1) / 2, 0, 1))
        ax[:, 1] *= np.where(Rn[:, 0, 1] + Rn[:, 1, 0] >= 0, 1, -1)
        ax[:, 2] *= np.where(Rn[:, 0, 2] + Rn[:, 2, 0] >= 0, 1, -1)
        out[near_pi] = ax * math.pi
    return out


class _Sink(list):
    """A list that keeps nothing (frames(stack=False): only the last body is wanted)."""

    def append(self, x) -> None:
        pass


class ArmChain:
    """One arm's kinematic chain from base_link to its TCP site, torso joints included, in numpy, batched.

    fk(Q) -> TCP positions / rotations (base_link frame); bodies(Q) -> every chain body's frame (for the
    surface points); jac. Q: (N, len(names)) with names = torso joints + arm joints."""

    def __init__(self, model: mujoco.MjModel, profile, arm: str, qpos: np.ndarray):
        m = model
        self.m, self.profile, self.arm = m, profile, arm
        spec = profile.arms[arm]
        self.arm_joints = list(spec.joints)
        self.torso_joints = list(profile.groups.get("body", []))
        self.names = self.torso_joints + self.arm_joints
        site = m.site(f"{spec.end_effector}_tcp").id
        base = m.body(profile.base_frame).id
        b = int(m.site_bodyid[site])
        chain = []
        while b != base and b > 0:
            chain.append(b)
            b = int(m.body_parentid[b])
        if b != base:
            raise ValueError(f"the {arm} TCP isn't under {profile.base_frame}")
        self.bodies = list(reversed(chain))
        idx = {n: i for i, n in enumerate(self.names)}
        self.steps = []  # per body: (pos, rot, [(joint index in names, axis, anchor)])
        for bb in self.bodies:
            js = []
            for j in range(m.njnt):
                if m.jnt_bodyid[j] != bb:
                    continue
                if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or m.joint(j).name not in idx:
                    raise ValueError(f"unexpected joint {m.joint(j).name} on the {arm} chain")
                js.append((idx[m.joint(j).name], m.jnt_axis[j].copy(), m.jnt_pos[j].copy()))
            self.steps.append((m.body_pos[bb].copy(), _quat_mat(m.body_quat[bb]), js))
        self.site_pos = m.site_pos[site].copy()
        self.site_rot = _quat_mat(m.site_quat[site])
        self.lo = np.array([profile.safe_range(j)[0] for j in self.arm_joints]) + RULE_MARGIN_RAD
        self.hi = np.array([profile.safe_range(j)[1] for j in self.arm_joints]) - RULE_MARGIN_RAD
        self.rules = [([self.arm_joints.index(j) for j in r.joints], float(r.max))
                      for r in profile.safety_rules.sum_abs_max if all(j in self.arm_joints for j in r.joints)]
        adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in self.names}
        self.q_now = np.array([qpos[adr[n]] for n in self.names], float)
        self.nt = len(self.torso_joints)
        # an upper bound on how far the TCP gets from the first arm joint's anchor: every offset after it, summed
        k = self._split()
        self.reach_max = float(sum(np.linalg.norm(pos) + sum(np.linalg.norm(anc) for _, _, anc in js) * 2
                                   for pos, _, js in self.steps[k + 1:]) + np.linalg.norm(self.site_pos)) + 0.01

    def shoulder(self, torso) -> np.ndarray:
        """The first arm joint's anchor (base_link) for a torso pose."""
        k = self._split()
        R0, p0, _, _, _ = self._root(torso)
        pos, rot, js = self.steps[k]
        return p0 + R0 @ pos + (R0 @ rot) @ js[0][2]

    def _walk(self, steps, R, p, Q, Rs, ps, axes):
        for pos, rot, js in steps:
            p = p + R @ pos
            R = R @ rot
            for ji, ax, anc in js:
                a_w = R @ ax
                axes[ji] = (a_w, p + R @ anc)
                if np.any(anc):
                    p = p + R @ anc
                if ax[0] == 0.0 and ax[1] == 0.0 and ax[2] == 1.0:  # (every arm joint: about its own z, the cheap way)
                    c, s = np.cos(Q[:, ji])[:, None], np.sin(Q[:, ji])[:, None]
                    x, y = R[:, :, 0], R[:, :, 1]
                    Rn = np.empty((len(R), 3, 3))  # (the very numbers np.stack gave, without its copies)
                    Rn[:, :, 0] = x * c + y * s
                    Rn[:, :, 1] = y * c - x * s
                    Rn[:, :, 2] = R[:, :, 2]
                    R = Rn
                else:
                    R = R @ _rot_axis(ax, Q[:, ji])
                if np.any(anc):
                    p = p - R @ anc
            Rs.append(R)
            ps.append(p)
        return R, p

    def _root(self, torso: np.ndarray):
        """The frames up to the arm's first joint for one torso pose (memoised: few torso poses per search)."""
        key = np.round(np.asarray(torso, float), 9).tobytes()
        memo = self.__dict__.setdefault("_roots", {})
        got = memo.get(key)
        if got is None:
            Q = np.concatenate([np.asarray(torso, float), np.zeros(len(self.arm_joints))])[None]
            Rs, ps, axes = [], [], {}
            k = self._split()
            R, p = self._walk(self.steps[:k], np.eye(3)[None], np.zeros((1, 3)), Q, Rs, ps, axes)
            got = memo[key] = (R[0], p[0], [r[0] for r in Rs], [x[0] for x in ps],
                               {j: (a[0], o[0]) for j, (a, o) in axes.items()})
            if len(memo) > 64:
                memo.clear()
        return got

    def _split(self) -> int:
        """Index of the first chain step that carries an arm joint."""
        k = getattr(self, "_k", None)
        if k is None:
            k = next(i for i, (_, _, js) in enumerate(self.steps) if any(ji >= self.nt for ji, _, _ in js))
            self._k = k
        return k

    def frames(self, Q: np.ndarray, stack: bool = True):
        """Every chain body's (R (N, nb, 3, 3), p (N, nb, 3)) and every joint's (axis, anchor) in base_link."""
        N = len(Q)
        k = self._split()
        T = Q[:, :self.nt]
        if N == 0 or np.all(T == T[0]):  # one torso pose (no lean): its root broadcast
            r = self._root(T[0] if N else self.q_now[:self.nt])
            R0, p0 = np.broadcast_to(r[0], (N, 3, 3)), np.broadcast_to(r[1], (N, 3))
            Rs = [np.broadcast_to(x, (N, 3, 3)) for x in r[2]] if stack else []
            ps = [np.broadcast_to(x, (N, 3)) for x in r[3]] if stack else []
            axes = {}
        else:
            uniq, inv = np.unique(np.round(T, 9), axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            roots = [self._root(t) for t in uniq]
            R0 = np.stack([r[0] for r in roots])[inv]
            p0 = np.stack([r[1] for r in roots])[inv]
            Rs = [np.stack([r[2][i] for r in roots])[inv] for i in range(k)] if stack else []
            ps = [np.stack([r[3][i] for r in roots])[inv] for i in range(k)] if stack else []
            axes = {}
        if not stack:
            Rs, ps = _Sink(), _Sink()
        R, p = self._walk(self.steps[k:], R0, p0, Q, Rs, ps, axes)
        if not stack:
            return R, p, axes
        del N
        return np.stack(Rs, 1), np.stack(ps, 1), axes

    def fk(self, Q: np.ndarray):
        R, p, axes = self.frames(Q, stack=False)
        return p + R @ self.site_pos, R @ self.site_rot, axes

    def full(self, Qarm: np.ndarray, torso: np.ndarray) -> np.ndarray:
        """(N, names) from arm joints (N, 7) and torso joints ((nt,) or (N, nt))."""
        T = np.broadcast_to(np.asarray(torso, float), (len(Qarm), self.nt))
        return np.concatenate([T, Qarm], 1)

    def project(self, Qa: np.ndarray) -> np.ndarray:
        Qa = np.clip(Qa, self.lo, self.hi)
        for ids, mx in self.rules:
            s = np.abs(Qa[:, ids]).sum(1)
            over = s > mx - RULE_MARGIN_RAD
            if over.any():
                Qa[np.ix_(over, ids)] *= ((mx - RULE_MARGIN_RAD) / s[over])[:, None]
        return Qa

    @staticmethod
    def _dls(J: np.ndarray, e: np.ndarray, toward: np.ndarray) -> np.ndarray:
        """Damped least-squares step for error e, plus a null-space pull `toward` (the preferred shape)."""
        n = J.shape[2]
        JJt = J @ np.transpose(J, (0, 2, 1)) + IK_DAMP ** 2 * np.eye(J.shape[1])[None]
        X = np.linalg.solve(JJt, np.concatenate([e[:, :, None], J], 2))
        dq = np.einsum("nji,nj->ni", J, X[:, :, 0])
        Jp = np.einsum("nji,njk->nik", J, X[:, :, 1:])  # J^T (J J^T)^-1 J
        return dq + np.einsum("nik,nk->ni", np.eye(n)[None] - Jp, toward)

    def _elbow_pull(self, A: np.ndarray, O: np.ndarray) -> np.ndarray:
        """The arm IK's natural-elbow wish as a joint velocity (ik.ArmIK._tasks: the elbow -- the middle joint's body
        -- pulled ELBOW_DROP below the shoulder and ELBOW_OUT out to its side, sideways and down only), for the null
        space: stage 1's arm shapes are then the ones the planner's IK settles on (its unseen-space and clearance
        checks see the same elbow). A, O: (n, 3, 7) joint axes and anchors, base_link."""
        from roplay.motion.ik import ELBOW_DROP, ELBOW_OUT

        e_i = 3  # the middle of 7: ArmIK's elbow body (the one joint 4 turns)
        pe_, sh = O[:, :, e_i], O[:, :, 0]
        out = np.where(np.abs(sh[:, 1]) > 1e-3, np.copysign(ELBOW_OUT, sh[:, 1]), 0.0)
        err = np.stack([np.zeros(len(sh)), sh[:, 1] + out - pe_[:, 1], sh[:, 2] - ELBOW_DROP - pe_[:, 2]], 1)
        Je = np.zeros((len(sh), 3, 7))
        D = pe_[:, :, None] - O[:, :, :e_i]
        a = A[:, :, :e_i]
        Je[:, 1, :e_i] = a[:, 2] * D[:, 0] - a[:, 0] * D[:, 2]
        Je[:, 2, :e_i] = a[:, 0] * D[:, 1] - a[:, 1] * D[:, 0]
        X = np.linalg.solve(Je @ np.transpose(Je, (0, 2, 1)) + IK_DAMP ** 2 * np.eye(3)[None], err[:, :, None])
        return np.einsum("nji,nj->ni", Je, X[:, :, 0])

    row_memo: Optional[Dict] = None  # rows solved before (roplay.sim.rehearse: one per look, the tries share it)

    def ik(self, P: np.ndarray, R: np.ndarray, Qa0: np.ndarray, torso: np.ndarray, iters: int = IK_ITERS,
           q_pref: Optional[np.ndarray] = None, elbow: bool = True):
        """Batched damped-least-squares IK for TCP targets (base_link frame), arm joints only. Returns
        (Qa (N, 7), position error (N,), rotation error (N,)).

        Each row is its own solve (its own live mask, stall check and step; every product is per row), so with one
        torso pose for the whole batch a row's answer is a function of the row alone: rows `row_memo` has seen (the
        same target, start, torso, preferred shape, iterations, on this chain) are its very answers, the rest are
        solved as one batch. A batch over several torso poses (a lean) is solved whole as ever: which rows are still
        live there decides whether the chain's root is broadcast or rounded per pose."""
        memo = self.row_memo
        N = len(Qa0)
        if memo is None or not N or not row_memo_on() or (np.ndim(torso) == 2 and not np.all(torso == torso[0])):
            return self._ik(P, R, Qa0, torso, iters, q_pref, elbow)
        T = np.asarray(torso[0] if np.ndim(torso) == 2 else torso, float)
        pref = np.zeros((N, 0)) if q_pref is None else np.broadcast_to(np.asarray(q_pref, float), (N, len(self.arm_joints)))
        rows = np.ascontiguousarray(np.concatenate([np.asarray(P, float).reshape(N, -1), np.asarray(R, float).reshape(N, -1),
                                                    np.asarray(Qa0, float).reshape(N, -1), pref], 1))
        head = self._row_ident() + repr((int(iters), q_pref is None, bool(elbow))).encode() + T.tobytes()
        keys = [head + rows[i].tobytes() for i in range(N)]
        got = [memo.get(k) for k in keys]
        miss = [i for i, g in enumerate(got) if g is None]
        Q = np.empty((N, len(self.arm_joints)))
        pe, re = np.empty(N), np.empty(N)
        for i, g in enumerate(got):
            if g is not None:
                Q[i], pe[i], re[i] = g
        if miss:
            mi = np.array(miss, int)
            Qm, pem, rem = self._ik(P[mi], R[mi], Qa0[mi], torso[mi] if np.ndim(torso) == 2 else torso, iters,
                                    None if q_pref is None else pref[mi], elbow)
            Q[mi], pe[mi], re[mi] = Qm, pem, rem
            if len(memo) + len(miss) > ROW_MEMO:
                memo.clear()
            for j, i in enumerate(miss):
                memo[keys[i]] = (Qm[j].copy(), float(pem[j]), float(rem[j]))
        return Q, pe, re

    def _row_ident(self) -> bytes:
        """The chain's make-up (its kinematics, safe ranges and wrist rules): a row memo's key starts with it."""
        got = self.__dict__.get("_ident")
        if got is None:
            parts = [repr((self.arm, self.names, self.nt, self.rules)).encode(), self.site_pos.tobytes(),
                     self.site_rot.tobytes(), self.lo.tobytes(), self.hi.tobytes()]
            for pos, rot, js in self.steps:
                parts += [pos.tobytes(), rot.tobytes()] + [repr(ji).encode() + ax.tobytes() + anc.tobytes()
                                                           for ji, ax, anc in js]
            got = self._ident = hashlib.sha1(b"|".join(parts)).digest()
        return got

    def _ik(self, P: np.ndarray, R: np.ndarray, Qa0: np.ndarray, torso: np.ndarray, iters: int = IK_ITERS,
            q_pref: Optional[np.ndarray] = None, elbow: bool = True):
        """ik's batch solve (no memo)."""
        from roplay.motion.ik import POS_TOL, ROT_TOL

        Qa = self.project(np.array(Qa0, float))
        N = len(Qa)
        nt = self.nt
        pref = Qa.copy() if q_pref is None else np.broadcast_to(q_pref, Qa.shape)
        live = np.ones(N, bool)
        pe = re = None
        last = np.full(N, np.inf)  # each row's error STALL_EVERY iterations ago
        for it in range(iters):
            idx = np.flatnonzero(live)
            if not len(idx):
                break
            Q = self.full(Qa[idx], torso[idx] if np.ndim(torso) == 2 else torso)
            IK_WORK[0] += len(idx)
            IK_WORK[1] += 1
            p, Rt, axes = self.fk(Q)
            ep = P[idx] - p
            er = _rotvec(R[idx] @ np.transpose(Rt, (0, 2, 1)))
            pn, rn = np.linalg.norm(ep, axis=1), np.linalg.norm(er, axis=1)
            done = (pn < POS_TOL * 0.3) & (rn < ROT_TOL * 0.3)
            if it and it % STALL_EVERY == 0:  # settled on a miss (a joint limit, out of reach): stop that row
                e = pn + rn * ROT_W
                stuck = (e > STALL_FAR * POS_TOL) & (e > STALL_GAIN * last[idx])
                last[idx] = e
                if stuck.any():
                    live[idx[stuck]] = False
                    keep_ = ~stuck
                    idx, p, Rt, ep, er, done = idx[keep_], p[keep_], Rt[keep_], ep[keep_], er[keep_], done[keep_]
                    axes = {k: (a[keep_], o[keep_]) for k, (a, o) in axes.items()}
                    if not len(idx):
                        break
            A = np.stack([axes[nt + k][0] for k in range(7)], 2)  # (n, 3, 7) joint axes
            D = p[:, :, None] - np.stack([axes[nt + k][1] for k in range(7)], 2)  # anchor -> TCP
            J = np.empty((len(idx), 6, 7))
            J[:, 0] = A[:, 1] * D[:, 2] - A[:, 2] * D[:, 1]
            J[:, 1] = A[:, 2] * D[:, 0] - A[:, 0] * D[:, 2]
            J[:, 2] = A[:, 0] * D[:, 1] - A[:, 1] * D[:, 0]
            J[:, 3:] = A * ROT_W
            e = np.concatenate([ep, er * ROT_W], 1)
            qi = Qa[idx]
            null = NULL_GAIN * (pref[idx] - qi)
            if ELBOW_GAIN and elbow:
                O = np.stack([axes[nt + k][1] for k in range(7)], 2)
                null = null + ELBOW_GAIN * self._elbow_pull(A, O)
            dq = self._dls(J, e, null)
            # active set: a joint at its safe limit that the step pushes further is held there, the rest solve again
            # (the answer often has a wrist joint on its limit: plain clamping stalls the solve short of it)
            lock = ((qi <= self.lo + 1e-6) & (dq < 0)) | ((qi >= self.hi - 1e-6) & (dq > 0))
            rows = np.flatnonzero(lock.any(1))
            if len(rows):
                Jl = J[rows] * (~lock[rows])[:, None, :]
                dq[rows] = self._dls(Jl, e[rows], null[rows] * (~lock[rows])) * (~lock[rows])
            big = np.abs(dq).max(1)
            dq *= np.minimum(1.0, STEP_MAX / np.maximum(big, 1e-12))[:, None]
            dq[done] = 0.0
            Qa[idx] = self.project(Qa[idx] + dq)
            live[idx[done | (big < 1e-7)]] = False
        Q = self.full(Qa, torso)
        p, Rt, _ = self.fk(Q)
        pe = np.linalg.norm(P - p, axis=1)
        re = np.linalg.norm(_rotvec(R @ np.transpose(Rt, (0, 2, 1))), axis=1)
        return Qa, pe, re
