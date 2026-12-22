"""GraspSearch's batched solves around the grasp IK: the tolerance measure, grips solved by group, the pre-grasp
and the lift along their lines, the reach margin (moved from roplay/motion/grasp_search.py as they were; `_solve`
itself stays there: tests set RESTARTS on that module). A mixin: grasp_search.GraspSearch inherits it. This module
never imports grasp_search.py."""

from __future__ import annotations

import numpy as np

from roplay.motion.grasp_search_candidates import Candidates
from roplay.motion.grasp_search_chain import ArmChain
from roplay.motion.grasp_search_common import (ALONG_ITERS, ALONG_STEPS, CHAIN_JUMP, GROUP_GIVE_UP, GROUP_ITERS,
                                               MARGIN_STEPS)


class SolveMixin:
    """GraspSearch's methods that solve many grips at once around `_solve`."""

    def _waypoints(self, C, sub, Q, err, T, chains, WP) -> np.ndarray:
        """The pre-grasp and the lift for grips `sub` (their grasp solved), along the lines from the grasp (one arm
        shape): fills Q / err; True where all three reach and no joint jumps more than CHAIN_JUMP between them."""
        for ai, arm in enumerate(C.arms):
            s = sub[C.arm[sub] == ai]
            if not len(s):
                continue
            ch = chains[arm]
            for w in (0, 2):
                live = s[err[s, 1] <= 1.0] if w == 0 else s[err[s, 0] <= 1.0]
                if not len(live):
                    continue
                q2, pe2, re2 = self._along(ch, WP[live, 1], WP[live, w], C.R[live], Q[live, 1], T[live])
                Q[live, w] = q2
                err[live, w] = self._err(pe2, re2)
        jump = np.maximum(np.abs(Q[sub, 0] - Q[sub, 1]).max(1), np.abs(Q[sub, 2] - Q[sub, 1]).max(1))
        return (err[sub] <= 1.0).all(1) & (jump <= CHAIN_JUMP)

    @staticmethod
    def _err(pe: np.ndarray, re: np.ndarray) -> np.ndarray:
        """<= 1: within the arm IK's tolerances (POS_TOL, ROT_TOL)."""
        from roplay.motion.ik import POS_TOL, ROT_TOL

        return np.maximum(pe / POS_TOL, re / ROT_TOL)

    def _solve_grouped(self, ch: ArmChain, P, R, T, qa_now):
        """`_solve` for many grips, hierarchically: grips held the same way (rotation, torso) differ only in where
        on the item (height, depth): one of each is solved in full, the rest start from its answer; only those that
        then miss (and whose representative came within GROUP_GIVE_UP) get the full solve too."""
        key = np.concatenate([np.round(R.reshape(len(R), 9), 4), np.round(T, 4)], 1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        if len(first) * 2 > len(P):  # (few repeats: nothing to gain)
            return self._solve(ch, P, R, T, qa_now)
        Qr, per, rer = self._solve(ch, P[first], R[first], T[first], qa_now)
        Q, pe, re = ch.ik(P, R, Qr[inv], T, iters=GROUP_ITERS, q_pref=qa_now)
        e = self._err(pe, re)
        retry = np.flatnonzero((e > 1.0) & (per[inv] < GROUP_GIVE_UP))
        retry = retry[~np.isin(retry, first)]
        if len(retry):
            Q2, pe2, re2 = self._solve(ch, P[retry], R[retry], T[retry], qa_now)
            better = self._err(pe2, re2) < e[retry]
            Q[retry[better]], pe[retry[better]], re[retry[better]] = Q2[better], pe2[better], re2[better]
        return Q, pe, re

    @staticmethod
    def _along(ch: ArmChain, P0, P1, R, Q0, T, steps: int = ALONG_STEPS):
        """IK to P1 by continuation along the straight line from P0 (where Q0 has the hand), the rotation held: one
        arm shape, as the grab's straight moves keep it (the pre-grasp -> grasp line, the lift)."""
        Q = Q0
        for k in range(1, steps + 1):
            f = k / steps
            Q, pe, re = ch.ik(P0 + f * (P1 - P0), R, Q, T, iters=ALONG_ITERS if k < steps else 2 * ALONG_ITERS,
                              q_pref=None, elbow=False)  # (a straight move keeps the arm's shape: no elbow pull)
        return Q, pe, re

    def _margin(self, C: Candidates, sel, Q, T, chains, WP) -> np.ndarray:
        """Reach margin (m) per selected candidate: how much further out (away from its shoulder, level) all three
        waypoints still reach, in MARGIN_STEPS."""
        out = np.zeros(len(sel))
        for ai, arm in enumerate(C.arms):
            k = np.flatnonzero(C.arm[sel] == ai)
            if not len(k):
                continue
            i = sel[k]
            ch = chains[arm]
            Rb, pb, _ = ch.frames(ch.full(Q[i, 1], T[i]))
            sh = pb[:, 0, :2] if ch.nt == 0 else pb[:, ch.nt, :2]  # (the arm's first body: the shoulder)
            out_dir = WP[i, 1, :2] - sh
            out_dir /= np.maximum(np.linalg.norm(out_dir, axis=1, keepdims=True), 1e-6)
            alive = np.ones(len(i), bool)
            for step in MARGIN_STEPS:
                if not alive.any():
                    break
                j = np.flatnonzero(alive)
                good = np.ones(len(j), bool)
                for w in (0, 1, 2):
                    P = WP[i[j], w].copy()
                    P[:, :2] += step * out_dir[j]
                    _, pe, re = ch.ik(P, C.R[i[j]], Q[i[j], w], T[i[j]], iters=25)
                    good &= self._err(pe, re) <= 1.0
                out[k[j[good]]] = step
                alive[j[~good]] = False
        return out
