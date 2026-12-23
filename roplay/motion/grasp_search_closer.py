"""GraspSearch's 'move closer' answers: how far the item, or the bin, must come when nothing reaches (moved from
roplay/motion/grasp_search.py as they were). A mixin: grasp_search.GraspSearch inherits it. This module never
imports grasp_search.py."""

from __future__ import annotations

from typing import Optional

import numpy as np

from roplay.motion.grasp_search_candidates import sample
from roplay.motion.grasp_search_common import CLOSER_BEST, CLOSER_COARSE, CLOSER_FINE, CLOSER_STEPS, PRE
from roplay.motion.grasp_search_results import MoveCloser


class CloserMixin:
    """GraspSearch's methods that say how far the item or the bin must come."""

    def _reaches_at(self, cb, height, width, iy, arms, chains, shoulders, footprint, lift, t_now) -> Optional[str]:
        """Does any grip sampled around the item at `cb` (base_link) reach (pre-grasp, grasp, lift; IK only)? The arm
        that does, else None."""
        tilt = self._tilt
        C = sample(cb, height, width, iy, list(arms), shoulders, footprint, item_tilt=None if tilt is None else tilt[0])
        a_ = C.R[:, :, 2]
        WP = np.stack([C.grasp - PRE * a_, C.grasp, C.grasp + lift * (np.array([0.0, 0.0, 1.0]) if tilt is None
                                                                       else tilt[0][:, 2])], 1)
        for ai, arm in enumerate(C.arms):
            ch = chains[arm]
            sel = np.flatnonzero(C.arm == ai)
            sel = sel[(np.linalg.norm(WP[sel] - ch.shoulder(t_now), axis=2) <= ch.reach_max).all(1)]
            if not len(sel):
                continue
            T = np.repeat(t_now[None], len(sel), 0)
            qg, pe, re = self._solve(ch, WP[sel, 1], C.R[sel], T, ch.q_now[ch.nt:])
            good = np.flatnonzero(self._err(pe, re) <= 1.0)
            for w in (0, 2):
                if not len(good):
                    break
                _, pe2, re2 = ch.ik(WP[sel[good], w], C.R[sel[good]], qg[good], T[good], iters=40)
                good = good[self._err(pe2, re2) <= 1.0]
            if len(good):
                return arm
        return None

    def _move_closer_item(self, cb, height, width, iy, arms, chains, shoulders, footprint, lift, t_now
                          ) -> Optional[MoveCloser]:
        """No grip reaches the item: how far it must come toward the robot (or the robot toward it). Grips are sampled
        afresh around the item moved toward base_link's origin -- what a stand that much closer would offer -- in
        CLOSER_COARSE steps, then halved down to CLOSER_FINE. None when a grip reaches it where it is (IK alone): then
        it isn't the distance that stopped every grip, and 'move closer' would be wrong."""
        d0 = np.linalg.norm(cb[:2])
        to = -cb[:2] / max(d0, 1e-6)

        def at(s):
            c = np.array(cb, float)
            c[:2] += s * to
            return self._reaches_at(c, height, width, iy, arms, chains, shoulders, footprint, lift, t_now)

        if at(0.0) is not None:
            return None
        lo, hi, arm = 0.0, None, None
        for s in np.arange(CLOSER_COARSE, min(CLOSER_STEPS[-1], d0 - 0.25) + 1e-9, CLOSER_COARSE):
            a = at(float(s))
            if a is not None:
                hi, arm = float(s), a
                break
            lo = float(s)
        if hi is None:
            return MoveCloser("item", None)
        while hi - lo > CLOSER_FINE:
            mid = 0.5 * (lo + hi)
            a = at(mid)
            if a is not None:
                hi, arm = mid, a
            else:
                lo = mid
        return MoveCloser("item", round(hi, 3), arm, (float(to[0]), float(to[1])))

    def _move_closer(self, C, keep, err, WP, T, chains) -> Optional[MoveCloser]:
        """(Kept for a scene with no item frame at hand.) No grip reaches the item: the nearest misses re-solved with
        all three waypoints moved toward base_link's origin in CLOSER_STEPS; the first step at which one reaches."""
        cand = np.flatnonzero(keep) if keep.any() else np.arange(len(C))
        if not len(cand):
            return MoveCloser("item", None)
        worst = err[cand].max(1)
        cand = cand[np.argsort(worst)[:CLOSER_BEST]]
        for step in CLOSER_STEPS:
            for ai, arm in enumerate(C.arms):
                s = cand[C.arm[cand] == ai]
                if not len(s):
                    continue
                ch = chains[arm]
                g = WP[s, 1, :2]
                to = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)  # toward base_link's origin
                good = np.ones(len(s), bool)
                Qp = None
                for w in (1, 0, 2):
                    P = WP[s, w].copy()
                    P[:, :2] += step * to
                    q0 = np.repeat(ch.q_now[ch.nt:][None], len(s), 0) if Qp is None else Qp
                    q, pe, re = (self._solve(ch, P, C.R[s], T[s], ch.q_now[ch.nt:]) if Qp is None else
                                 ch.ik(P, C.R[s], q0, T[s], iters=30))
                    if Qp is None:
                        Qp = q
                    good &= self._err(pe, re) <= 1.0
                if good.any():
                    j = s[np.flatnonzero(good)[0]]
                    g0 = WP[j, 1, :2]
                    return MoveCloser("item", float(step), arm, tuple(map(float, -g0 / max(np.linalg.norm(g0), 1e-6))))
        return MoveCloser("item", None)

    def _bin_closer(self, C, cand_mask, Q, T, chains, spots_b, height) -> Optional[MoveCloser]:
        """The item reaches but the drop doesn't: how far the bin must come toward the robot (the drop spots moved
        toward base_link's origin in CLOSER_STEPS, re-solved from the grips' lifts)."""
        cand = np.flatnonzero(cand_mask)[:CLOSER_BEST]
        ok = np.zeros(len(C), bool)
        ok[cand] = True
        for step in CLOSER_STEPS:
            moved = {}
            for a, v in spots_b.items():
                moved[a] = []
                for sp in v:
                    q = sp.copy()
                    q[:2] += step * (-sp[:2] / max(np.linalg.norm(sp[:2]), 1e-6))
                    moved[a].append(q)
            got = self._bin_reach(C, ok, Q, T, chains, moved, height)
            if got.any():
                i = int(np.flatnonzero(got)[0])
                sp = spots_b[C.arms[C.arm[i]]][0]
                return MoveCloser("bin", float(step), C.arms[C.arm[i]],
                                  tuple(map(float, -sp[:2] / max(np.linalg.norm(sp[:2]), 1e-6))))
        return MoveCloser("bin", None)
