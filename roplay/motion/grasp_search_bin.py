"""The drop over the bin in the grasp search: does a held item reach a drop spot (GraspSearch's `_bin_reach`, a
mixin grasp_search.GraspSearch inherits), and a twin's drop spots (moved from roplay/motion/grasp_search.py as
they were, which still offers every name). This module never imports grasp_search.py."""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from roplay.motion.grasp_search_candidates import Candidates
from roplay.motion.grasp_search_common import BIN_LOW, BIN_RISE, BIN_TIPS, BIN_TURNS


BIN_SPOT_MARGIN = 0.05  # m: the nearest drop spot is this far inside the opening's edge toward the robot


def bin_spots_of(robot) -> Optional[Dict[str, List[np.ndarray]]]:
    """Drop spots (world) at a twin's bin opening for stage 1's drop check, per arm: its centre and toward that arm's
    shoulder, as `SimSkills.discard` lays them out (that one also knows the held item's size: this keeps
    BIN_SPOT_MARGIN). At the opening's height: a reach check only. The drop itself tries the same spots just above
    the bin's floor first (discard's deep spots, 12-12) and these after, so a grip that reaches these can always drop."""
    venue = getattr(robot, "venue", None)
    b = getattr(venue, "bin", None) if venue is not None else None
    if b is None:
        return None
    try:
        top = float(robot.d.site("bin_opening").xpos[2])
    except KeyError:
        top = float(b.z + b.size[2])
    m = robot.m
    out = {}
    for arm, spec in robot.profile.arms.items():
        sh = robot.d.xpos[int(m.jnt_bodyid[m.joint(spec.joints[0]).id])][:2]
        to = np.array([sh[0] - b.pose.x, sh[1] - b.pose.y])
        to /= max(np.linalg.norm(to), 1e-6)
        foot = b.size[:2] if getattr(b, "bottom", None) is None else [v - 2 * b.wall for v in b.bottom]
        hx, hy = foot[0] / 2 - BIN_SPOT_MARGIN, foot[1] / 2 - BIN_SPOT_MARGIN
        cb, sb = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        du, dv = cb * to[0] + sb * to[1], -sb * to[0] + cb * to[1]
        lims = [h / abs(c) for h, c in ((hx, du), (hy, dv)) if abs(c) > 1e-6]
        inner = max(0.0, min(lims)) if lims and hx > 0 and hy > 0 else 0.0
        out[arm] = [np.array([b.pose.x + k * to[0], b.pose.y + k * to[1], top]) for k in (inner, inner / 2, 0.0)]
    return out


class BinMixin:
    """GraspSearch's drop check."""

    def _bin_reach(self, C: Candidates, ok, Q, T, chains, spots_b, height) -> np.ndarray:
        """Per candidate: does a drop over any spot reach (at the release height and the carry's end), with the
        item held as this grip holds it (turned about the vertical, or tipped, as the drop may)?"""
        sel = np.flatnonzero(ok)
        out = np.zeros(len(C), bool)
        rots = []
        for t in BIN_TURNS:
            c, s = math.cos(t), math.sin(t)
            rots.append(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]))
        for tip in BIN_TIPS:
            for ax in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                c_, s_ = math.cos(tip), math.sin(tip)
                K = np.array([[0.0, 0.0, ax[1]], [0.0, 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
                rots.append(np.eye(3) + s_ * K + (1 - c_) * K @ K)
        rots = np.array(rots)
        for ai, arm in enumerate(C.arms):
            s_i = sel[C.arm[sel] == ai]
            spots = spots_b.get(arm, ())
            if not len(s_i) or not len(spots):
                continue
            ch = chains[arm]
            # the held item's bottom from the TCP (along its own axis, as held): its middle is `height` below the grasp
            below = height / 2 + C.height[s_i]
            ax_i = None if self._tilt is None else self._tilt[0][:, 2]  # (its axis on a tilted top)
            # grips that hold the item the same way (rotation, height in the hand, torso) drop the same way: one each
            key = np.concatenate([np.round(C.R[s_i].reshape(len(s_i), 9), 3), np.round(below, 2)[:, None],
                                  np.round(T[s_i], 3)], 1)
            _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            memo = self.__dict__.setdefault("_bin_memo", {})  # (this search's earlier chunks: the same holds)
            kb = [(arm, key[f].tobytes(), np.asarray(spots).round(3).tobytes()) for f in first]
            known = np.array([memo.get(k_) for k_ in kb], dtype=object)
            todo = np.flatnonzero([v is None for v in known])
            if not len(todo):
                out[s_i] = np.array(known, bool)[inv]
                continue
            first_all, first = first, first[todo]
            u = s_i[first]
            nu, nS = len(u), len(spots)
            reach_u = np.zeros(nu, bool)
            # the held rotation as it is first (most drops), then the other turns / tips for what didn't reach; each
            # phase every (grip, spot, rotation) at once: the release height, then the rise for those that reach it
            for rr in (rots[:1], rots[1:]):
                left = np.flatnonzero(~reach_u)
                if not len(left) or not len(rr):
                    continue
                nR, n_ = len(rr), len(left)
                Rt = np.einsum("rij,njk->nrik", rr, C.R[u[left]])  # (n_, nR, 3, 3)
                Rt = np.repeat(Rt[:, None], nS, 1).reshape(-1, 3, 3)
                sp = np.repeat(np.repeat(np.asarray(spots)[None], n_, 0)[:, :, None], nR, 2).reshape(-1, 3)
                b_ = np.repeat(below[first[left]], nS * nR)
                q0 = np.repeat(Q[u[left], 2], nS * nR, 0)
                Tk = np.repeat(T[u[left]], nS * nR, 0)
                # the item's bottom hangs `below` the hand along the turned / tipped item axis: a tipped hold puts the
                # hand that far beside the spot (SimSkills._release_at: tcp = spot + z - Rz @ off)
                up_k = np.tile(rr[:, :, 2] if ax_i is None else rr @ ax_i, (n_ * nS, 1))  # (rows, 3): the item's axis per row
                tgt = sp + b_[:, None] * up_k
                tgt[:, 2] += BIN_LOW
                q, pe, re = ch.ik(tgt, Rt, q0, Tk, iters=40)
                good = np.flatnonzero(self._err(pe, re) <= 1.0)
                if len(good):
                    tgt = sp[good] + b_[good][:, None] * up_k[good]
                    tgt[:, 2] += BIN_RISE
                    _, pe2, re2 = ch.ik(tgt, Rt[good], q[good], Tk[good], iters=30)
                    good = good[self._err(pe2, re2) <= 1.0]
                reach_u[left[good // (nS * nR)]] = True
            for t_, v in zip(todo, reach_u):
                memo[kb[t_]] = bool(v)
                known[t_] = bool(v)
            out[s_i] = np.array(known, bool)[inv]
            del first_all
        return out
