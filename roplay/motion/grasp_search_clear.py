"""GraspSearch's view of the robot against the scene: the arm chains, the robot's surface points, the arm's links
against the field and unseen space, a waist turn's own check, and the debugging trace (moved from
roplay/motion/grasp_search.py as they were). A mixin: grasp_search.GraspSearch inherits it. This module never
imports grasp_search.py."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

from roplay.motion.grasp_search_chain import ArmChain
from roplay.motion.grasp_search_common import POINT_STEP
from roplay.motion.grasp_search_field import _item_sdf


class ClearMixin:
    """GraspSearch's methods for the robot's surface against the scene's field and unseen space."""

    # --- robot surface points (in chain-body frames) at a gripper opening -----------------------------------
    def _surface(self, chain: ArmChain, qpos: np.ndarray, width: float):
        key = (chain.arm, round(width, 3))
        got = self._points.get(key)
        if got is not None:
            return got
        from roplay.motion.stance import set_gripper
        from roplay.sim.keepout import robot_surface

        m = chain.m
        d = mujoco.MjData(m)
        q = np.array(qpos, float)
        set_gripper(m, q, chain.profile, chain.profile.arms[chain.arm].end_effector, width)
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        s = chain.arm[0]
        gids, local = robot_surface(m, step=POINT_STEP, prefixes=(f"arm_{s}_link", f"gripper_{s}_"))
        # each point in the frame of the chain body it rides on (a finger: the gripper's base, at this opening)
        chain_set = {b: i for i, b in enumerate(chain.bodies)}
        Wp = np.einsum("nij,nj->ni", d.geom_xmat[gids].reshape(-1, 3, 3), local) + d.geom_xpos[gids]
        which, loc, grip = [], [], []
        for k, g in enumerate(gids):
            b = int(m.geom_bodyid[g])
            name = m.body(b).name
            while b not in chain_set:
                b = int(m.body_parentid[b])
            if name.endswith(("link1", "link2")) and name.startswith("arm_"):
                continue  # the shoulder sits on the torso (as the IK's pairs skip it)
            Rb, pb = d.xmat[b].reshape(3, 3), d.xpos[b]
            which.append(chain_set[b])
            loc.append(Rb.T @ (Wp[k] - pb))
            grip.append(name.startswith("gripper_"))
        # base_link frame of this qpos (the chain's frames are in it)
        base = m.body(chain.profile.base_frame).id
        got = (np.array(which, int), np.array(loc), np.array(grip, bool), d.xmat[base].reshape(3, 3).copy(),
               d.xpos[base].copy())
        self._points[key] = got
        return got

    def _chain(self, arm: str, qpos: np.ndarray) -> ArmChain:
        key = (arm, id(self.gp.m))
        ch = self._chains.get(key)
        if ch is None:
            ch = self._chains[key] = ArmChain(self.gp.m, self.gp.profile, arm, qpos)
            ch.row_memo = getattr(self, "row_memo", None)  # (roplay.sim.rehearse: the look's, shared by its tries)
        else:
            adr = {n: int(ch.m.jnt_qposadr[ch.m.joint(n).id]) for n in ch.names}
            ch.q_now = np.array([qpos[adr[n]] for n in ch.names], float)
        return ch

    def _gripper_points_tcp(self, chain: ArmChain, qpos, width):
        """The gripper's surface points in the TCP frame (they ride on the chain's last body)."""
        which, loc, grip, _, _ = self._surface(chain, qpos, width)
        last = len(chain.bodies) - 1
        sel = grip & (which == last)
        return chain.site_rot.T @ (loc[sel] - chain.site_pos).T

    def _arm_clear(self, C, sub, Q, T, chains, qpos, grip, fld, Rw, tw, center_world, ext, item_yaw_world, ko,
                   aclear, unseen) -> None:
        """The arm's links (and the gripper) of grips `sub` against the scene's field and the item at the three
        waypoints, and against unseen space (the gate's rule, as GrabPlanner._unseen: a point that starts closer may
        come GAP_SLACK closer still; the plan keeps UNSEEN_PLAN_MARGIN more): fills aclear / unseen (m)."""
        for ai, arm in enumerate(C.arms):
            sel = sub[C.arm[sub] == ai]
            if not len(sel):
                continue
            ch = chains[arm]
            which, loc, isgrip, _, _ = self._surface(ch, qpos, grip)
            ko_need = None
            if ko is not None:
                from roplay.motion.stance import UNSEEN_PLAN_MARGIN
                from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP

                Rb0, pb0, _ = ch.frames(ch.q_now[None])
                P0 = (np.einsum("kij,kj->ki", Rb0[0, which], loc) + pb0[0, which]) @ Rw.T + tw
                c0 = ko.clearance(P0) - KEEPOUT_STEP / 2
                per = np.full(len(ch.bodies), np.inf)
                np.minimum.at(per, which, c0)  # (per body, as the gate keeps it)
                ko_need = np.minimum(UNSEEN_GAP, per[which] - GAP_SLACK) + UNSEEN_PLAN_MARGIN
            for w in range(3):
                Rb, pb, _ = ch.frames(ch.full(Q[sel, w], T[sel]))
                P = np.einsum("nkij,kj->nki", Rb[:, which], loc) + pb[:, which]
                Pworld = P @ Rw.T + tw
                gap = fld(Pworld)
                gi = _item_sdf(Pworld, center_world, ext, item_yaw_world,
                               None if self._tilt is None else self._tilt[1])
                gi = np.where(isgrip[None, :], np.inf if w else gi, gi)  # pads / fingers on the item from the grasp on
                aclear[sel] = np.minimum(aclear[sel], np.minimum(gap.min(1), gi.min(1)))
                if ko_need is not None:
                    from roplay.sim.gate import KEEPOUT_STEP

                    c = ko.clearance(Pworld.reshape(-1, 3)).reshape(Pworld.shape[:2]) - KEEPOUT_STEP / 2
                    unseen[sel] = np.minimum(unseen[sel], (c - ko_need[None, :]).min(1))

    def _trace(self, rep, C, mask, stage, a=None, b=None, c=None) -> None:
        """Debugging: where the grips named in `self.trace` (a set of names without the arm prefix) drop out."""
        names = getattr(self, "trace", None)
        if not names:
            return
        t = rep.setdefault("trace", {})
        for i, n in enumerate(C.names):
            key = f"{C.arms[C.arm[i]][0]}:{n}"
            if key in names and t.get(key, "in") == "in":
                if not mask[i]:
                    vals = [None if v is None else np.round(v[i], 4).tolist() for v in (a, b, c)]
                    t[key] = f"out at {stage} {vals}"
        for n in names:
            t.setdefault(n, "in")

    def _lean_ok(self, torso: np.ndarray, names: Sequence[str], qpos, arms) -> bool:
        """A waist turn stays stable (centre of mass margin, the payload in the hand), its trunk keeps the gate's gap
        (+ the sag) from the world on the way and there, and the trunk and head stay out of space the eyes didn't see
        (the 12-07 torso rehearsals failed on exactly these: the chest 15 mm from the table edge, body_link4 in unseen
        space -- docs/research/demo1_reach_anywhere.md). The arms riding along are stage 2's (verify_in_scene)."""
        from roplay.motion.stance import LEAN_SAG, ROBOT_BODY, body_clearance

        gp = self.gp
        tq = dict(zip(names, map(float, torso)))
        if gp.chooser.com_margin_at(tq, {}, arms[0] if arms else None) < gp.chooser.com_margin:
            return False
        m = gp.m
        d = mujoco.MjData(m)
        q = np.array(qpos, float)
        q0 = q.copy()
        ko = getattr(gp, "keepout", None)
        pts = None
        if ko is not None:
            from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP
            from roplay.sim.keepout import robot_surface, world_points

            gids, local = robot_surface(m, step=KEEPOUT_STEP, prefixes=("body_", "head_"))
            d.qpos[:] = q0
            mujoco.mj_kinematics(m, d)
            pts = (gids, local, np.minimum(UNSEEN_GAP, ko.clearance(world_points(d, gids, local)) - KEEPOUT_STEP / 2
                                           - GAP_SLACK))
        for f in (0.25, 0.5, 0.75, 1.0):
            for n, v in tq.items():
                a = m.jnt_qposadr[m.joint(n).id]
                q[a] = q0[a] + f * (v - q0[a])
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            if body_clearance(m, d, ROBOT_BODY, ROBOT_BODY + ("arm_", "gripper_")) - LEAN_SAG < 0.02:
                return False
            if pts is not None and len(pts[0]):
                c = ko.clearance(world_points(d, pts[0], pts[1])) - KEEPOUT_STEP / 2
                if (c < pts[2] - 1e-6).any():
                    return False
        return True
