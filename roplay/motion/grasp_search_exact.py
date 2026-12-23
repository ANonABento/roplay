"""GraspSearch's exact checks of a fitted candidate (the ghost gripper's sweep, the arm's gap, unseen space) and
the one grip a real run asks for (`only`: by name, or a rehearsed grip's geometry) (moved from
roplay/motion/grasp_search.py as they were). A mixin: grasp_search.GraspSearch inherits it. This module never
imports grasp_search.py."""

from __future__ import annotations

import time
from typing import Optional

import mujoco
import numpy as np

from roplay.motion.grasp_search_candidates import Candidates, only_match
from roplay.motion.grasp_search_common import CHAIN_JUMP, PRE, REACH_SAMPLES
from roplay.motion.grasp_search_results import Proposal, RehearsedGrip, only_name


class ExactMixin:
    """GraspSearch's methods for the exact checks and the `only` grip."""

    def _exact_one(self, o, i, C, Q, T, chains, qpos, item, base_pose, center_world, grip, exact_rep):
        """One fitted candidate re-solved and given the exact checks: its three arm poses, or None (counted in
        exact_rep by what failed)."""
        exact_rep["checked"] += 1
        ch = chains[o.arm]
        # the ghost gripper's sweep first, as the planner's own families get it (a pick: a straight lift blocked
        # overhead is cut to what clears, never under PICK_LIFT_MIN -- stance.clear_options(min_lift)): the lift's arm
        # pose below is then solved along the lift the grip will really make (12-13 shelf: every search grip's wrist
        # camera met the deck above at the full lift, and the shelf picks fell back to the hand-made families)
        if self._ghost(o, qpos, item, base_pose, center_world, grip, min_lift=getattr(self.gp, "_min_lift", None)) is not None:
            exact_rep["ghost"] += 1
            return None
        P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])  # (the finger fit may have moved them back)
        Ri, Ti = C.R[i][None], T[i][None]
        qg, pe1, re1 = ch.ik(P3[1:2], Ri, Q[i, 1][None], Ti, iters=30)  # the grasp from its stage-1 pose, then the
        q0, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], Ri, qg, Ti)  # pre-grasp and the lift along its lines
        q2, pe2, re2 = self._along(ch, P3[1:2], P3[2:3], Ri, qg, Ti)
        q3 = np.concatenate([q0, qg, q2])
        pe, re = np.concatenate([pe0, pe1, pe2]), np.concatenate([re0, re1, re2])
        if (self._err(pe, re) > 1.0).any() or max(np.abs(q3[0] - q3[1]).max(), np.abs(q3[2] - q3[1]).max()) > CHAIN_JUMP:
            exact_rep["jump"] += 1
            return None
        why = self._exact(o, q3, T[i], qpos, item, base_pose, center_world, grip, ch)
        if why is not None:
            exact_rep[why] += 1
            return None
        # the reach out of the arm now (not modelled above): the joint move to the pre-grasp against the unseen-space
        # rule. Not a refusal (the grab's line may be clear), an order: such grips go after the rest
        self._reach_unseen[i] = False
        gp = self.gp
        if gp.keepout is not None and not C.lean[i]:
            from roplay.motion.stance import _blend

            q_from = dict(zip(ch.arm_joints, map(float, ch.q_now[ch.nt:])))
            q_pre = dict(zip(ch.arm_joints, map(float, q3[0])))
            self._reach_unseen[i] = gp._unseen(o.arm, _blend(q_from, q_pre, REACH_SAMPLES), qpos, q_from) is not None
            exact_rep["reach_unseen"] = exact_rep.get("reach_unseen", 0) + int(self._reach_unseen[i])
        return q3

    def _only(self, C: Candidates, only: str, cb, lift, chains, leans, width, fit, rep, t0, up=(0.0, 0.0, 1.0)) -> Proposal:
        """The one grip named `only` (fitted to the fingers; its IK solved as a seed when it reaches), no filter."""
        from roplay.motion.stance import GripOption, Waypoint

        if isinstance(only, RehearsedGrip) and only.arm in chains:
            return self._only_geom(only, cb, chains, leans, rep, t0)
        only = only_name(only)
        pick = only_match(C, only)
        opts, seeds, lns = [], [], []
        for i in pick[:1]:
            arm = C.arms[C.arm[i]]
            a_ = C.R[i][:, 2]
            P3 = np.stack([C.grasp[i] - PRE * a_, C.grasp[i], C.grasp[i] + lift * np.asarray(up, float)])
            o = GripOption(waypoints=[Waypoint(P3[w].copy(), a_.copy(), 15.0) for w in range(3)], name=only, arm=arm,
                           finger=C.R[i][:, 1].copy(), width=width)
            if fit is not None:
                kept = fit([o])
                if not kept:
                    break
                o = kept[0]
            ch = chains[arm]
            P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])
            tl = leans[C.lean[i]]
            # the seed as stage 1 makes it: the grasp solved, then the pre-grasp along its line (one arm shape). Solved
            # straight from the parked arm the pre-grasp can land in a local minimum (twin: 182 mm off, the real run
            # then refused the rehearsed grip)
            qg, pe, re = self._solve(ch, P3[1:2], C.R[i][None], tl[None], ch.q_now[ch.nt:])
            q, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], C.R[i][None], qg, tl[None])
            ok_ = self._err(pe, re)[0] <= 1.0 and self._err(pe0, re0)[0] <= 1.0
            opts.append(o)
            seeds.append(dict(zip(ch.arm_joints, map(float, q[0]))) if ok_ else None)
            lns.append(dict(zip(ch.torso_joints, map(float, tl))))
        rep["kept"] = [o.name for o in opts]
        rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = rep
        return Proposal(opts, seeds, lns, [0.0] * len(opts), rep, None)

    def _only_geom(self, g: RehearsedGrip, cb, chains, leans, rep, t0) -> Proposal:
        """The rehearsed grip as it was planned (RehearsedGrip: its waypoints at the item's centre now, its finger fit
        as rehearsed -- not fitted again), the IK seeded as `_only` does; stage 2 checks it as before."""
        o = g.option(cb)
        R = o.rotation()
        ch = chains[g.arm]
        tl = leans[0]  # (a real run holds the torso as rehearsed: leans are off for `only`)
        P3 = np.array([np.asarray(w.pos, float) for w in o.waypoints])
        if g.seed and all(j in g.seed for j in ch.arm_joints):  # the rehearsed arm shape, as the rehearsal reached it
            rep["kept"] = [o.name]
            rep["only"] = "rehearsed geometry + arm shape"
            rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
            self.last = rep
            return Proposal([o], [{j: float(g.seed[j]) for j in ch.arm_joints}],
                            [dict(zip(ch.torso_joints, map(float, tl)))], [0.0], rep, None)
        qg, pe, re = self._solve(ch, P3[1:2], R[None], tl[None], ch.q_now[ch.nt:])
        q, pe0, re0 = self._along(ch, P3[1:2], P3[0:1], R[None], qg, tl[None])
        ok_ = self._err(pe, re)[0] <= 1.0 and self._err(pe0, re0)[0] <= 1.0
        rep["kept"] = [o.name]
        rep["only"] = "rehearsed geometry"
        rep["ms"] = {"total": round((time.perf_counter() - t0) * 1e3, 1)}
        self.last = rep
        return Proposal([o], [dict(zip(ch.arm_joints, map(float, q[0]))) if ok_ else None],
                        [dict(zip(ch.torso_joints, map(float, tl)))], [0.0], rep, None)

    def _ghost(self, o, qpos, item, base_pose, center_world, grip, min_lift=None) -> Optional[str]:
        """The ghost gripper's sweep for one candidate (stance.clear_options; `min_lift`: a blocked straight lift cut
        to what clears, the candidate's lift waypoint set). None if it is clear, else "ghost" (why: _ghost_why)."""
        from roplay.motion.clearance import Clearance
        from roplay.motion.stance import clear_options

        gp, m = self.gp, self.gp.m
        cls = getattr(self, "_cl", None)
        if cls is None or cls[0] is not qpos:
            d = mujoco.MjData(m)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(m, d)
            cls = self._cl = (qpos, {}, d, float(d.body(gp.profile.base_frame).xpos[2]))
        d, base_z = cls[2], cls[3]
        gw = round(o.open_m or grip, 4)
        key = (o.arm, gw, o.open_m is not None)
        cl = cls[1].get(key)
        if cl is None:
            cl = cls[1][key] = Clearance(m, d, gp.ghost(o.arm, gw, pads_only=o.open_m is not None), center_world)
        keep, why = clear_options([o], cl, base_pose, base_z, (item,), (), min_lift=min_lift)
        if not keep:
            self._ghost_why = why
            return "ghost"
        return None

    def _exact(self, o, q3, torso, qpos, item, base_pose, center_world, grip, ch) -> Optional[str]:
        """The planner's own checks for one candidate (exact, MuJoCo): the ghost gripper's sweep, the arm's gap at the
        three waypoints (ArmIK.min_gap: the IK's COLLISION_GAP, the item only for the pads from the grasp on), the
        unseen-space rule. None if it passes, else which failed."""
        from roplay.motion.ik import COLLISION_GAP, GAP_TOL
        from roplay.motion.stance import set_gripper

        gp, m = self.gp, self.gp.m
        if self._ghost(o, qpos, item, base_pose, center_world, grip) is not None:
            return "ghost"
        gw = round(o.open_m or grip, 4)
        ik = gp.iks[o.arm]
        saved = ik.cfg.q.copy()
        try:
            q2 = np.array(qpos, float)
            set_gripper(ik.m, q2, gp.profile, gp.profile.arms[o.arm].end_effector, gw)
            for n, v in zip(ch.torso_joints, torso):
                q2[ik.m.jnt_qposadr[ik.m.joint(n).id]] = v
            ik.sync(q2)
            for w in range(3):
                ik.set_joints(dict(zip(ch.arm_joints, map(float, q3[w]))))
                if ik.min_gap((item,) if w else ()) < COLLISION_GAP - GAP_TOL:
                    return "gap"
        finally:
            ik.cfg.update(saved)
        if gp.keepout is not None:
            qs = [dict(zip(ch.arm_joints, map(float, q3[w]))) for w in range(3)]
            q_from = dict(zip(ch.arm_joints, map(float, ch.q_now[ch.nt:])))
            q_at = np.array(qpos, float)  # (a waist-turned candidate: its arm poses on the turned torso)
            for n, v in zip(ch.torso_joints, torso):
                q_at[m.jnt_qposadr[m.joint(n).id]] = v
            if gp._unseen(o.arm, qs, q_at, q_from) is not None:
                return "unseen"
        return None
