"""GrabPlanner's checks of the way to a verified grasp (split out of stance.py, moved as they were): the base's
obstacle stop, the dry-run reach, the gripper shut on the way, unseen space, the swept links, the straight lines, the
lean and the base nudge. A mixin: stance.GrabPlanner inherits it. This module never imports stance.py."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Tuple

import mujoco
import numpy as np

from roplay.motion.shared import GRAB_SPEED_M_S, REACH_SPEED_X
from roplay.motion.stance_common import (BASE_JOINTS, REACH_GAP, REACH_SAMPLES, REFINE_STEPS, UNSEEN_PLAN_MARGIN,
                                         Check, GripOption, Stance, _blend, set_gripper, shifted_pose,
                                         world_waypoints)


class ReachMixin:
    """GrabPlanner's methods that check (and repair) the way to a grasp the IK verified."""

    def _stop_obs(self, cands) -> Optional[np.ndarray]:
        """The obstacles the base's stop sees now (self.stop_obstacles), when this plan may move the base; else None."""
        if getattr(self, "stop_obstacles", None) is None or not getattr(self, "allow_base", True):
            return None
        from roplay.motion.grab import SHIFT_MIN

        if not REFINE_STEPS and not any(math.hypot(c.shift[0], c.shift[1]) > SHIFT_MIN for c in cands):
            return None
        try:
            obs = self.stop_obstacles()
        except Exception:  # noqa: BLE001 -- no view of the stop: the executor's pose check still catches a cut move
            return None
        return None if obs is None else np.asarray(obs, float)

    def _fit_stop(self, cand: Stance) -> Tuple[Stance, Optional[str]]:
        """The stance with its base move as far as the base's obstacle stop lets it go: a move the stop would end early
        (watch.move_end) planned shorter, to END_SPARE of room past its end; and a note when that cut it short. The stop is never touched:
        a stance whose move it would end early is planned (and its reach checked) where it would end, not offered as
        reachable from a spot the base won't get to (twin 12-16, fry carton: a 7 cm re-dock planned 4 cm into the
        stop's margin ended 5 cm short; from there the line into the grasp missed by 5 mm)."""
        obs = getattr(self, "_stop_now", None)  # (getattr: test doubles built without __init__)
        from roplay.motion.grab import SHIFT_MIN

        dx, dy, dyaw = cand.shift
        if obs is None or math.hypot(dx, dy) <= SHIFT_MIN:
            return cand, None
        from roplay.runtime.navigation.watch import move_end

        f, room = move_end(obs, cand.shift)
        if f >= 1.0:
            return cand, None
        why = (f"base move {math.hypot(dx, dy) * 100:.1f} cm cut to {f * math.hypot(dx, dy) * 100:.1f} cm: the obstacle "
               f"stop would end it there ({room * 100:+.1f} cm of room past its end)")
        return replace(cand, shift=(f * dx, f * dy, dyaw), notes=list(cand.notes) + [why]), why

    def _reach_miss(self, qpos, cand: Stance, chk: Check, opt: GripOption, base_pose, grip: float) -> Optional[str]:
        """Dry-run the grab's fast reach (kinematics only, nothing moves) from the arm as it is now:
        None if it ends where the grab can carry on (near the staging point, or close enough in
        joints to glide onto the plan's pre-grasp shape); else why not. A plan whose final pose is
        fine can still be unreachable this way: the streamed reach slides onto another arm shape
        (a top grip on the demo-table can from the side-reach crouch ended 182 mm off, twin
        2026-12-01). A stance with a base shift is dry-run from the shifted base (the grab shifts
        first, then reaches; the waypoints are fixed in the room)."""
        from roplay.motion import grab as G

        if not chk.q:
            return None
        import mink

        ik = self.iks[cand.arm]
        m = ik.m
        adr = lambda n: int(m.jnt_qposadr[m.joint(n).id])  # noqa: E731
        if math.hypot(cand.shift[0], cand.shift[1]) > G.SHIFT_MIN or abs(cand.shift[2]) > G.SHIFT_MIN:
            qpos = np.array(qpos, float)
            for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
                qpos[adr(n)] = v
        if chk.tuck:  # arms brought in before the shift (the grabbing one too): the reach starts from there
            qpos = np.array(qpos, float)
            for q_in in chk.tuck.values():
                for n, v in q_in.items():
                    qpos[adr(n)] = v

        # the grab's first choice: straight to the pre-grasp in joint space, if that's clear all the way
        names = list(ik.joints) + list(cand.torso)
        q_from = {n: float(qpos[adr(n)]) for n in names}
        q_to = {**{j: chk.q[0][j] for j in ik.joints}, **dict(cand.torso)}
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None and all(abs(q_to[j] - q_from[j]) < G.TORSO_HOLD for j in cand.torso):
            # cuRobo's reach first (the grab runs this same path: it asks with the same start and goal, the torso
            # held where it is as the grab holds it); it has already passed the RRT's rule and the unseen-space rule
            path = lp.reach(self.iks, cand.arm, q_from, {**q_to, **{j: q_from[j] for j in cand.torso}}, qpos, grip,
                            "reach_miss")
            if path is not None:
                return self._shut_on_the_way(cand.arm, list(path), qpos, grip) or \
                    self._unseen(cand.arm, list(chk.q), qpos, q_from)
        if all(abs(q_to[j] - q_from[j]) < G.TORSO_HOLD for j in cand.torso):  # the grab's first choice: a line
            d0 = mujoco.MjData(self.m)
            d0.qpos[:] = qpos
            mujoco.mj_kinematics(self.m, d0)
            w0 = world_waypoints(opt.waypoints, base_pose, float(d0.body(self.profile.base_frame).xpos[2]))
            appr = mink.SO3(np.asarray(chk.quat, float)).as_matrix()[:, 2]
            line = G.line_reach(ik, q_from, w0[0][0] - G.STAGING_BACK * appr, chk.quat, chk.q[0], qpos)
            if line is not None and G.joint_reach_clear(self.iks, line[-1], {j: chk.q[0][j] for j in ik.joints},
                                                        qpos, (cand.arm, grip), self.profile):
                hook = getattr(ik, "reach_unseen", None)  # (hook, grasp_search) a line through unseen space: the joint
                if hook is None or hook(list(line) + [{j: chk.q[0][j] for j in ik.joints}], qpos, q_from) is None:
                    return self._shut_on_the_way(cand.arm, list(line) + [dict(chk.q[0])], qpos, grip) or \
                        self._unseen(cand.arm, list(line) + _blend(line[-1], chk.q[0]) + list(chk.q), qpos, q_from)
                # move instead, as the grab then does (grab.grab: glide_ok off)
        if G.joint_reach_clear(self.iks, q_from, q_to, qpos, (cand.arm, grip), self.profile):
            return self._shut_on_the_way(cand.arm, [q_from, q_to], qpos, grip) or \
                self._unseen(cand.arm, _blend(q_from, q_to) + list(chk.q), qpos, q_from)
        path = G.reach_path(self.iks, q_from, q_to, qpos, self.profile, cand.arm, grip)
        if path is not None:
            legs = [q for a_, b_ in zip(path[:-1], path[1:]) for q in _blend(a_, b_)]
            return self._shut_on_the_way(cand.arm, list(path), qpos, grip) or \
                self._unseen(cand.arm, legs + list(chk.q), qpos, q_from)

        class _Dry:  # the robot as the reach sees it: reads the scene's joints, records the commands
            profile = self.profile

            def __init__(s):
                s.q = {}
                s.trace = []

            def commanded_positions(s, names):
                return [s.q.get(n, float(qpos[adr(n)])) for n in names]

            def servo(s, names, cmd):
                s.q.update(zip(names, cmd, strict=True))
                s.trace.append(dict(s.q))

            def end_servo(s):
                pass

        saved = {a: k.cfg.q.copy() for a, k in self.iks.items()}
        try:
            d = mujoco.MjData(self.m)
            d.qpos[:] = qpos
            mujoco.mj_kinematics(self.m, d)
            base_z = float(d.body(self.profile.base_frame).xpos[2])
            wps = world_waypoints(opt.waypoints, base_pose, base_z)
            approach = mink.SO3(np.asarray(chk.quat, float)).as_matrix()[:, 2]
            staging = wps[0][0] - G.STAGING_BACK * approach
            dry = _Dry()
            end = G.reach_while_leaning(dry, self.iks, cand.torso, cand.arm, staging, chk.quat,
                                        speed=round(GRAB_SPEED_M_S * REACH_SPEED_X, 6),  # (the grab's own, MOT-28)
                                        sync_qpos=qpos, grip_width=grip)[cand.arm]
            shape = max(abs(end[j] - chk.q[0][j]) for j in ik.joints)
            glide = [{**dry.q, **{j: end[j] + f * (chk.q[0][j] - end[j]) for j in ik.joints}}
                     for f in np.linspace(0.0, 1.0, REACH_SAMPLES)] if shape <= G.REHEARSED_MAX else []
            hit = self._swept(dry.trace, glide, cand.arm)
            if hit is None:
                hit = self._shut_on_the_way(cand.arm, [{n: float(qpos[adr(n)]) for n in names}]
                                            + dry.trace[::max(1, len(dry.trace) // REACH_SAMPLES)] + dry.trace[-1:]
                                            + glide, qpos, grip)
            if hit is not None:
                return hit
            if shape <= G.REHEARSED_MAX:
                return self._unseen(cand.arm, dry.trace[::max(1, len(dry.trace) // REACH_SAMPLES)] + dry.trace[-1:] + glide
                                    + list(chk.q), qpos, q_from)
            ik.set_joints(end)
            off = float(np.linalg.norm(ik.fk(frame="world")[0] - staging))
            if off <= G.REACH_TOL + G.STAGING_BACK:
                return None
            return f"the reach ends on another arm shape {off * 1e3:.0f} mm off"
        finally:
            for a, k in self.iks.items():
                k.cfg.update(saved[a])

    def _shut_on_the_way(self, arm: str, path: List[Mapping[str, float]], qpos, grip: float) -> Optional[str]:
        """The grab opens the fingers as the reach sets out, but only as wide as keeps them clear where the hand rests
        (`grab.open_here`); the rest of the opening waits for the pre-grasp. The reach's own checks are made with the
        fingers at `grip` (open): with less open fingers, this linkage's fingertips reach further forward, so the
        same reach is checked again at the opening the grab will really start with (the same rule, from the same
        state). `path`: the reach's joint waypoints (start first), each leg checked as a straight joint move.
        None when the fingers open all the way at once, or the reach keeps the arm clear at that opening (REACH_GAP,
        or where the arm starts closer than that, no closer); else why not. Nothing moves."""
        from roplay.motion import grab as G

        ik = self.iks[arm]
        m = ik.m
        spec = self.profile.end_effectors[self.profile.arms[arm].end_effector]
        now = max(0.0, float(spec.width_for_command(float(qpos[m.jnt_qposadr[m.joint(spec.joint).id]]))))
        w = G.open_here(self.iks, arm, qpos, self.profile, grip, now)
        if w is None or not path:
            return None
        saved = ik.cfg.q.copy()
        try:
            q = np.array(qpos, float)
            set_gripper(m, q, self.profile, self.profile.arms[arm].end_effector, w)
            ik.sync(q)
            ik.set_joints(dict(path[0]))
            need = min(G.REACH_GAP, ik.min_gap()) - 1e-4
            for a_, b_ in zip(path[:-1], path[1:]):
                names = [j for j in b_ if j in a_]
                span = max((abs(b_[j] - a_[j]) for j in names), default=0.0)
                for f in np.linspace(0.0, 1.0, max(2, math.ceil(span / G.REACH_STEP) + 1))[1:]:
                    ik.set_joints({j: a_[j] + f * (b_[j] - a_[j]) for j in names})
                    if (gap := ik.min_gap()) < need:
                        return (f"the reach passes {max(gap, 0.0) * 1e3:.0f} mm from something with the fingers "
                                f"{w * 1e3:.0f} mm open (where the hand rests they can't open further)")
            return None
        finally:
            ik.cfg.update(saved)

    def _unseen(self, arm: str, qs: List[Mapping[str, float]], qpos, q_from: Mapping[str, float]) -> Optional[str]:
        """The rehearsal gate's unseen-space rule on the arm's way (the joint poses `qs`: the reach the
        grab will take and the checked waypoints): every surface point of the grabbing arm and its
        gripper stays out of space the eyes didn't see (`self.keepout`, roplay.sim.keepout; UNSEEN_GAP,
        or as close as it starts, less GAP_SLACK). None if it does (or no keepout), else why not. The
        gate would refuse such a grip in the rehearsal (robot day 12-05: the top grips the planner ranked
        first took the left gripper's camera 20 mm into space beside the head's view)."""
        ko = self.keepout
        if ko is None or not qs:
            return None
        from roplay.sim.gate import GAP_SLACK, KEEPOUT_STEP, UNSEEN_GAP
        from roplay.sim.keepout import robot_surface, world_points

        if arm not in self._ko_pts:
            a = self.profile.arms[arm]
            pre = tuple(dict.fromkeys(self.m.body(self.m.jnt_bodyid[self.m.joint(j).id]).name.rsplit("_link", 1)[0] + "_"
                                      for j in a.joints))
            ee = f"gripper_{arm[0]}_"
            self._ko_pts[arm] = robot_surface(self.m, step=KEEPOUT_STEP, prefixes=pre + (ee,))
        gids, local = self._ko_pts[arm]
        if not len(gids):
            return None
        ik = self.iks[arm]
        saved = ik.cfg.q.copy()
        try:
            ik.sync(np.asarray(qpos, float))

            bodies = self.m.geom_bodyid[gids]
            ub, inv = np.unique(bodies, return_inverse=True)

            def per_body(q):  # each body's closest point to unseen space (as the gate checks it, per body)
                ik.set_joints({j: q[j] for j in ik.joints if j in q})
                c = ko.clearance(world_points(ik.cfg.data, gids, local)) - KEEPOUT_STEP / 2
                out = np.full(len(ub), np.inf)
                np.minimum.at(out, inv, c)
                return out

            # a part that starts closer (a hand parked by the view's edge) may come GAP_SLACK closer still
            # the plan keeps UNSEEN_PLAN_MARGIN more: the gate samples the moving arm every 30 ms and the
            # streamed reach lags its plan a little, so a plan that only grazes the view's edge fails there
            # (robot day 12-05 look: one sample of 8670 in the reach took link5 into an unseen cell)
            need = np.minimum(UNSEEN_GAP, per_body(q_from) - GAP_SLACK) + UNSEEN_PLAN_MARGIN
            for q in qs:
                c = per_body(q)
                bad = np.flatnonzero(c < need - 1e-6)
                if len(bad):
                    k = bad[int(np.argmin(c[bad] - need[bad]))]
                    return (f"the reach takes the {self.m.body(int(ub[k])).name} {-c[k] * 1e3:.0f} mm into space the "
                            f"eyes didn't see")
            return None
        finally:
            ik.cfg.update(saved)

    def _swept(self, trace: List[Dict[str, float]], glide: List[Dict[str, float]], arm: str) -> Optional[str]:
        """Do the arms keep clear of the world all along the dry-run reach (`trace`: the commanded
        joints every tick) and the joint glide onto the plan's shape after it? The streamed IK keeps
        its own arm clear tick by tick, but the torso moving under both arms and the unchecked glide
        can sweep a link into a neighbour (twin 2026-12-02: a wrist link onto a cube). The IKs are
        left in the last state checked. Only the reaching `arm`: the others ride along as they are and
        verify_in_scene checked them (`_rides_clear`, brought in first if need be)."""
        step = max(1, len(trace) // REACH_SAMPLES)
        iks = {arm: self.iks[arm]}
        need = {}  # an arm that starts closer than REACH_GAP (parked by the table) mustn't get closer still
        for a, ik in iks.items():
            if trace:
                ik.set_joints(trace[0])
            need[a] = min(REACH_GAP, ik.min_gap() - 0.002)
        for k, q in enumerate(trace[::step] + trace[-1:] + glide):
            for a, ik in iks.items():
                ik.set_joints(q)
                gap = ik.min_gap()
                if gap < need[a]:
                    what = "the glide onto the planned arm shape" if k > len(trace[::step]) else "the reach"
                    return f"{what} passes {gap * 1e3:.0f} mm from something ({a} arm)"
        return None

    def _lines(self, qpos, cand: Stance, chk: Check, opt: GripOption, base_pose, touch, grip: float) -> Optional[str]:
        """Rehearse the grab's straight moves between the checked waypoints (IK every cm, one arm
        shape, as `move_tcp` will run them): the waypoints alone can each be reachable while the
        line between them isn't (a push that stops 10 cm short of its end, a lift that drops the
        item). None if every line holds, else why not. Nothing moves."""
        from roplay.motion.cartesian import straight_path

        if len(chk.q) < 2 or chk.quat is None:
            return None
        ik = self.iks[cand.arm]
        m = ik.m
        q2 = np.array(qpos, float)
        set_gripper(m, q2, self.profile, self.profile.arms[cand.arm].end_effector, grip)
        for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in cand.torso.items():
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        saved = ik.cfg.q.copy()
        try:
            ik.sync(q2)
            base_z = float(ik.cfg.data.body(self.profile.base_frame).xpos[2])
            wps = world_waypoints(opt.waypoints, base_pose, base_z)
            quat = np.asarray(chk.quat, float)
            names = ("pre-grasp", "grasp", "lift")
            for i in range(1, len(chk.q)):
                ik.set_joints(chk.q[i - 1])
                p0 = ik.fk(frame="world")[0]
                path = straight_path(ik, chk.q[i - 1], p0, quat, wps[i][0], quat, "world", ignore=tuple(touch))
                if path is None:
                    return f"the straight move to the {names[min(i, 2)]} point isn't reachable in one arm shape"
            return None
        finally:
            ik.cfg.update(saved)

    def _leaned(self, cand: Stance, opt: GripOption, chk: Check, qpos, base_pose, touch, grip: float,
                arm_q) -> Optional[Stance]:
        """The same grip and base, with the torso the whole-body IK finds for the waypoint the check
        failed at (arm + torso joints free, the torso's safe ranges and collisions included), if the
        robot stays stable leaning like that."""
        from roplay.motion.ik import ArmIK

        ch = self.chooser
        if cand.arm not in self._tiks:
            self._tiks[cand.arm] = ArmIK(self.profile, self.m, cand.arm, torso=ch.torso_joints)
        tik, ik = self._tiks[cand.arm], self.iks[cand.arm]
        tik.held = ik.held
        if getattr(ik, "_memo_shared", False):  # (a look's shared IK memo: its own make-up is in the key)
            tik._solve_memo, tik._memo_shared = ik._solve_memo, True
        m = tik.m
        q2 = np.array(qpos, float)
        set_gripper(m, q2, self.profile, self.profile.arms[cand.arm].end_effector, grip)
        for n, v in zip(BASE_JOINTS, shifted_pose(base_pose, cand.shift), strict=True):
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        for n, v in cand.torso.items():
            q2[m.jnt_qposadr[m.joint(n).id]] = v
        tik.sync(q2)
        d = mujoco.MjData(self.m)
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.m, d)
        base_z = float(d.body(self.profile.base_frame).xpos[2])
        wps = world_waypoints(opt.waypoints, base_pose, base_z)
        i = min(len(chk.q), len(wps) - 1)  # the waypoint that failed
        seed = dict(chk.q[-1]) if chk.q else dict(cand.seed or ik.arm_q())
        r = tik.solve(wps[i][0], chk.quat, frame="world", seed=seed, ignore=tuple(touch) if i else ())
        if not r.ok:
            return None
        torso = {j: float(r.q[j]) for j in ch.torso_joints}
        arm = {j: float(r.q[j]) for j in ik.joints}
        if max(abs(torso[j] - cand.torso[j]) for j in torso) < 1e-3:
            return None
        if ch.com_margin_at(torso, {**dict(arm_q or {}), **arm}, cand.arm) < ch.com_margin:
            return None
        return replace(cand, torso=torso, seed=arm if i == 0 else cand.seed, notes=list(cand.notes) + ["leaned by IK"])

    def _nudged(self, cand: Stance, miss_world, base_pose, opt: GripOption, torso_now, arm_q, venue,
                options) -> Optional[Stance]:
        """The same stance with the base moved by the miss (plus 1 cm), if that's allowed and stable."""
        yaw = base_pose[2] + cand.shift[2]
        c, s = math.cos(yaw), math.sin(yaw)
        mx, my = miss_world[0], miss_world[1]
        n = math.hypot(mx, my)
        if n < 1e-6:  # a pure height miss (an item too low): moving the base can't fix it
            return None
        k = (n + 0.01) / n
        dxb, dyb = k * (c * mx + s * my), k * (-s * mx + c * my)  # in the shifted base frame
        c0, s0 = math.cos(cand.shift[2]), math.sin(cand.shift[2])
        shift = (cand.shift[0] + c0 * dxb - s0 * dyb, cand.shift[1] + s0 * dxb + c0 * dyb, cand.shift[2])
        if math.hypot(shift[0], shift[1]) > self.chooser.max_shift:
            return None
        ch = self.chooser
        t_now = np.clip([(torso_now or {}).get(j, ch.ref.get(j, 0.0)) for j in ch.torso_joints], ch.tlo, ch.thi)
        x = np.concatenate([[cand.torso[j] for j in ch.torso_joints], shift])
        _, st = ch.evaluate(x, [opt], [cand.arm], t_now, dict(arm_q or {}), venue, base_pose)
        if st.notes or st.score <= 0:
            return None
        st.option = cand.option
        return st
