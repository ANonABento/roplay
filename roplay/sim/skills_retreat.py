"""The twin skills' retreat: the empty hand up and back to its rest (or ready) pose, or in by the body.

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from roplay.sim.skills_common import CARRY_MIN_Z, CARRY_SPEED, CARRY_SPOTS, CARRY_XY, RETREAT_FRACS, RETREAT_UP, _ease


class RetreatSkills:
    """SimSkills' retreat stage (a mixin: state and helpers are SimSkills')."""
    def _rise_and_retreat(self, tool: str, arm: str, item: str, up, quat, touch: Tuple[str, ...]) -> Optional[float]:
        """After letting go: the hand straight up to `up` (out of the bin / off the item), then back to the
        rest pose, as ONE motion (no stop at the top). The real run replays the rehearsal's (it began at
        the rise). Returns the rise's TCP error, or None (nothing moved: the caller does it in two moves)."""
        from roplay.motion import timing
        from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
        from roplay.motion.grab import blend_corners, corners_of

        r, ik = self.r, self.gp.iks[arm]
        seg = self.replay_retreat
        if seg:
            if not str(seg[0].get("_stage", "")).startswith(f"{tool}:rise"):
                return None  # the rehearsal's retreat began at rest after its rise: two moves, as it did
            self.replay_retreat = None
            return 0.0 if self._replay(seg, arm, "retreat_how") is not None else None
        ik.sync(r.d.qpos)
        now = dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True))
        ik.set_joints(now)
        p0, r0 = ik.fk(frame="world")
        rise = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(up, float), np.asarray(quat, float), "world",
                             ignore=touch + (item,))
        if rise is None:
            return None
        ik.set_joints(dict(rise[-1]))
        e_up = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(up, float)))
        path, how = self._retreat_path(arm, (item,) + touch, now=dict(rise[-1]))
        if path is None:
            return None
        W = [dict(w) for w in rise] + [{j: w[j] for j in ik.joints} for w in path[1:]]
        k0 = len(rise) - 1
        src = np.arange(len(W), dtype=float)
        rounded = 0
        if k0 in corners_of(W):  # the rise flows into the way home where that keeps the arm as clear
            loose = tuple(n for n in (item,) + touch if not n.startswith(("table", "bin")))
            W, rounded, src = blend_corners(self.gp.iks, W, [k0], r.d.qpos, ignore=loose)
        A = np.array([[w[j] for j in ik.joints] for w in W], float)
        caps = np.full(len(W) - 1, np.inf)
        rise_n = int(np.argmax(src >= k0))
        if rise_n > 0:  # the rise at its own hand speed (0.08 m/s mean, as before); the way home: joints only
            caps[:rise_n] = timing.tcp_caps([ik.fk(w, frame="world") for w in W[:rise_n + 1]], PEAK * 0.08,
                                            PEAK * TCP_TURN, A[:rise_n + 1])
        classes = ["approach"] * rise_n + ["transit"] * (len(W) - 1 - rise_n)  # out of the bin, then home
        self.r._record("retreat_how", how=how, merged="rise", rounded=rounded)
        timing.stream(r, ik.joints, A, sd_max=caps, classes=classes,
                      marks={rise_n: lambda: self._doing(f"{tool}:retreat:{item}")})
        ik.set_joints(W[-1])
        return e_up

    def _retreat(self, arm: str, ignore: Tuple[str, ...] = ()) -> float:
        """The skills' retreat stage: bring the (empty) hand back in close to the body at its
        current height, out of the way of whatever the robot does next."""
        p, q = self._tcp_now(arm)
        replay, self.replay_retreat = self.replay_retreat, None
        # the real run: the rehearsal's retreat and way home, sample for sample (planning it again from the
        # measured state found a different path: robot day 12-05, the wrist turned the other way and left the
        # rehearsed tube after the drop)
        if self._replay(replay, arm, "retreat_how") is not None:
            return 0.0
        path, how = self._retreat_path(arm, ignore)
        if how is not None:
            from roplay.motion.jointplan import stream_joint_path

            self.r._record("retreat_how", how=how if path is not None else "carry_search")
            if path is not None:
                stream_joint_path(self.r, path, classes="transit")  # (the empty hand home: free space)
                return 0.0
        return self._retreat_carry(arm, ignore, p, q)

    def _retreat_path(self, arm: str, ignore: Tuple[str, ...] = (), now: Optional[Dict[str, float]] = None):
        """The way back to the rest pose (when there is one) from `now` (default: the arm's commanded
        joints): (joint path, "line" | "joints" | "planned"), or (None, "carry_search") when none is
        clear, or (None, None) without a rest pose. "planned" (a stationary robot only: the mobile
        retreat is as it was): a planned joint path when neither straight way is clear. Nothing moves."""
        ik = self.gp.iks[arm]
        if not (self.rest and all(j in self.rest for j in ik.joints)):
            return None, None
        # a rest pose to go back to (the start pose at a table): straight there in joint space, or
        # around what's in the way by a planned joint path -- the way a person lowers the arm,
        # not a hand pulled along a line in a held rotation (that raised the elbow over the head)
        import mink

        from roplay.motion.cartesian import rehearse_poses
        from roplay.motion.grab import REHEARSED_MAX, joint_reach_clear

        now = dict(now) if now is not None else dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True))
        goal = {j: self.rest[j] for j in ik.joints}
        if self.wait_ready:  # more to do at this table: the ready pose by it, when one passes (else rest, as ever)
            from roplay.motion.ready import ready_pose

            why: Dict = {}
            rq = ready_pose(self, arm, now, goal, why)
            self.r._record("ready_pose", ok=rq is not None, **{k: v for k, v in why.items() if k != "tried"})
            if rq is not None:
                goal = rq
                self.rest_used = dict(goal)
                loose = tuple(n for n in ignore if not n.startswith(("table", "bin")))
                if joint_reach_clear(self.gp.iks, now, goal, self.r.d.qpos, ignore=loose):
                    # the ready pose was solved from this very arm shape: one joint-space swing there is the
                    # shortest way (the lead joint's change sets the time) and the arm keeps its shape
                    return [now, goal], "joints"
        self.rest_used = dict(goal)
        lp = getattr(self, "leg_planner", None)  # (a split rehearsal's cuRobo service, step 4; else None: today's)
        if lp is not None:
            cur = lp.retreat(self.gp.iks, arm, now, goal, self.r.d.qpos,
                             ignore=tuple(n for n in ignore if not n.startswith(("table", "bin"))))
            if cur is not None:
                return cur, "curobo"
        ik.sync(self.r.d.qpos)
        p, q = ik.fk(now, frame="world")
        # first choice: the hand back along a line to where the rest pose puts it, the IK keeping
        # the elbow low the whole way, then a short glide onto the rest angles
        ik.sync(self.r.d.qpos)
        p1, q1 = ik.fk(goal, frame="world")
        ik.set_joints(now)
        R0 = mink.SO3(np.asarray(q))
        d = (R0.inverse() @ mink.SO3(np.asarray(q1))).log()
        # up out of the bin / away from the table first (as far as the home pose is higher, at least
        # RETREAT_UP), then along the line home
        from roplay.motion.cartesian import PATH_TOL

        # (only the item just let go of may be touched: not the bin or the table it's in / on)
        loose = tuple(n for n in ignore if not n.startswith(("table", "bin")))
        path = None
        for up in (max(RETREAT_UP, min(float(p1[2] - p[2]), 0.25)), 0.0):
            pu = p + np.array([0.0, 0.0, up])
            nu = max(1, math.ceil(up / 0.01))
            n = max(2, math.ceil(max(float(np.linalg.norm(p1 - pu)) / 0.01, float(np.linalg.norm(d)) / 0.05)))
            poses = [(p + _ease(k / nu) * (pu - p), np.asarray(q)) for k in range(nu + 1)] if up else [(p, np.asarray(q))]
            poses += [(pu + _ease(k / n) * (p1 - pu), (R0 @ mink.SO3.exp(_ease(k / n) * d)).wxyz)
                      for k in range(1, n + 1)]
            path = rehearse_poses(ik, now, poses, ignore=loose, natural=True, tol=PATH_TOL)
            ik.set_joints(now)
            if path is not None:
                break
        ik.set_joints(now)
        how = "line"
        if path is not None and max(abs(path[-1][j] - goal[j]) for j in ik.joints) <= REHEARSED_MAX \
                and joint_reach_clear(self.gp.iks, path[-1], goal, self.r.d.qpos, ignore=loose):
            path = path + [goal]
        elif joint_reach_clear(self.gp.iks, now, goal, self.r.d.qpos, ignore=loose):
            # (the item just let go of doesn't count: the twin has it fallen into the bin, the real
            # robot's mirror where it was let go or picked -- the real retreat then left the rehearsed one)
            path, how = [now, goal], "joints"
        elif not self.gp.allow_base and (path := self._planned_home(now, goal, loose)) is not None:
            how = "planned"
        else:
            path, how = None, "carry_search"  # (a hand that starts in a bin or by a wall: the carry search lifts it out first)
        return path, how

    def _planned_home(self, now: Dict[str, float], goal: Dict[str, float], loose: Tuple[str, ...]):
        """A stationary robot's empty hand: a planned joint path to the rest pose (jointplan, every
        pose checked on the IKs' own models, all arms), the way rehearse._home goes home. Without it a
        way home the straight checks refused fell to the carry search -- spots by the body for a hand
        that will drive, after the item is already in the bin -- and then home was planned anyway
        (12-05 cube look: 24 of the rehearsal's 38 s). The straight checks refuse more than the move
        needs: they hold every arm, the still one too, to the full planning gap, and the other arm
        resting 22.9 mm from a seen obstacle (the gate wants 20) failed every straight way home; the
        planner keeps the full gap except where an end itself is closer, as it does for the way home
        already. Every pose also keeps the gate's unseen-space rule (stance._unseen, as a grip's reach does,
        when the rehearsal hands the planner its keepout): the planner is free to pick any arm shape, and
        the way out of a 12-05 cube slip that the carry search took (the empty hand swung in by the body)
        put arm_r_link5 20 mm into space the head didn't see -- the gate refused the whole rehearsal at
        "home". None: no such path (the caller searches as before). Nothing moves."""
        from roplay.motion.jointplan import plan_joint_path

        arm = next((a for a, k in self.gp.iks.items() if all(j in now for j in k.joints)), None)
        valid = None
        if arm is not None and getattr(self.gp, "keepout", None) is not None:
            qpos = self.r.d.qpos.copy()
            valid = lambda q: self.gp._unseen(arm, [q], qpos, now) is None  # noqa: E731
        return plan_joint_path(self.gp.iks, now, goal, sync_qpos=self.r.d.qpos, profile=self.P, ignore=loose,
                               valid=valid)

    def _retreat_carry(self, arm: str, ignore: Tuple[str, ...], p, q) -> float:
        """The retreat without a rest pose or a clear way to it: the hand in by the body (a carry spot)."""
        from roplay.motion.cartesian import move_tcp

        ik = self.gp.iks[arm]
        # the carry search's rise-then-swing-in, the wrist free to turn about the vertical (a held
        # rotation can be out of reach near the body: the arm went up over the head to keep it)
        # first the carry spots by the body, then partway from the hand toward the shoulder (from a
        # deep crouch at a table the spots by the hip can be out of reach)
        x, y, yaw = self.r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        side = 1.0 if arm.startswith("l") else -1.0
        hx, hy = c * (p[0] - x) + s_ * (p[1] - y), -s_ * (p[0] - x) + c * (p[1] - y)
        sh = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()
        sx, sy = c * (sh[0] - x) + s_ * (sh[1] - y), -s_ * (sh[0] - x) + c * (sh[1] - y)
        toward = [(hx + f * (sx - hx), side * (hy + f * (sy - hy)), dz) for f in RETREAT_FRACS for dz in (0.0, 0.05)]
        found = self._carry_path(ik, arm, p, np.asarray(q), max(p[2], CARRY_MIN_Z - 0.1), ignore,
                                 spots=list(CARRY_SPOTS) + toward, inside=False)
        if found is not None:
            from roplay.motion.cartesian import servo_path

            path, dist, ang = found
            servo_path(self.r, ik, path, dist, ang, speed=CARRY_SPEED, classes="transit")
            return 0.0
        if self.held is None or self.held.arm != arm:
            # an empty hand needn't keep its rotation: no line in from an arm a far reach left at its joint limits
            # (12-16, demo-2 soda put on the tray from a lean: joints 3 and 7 at their limits) -> the drive's carry
            # pose by a planned joint path, clear of everything as every planned arm move is (jointplan's own gap)
            from roplay.motion.jointplan import plan_joint_path, stream_joint_path
            from roplay.runtime.navigation.posture import carry_pose

            now = dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True))
            goal = {j: v for j, v in carry_pose(self.P).q.items() if j in ik.joints}
            if len(goal) == len(ik.joints):
                path = plan_joint_path({arm: ik}, now, goal, sync_qpos=self.r.d.qpos, profile=self.P,
                                       ignore=tuple(ignore))
                ik.set_joints(now)
                if path is not None:
                    self.r._record("retreat_how", how="carry_pose_planned")
                    stream_joint_path(self.r, path, classes="transit")
                    return 0.0
        x, y, yaw = self.r.base_pose()
        side = 1.0 if arm.startswith("l") else -1.0
        bx, by = CARRY_XY[0], side * CARRY_XY[1]
        c, s_ = math.cos(yaw), math.sin(yaw)
        target = np.array([x + c * bx - s_ * by, y + s_ * bx + c * by, max(p[2], CARRY_MIN_Z - 0.1)])
        return move_tcp(self.r, self.gp.iks[arm], target, np.asarray(q), frame="world", sync_qpos=self.r.d.qpos,
                        ignore=ignore, classes="transit")
