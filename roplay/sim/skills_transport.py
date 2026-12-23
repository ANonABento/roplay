"""The twin skills' transport: a lift the pick left to the drop, the carry to over the spot and the lower as one
motion, and the did-it-come-up check at the top of the lift.

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from roplay.storage.schemas import Receipt
from roplay.sim.skills_common import LIFT_EMPTY_SHARE, LIFT_MIN_M, LIFT_SHARE, Held, LiftSlip


class TransportSkills:
    """SimSkills' lift / carry / lower motion and the lift's slip check (a mixin: state and helpers are SimSkills')."""
    def _finish_lift(self) -> float:
        """A lift the pick left to the transport (lift_into_transport), done now as its own move (the drop
        couldn't take it: nothing to carry, or no plan). Returns the TCP error (0 if none was pending)."""
        pend, self._lift_pending = self._lift_pending, None
        if pend is None:
            return 0.0
        from roplay.motion.cartesian import move_tcp

        arm, item, up, quat = pend
        self._doing(f"pick:lift:{item}")
        e = move_tcp(self.r, self.gp.iks[arm], up, quat, frame="world", speed=0.08, ignore=(item,),
                     sync_qpos=self.r.d.qpos)
        self.activity = ""
        return e

    def _lift_path(self, h: Held):
        """The pending lift's rehearsed line (arm joints, start first), or None (none pending / not this
        item / it can't be rehearsed). Nothing moves."""
        from roplay.motion.cartesian import straight_path

        pend = self._lift_pending
        if pend is None or pend[0] != h.arm or pend[1] != h.item:
            return None
        arm, item, up, quat = pend
        ik = self.gp.iks[arm]
        ik.sync(self.r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, self.r.commanded_positions(ik.joints), strict=True)))
        p0, r0 = ik.fk(frame="world")
        path = straight_path(ik, ik.arm_q(), p0, r0, up, quat, "world", ignore=(item,))
        return path

    def _transport(self, tool: str, h: Held, ik, st, plan, wps, q, touch: Tuple[str, ...], lift=None):
        """The lift (`lift`: its rehearsed line, when the pick left it to here), the carry to over the spot,
        onto the plan's shape there and down to the release point as ONE motion (no stop between the close
        and the release): the carry's path (reach_while_leaning's, worked out first), the glide, the lower
        line (0.05 m/s mean, as before), corners rounded where that keeps the arm as clear. Returns (last arm
        joints, the lower's TCP error), or (last, None) when the lower couldn't be rehearsed from there (then
        only the lift, the carry and the glide ran, as before)."""
        from roplay.motion import timing
        from roplay.motion.cartesian import PEAK, TCP_TURN, straight_path
        from roplay.motion.grab import REHEARSED_MAX, blend_corners, corners_of, reach_while_leaning
        from roplay.robot import speed_policy

        r = self.r
        self._lift_pending = None
        names, rows = reach_while_leaning(r, self.gp.iks, st.torso, h.arm, wps[0][0], q, speed=0.10,
                                          sync_qpos=r.d.qpos, ignore=(h.item,), dry=True,
                                          start_q={h.arm: dict(lift[-1])} if lift else None)
        start = dict(zip(names, r.commanded_positions(names), strict=True))
        W = [start] + [{**start, **{j: w[j] for j in ik.joints}} for w in (lift or [])[1:]]
        k_lift = len(W) - 1
        W += [dict(zip(names, map(float, row))) for row in rows]
        k_carry = len(W) - 1
        end = {j: W[-1][j] for j in ik.joints}
        if plan.check.q and max(abs(plan.check.q[0][j] - end[j]) for j in ik.joints) <= REHEARSED_MAX:
            W.append({**W[-1], **{j: plan.check.q[0][j] for j in ik.joints}})  # onto the plan's shape
        k_glide = len(W) - 1
        ik.sync(r.d.qpos)
        ik.set_joints({j: W[-1][j] for j in ik.joints})
        p0, r0 = ik.fk(frame="world")
        lower = straight_path(ik, ik.arm_q(), p0, r0, np.asarray(wps[1][0], float), np.asarray(q, float), "world",
                              ignore=touch + (h.item,))
        e_low = None
        if lower is not None:
            ik.set_joints(dict(lower[-1]))
            e_low = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
            W += [{**W[-1], **{j: w[j] for j in ik.joints}} for w in lower[1:]]
        src = np.arange(len(W), dtype=float)
        rounded = 0
        cs = [c for c in corners_of(W) if c == k_lift or k_carry - 1 <= c <= k_glide]
        if cs:  # the carry flows onto the plan's shape and into the lower (the lower's last 70 % stays straight)
            rest = float(sum(max(abs(b[j] - a[j]) for j in ik.joints) for a, b in zip(W[k_glide:], W[k_glide + 1:])))
            W, rounded, src = blend_corners(self.gp.iks, W, cs, r.d.qpos, ignore=(h.item,),
                                            after_max={k_glide: 0.3 * rest} if rest > 0 else None)
        A = np.array([[w[n] for n in names] for w in W], float)
        poses = [ik.fk({j: w[j] for j in ik.joints}, frame="world") for w in W]
        caps = np.full(len(W) - 1, np.inf)
        classes = []  # speed classes (roplay.robot.speed_policy): lift-off and lower approach, the carry transit
        g0 = int(np.argmax(src >= k_glide)) if np.any(src >= k_glide) else len(W) - 1
        tail = set()  # the carry's last approach_dist_m before the glide / lower: approach (homing in over the spot)
        if g0 > 0:
            near_end = timing.tail_classes(poses[:g0 + 1], speed_policy.approach_dist(r.profile))
            tail = {i for i, c in enumerate(near_end) if c == "approach"}
        for i in range(len(W) - 1):
            if src[i] >= k_glide:  # the lower (and the rounding into it)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.05, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach")
            elif src[i + 1] <= k_lift:  # the lift (0.08 m/s mean, as before)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.08, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach")
            elif src[i + 1] <= k_carry:  # the carry's hand line (0.10 m/s mean)
                caps[i] = timing.tcp_caps(poses[i:i + 2], PEAK * 0.10, PEAK * TCP_TURN, A[i:i + 2])[0]
                classes.append("approach" if i in tail else "transit")
            else:  # the glide onto the plan's shape
                classes.append("approach" if i in tail else "transit")
        marks = {}
        if k_lift > 0:  # it starts with the lift, and is the carry from the top of it
            self._doing(f"pick:lift:{h.item}")
            came_up = self._came_up_check(h)

            def top_of_lift():
                came_up()  # (raises LiftSlip: the item stayed on the table, nothing to carry)
                self._doing(f"{tool}:carry:{h.item}")
            marks[int(np.argmax(src >= k_lift))] = top_of_lift
        if lower is not None:
            marks[int(np.argmax(src >= k_glide))] = lambda: self._doing(f"{tool}:lower:{h.item}")
        r._record("transport", merged=(["lift"] if k_lift > 0 else []) + ["carry", "glide"]
                  + (["lower"] if lower is not None else []), rounded=rounded)
        timing.stream(r, names, A, sd_max=caps, marks=marks, classes=classes)
        last = {j: W[-1][j] for j in ik.joints}
        ik.set_joints(last)
        return last, e_low

    def _came_up_check(self, h: Held):
        """A check to run at the top of a lift that starts now: did the item rise with the hand? Where the item can be
        seen (the twin: `sees_truth`) it raises LiftSlip when the item rose less than LIFT_SHARE of what the hand did --
        the pick's own lift ends with the same question (is it still in the fingers); a lift merged into the carry
        never asked, so a grip that let go at the lift carried on to the bin with an empty hand and read as "the held
        item touched the table in the carry; missed the bin". On the real robot (no truth to read) and in the twin
        alike, the fingers say it too: the reading after the lift closed more than LIFT_EMPTY_SHARE of the way from
        where they settled on the item to the close's last command (the drive keeps pushing in: an empty hand closes
        onto that command) = the hand is empty. Robot 12-12 11:36: a full can stayed on the table at the lift, the
        fingers closed on air and the run carried on to the bin ("let go over the bin, not checked")."""
        r = self.r
        from roplay.embodiment import make_end_effector

        gh = self._grip_hold if self._grip_hold is not None and self._grip_hold[:2] == (h.arm, h.item) else None
        tool = make_end_effector(r, self.P.arms[h.arm].end_effector) if gh is not None else None

        def fingers() -> None:
            if gh is None:
                return
            settled, cmd = gh[2], gh[3]
            w = float(tool.width())
            if w < cmd + LIFT_EMPTY_SHARE * (settled - cmd):
                r._record("lift_empty", item=h.item, reading_m=round(w, 4), settled_m=round(settled, 4), cmd_m=round(cmd, 4))
                raise LiftSlip(f"the fingers closed to {w * 1e3:.1f} mm after the lift (they had settled on {h.item} at "
                               f"{settled * 1e3:.1f} mm, command {cmd * 1e3:.1f}): the hand is empty", r.now())

        if not getattr(r, "sees_truth", True):
            return fingers
        tcp = r.d.site(f"{self.P.arms[h.arm].end_effector}_tcp")  # (the twin's own hand: read, nothing solved or set)
        z_item, z_hand = float(r.d.body(h.item).xpos[2]), float(tcp.xpos[2])

        def check() -> None:
            up_hand = float(tcp.xpos[2]) - z_hand
            up_item = float(r.d.body(h.item).xpos[2]) - z_item
            if up_hand > LIFT_MIN_M and up_item < LIFT_SHARE * up_hand:
                raise LiftSlip(f"{h.item} rose {up_item * 1e3:.0f} mm of the hand's {up_hand * 1e3:.0f} mm", r.now())
            fingers()  # (the real robot's check, rehearsed: what it would say there)
        return check

    def _lift_slipped(self, tool: str, h: Held, e: LiftSlip, t0: float, data: dict) -> Receipt:
        """The receipt for a LiftSlip: the hand is empty and open above the table, the grip logged as slipped (its
        family isn't tried on this item again), said as the pick's own lift says it."""
        from roplay.embodiment import make_end_effector

        r = self.r
        self.held = None  # (first: nothing below may count the item as held)
        self.gp.iks[h.arm].held = ()
        self.activity = ""
        r.end_servo()
        r.settle_time()
        make_end_effector(r, self.P.arms[h.arm].end_effector).release()
        pick, self._lift_grip = self._lift_grip, None
        if pick is not None and pick[0].object_id == h.item:
            held = next((rec for rec in reversed(self.grip_log.records)
                         if rec.get("item") == h.item and rec.get("result") == "held"), None)
            if held is not None and self.grip_log.path is None:
                self.grip_log.records.remove(held)  # (kept in memory only: the pick's "held" becomes this "slipped")
            # (a file is append-only: the record says it replaces the pick's "held"; GripLog drops that one on load)
            self._log_grip(pick[0], dict(pick[1], slipped_at="lift",
                                         **({"replaces_held": held.get("t")} if held is not None and self.grip_log.path else {})),
                           "slipped")  # (and its family: not on this item again)
        p = r.d.body(h.item).xpos
        data = dict(data, slipped_at="lift", why=e.reason, holding=None, at=self.at,
                    item_final=[round(float(v), 3) for v in p])
        return self._rc(tool, "failed", f"Missed {h.item} at lift: it slipped out. Gripper open, arm above the table.", t0,
                        stage="lift", data=data)
