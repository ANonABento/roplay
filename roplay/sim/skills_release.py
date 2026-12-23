"""The twin skills' release: putting the held item down at one of the candidate spots (place and discard both end
here), and the checks around it.

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from roplay.robot.interface import Interrupted
from roplay.storage.schemas import Receipt
from roplay.sim.skills_common import (
    BIN_TIP, BIN_TIP_FAR, FINGER_BELOW_TCP, HELD_TURNS, LOST_FRACTION, RELEASE_OPEN_MARGIN_M, RELEASE_OPEN_MAX_M,
    RETREAT_UP, LiftSlip, _corner_dip, drop_waits,
)


class ReleaseSkills:
    """SimSkills' _release_at and its checks (a mixin: state and helpers are SimSkills')."""
    def _held_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """The held grip's approach and finger axes in base_link (rotation kept from the pick)."""
        import mink

        R = mink.SO3(np.asarray(self._tcp_now(self.held.arm)[1])).as_matrix()
        yaw = self.r.base_pose()[2]
        c, s_ = math.cos(yaw), math.sin(yaw)
        Rb = np.array([[c, s_, 0.0], [-s_, c, 0.0], [0.0, 0.0, 1.0]]) @ R
        return Rb[:, 2], Rb[:, 1]

    def _landed(self, item: str, where: str) -> Tuple[bool, str]:
        """Did the item end up where it was put? (The robot would look; the twin checks its truth.)"""
        p = self.r.d.body(item).xpos
        up = float(self.r.d.body(item).xmat.reshape(3, 3)[2, 2])
        if not getattr(self.r, "sees_truth", True):  # the real robot: its eyes check this (A2), not yet --
            return True, "unchecked"  # _release_at then reports "done (unchecked)", never "in the bin"
        if where == "bin":
            return self.in_bin(item), "missed the bin"
        if up < math.cos(math.radians(30)):
            return False, "tipped over"
        if where == "tray":
            tray = next(i for i in self.r.scene.items if i.kind == "tray" and i.station == self.at)
            return (item in self._on(tray.name)), "landed off the tray"
        return True, ""

    def _release_at(self, tool: str, spots: List[np.ndarray], skill_id: str, touch: Tuple[str, ...],
                    what: str, where: str = "", deep: Sequence[Tuple[str, Sequence[np.ndarray]]] = ()) -> Receipt:
        """Put the held item down: for each candidate spot (world point the item's bottom should end
        on), the skill's stages give carry -> lower heights above it; the grab planner finds a stance
        + arm path (rotation kept from the pick), then carry, lower, open, rise. `deep`: levels below `spots`' height,
        deepest first, each (tag, its spots) (a bin's: just above its floor, then half way up): each level is tried,
        all of its spots, before the next and before `spots`; the hand comes over them as high as over `spots` (the
        carry heights count from there) and goes straight down. A level's options are named by its tag ("l:low0",
        "l:mid2t1"), `spots`' as before ("l:spot0"), the same in the rehearsal and the real run."""
        from roplay.embodiment import make_end_effector
        from roplay.motion.cartesian import move_tcp
        from roplay.motion.grab import SHIFT_MIN as SHIFT_MIN_PLACE
        from roplay.motion.stance import GripOption, Waypoint, world_waypoints

        t0, r, h = self.r.now(), self.r, self.held
        skill = self.lib[skill_id]
        ons = [c for st in skill.stages for c in st.constraints if c.kind == "on"]
        carry_z, low_z = (ons[0].offset_m[2], ons[1].offset_m[2]) if len(ons) >= 2 else (0.10, 0.005)
        a, f = self._held_axes()
        off = self._bottom_from_tcp()
        # after letting go, rise until the fingertips clear the item's top (a cup held round its
        # middle needs more than RETREAT_UP, or the next move clips it)
        rise0 = max(RETREAT_UP, h.extents[2] + off[2] + FINGER_BELOW_TCP + 0.04)
        rim_z = float(spots[0][2]) if spots else None
        levels = [(tag, [np.asarray(s_, float) for s_ in sp]) for tag, sp in deep if sp] + [("spot", list(spots))]
        all_spots = [sp for _, lv in levels for sp in lv]

        def rise_at(spot) -> float:
            if where != "bin":
                return rise0
            # ... and out of the bin: the fingertips over its rim (the hand left at the rim brushed it on
            # the way home)
            b = r.venue.bin
            return max(rise0, b.z + b.size[2] + 0.03 + FINGER_BELOW_TCP - float(spot[2]) - low_z + float(off[2]))
        opts = []
        # the hand may also turn about the vertical: the item stays upright, and a far spot often
        # needs the wrist turned differently than it was at the pick
        turns = HELD_TURNS  # (the tray too: straight first; the planner checks the turned fingers against what's there)
        rots = []
        for turn in turns:
            c_, s_ = math.cos(turn), math.sin(turn)
            rots.append(np.array([[c_, -s_, 0.0], [s_, c_, 0.0], [0.0, 0.0, 1.0]]))
        if tool == "discard":
            # into a bin the item needn't stay upright: the hand may also tip (a steep or top-down grip
            # held as it was is often out of reach over a bin off to the side)
            for tip in (BIN_TIP, BIN_TIP_FAR):
                for ax in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    c_, s_ = math.cos(tip), math.sin(tip)
                    x_, y_ = ax
                    K = np.array([[0.0, 0.0, y_], [0.0, 0.0, -x_], [-y_, x_, 0.0]])
                    rots.append(np.eye(3) + s_ * K + (1 - c_) * K @ K)
        far_tip = len(rots) - 4 if tool == "discard" else len(rots)  # rots[far_tip:]: tipped BIN_TIP_FAR
        # the hand comes over the spot at the skill's carry height, or (a far spot) lower: halfway down
        # to the release, still over everything there (the waypoints after it are the same)
        carry_zs = [carry_z] + ([0.5 * (carry_z + low_z)] if carry_z - low_z > 0.04 else [])
        spot_of = {}  # option name -> its spot
        for hi, cz in enumerate(carry_zs):
            for lvl, tag, i0, spot in [(lv, t, j, sp) for lv, (t, sps) in enumerate(levels) for j, sp in enumerate(sps)]:
                low = tag != "spot"
                i = i0 + hi * len(levels[lvl][1])  # (spot index within its level: "spot" at the opening as ever)
                over = cz + (rim_z - float(spot[2]) if low and rim_z is not None else 0.0)
                rise = rise_at(spot)
                for k, Rz in enumerate(rots):
                    if low and k >= len(turns):
                        continue  # (low in the bin: upright, the wrist turned at most; tipping it is for the opening)
                    o_, a_, f_ = Rz @ off, Rz @ a, Rz @ f
                    # tipped this far, the item's low corner hangs well below its bottom's centre:
                    # let go that much higher, so that corner (not the centre) is at the release height
                    dip = _corner_dip(Rz, h.extents) if k >= far_tip else 0.0
                    tcp = [spot + np.array([0, 0, z + dip]) - o_ for z in (over, low_z, low_z + rise)]
                    o = GripOption(name=f"{h.arm[0]}:{tag}{i}" + (f"t{k}" if k else ""), arm=h.arm, finger=f_,
                                   width=h.width, waypoints=[Waypoint(self._base_frame(p), a_, 15.0) for p in tcp])
                    o._deep = lvl if low else None
                    spot_of[o.name] = spot
                    opts.append(o)
        if tool in ("discard", "place") and self.only_drop is not None:  # (place: the grip trials' put-back)
            # the real run: exactly the drop the rehearsal passed with (another spot leaves the rehearsed
            # path; robot-on-twin test 12-05: the measured arm after the lift ranked spot5 over the
            # rehearsal's spot2)
            pinned, self.only_drop = self.only_drop, None
            opts = [o for o in opts if o.name == pinned]
            if not opts:
                self._finish_lift()
                return self._rc(tool, "failed", f"The rehearsed drop ({pinned}) isn't on offer now. Still holding "
                                                f"{h.item}.", t0, stage="plan")
        bp = r.base_pose()
        qpos0, arm_q0 = r.d.qpos.copy(), self._arm_q()
        lift = self._lift_path(h)
        if lift is not None:  # a lift still to come (in one motion with the carry): plan from where it ends
            for j, v in lift[-1].items():
                qpos0[int(r.m.joint(j).qposadr[0])] = v
                arm_q0[j] = v

        from roplay.motion.ik import reach_prune_on

        prune = reach_prune_on()

        def _plan(cands, checks):
            # a deep drop goes into the bin: the hand keeps its usual gap from the bin's walls and floor there (the bin
            # is only `touch` -- may be brushed -- for a release at the opening, as before)
            low = bool(cands) and getattr(cands[0], "_deep", None) is not None
            tch = tuple(t for t in touch if t != "bin") if low else touch
            # (prune_reach: spots and hand turns provably out of the arm's reach fail their check without the IK's
            # solves and restarts -- the same spots pass and fail, 12-15 rehearse_speed: the drop's search was the
            # rehearsal's biggest piece)
            return self.gp.plan_with(qpos0.copy(), cands, tch + (h.item,), min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M), all_spots[0],
                                     bp, r.venue, arm_q=arm_q0, torso_now=self._torso_q(), max_checks=checks,
                                     held=(h.item,) if tool == "place" else (), prune_reach=prune)

        def rot_k(o) -> int:
            t_ = re.split(r"spot|low|mid", o.name)[1]
            return int(t_.split("t")[1]) if "t" in t_ else 0

        plan, tried = None, 0
        # low in the bin first (the item let go just above the floor: it doesn't fall the bin's depth, 12-12), then at
        # the opening as before; each the same way: straight, then the wrist turned, then tipped further
        for lvl in [k for k, (tag, _) in enumerate(levels) if tag != "spot"] + [None]:
            group = [o for o in opts if getattr(o, "_deep", None) == lvl]
            if not group:
                continue
            straight = [o for o in group if rot_k(o) == 0]
            near = [o for o in group if rot_k(o) < far_tip]
            plan = _plan(straight, 4) if straight else None
            if (plan is None or not plan.ok) and len(straight) < len(near):  # only then turn (or tip) the wrist, and
                plan = _plan(near, 10)  # check more of them (the reach maps rank a held rotation coarsely)
            if (plan is None or not plan.ok) and len(near) < len(group):  # and only then tip it further
                plan = _plan([o for o in group if rot_k(o) >= far_tip], 6)
            tried += plan.tried if plan is not None else 0
            if plan is not None and plan.ok:
                break
        data = {"skill": skill_id, "plan_tried": tried}
        if plan is None or not plan.ok:
            self._finish_lift()
            why = plan.notes[-1] if plan is not None and plan.notes else "no path"
            data["at"] = self.at
            return self._rc(tool, "failed", f"Can't reach {what} with {h.item} ({why}). Still holding it.", t0,
                            stage="plan", data=data)
        st, opt = plan.stance, plan.option
        self.last_drop = opt.name  # (the rehearsal reads it: a low drop the gate stopped is tried at the opening)
        data["torso_lean"] = {j: round(st.torso[j] - v, 3) for j, v in self._torso_q().items() if j in st.torso}
        from roplay.motion.grab import bring_in

        if not bring_in(r, self.gp.iks, plan.check.tuck, r.d.qpos):
            self._finish_lift()
            return self._rc(tool, "failed", f"Can't get the free hand out of the way to reach {what}. Still holding "
                                            f"{h.item}.", t0, stage="plan", data=data)
        dx, dy, dyaw = st.shift
        if math.hypot(dx, dy) > SHIFT_MIN_PLACE or abs(dyaw) > SHIFT_MIN_PLACE:
            r.shift_base(dx, dy, dyaw)
            from roplay.motion.grab import base_moved, base_off

            # where the base ended against the plan, for the receipt (a pose read). Logged only: a drop lets go over a
            # spot with room around it and its landing is checked (_landed); a 20 cm carry re-dock ends ~1-3 cm off in
            # the twin and the old rule ran those fine. The re-check-or-stop rule is the grab's (grab.after_base_move)
            moved = base_moved(bp, r.base_pose())
            data["base_check"] = dict(planned=[round(float(v), 4) for v in st.shift],
                                      moved=[round(float(v), 4) for v in moved],
                                      off_m=round(base_off(opt, st.shift, moved), 4))
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        wps = world_waypoints(opt.waypoints, bp, base_z)
        q = np.asarray(plan.check.quat)
        ik = self.gp.iks[h.arm]
        try:
            self._doing(f"{tool}:carry:{h.item}")
            from roplay.motion.grab import joint_glide

            replay, self.replay_carry = self.replay_carry, None
            on_carry = None
            if replay and self._lift_pending is not None:
                # the real run's carry replays the rehearsed lift with it: at the top of the lift (the carry's own
                # stage mark) the same empty-hand check as the twin's merged lift (_came_up_check), else it carried an
                # empty hand on to the bin (robot 12-12 11:36)
                came_up = self._came_up_check(h)

                def on_carry(name: str) -> None:
                    if name == "carry":
                        came_up()  # (raises LiftSlip: the item stayed on the table, nothing to carry)
                    self._doing(f"{'pick' if name == 'lift' else tool}:{name}:{h.item}")

                # it starts with the lift (the carry from its top, on_carry): said as the twin's merged lift says it
                # (_transport), so a vendor trip on the way up is "at lift" (pick_guard, 12-13), not "at carry"
                self._doing(f"pick:lift:{h.item}")
            done = self._replay(replay, h.arm, "carry_how", on_stage=on_carry) if tool in ("discard", "place") else None
            if done is not None:
                self._lift_pending = None  # (the rehearsal's carry began with it when it was pending there too)
            elif self._lift_pending is not None and lift is None:
                self._finish_lift()  # can't be part of the carry: on its own first, as it was
            e_low = None
            if done is not None:  # the real run: the rehearsal's own carry (and lower, when it was one motion)
                last = {j: done[j] for j in ik.joints}
                ik.set_joints(last)
                at = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
                low, self.replay_lower = self.replay_lower, None
                ran_lower = any(str(w.get("_stage", "")).startswith(f"{tool}:lower") for w in replay or [])
                if at <= 0.004 or ran_lower:
                    # it ran on to the release point: so did this. Or the rehearsal's carry and lower were one
                    # motion and its replay just ran all of it: the hand is where the rehearsal let go (the release
                    # point planned again from the real hold can be a few mm off; a fresh straight line there took
                    # the arm 101 mrad out of the tube, twin 12-06 cube_right 3). The drop check says where it lands
                    e_low = at
                elif low and (self._doing(f"{tool}:lower:{h.item}") or True) and \
                        (lowered := self._replay(low, h.arm, "lower_how")) is not None:
                    # the rehearsal's own lower, sample for sample: planned again from the real arm it took the wrist
                    # another way and left the rehearsed tube (twin 12-06: a third item's farther drop spot, joint6)
                    last = {j: lowered[j] for j in ik.joints}
                    ik.set_joints(last)
                    e_low = float(np.linalg.norm(ik.fk(frame="world")[0] - np.asarray(wps[1][0], float)))
                elif plan.check.q:  # onto the plan's exact start of the lower (the recording's last sample may be short of it)
                    last = joint_glide(r, ik.joints, last, plan.check.q[0]) or last
            else:
                last, e_low = self._transport(tool, h, ik, st, plan, wps, q, touch, lift)
            if e_low is None:
                self._doing(f"{tool}:lower:{h.item}")
                e_low = move_tcp(r, ik, wps[1][0], q, frame="world", speed=0.05, ignore=touch + (h.item,),
                                 sync_qpos=r.d.qpos, start_q=last)
        except LiftSlip as e:  # the item never came up with the lift: nothing was carried
            return self._lift_slipped(tool, h, e, t0, data)
        except Interrupted as e:  # still in the hand
            return self._stopped(tool, e, t0, f"carrying {h.item} to {what}", data)
        grip = make_end_effector(r, self.P.arms[h.arm].end_effector)
        self._doing(f"{tool}:release:{h.item}")
        # the arm's stream ends here (the hand holds still while the fingers open): a carry that ran on to the
        # release point left it open, and the 0.6 s wait tripped the twin's servo watchdog -- a crashed rehearsal,
        # the pick refused (twin 12-06: the second item of a request, back at the start pose)
        r.end_servo()
        grip.open_to(min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M))
        w_release, w_after = drop_waits()
        r.advance(w_release)
        item = h.item
        self.held = None
        self.gp.iks[h.arm].held = ()
        try:
            self._doing(f"{tool}:rise:{item}")
            e_up = self._rise_and_retreat(tool, h.arm, item, wps[2][0], q, touch)
            if e_up is None:  # no way back in one motion: up, then the retreat, as two moves
                e_up = move_tcp(r, ik, wps[2][0], q, frame="world", speed=0.08, ignore=touch + (item,),
                                sync_qpos=r.d.qpos)
                self._doing(f"{tool}:retreat:{item}")
                self._retreat(h.arm, (item,) + touch)
        except Interrupted as e:  # already let go: finish the report from here
            e_up = float("nan") if "e_up" not in dir() else e_up
            data["stopped_rising"] = round(e.at, 3)
            r.settle_time()
        self.activity = ""
        r.end_servo()  # (a retreat that ended mid-stream: the wait below would trip the twin's servo watchdog)
        r.advance(w_after)
        self.held = None
        self.gp.iks[h.arm].held = ()
        if not getattr(r, "sees_truth", True):  # the robot's model of the scene: it's where we let go
            r.believe_item_at(item, spot_of[opt.name])
            data["checked"] = False  # nobody looked yet (the eyes come in A2)
        p = r.d.body(item).xpos.copy()
        Rz = r.d.body(item).xmat.reshape(3, 3)[:, 2]
        ok, why = self._landed(item, where)
        data["at"] = self.at
        if not ok:
            self.r._record("dropped", item=item, why=why)
            data.update(holding=None, item_final=[round(float(v), 3) for v in p])  # the hand is empty now
            return self._rc(tool, "failed", f"Let go of {item} but it {why}; the hand is empty.", t0,
                            stage="release", data=data)
        data.update(spot=opt.name, low_err_m=round(e_low, 4), up_err_m=round(e_up, 4),
                    spot_xyz=[round(float(v), 3) for v in spot_of[opt.name]], item_final=[round(float(v), 3) for v in p],
                    tilt_deg=round(math.degrees(math.acos(min(1.0, abs(float(Rz[2]))))), 1))
        where_to = "in the bin" if tool == "discard" else "on " + what
        if data.get("checked") is False:
            # nobody has looked: say what was done, not where it ended up (A2's eyes check it)
            data["result"] = "done (unchecked)"
            return self._rc(tool, "done", f"Let go of {item} over {'the bin' if tool == 'discard' else what} "
                                          f"(not checked: nobody has looked yet).", t0, data=data)
        return self._rc(tool, "done", f"{item} {where_to}.", t0, data=data)

    def _dropped_on_the_way(self, tool: str = "place") -> Optional[Receipt]:
        """The held item isn't at the hand any more (it slipped out on a drive or a carry move): say so
        and where it is, instead of 'letting go' of nothing and calling the fall a tip."""
        h, r = self.held, self.r
        ee_name = self.P.arms[h.arm].end_effector
        if not getattr(r, "sees_truth", True):
            # the real robot: the mirror's item stays where it was seen (nothing carries it), so its
            # position says nothing. The fingers do: closed well past the item's width = it's gone.
            # Never open the hand here (robot day 12-05: this check, reading the mirror, opened the real
            # gripper and dropped a cube that was held fine).
            from roplay.embodiment import make_end_effector

            reading = float(make_end_effector(r, ee_name).width())  # the finger opening, m (command units -> width)
            if reading >= LOST_FRACTION * float(h.width):
                return None
            item = h.item
            self.held = None
            return self._rc(tool, "failed", f"{item} isn't in the hand any more: the fingers closed to "
                                            f"{reading * 1e3:.0f} mm on a {h.width * 1e3:.0f} mm item. Where it fell "
                                            f"needs a look.", self.r.now(), stage="carry",
                            data={"finger_reading_m": round(reading, 4), "holding": None})
        ik = self.gp.iks[h.arm]
        ik.sync(r.d.qpos)
        tcp, _ = ik.fk(frame="world")
        p = r.d.body(h.item).xpos.copy()
        if np.linalg.norm(p - tcp) < 0.5 * float(np.linalg.norm(h.extents)) + 0.08:
            return None
        item = h.item
        self.held = None
        from roplay.embodiment import make_end_effector

        make_end_effector(r, ee_name).open_to(min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M))
        where = "on the floor" if p[2] < 0.3 else f"at ({p[0]:.2f}, {p[1]:.2f})"
        return self._rc(tool, "failed", f"{item} isn't in the hand any more: it slipped out on the way and is "
                                        f"{where}. The hand is empty.", self.r.now(), stage="carry",
                        data={"item_final": [round(float(v), 3) for v in p], "holding": None})
