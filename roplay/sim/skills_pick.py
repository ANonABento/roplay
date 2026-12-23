"""The twin skills' pick: plan a grip, the staged grab, the checks after it, the grip log.

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from roplay.robot.interface import Interrupted
from roplay.skills.adapt import retrieve
from roplay.storage.schemas import PerceivedObject, Receipt
from roplay.sim.skills_common import GRASP_TOL, WIDE_MARGIN_M, Held, _receipt_on_error


class PickSkills:
    """SimSkills' pick and its helpers (a mixin: state and helpers are SimSkills')."""
    def _avoid(self, obj: PerceivedObject) -> set:
        return set(self.missed.get(obj.object_id, ())) | self.grip_log.bad(obj.label)

    def _log_grip(self, obj: PerceivedObject, data: dict, result: str) -> None:
        from roplay.motion.grip_log import grip_key

        # the last grip, as the console shows the hand (status only: roplay.runtime.g2.arm_status.skills_extra)
        self.last_grip = {"item": obj.object_id, "grip": data.get("grip", ""), "result": result, "gap_m": data.get("gap_m"),
                          "item_width_m": data.get("item_width_m"), "in_hand_seen": data.get("in_hand_seen"),
                          "stall_warning": data.get("stall_warning"), "t": round(float(self.r.now()), 2)}
        steps = [e.data for e in self.r.log if e.kind == "grasp_steps"][-1:] if hasattr(self.r, "log") else []
        self.grip_log.add(item=obj.object_id, kind=obj.label, shape=obj.shape,
                          extents=[round(float(v), 4) for v in obj.extents], grip=data.get("grip", ""),
                          arm=data.get("arm"), skill=data.get("skill"), result=result,
                          gap_m=data.get("gap_m"), item_width_m=data.get("item_width_m"),
                          grasp_err_m=(data.get("tcp_err_m") or {}).get("grasp"),
                          in_hand_seen=data.get("in_hand_seen"), steps=steps[0].get("steps") if steps else None,
                          grasp_tcp_base=data.get("grasp_tcp_base"), grasp_rel_item=data.get("grasp_rel_item"),
                          approach_base=data.get("approach_base"), torso_moved=data.get("torso_moved"),
                          stall_warning=data.get("stall_warning"), probe=data.get("probe"),
                          **{k: data[k] for k in ("payload", "width_check", "replaces_held", "slipped_at")
                             if data.get(k) is not None})
        if result in ("missed", "slipped") and data.get("grip"):
            self.missed.setdefault(obj.object_id, set()).add(grip_key(data["grip"]))

    def _squeeze(self, item: str, arm: str, stall_m: Optional[float]):
        """How far past the stall the fingers keep closing on `item` (roplay.motion.squeeze: its mass band's heavy end,
        the grip's friction, its category's rigidity), or None (off: ROPLAY_GRIP_SQUEEZE=0, or the scene doesn't know
        the item)."""
        from roplay.motion import squeeze

        if not squeeze.enabled():
            return None
        it = next((i for i in getattr(self.r.scene, "items", []) if i.name == item), None)
        if it is None:
            return None
        return squeeze.for_item(it, self.P, self.P.arms[arm].end_effector, stall_m=stall_m)

    def _hold_from_now(self, item: str, arm: str, extents, width: float, picked_from=None) -> None:
        """Mid-pick stop with the fingers closed on the item: it's held as it sits in the hand now."""
        bottom = self._bottom_of(item, self.r.d.body(item).xpos, extents)
        self.held = Held(item, arm, self._bottom_in_hand(arm, bottom), width, tuple(extents), picked_from=picked_from)
        self.gp.iks[arm].held = (item,)

    def _item_up(self, item: str) -> Optional[np.ndarray]:
        """The item's own up (world unit vector) when it stands on a tilted top (the scene's Item.tilt: the twin
        stands it flat on the top, the mirror twin too), else None (upright: everything as before)."""
        it = next((i for i in getattr(getattr(self.r, "scene", None), "items", None) or [] if i.name == item), None)
        if it is None or not getattr(it, "tilt", None):
            return None
        from roplay.sim.venue import tilt_normal

        return tilt_normal(*it.tilt)

    def _bottom_of(self, item: str, centre, extents) -> np.ndarray:
        """The bottom centre (world) of an item standing with its centre at `centre`: half its height down its own
        axis (on a tilted top, the top's normal; else straight down)."""
        up = self._item_up(item)
        return np.asarray(centre, float) - (np.array([0.0, 0.0, 1.0]) if up is None else up) * (extents[2] / 2)

    def _bottom_in_hand(self, arm: str, bottom_world, hand=None) -> np.ndarray:
        """The held item's bottom centre in the TCP frame, with the fingers closed on it: the hand from
        the measured joints (not the plan, not the commands: a hand that sat 8 mm high on the item
        holds it 8 mm lower in the hand), the item where it was seen except across the fingers, where
        closing them centred it between the pads (the calibration's centre offset, 0 until measured).
        `hand`: the measured TCP (pos, wxyz) when the fingers closed, if the hand has moved since."""
        import mink

        from roplay.embodiment import make_end_effector
        from roplay.motion.fingers import centre_offset, finger_profile

        tcp, quat = hand if hand is not None else self._tcp_now(arm, measured=True)
        R = mink.SO3(np.asarray(quat)).as_matrix()
        b = R.T @ (np.asarray(bottom_world, float) - np.asarray(tcp, float))
        w = make_end_effector(self.r, self.P.arms[arm].end_effector).width()
        b[1] = finger_profile(self.gp.m, self.P, arm).centre_y(w) + centre_offset(self.P, w)
        return b

    # --- pick ------------------------------------------------------------------------
    def _pick_again(self, obj: PerceivedObject) -> Receipt:
        """A pick's one retry with another grip, through `self.pick(obj)` as anyone calls it (a subclass's or a
        wrapper's pick(obj) included: they take only the item); the no-further-retry flag rides on the instance,
        not as an argument (12-12: the miss check's retry passed `_again=False` into vid2sim's wrapper, a TypeError)."""
        was, self._retrying = getattr(self, "_retrying", False), True
        try:
            return self.pick(obj)
        finally:
            self._retrying = was

    @_receipt_on_error
    def pick(self, obj: PerceivedObject, _again: bool = True) -> Receipt:
        """`_again`: if the hand doesn't get to the grasp point (the fingers never closed, nothing was
        touched), bring it in and plan once more without that grip."""
        from roplay.embodiment import make_end_effector
        from roplay.motion.grab import grab

        t0, r = self.r.now(), self.r
        _again = _again and not getattr(self, "_retrying", False)  # (a retry's own pick: no retry of its own)
        only, self.only_grip = self.only_grip, None
        avoid = self._avoid(obj)
        skill = retrieve(self.lib, obj.label)
        bp = r.base_pose()
        yaw = None if obj.shape == "cylinder" else obj.pose[3]
        sigma = self.pose_std.get(obj.object_id)
        rnd = tuple(obj.roundness) if obj.shape == "superquadric" and obj.roundness else None  # the finger fit's shape
        up = self._item_up(obj.object_id)  # (standing on a tilted top: its own up, the grips in its frame)
        if skill is not None:
            plan = self.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), 0.0, 0.0, yaw, bp, r.venue,
                                arm_q=self._arm_q(), torso_now=self._torso_q(), skill=skill, extents=obj.extents,
                                avoid=avoid, only=only, kind=obj.label, pose_std=sigma, roundness=rnd, item_up=up)
        else:  # no skill for this kind of item: grips from its measured shape alone
            ex = obj.extents
            width = min(ex[0], ex[1])
            from roplay.motion.shared import max_opening

            if width > max_opening(self.P, self.P.arms[next(iter(self.P.arms))].end_effector) - WIDE_MARGIN_M:
                return self._rc("pick", "failed", f"{obj.object_id} is {width * 1e3:.0f} mm across: too wide for the "
                                                  f"gripper. Nothing moved.", t0, stage="plan")
            plan = self.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), ex[2], width, yaw, bp,
                                r.venue, arm_q=self._arm_q(), torso_now=self._torso_q(),
                                footprint=None if yaw is None else ex[:2], avoid=avoid, only=only, kind=obj.label,
                                pose_std=sigma, roundness=rnd, item_up=up)
        data = {"skill": skill.skill_id if skill else "shape", "plan_tried": plan.tried, "plan_notes": list(plan.notes),
                **({"avoided": sorted(avoid)} if avoid else {})}
        if getattr(plan, "search", None):  # the grasp search's stage-1 report (counts per filter, times, kept grips)
            from roplay.motion.grasp_search import report_brief

            data["search"] = report_brief(plan.search)
        if not plan.ok:
            why = plan.notes[-1] if plan.notes else "no grip found"
            if why.startswith("need a closer look"):  # not "can't reach": the eyes aren't sure enough where it is
                data["need_closer_look"] = True
                return self._rc("pick", "failed", f"Need a closer look at {obj.object_id} before picking it "
                                                  f"({why[len('need a closer look: '):]}). Nothing moved.", t0,
                                stage="plan", data=data)
            return self._rc("pick", "failed", f"Can't reach {obj.object_id} cleanly ({why}). Nothing moved.", t0,
                            stage="plan", data=data)
        opt, chk = plan.option, plan.check
        self.planned_grip = opt.name  # (a rehearsal the twin's safety check stops names the grip it refused)
        # the grip's geometry as data (base frame where the robot stood, item centre as origin): for
        # grip statistics / a learned scorer, instead of parsing grip names
        ctr = self._base_frame(np.array(obj.pose[:3]))
        data.update(grasp_tcp_base=[round(float(v), 4) for v in opt.waypoints[1].pos],
                    grasp_rel_item=[round(float(v), 4) for v in np.asarray(opt.waypoints[1].pos) - ctr],
                    approach_base=None if opt.waypoints[1].approach is None else
                    [round(float(v), 4) for v in opt.waypoints[1].approach],
                    torso_moved=round(max((abs(plan.stance.torso[j] - v) for j, v in self._torso_q().items()
                                           if j in plan.stance.torso), default=0.0), 3),
                    torso_lean={j: round(plan.stance.torso[j] - v, 3) for j, v in self._torso_q().items()
                                if j in plan.stance.torso},
                    open_m=round(plan.grip_width, 4), stall_expected_m=None if opt.stall_m is None else round(opt.stall_m, 4),
                    fit_back_m=round(opt.back_m, 4))
        from roplay.motion.grasp_search import RehearsedGrip

        geom = RehearsedGrip.of(opt, ctr, seed=plan.stance.seed)  # the grip as planned (fitted) and the arm shape it was
        # reached with: a real run replays this, not the name
        if geom is not None:
            data["grip_geom"] = geom.to_dict()
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        try:
            closed = {}  # the measured hand the moment the fingers are on it (the lift starts): the hold's frame

            def on_stage(st: str) -> None:
                if st == "lift":
                    closed["hand"] = self._tcp_now(plan.stance.arm, measured=True)
                self._doing(f"pick:{st}:{obj.object_id}")

            reach, self.replay_reach = self.replay_reach, None
            lines, self.replay_lines = self.replay_lines, None
            n_log = len(getattr(r, "log", []))
            sq = self._squeeze(obj.object_id, plan.stance.arm, opt.stall_m)  # how hard, from its weight and rigidity
            if sq is not None:
                data["squeeze"] = sq.to_dict()
            out = grab(r, self.gp.iks, plan.stance, opt, chk, bp, base_z, opt.width, item=(obj.object_id,),
                       gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos, on_stage=on_stage,
                       max_grasp_err=GRASP_TOL, stall_m=opt.stall_m, squeeze_m=None if sq is None or sq.effort is not None else sq.depth_m,
                       squeeze_effort=None if sq is None else sq.effort,
                       replay_reach=None if reach is None else
                       (lambda on_stage=None: self._replay(reach, plan.stance.arm, "reach_replay", on_stage=on_stage)),
                       replay_line=None if reach is None or not lines or not any(lines.values()) else
                       (lambda label: self._replay(lines.get(label), plan.stance.arm, f"{label}_replay")),
                       replay_back=None if reach is None else
                       self._back_replay((lines or {}).get("grasp") or reach, plan.stance.arm),
                       lift=not self.lift_into_transport,
                       recheck=lambda moved: self.gp.recheck(r.d.qpos.copy(), plan.stance, opt, bp, moved, plan.touch,
                                                             plan.grip_width))
            base_chk = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "base_check"), None)
            if base_chk is not None:
                data["base_check"] = base_chk  # where the base ended against the plan (grab.after_base_move)
            probe = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "lift_probe"), None)
            if probe is not None:
                data["probe"] = probe  # the width trace through the lift probe and the lift's acceleration
            weighed = next((e.data for e in reversed(list(getattr(r, "log", []))[n_log:]) if e.kind == "payload"), None)
            if weighed is not None:
                data["payload"] = weighed  # the held mass from the arm's joint torques (roplay.motion.payload)
            if self.lift_into_transport and not out.get("aborted") and not out.get("probe_slip"):
                from roplay.motion.stance import world_waypoints

                up = world_waypoints(opt.waypoints, bp, base_z)[2][0]
                self._lift_pending = (plan.stance.arm, obj.object_id, np.asarray(up, float), np.asarray(chk.quat, float))
                self._lift_grip = (obj, data)  # (for the grip log, should the item not come up with that lift)
        except Interrupted as e:
            stage = self.activity.split(":")[1] if self.activity.count(":") >= 2 else "reach"
            tool = make_end_effector(r, self.P.arms[plan.stance.arm].end_effector)
            if stage in ("close", "lift", "probe", "put_back") and tool.width() > 0.005:  # fingers on it: it's in the hand
                self._hold_from_now(obj.object_id, plan.stance.arm, obj.extents, opt.width,
                                    picked_from=self._bottom_of(obj.object_id, obj.pose[:3], obj.extents))
            data.update(grip=opt.name, arm=plan.stance.arm)
            self._log_grip(obj, data, "stopped")
            return self._stopped("pick", e, t0, f"picking {obj.object_id} at {stage}", data)
        self.activity = ""
        tool = make_end_effector(r, self.P.arms[plan.stance.arm].end_effector)
        if out.get("probe_slip"):
            return self._probe_slipped(obj, plan, opt, out, data, t0, _again, only)
        if out.get("base_off") is not None:
            # the base's move ended off the plan (its obstacle stop cut it short, a slip) and the grip doesn't hold from
            # there: the arm never reached, nothing was touched. Planned again from where the base is (the grip isn't
            # to blame: not marked missed, not in the grip log); a pinned grip (a real run) just stops and says why
            data.update(grip=opt.name, arm=plan.stance.arm, base_off_m=round(out["base_off"], 4))
            if _again and only is None:
                again = self._pick_again(obj)
                if again.status != "failed":
                    return again
                data["retry"] = {"say": again.say, "stage": again.stage}
            return self._rc("pick", "failed", f"The base stopped {out['base_off'] * 100:.0f} cm from where the plan put "
                                              f"it for {obj.object_id} (something in its way), and the grip doesn't "
                                              f"hold from there, so the arm didn't reach. Nothing touched it.", t0,
                            stage="reach", data=data)
        if out.get("aborted"):
            data.update(grip=opt.name, arm=plan.stance.arm, tcp_err_m={k: round(v, 4) for k, v in out.items()
                                                                         if k not in ("holding", "aborted")})
            if "stall_miss" in out:  # the fingers stalled far narrower than the plan: not on it where planned
                data["stall_warning"] = (f"the fingers stalled {out['stall_miss'] * 1e3:.0f} mm narrower than the pads "
                                         f"on {obj.object_id} would: a miss")
            self._log_grip(obj, data, "missed" if "stall_miss" in out else "no_reach")
            if _again and only is None:
                # another grip, planned from here (a stance with a base shift has made its shift),
                # on the item as it's seen now (the pads may have brushed it)
                from roplay.motion.grip_log import grip_key

                self.missed.setdefault(obj.object_id, set()).add(grip_key(opt.name))
                self._retreat(plan.stance.arm, (obj.object_id,))
                seen = [o for o in self.perceive(self.at) if o.object_id == obj.object_id] if self.at else []
                again = self._pick_again(seen[0] if seen else obj)
                if again.status != "failed":  # held it, or stopped mid-pick (maybe holding): that's the news
                    return again
                data["retry"] = {"say": again.say, "stage": again.stage}
            if "stall_miss" in out:
                what = (f"Missed {obj.object_id}: the fingers stalled {out['stall_miss'] * 1e3:.0f} mm narrower than the "
                        f"pads on it would (not where the plan put it), so let go before lifting. Backed off.")
            elif "off_pads" in out:
                what = (f"The fingers stopped {out['off_pads'] * 1e3:.0f} mm wider than the pads on {obj.object_id} "
                        f"would (an edge, not the pads), so let go before lifting. Backed off.")
            elif out.get("landed_short", 0.0) > 0.004:
                what = (f"The hand stopped {out['landed_short'] * 1e3:.0f} mm short of the grasp point on "
                        f"{obj.object_id} (landed on something), so didn't close. Backed off.")
            else:
                off = max(out.get("grasp", 0.0), out.get("grasp_meas", 0.0))
                what = (f"Couldn't reach the grasp point on {obj.object_id} ({off * 1e3:.0f} mm off), so didn't "
                        f"close. Backed off; nothing moved it.")
            return self._rc("pick", "failed", what, t0, stage="grasp", data=data)
        gap = tool.width()
        data.update(grip=opt.name, arm=plan.stance.arm, gap_m=round(gap, 4), item_width_m=round(opt.width, 4),
                    tcp_err_m={k: round(v, 4) for k, v in out.items() if k != "holding"})
        if gap >= 0.005:  # the item's size along the grip, from where the fingers stalled (payload.width_check)
            from roplay.motion.fingers import reading_offset
            from roplay.motion.payload import width_check

            data["width_check"] = width_check(gap, opt.width, opt.stall_m,
                                              reading_offset(self.P, real=not getattr(r, "sees_truth", True)))
        # where the fingers ended on it (the close's last command and its settled reading): the lift's empty-hand check
        # compares the reading after the lift with these (_came_up_check)
        st = [e.data for e in list(getattr(r, "log", []))[n_log:] if e.kind == "grasp_steps"]
        self._grip_hold = None
        if st and st[-1].get("steps"):
            cmd_m, settled_m = st[-1]["steps"][-1]
            self._grip_hold = (plan.stance.arm, obj.object_id, float(settled_m), float(cmd_m))
        # receipt checks from the skill's stages (the gate will stop mid-way on these later)
        exp = next((s.expect for s in skill.stages if s.name == "close"), None) if skill else None
        lo, hi = exp.gap_vs_contacts_m if exp and exp.gap_vs_contacts_m else (-0.02, 0.01)
        # against what the finger model says the pads stall at (the reading isn't the item's width:
        # grab already refused a stall wider than that + 3 sigma), else against the item's width
        ref = opt.stall_m if opt.stall_m is not None else opt.width
        if not out["holding"] and gap >= 0.005 and hasattr(r, "sees_in_hand"):
            # the fingers never stalled (a soft or barely-pinched item doesn't push back), but they
            # aren't shut either: look before calling it a miss
            seen = r.sees_in_hand(plan.stance.arm, obj.extents)
            data["in_hand_seen"] = seen
            if seen:
                out["holding"] = 1.0
        if not out["holding"] or gap < 0.005:  # holding = fingers stalled on it (grab's own gripper)
            tool.release()
            self._finish_lift()  # (a deferred lift: the open hand still goes up, as it always did)
            stage = "close" if gap < 0.005 else "lift"
            what = f"gripper shut empty ({gap * 1e3:.0f} mm)" if stage == "close" else "it slipped out"
            self._log_grip(obj, data, "missed" if stage == "close" else "slipped")
            return self._rc("pick", "failed", f"Missed {obj.object_id} at {stage}: {what}. Gripper open, arm above the table.",
                            t0, stage=stage, data=data)
        if not lo <= gap - ref <= hi:
            data["gap_off_m"] = round(gap - ref, 4)
            say = (f"Holding {obj.object_id}, but the grip is {abs(gap - ref) * 1e3:.0f} mm "
                   f"{'tighter' if gap < ref else 'looser'} than expected.")
        else:
            say = f"Holding {obj.object_id}."
        # how it sits in the hand: from where the hand really is now (measured joints), not the plan
        bottom = self._bottom_of(obj.object_id, obj.pose[:3], obj.extents)
        self.held = Held(obj.object_id, plan.stance.arm, self._bottom_in_hand(plan.stance.arm, bottom, closed.get("hand")),
                         opt.width, tuple(obj.extents), picked_from=bottom.copy())
        self.gp.iks[plan.stance.arm].held = (obj.object_id,)
        self._log_grip(obj, data, "held")
        return self._rc("pick", "done", say, t0, data=data)

    def _probe_slipped(self, obj: PerceivedObject, plan, opt, out: Dict, data: Dict, t0: float, _again: bool,
                       only) -> Receipt:
        """The lift probe (grab.lift_probe) saw the reading fall: the item is back down at the grasp point,
        the gripper open, the hand at the pre-grasp. A slip of this grip family (not tried on it again);
        with retries left (not a rehearsed grip), the next family, planned from here on the item as seen
        now. On the robot the grip is the rehearsed one: the brain's retry rehearses the next family."""
        from roplay.motion.grab import LIFT_PROBE_HOLD_S

        arm = plan.stance.arm
        p = data.get("probe") or {}
        data.update(grip=opt.name, arm=arm, item_width_m=round(opt.width, 4), slipped_at="probe",
                    tcp_err_m={k: round(v, 4) for k, v in out.items() if k not in ("holding", "probe_slip")})
        data["gap_m"] = p.get("width_min_m")
        self._log_grip(obj, data, "slipped")  # (the family goes into self.missed for this item)
        fall = float(p.get("fall_m") or 0.0)
        if fall > 0.0002:
            how = f"the width reading fell {fall * 1e3:.1f} mm" + (" to the close command" if p.get("at_cmd") else "")
        else:  # (already at the close command before it lifted: the fingers had closed on air)
            how = "the width reading was at the close command"
        how += f" lifting {p.get('up_m', 0.0) * 1e2:.1f} cm and holding {LIFT_PROBE_HOLD_S:.1f} s"
        if _again and only is None:
            self._retreat(arm, (obj.object_id,))
            seen = [o for o in self.perceive(self.at) if o.object_id == obj.object_id] if self.at else []
            again = self._pick_again(seen[0] if seen else obj)
            if again.status != "failed":
                again.data = dict(again.data or {}, probe_retry={"slipped": opt.name, "probe": p})
                return again
            data["retry"] = {"say": again.say, "stage": again.stage}
        return self._rc("pick", "failed", f"{obj.object_id} slipped at the lift probe ({how}): put it back down, "
                                          f"opened and backed off.", t0, stage="lift", data=data)
