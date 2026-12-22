"""The twin skills' hand_over: sliding the tray to the customer.

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from roplay.robot.interface import Interrupted
from roplay.storage.schemas import Receipt
from roplay.sim.skills_common import RETREAT_UP, _receipt_on_error


class HandOverSkills:
    """SimSkills' hand_over (a mixin: state and helpers are SimSkills')."""
    @_receipt_on_error
    def hand_over(self, skill_id, _avoid: Tuple[str, ...] = (), _left: Optional[float] = None,
                  _from=None) -> Receipt:
        """`_avoid`: grip families not to use (a retry after a reach that didn't get to the rim).
        `_left` / `_from`: a follow-up push for what a short one left (how far still to go; the tray's
        start point and push direction), planned afresh from where the tray now is."""
        from roplay.motion.grab import grab

        t0, r = self.r.now(), self.r
        if self.at not in self.r.venue.stations:  # stopped between stations (a blocked drive)
            return self._rc("hand_over", "failed", "Not at a station: go_to the counter first.", t0, stage="plan")
        tray = next((o for o in self.perceive(self.at) if o.label == "tray"), None)
        if tray is None:
            return self._rc("hand_over", "failed", "No tray here.", t0, stage="plan")
        skill = self.lib[skill_id]
        if _left is not None:  # the same push, only as long as what's left
            skill = skill.model_copy(deep=True)
            for c in (c for st in skill.stages for c in st.constraints if c.kind == "follow" and c.path):
                end = c.path[-1]
                end.pos = [_left] + list(end.pos[1:])
        bp = r.base_pose()
        p0 = r.d.body(tray.object_id).xpos.copy()
        riders0 = {n: r.d.body(n).xpos.copy() for n in self._on(tray.object_id)}
        riding = tuple(self._on(tray.object_id))
        table = f"table_{self.r.venue.stations[self.at].table}"
        plan = self.gp.plan(r.d.qpos.copy(), tray.object_id, np.array(tray.pose[:3]), 0.0, 0.0, tray.pose[3], bp,
                            r.venue, arm_q=self._arm_q(), skill=skill, extents=tray.extents, ride=riding,
                            near=(table,), avoid=_avoid)
        data = {"skill": skill_id, "plan_tried": plan.tried, **({"avoided": list(_avoid)} if _avoid else {})}
        if not plan.ok:
            why = plan.notes[-1] if plan.notes else "no push found"
            return self._rc("hand_over", "failed", f"Can't reach the tray's edge ({why}).", t0, stage="plan", data=data)
        dur = skill.stages[1].constraints[0].path[-1].t if len(skill.stages) > 1 and skill.stages[1].constraints else 2.0
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        ik = self.gp.iks[plan.stance.arm]
        # once the fingers close, the tray moves with them and the riders with the tray (the IK's model of
        # them stays put): only from then on may the hand pass where they are now. Before that -- the
        # reach and approach -- the arm must keep clear of them like anything else.
        extra = riding + (tray.object_id,)

        def on_stage(st):
            self._doing(f"hand_over:{st}")
            if st == "close":
                ik.held = tuple(ik.held) + extra
        try:
            out = grab(r, self.gp.iks, plan.stance, plan.option, plan.check, bp, base_z, plan.option.width or 0.0,
                       item=(tray.object_id, table),
                       gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos, speed=max(0.06, 0.25 / dur),
                       on_stage=on_stage,
                       recheck=lambda moved: self.gp.recheck(r.d.qpos.copy(), plan.stance, plan.option, bp, moved,
                                                             plan.touch, plan.grip_width, ride=riding))
        except Interrupted as e:  # let go of the rim where it is
            from roplay.embodiment import make_end_effector

            make_end_effector(r, self.P.arms[plan.stance.arm].end_effector).open_to(plan.grip_width)
            r.advance(0.4)
            return self._stopped("hand_over", e, t0, "sliding the tray", data)
        finally:
            ik.held = tuple(h for h in ik.held if h not in extra)
        self.activity = ""
        if out.get("aborted"):
            # the fast reach ended off the rim (another arm shape; a stance with a base shift isn't
            # dry-run by the planner), the fingers never closed. Bring the hand in and plan again from
            # here without that grip: the base has made its shift, so the planner's dry run now applies.
            from roplay.motion.grip_log import grip_key

            self._retreat(plan.stance.arm, (tray.object_id, table) + riding)
            if not _avoid:
                return self.hand_over(skill_id, _avoid=(grip_key(plan.option.name),), _left=_left, _from=_from)
            data.update(grip=plan.option.name, tcp_err_m={k: round(v, 4) for k, v in out.items() if k != "holding"})
            return self._rc("hand_over", "failed", f"Couldn't reach the tray's rim ({out.get('reach', 0) * 1e3:.0f} mm "
                                                   f"off); the tray didn't move.", t0, stage="reach", data=data)
        # release + retreat (the skill's last stages): open, then straight up
        from roplay.embodiment import make_end_effector
        from roplay.motion.cartesian import move_tcp

        make_end_effector(r, self.P.arms[plan.stance.arm].end_effector).open_to(plan.grip_width)
        r.advance(0.5)
        ik = self.gp.iks[plan.stance.arm]
        ik.sync(r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True)))
        p_tcp, q_tcp = ik.fk(frame="world")
        move_tcp(r, ik, p_tcp + np.array([0.0, 0.0, RETREAT_UP]), q_tcp, frame="world", sync_qpos=r.d.qpos,
                 ignore=(tray.object_id, table))
        r.advance(0.5)
        moved = r.d.body(tray.object_id).xpos - p0
        push = np.array(plan.option.waypoints[2].pos) - np.array(plan.option.waypoints[1].pos)
        along = float(np.dot(moved[:2], push[:2] / max(1e-9, np.linalg.norm(push[:2]))))
        data.update(grip=plan.option.name, slid_m=round(along, 3), tcp_err_m={k: round(v, 4) for k, v in out.items()
                                                                               if k != "holding"})
        still_on = set(self._on(tray.object_id))
        data["riders_kept"] = sorted(n for n in riders0 if n in still_on)
        data["riders_lost"] = sorted(n for n in riders0 if n not in still_on)
        if data["riders_lost"]:
            return self._rc("hand_over", "failed", f"The tray moved but {', '.join(data['riders_lost'])} fell off.", t0,
                            stage="slide", data=data)
        full = float(np.linalg.norm(push[:2]))
        if _from is None:
            _from = (p0[:2].copy(), push[:2] / max(1e-9, full), full)
        start, u, want = _from
        total = float(np.dot(r.d.body(tray.object_id).xpos[:2] - start, u))  # all pushes so far
        data["slid_total_m"] = round(total, 3)
        if total < 0.6 * want:
            # a short push (the hand ran out of reach or slipped on the rim): once more for what's left,
            # from where the tray is now -- the planner may step the base in
            if _left is None and want - total > 0.03:
                again = self.hand_over(skill_id, _left=want - total, _from=_from)
                if again.ok:
                    return again
                data["follow_up"] = {"say": again.say, "stage": again.stage,
                                     **{k: v for k, v in again.data.items() if k != "plan_tried"}}
            return self._rc("hand_over", "failed", f"The tray only moved {total * 100:.0f} cm.", t0, stage="push",
                            data=data)
        return self._rc("hand_over", "done", "Tray slid to the customer.", t0, data=data)
