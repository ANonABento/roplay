"""The tools' backend in the twin: go_to / look / pick (place, discard, hand_over next) on a
SimRobot, each returning a receipt.

Perception here is the twin's truth (`look` reads item poses from the scene) behind the same
PerceivedObject contract the camera pipeline fills in Phase 4. Everything else is the real
stack: navigation + LiDAR docking, the skill library, the grab planner, the staged grab.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.robot.interface import PathBlocked
from roplay.skills import load_library
from roplay.skills.adapt import retrieve
from roplay.storage.schemas import PerceivedObject, Receipt

SHAPES = {"cylinder": "cylinder", "box": "box", "tray": "box"}
CARRY_XY = (0.36, 0.20)  # m, base_link: where the carrying hand waits while driving (inside the 0.40 m footprint)
CARRY_MIN_Z = 1.05  # m (map z) for the TCP: a carried item's bottom clears cups standing on the 0.76-0.80 m tables
SQUARE_TOL = 0.02  # rad: re-square the base to the table before leaving if it's turned more than this


@dataclass
class Held:
    item: str
    arm: str
    bottom_from_tcp: np.ndarray  # world vector: TCP -> object's bottom centre, as gripped
    quat: Tuple[float, float, float, float]  # gripper rotation (wxyz, world) it was gripped with
    width: float  # across the item where the fingers hold it


class SimSkills:
    def __init__(self, robot, library=None):
        from roplay.motion.stance import GrabPlanner

        self.r = robot
        self.P = robot.profile
        self.lib = library or load_library()
        self.gp = GrabPlanner(self.P, robot.m)
        self.at: Optional[str] = None
        self.held: Optional[Held] = None

    def now(self) -> float:
        return self.r.now()

    def _rc(self, tool, status, say, t0, **kw) -> Receipt:
        return Receipt(tool=tool, status=status, say=say, t_start=t0, t_end=self.r.now(), **kw)

    # --- go_to / look ---------------------------------------------------------------
    def _carry(self) -> float:
        """Get the held item ready to drive, without moving the base yet: straighten the torso
        with both hands kept still in the room, raise the holding hand straight up until the
        item clears anything on the table, then bring it in close (same rotation it gripped
        with) so hand + item stay inside the footprint. Returns the worst TCP error."""
        from roplay.motion.cartesian import move_tcp
        from roplay.motion.grab import lean_holding_hands

        r, h = self.r, self.held
        lean_holding_hands(r, self.gp.iks, r._upright_torso(), sync_qpos=r.d.qpos)
        ik = self.gp.iks[h.arm]
        ik.sync(r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True)))
        p_now = ik.fk(frame="world")[0]
        q = np.asarray(h.quat)
        up = np.array([p_now[0], p_now[1], max(p_now[2], CARRY_MIN_Z)])
        e1 = move_tcp(r, ik, up, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,))
        x, y, yaw = r.base_pose()
        side = 1.0 if h.arm.startswith("l") else -1.0
        bx, by = CARRY_XY[0], side * CARRY_XY[1]
        c, s_ = math.cos(yaw), math.sin(yaw)
        target = np.array([x + c * bx - s_ * by, y + s_ * bx + c * by, up[2]])
        e2 = move_tcp(r, ik, target, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,))
        return max(e1, e2)

    def _square_up(self) -> None:
        """Turn the base back to the station's heading (a pick's stance may have turned it), so
        backing away from the table goes straight out and doesn't sweep the furniture beside it."""
        if self.at is None or self.r.venue.stations[self.at].table is None:
            return
        d = (self.r.venue.stations[self.at].stand.yaw - self.r.base_pose()[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > SQUARE_TOL:
            self.r.shift_base(0.0, 0.0, d)

    def go_to(self, place: str) -> Receipt:
        t0 = self.r.now()
        data = {}
        try:
            if self.held:
                data["carry_err_m"] = round(self._carry(), 4)
            self._square_up()
            self.r.go_to_station(place, keep=self.held.arm if self.held else None)
        except PathBlocked as e:
            return self._rc("go_to", "stopped", f"Stopped on the way to {place}: {e}", t0, stage="drive", data=data)
        self.at = place
        dock = self.r.entries("dock")[-1].data if self.r.entries("dock") and self.r.venue.stations[place].table else {}
        note = "" if dock.get("ok", True) else " (couldn't see the table edge, parked by navigation)"
        data["dock"] = dock
        return self._rc("go_to", "done", f"Docked at {place}{note}.", t0, data=data)

    def _yaw(self, body: str) -> float:
        R = self.r.d.body(body).xmat.reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def perceive(self, place: str) -> List[PerceivedObject]:
        """The twin's truth for what's on `place`'s table (not what's in the hand)."""
        from roplay.sim.scene import item_extents

        out = []
        for it in self.r.scene.items:
            if it.station != place or (self.held and it.name == self.held.item):
                continue
            if not (it.graspable or it.kind == "tray"):
                continue
            p = self.r.d.body(it.name).xpos
            out.append(PerceivedObject(object_id=it.name, label=it.kind.replace("_", " "), station=place,
                                       pose=(float(p[0]), float(p[1]), float(p[2]), self._yaw(it.name)),
                                       extents=tuple(item_extents(it)), shape=SHAPES.get(it.shape, "unknown"),
                                       stamp=self.r.now(), source="sim_truth"))
        return out

    def look(self, place: str) -> Tuple[Receipt, List[PerceivedObject]]:
        t0 = self.r.now()
        if self.at != place:
            return self._rc("look", "failed", f"Can't see {place} from here: go_to {place} first.", t0), []
        objs = [o for o in self.perceive(place) if o.label != "tray"]
        say = f"Seen at {place}: {', '.join(o.object_id for o in objs)}." if objs else f"Nothing to pick at {place}."
        return self._rc("look", "done", say, t0), objs

    # --- pick ------------------------------------------------------------------------
    def _arm_q(self) -> Dict[str, float]:
        return {j: v for a in self.P.arms for j, v in zip(self.P.arms[a].joints,
                                                          self.r.joint_positions(self.P.arms[a].joints), strict=True)}

    def pick(self, obj: PerceivedObject) -> Receipt:
        from roplay.embodiment import make_end_effector
        from roplay.motion.grab import grab

        t0, r = self.r.now(), self.r
        skill = retrieve(self.lib, obj.label)
        if skill is None:
            return self._rc("pick", "failed", f"No skill for picking a {obj.label}.", t0, stage="plan")
        bp = r.base_pose()
        yaw = None if obj.shape == "cylinder" else obj.pose[3]
        plan = self.gp.plan(r.d.qpos.copy(), obj.object_id, np.array(obj.pose[:3]), 0.0, 0.0, yaw, bp, r.venue,
                            arm_q=self._arm_q(), skill=skill, extents=obj.extents)
        data = {"skill": skill.skill_id, "plan_tried": plan.tried}
        if not plan.ok:
            why = plan.notes[-1] if plan.notes else "no grip found"
            return self._rc("pick", "failed", f"Can't reach {obj.object_id} cleanly ({why}). Nothing moved.", t0,
                            stage="plan", data=data)
        opt, chk = plan.option, plan.check
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        out = grab(r, self.gp.iks, plan.stance, opt, chk, bp, base_z, opt.width, item=(obj.object_id,),
                   gripper_open_m=plan.grip_width, sync=lambda: r.d.qpos)
        tool = make_end_effector(r, self.P.arms[plan.stance.arm].end_effector)
        gap = tool.width()
        data.update(grip=opt.name, arm=plan.stance.arm, gap_m=round(gap, 4), item_width_m=round(opt.width, 4),
                    tcp_err_m={k: round(v, 4) for k, v in out.items() if k != "holding"})
        # receipt checks from the skill's stages (the gate will stop mid-way on these later)
        exp = next((s.expect for s in skill.stages if s.name == "close"), None)
        lo, hi = exp.gap_vs_contacts_m if exp and exp.gap_vs_contacts_m else (-0.02, 0.01)
        if not out["holding"] or gap < 0.005:  # holding = fingers stalled on it (grab's own gripper)
            tool.release()
            stage = "close" if gap < 0.005 else "lift"
            what = f"gripper shut empty ({gap * 1e3:.0f} mm)" if stage == "close" else "it slipped out"
            return self._rc("pick", "failed", f"Missed {obj.object_id} at {stage}: {what}. Gripper open, arm above the table.",
                            t0, stage=stage, data=data)
        if not lo <= gap - opt.width <= hi:
            data["gap_off_m"] = round(gap - opt.width, 4)
            say = (f"Holding {obj.object_id}, but the grip is {abs(gap - opt.width) * 1e3:.0f} mm "
                   f"{'tighter' if gap < opt.width else 'looser'} than expected.")
        else:
            say = f"Holding {obj.object_id}."
        from roplay.motion.stance import world_waypoints

        g_world = world_waypoints([opt.waypoints[1]], bp, base_z)[0][0]
        bottom = np.array(obj.pose[:3]) - np.array([0.0, 0.0, obj.extents[2] / 2])
        self.held = Held(obj.object_id, plan.stance.arm, bottom - g_world, tuple(chk.quat), opt.width)
        return self._rc("pick", "done", say, t0, data=data)

    # --- character -------------------------------------------------------------------
    def say(self, text: str) -> Receipt:
        t0 = self.r.now()
        self.r.say(text)
        return self._rc("say", "done", "Said it.", t0)

    def act(self, clip: str) -> Receipt:
        t0 = self.r.now()
        self.r._record("act", clip=clip)
        return self._rc("act", "done", f"Played {clip}.", t0)

    # --- next: place / discard / hand_over ---------------------------------------------
    def place(self, obj, where, skill_id) -> Receipt:
        return self._rc("place", "refused", "place isn't built in the twin yet.", self.r.now())

    def discard(self, obj) -> Receipt:
        return self._rc("discard", "refused", "discard isn't built in the twin yet.", self.r.now())

    def hand_over(self, skill_id) -> Receipt:
        return self._rc("hand_over", "refused", "hand_over isn't built in the twin yet.", self.r.now())
