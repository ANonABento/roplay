"""Tabletop skills for the fixed-base reference arm in simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from roplay.embodiment import make_end_effector
from roplay.embodiment.profile import SuctionGripperSpec
from roplay.robot.interface import Interrupted
from roplay.sim.bench_arm_model import ARM_JOINTS, LINK_M, SHOULDER_Z, TIP_M
from roplay.sim.gate import ClearanceGate
from roplay.skills import load_library
from roplay.skills.adapt import scaled_keypoints, retrieve
from roplay.storage.schemas import PerceivedObject, Receipt

LIFT_M = 0.12
RELEASE_GAP_M = 0.035


def _joints(xyz, profile):
    x, y, tip_z = xyz
    reach = math.hypot(x, y)
    z = tip_z + TIP_M - SHOULDER_Z
    bend_cos = (reach**2 + z**2 - 2 * LINK_M**2) / (2 * LINK_M**2)
    if not -1 <= bend_cos <= 1:
        raise ValueError("target is outside the bench arm's reach")
    elbow = -math.acos(bend_cos)
    shoulder = math.atan2(z, reach) - elbow / 2
    q = (math.atan2(y, x), shoulder, elbow, -math.pi / 2 - shoulder - elbow)
    for joint, value in zip(ARM_JOINTS, q, strict=True):
        lo, hi = profile.safe_range(joint)
        if not lo <= value <= hi:
            raise ValueError(f"target is outside the {joint} joint limits")
    return q


class BenchSuction:
    """Simulation-only seal model: join two touching bodies without moving either one."""

    def __init__(self, robot, spec):
        self.r, self.spec = robot, spec
        self.joint = None

    def acquire(self, obj: PerceivedObject) -> bool:
        m, d = self.r.m, self.r.d
        if min(obj.extents[:2]) / 2 <= self.spec.cup_radius_m:
            return False
        seal, item = m.body("seal_face").id, m.body(obj.object_id).id
        tcp = d.site("tool_tcp").xpos
        if np.linalg.norm(tcp[:2] - d.xpos[item][:2]) + self.spec.cup_radius_m >= min(obj.extents[:2]) / 2:
            return False
        pad = m.geom("seal_geom").id
        touching = any(
            pad in (a, b) and int(m.geom_bodyid[b if a == pad else a]) == item and distance <= 0
            for (a, b), distance in zip(d.contact.geom[:d.ncon], d.contact.dist[:d.ncon], strict=True)
        )
        if not touching:
            return False
        eq = m.equality(f"vacuum_{obj.object_id}").id
        inv, rot = np.empty(4), np.empty(4)
        mujoco.mju_negQuat(inv, d.xquat[seal])
        mujoco.mju_mulQuat(rot, inv, d.xquat[item])
        local = d.xmat[seal].reshape(3, 3).T @ (d.xpos[item] - d.xpos[seal])
        m.eq_data[eq, :11] = np.r_[0, 0, 0, local, rot, 1]
        d.eq_active[eq] = True
        self.joint = eq
        return True

    def release(self):
        if self.joint is not None:
            self.r.d.eq_active[self.joint] = False
            self.joint = None


@dataclass(frozen=True)
class HeldItem:
    item: str
    extents: tuple[float, float, float]


class BenchArmSkills:
    """Execute top approaches on the reference twin using the shared task and skill formats."""

    def __init__(self, robot, library=None):
        self.r = robot
        self.lib = load_library() if library is None else library
        self.at = "table"
        self.activity = ""
        self.held = None
        self.spec = robot.profile.end_effectors["tool"]
        self.suction = isinstance(self.spec, SuctionGripperSpec)
        self.tool = BenchSuction(robot, self.spec) if self.suction else make_end_effector(robot, "tool")
        self._gate = None
        self._lift_origin = None

    def now(self):
        return self.r.now()

    def say(self, text):
        self.r.say(text)
        return Receipt(tool="say", status="done", say=text)

    def act(self, clip):
        return Receipt(tool="act", status="refused", say="This arm has no expression actuator.")

    def go_to(self, place):
        if place == self.at:
            return Receipt(tool="go_to", status="done", say=f"Already at {place}.")
        return Receipt(tool="go_to", status="refused", say="This arm has a fixed base.")

    def look(self, place):
        items = []
        for item in self.r.scene.items:
            x, y, z = self.r.d.body(item.name).xpos
            if self.in_bin(item.name) or (self.held is not None and item.name == self.held.item):
                continue
            dims = item.dims
            ext = (2 * dims[0], 2 * dims[0], dims[1]) if item.shape == "cylinder" else tuple(dims)
            items.append(PerceivedObject(object_id=item.name, label=item.kind, station=self.at, extents=ext,
                                         pose=(x, y, z, item.yaw), shape=item.shape, stamp=self.now(),
                                         source="sim_truth"))
        return Receipt(tool="look", status="done", say=f"{len(items)} items on the table."), items

    def in_bin(self, item):
        b = self.r.venue.bin
        x, y, z = self.r.d.body(item).xpos
        c, s = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        u = c * (x - b.pose.x) + s * (y - b.pose.y)
        v = -s * (x - b.pose.x) + c * (y - b.pose.y)
        return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2 and b.z <= z < b.z + b.size[2]

    def _move(self, q, activity):
        self.activity = activity
        self.r.move_joints(ARM_JOINTS, q, vel=1.1)
        self.r.advance(0.18)

    def _carried_item(self):
        if self.held is None:
            return None
        if self._lift_origin is not None and self.r.d.body(self.held.item).xpos[2] <= self._lift_origin + 0.002:
            return None
        return self.held.item

    def pick(self, obj):
        if self.held is not None:
            return Receipt(tool="pick", status="refused", say="The end effector is occupied.")
        skill = retrieve(self.lib, obj.label)
        if (skill is None or skill.object_abstraction is None
                or skill.object_abstraction.symmetry != "rot_z" or obj.shape != "cylinder"):
            return Receipt(tool="pick", status="refused", stage="plan",
                           say="This reference arm supports upright, round tabletop items.")
        kind = "suction" if self.suction else "pinch"
        grasp = next((g for g in skill.grasps
                      if g.kind == kind and g.approach_obj_frame[2] < -0.99), None)
        if grasp is None:
            return Receipt(tool="pick", status="refused", stage="plan", say="No supported top grasp for that item.")
        pts = scaled_keypoints(skill, obj.extents)
        contacts = [pts[name] for name in grasp.contacts]
        x, y, z, yaw = obj.pose
        offset = np.mean(contacts, axis=0)
        c, s = math.cos(yaw), math.sin(yaw)
        contact = np.array([x + c * offset[0] - s * offset[1], y + s * offset[0] + c * offset[1],
                            z - obj.extents[2] / 2 + offset[2]])
        if self.suction:
            if min(obj.extents[:2]) / 2 <= self.spec.cup_radius_m:
                return Receipt(tool="pick", status="refused", stage="plan", say="The seal would overhang the item.")
            contact[2] -= 0.002  # small compression of the simulated seal
        else:
            width = float(np.linalg.norm(contacts[0][:2] - contacts[1][:2]))
            if width >= self.spec.max_width_m:
                return Receipt(tool="pick", status="refused", stage="plan", say="The item is too wide for this gripper.")
        high = contact + [0, 0, max(LIFT_M, grasp.pre_m)]
        try:
            approach, target = (_joints(p, self.r.profile) for p in (high, contact))
        except ValueError as exc:
            return Receipt(tool="pick", status="refused", stage="plan", say=str(exc))
        gate = ClearanceGate(self.r, item=obj.object_id, stage=lambda: self.activity,
                             held=self._carried_item).attach()
        gate.stop_early = True
        self._gate = gate
        try:
            self._move(approach, f"pick:reach:{obj.object_id}")
            self._move(target, f"pick:grasp:{obj.object_id}")
            self.activity = f"pick:close:{obj.object_id}"
            if self.suction:
                if not self.tool.acquire(obj):
                    return Receipt(tool="pick", status="failed", stage="close", say="The suction cup did not seal.")
            else:
                self.tool.grasp(width)
                if not self.tool.is_holding():
                    return Receipt(tool="pick", status="failed", stage="close", say="The gripper closed empty.")
            self.held = HeldItem(obj.object_id, obj.extents)
            self._lift_origin = z
            self._move(approach, f"pick:lift:{obj.object_id}")
            risen = float(self.r.d.body(obj.object_id).xpos[2]) - z
            if risen < LIFT_M / 2:
                self.tool.release()
                self.held = None
                return Receipt(tool="pick", status="failed", stage="lift", say="The item did not lift with the gripper.")
            return Receipt(tool="pick", status="done", say=f"Holding {obj.object_id}.",
                           data={"skill": skill.skill_id, "grasp": kind, "hold_evidence": {"lift_m": risen}})
        except Interrupted as exc:
            gate.stopped = True
            return Receipt(tool="pick", status="stopped", say=exc.reason)
        finally:
            self.activity = ""
            self._lift_origin = None
            if self.held is None or gate.stopped:
                gate.detach()

    def discard(self, obj):
        held = self.held
        if held is None or held.item != obj.object_id:
            return Receipt(tool="discard", status="refused", say="The item is not held.")
        gate = self._gate
        if gate is None or gate.stopped or self.r.step_watch != gate.on_step:
            return Receipt(tool="discard", status="refused", stage="plan", say="No valid carry from this grasp.")
        b = self.r.venue.bin
        item_z = float(self.r.d.body(obj.object_id).xpos[2])
        offset = float(self.r.d.site("tool_tcp").xpos[2]) - item_z
        release_z = b.z + b.size[2] + held.extents[2] / 2 + offset + RELEASE_GAP_M
        p = np.array([b.pose.x, b.pose.y, release_z])
        try:
            approach = _joints(p + [0, 0, 0.055], self.r.profile)
            release = _joints(p, self.r.profile)
        except ValueError as exc:
            return Receipt(tool="discard", status="refused", stage="plan", say=str(exc))
        try:
            self._move(approach, f"discard:carry:{obj.object_id}")
            self._move(release, f"discard:lower:{obj.object_id}")
            self.activity = f"discard:release:{obj.object_id}"
            self.tool.release()
            self.held = None
            self.r.advance(0.6)
            self._move(approach, f"discard:retreat:{obj.object_id}")
            landed = self.in_bin(obj.object_id)
            return Receipt(tool="discard", status="done" if landed else "failed",
                           stage=None if landed else "check",
                           say=f"{obj.object_id} landed in the bin." if landed else "The item missed the bin.",
                           data={"checked": True, "holding": None, "landing_evidence": "MuJoCo pose"})
        except Interrupted as exc:
            gate.stopped = True
            return Receipt(tool="discard", status="stopped", say=exc.reason)
        finally:
            self.activity = ""
            gate.detach()

    def place(self, obj, where, skill_id):
        return Receipt(tool="place", status="refused", say="This tabletop backend only supports the bin.")

    def hand_over(self, skill_id):
        return Receipt(tool="hand_over", status="refused", say="This tabletop backend has no hand-over skill.")
