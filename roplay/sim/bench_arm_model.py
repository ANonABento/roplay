"""Small fixed-base revolute arm for portability tests. No vendor assets or hardware driver."""

from __future__ import annotations

import mujoco
import numpy as np

from roplay.embodiment.profile import SuctionGripperSpec
from roplay.sim.embodiment import CollisionGeometry

ARM_JOINTS = ("swivel", "shoulder", "elbow", "wrist")
SHOULDER_Z = 1.07
LINK_M = 0.50
TIP_M = 0.108
HOME = (0.0, 1.40, -1.95, -1.02)

_MODEL = """
<mujoco model="bench_arm">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint damping="5" armature=".08"/>
    <geom contype="2" conaffinity="5" friction="1.5 0.01 0.001"/>
  </default>
  <worldbody>
    <body name="pedestal">
      <geom type="box" size=".10 .10 .42" pos="0 0 .43"/>
      <body name="turret" pos="0 0 {SHOULDER_Z}">
        <joint name="swivel" axis="0 0 1" range="-2.8 2.8"/>
        <geom type="sphere" size=".05"/>
        <body name="upper_beam">
          <joint name="shoulder" axis="0 -1 0" range="-2.3 2.3"/>
          <geom type="capsule" size=".027" fromto="0 0 0 {LINK_M} 0 0"/>
          <body name="lower_beam" pos="{LINK_M} 0 0">
            <joint name="elbow" axis="0 -1 0" range="-2.65 2.65"/>
            <geom type="capsule" size=".022" fromto="0 0 0 {LINK_M} 0 0"/>
            <body name="tool_mount" pos="{LINK_M} 0 0">
              <joint name="wrist" axis="0 -1 0" range="-2.8 2.8"/>
              {tool_geometry}
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="swivel" joint="swivel" kp="1500" kv="65"/>
    <position name="shoulder" joint="shoulder" kp="2500" kv="100"/>
    <position name="elbow" joint="elbow" kp="1500" kv="65"/>
    <position name="wrist" joint="wrist" kp="600" kv="35"/>
    {tool_actuator}
  </actuator>
  {tool_equality}
</mujoco>
"""


_PARALLEL_TOOL = """
              <geom type="box" size=".026 .058 .021" pos=".027 0 0"/>
              <site name="tool_tcp" pos="{TIP_M} 0 0"/>
              <body name="driven_pad" pos=".09 .055 0">
                <joint name="jaw_drive" type="slide" axis="0 -1 0" range="0 .05"/>
                <geom name="driven_face" type="box" size=".026 .005 .014"/>
              </body>
              <body name="passive_pad" pos=".09 -.055 0">
                <joint name="jaw_follower" type="slide" axis="0 1 0" range="0 .05"/>
                <geom name="passive_face" type="box" size=".026 .005 .014"/>
              </body>
"""

_SUCTION_TOOL = """
<geom type="box" size=".029 .020 .020" pos=".032 0 0"/>
<body name="seal_face" pos=".101 0 0">
  <geom name="seal_geom" type="cylinder" size="{radius} .007" quat=".7071067812 0 .7071067812 0"/>
</body>
<site name="tool_tcp" pos="{TIP_M} 0 0"/>
"""


def load_twin(profile) -> mujoco.MjSpec:
    tool = profile.end_effectors["tool"]
    if isinstance(tool, SuctionGripperSpec):
        geom = _SUCTION_TOOL.format(radius=tool.cup_radius_m, TIP_M=TIP_M)
        actuator = equality = ""
    else:
        geom = _PARALLEL_TOOL.format(TIP_M=TIP_M)
        actuator = '<position name="jaw_drive" joint="jaw_drive" kp="1800" kv="15" forcerange="-24 24"/>'
        equality = '<equality><joint joint1="jaw_follower" joint2="jaw_drive"/></equality>'
    return mujoco.MjSpec.from_string(_MODEL.format(SHOULDER_Z=SHOULDER_Z, LINK_M=LINK_M,
                                                  tool_geometry=geom, tool_actuator=actuator, tool_equality=equality))


def add_grip_pairs(spec, items):
    if spec.body("seal_face") is None:
        return 0
    for name in items:
        weld = spec.add_equality()
        weld.name, weld.name1, weld.name2 = f"vacuum_{name}", "seal_face", name
        weld.type, weld.objtype, weld.active = mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY, False
    return 0


def initial_controls(model, profile, scene, overrides=None):
    if any(abs(x) > 1e-9 for x in (scene.robot_start.x, scene.robot_start.y, scene.robot_start.yaw)):
        raise ValueError("fixed bench arm scenes must use the pedestal frame as their origin")
    pose = dict(zip(ARM_JOINTS, HOME, strict=True))
    pose.update(overrides or {})
    ctrl = np.zeros(model.nu)
    for joint in ARM_JOINTS:
        ctrl[model.actuator(joint).id] = pose[joint]
    return ctrl


def collision_geometry(model, base_frame):
    roles = {"pedestal": "trunk", "turret": "shoulder", "upper_beam": "shoulder", "lower_beam": "right",
             "tool_mount": "right"}
    pads = frozenset(name for name in ("driven_pad", "passive_pad", "seal_face")
                     if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0)
    roles.update(dict.fromkeys(pads, "right"))
    geometry = CollisionGeometry(roles, pads | {"tool_mount"}, pads, frozenset(roles) - {"pedestal"})
    geometry.validate(model, base_frame)
    return geometry
