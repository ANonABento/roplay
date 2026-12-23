"""Put a robot state into a MuJoCo model of the robot and its scene: the one way the real robot's
planning copy (RealG2's mirror) is kept up to date.

The twin never needs it: its physics moves every joint and finger. The mirror has no physics, so
anything not written here stays wherever it was. The equivalence test (tests/test_a1.py: RealG2
driving the twin as its hardware) checks that the mirror and the twin plan the same moves.
"""

from __future__ import annotations

from typing import Mapping

import mujoco

from roplay.embodiment.profile import EmbodimentProfile, ParallelGripperSpec


def set_robot_state(m: mujoco.MjModel, d: mujoco.MjData, profile: EmbodimentProfile,
                    joints: Mapping[str, float], ee_positions: Mapping[str, float]) -> None:
    """joints: every joint reading by name (unknown names are skipped); ee_positions: each end
    effector's raw position reading (a parallel gripper's driver command units, linkage included)."""
    from roplay.motion.stance import set_gripper

    for n, v in joints.items():
        try:
            d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
        except KeyError:
            continue
    for name, pos in ee_positions.items():
        spec = profile.end_effectors[name]
        if isinstance(spec, ParallelGripperSpec):
            set_gripper(m, d.qpos, profile, name, spec.width_for_command(pos))
    mujoco.mj_kinematics(m, d)
