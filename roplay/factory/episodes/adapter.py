"""The G2 action adapter: our joint targets + gripper commands <-> the 21-d G2 vector AgiBot World uses.

The vector (`scripts/learn/abw_to_lerobot.py`, docs/research/learned_models.md section 3), one layout for
`observation.state` (measured) and `action` (commanded), so teacher episodes and AgiBot World shards mix:

    0..6    left_arm_j1..7    idx21_arm_l_joint1..7   rad
    7..13   right_arm_j1..7   idx61_arm_r_joint1..7   rad
    14, 15  left_gripper, right_gripper               0 open .. 1 closed
    16..20  waist_0..4        idx01_body_joint1..5    rad

Gripper: our OmniPicker command (and the driver joint's reading) runs open_command (-0.785) .. closed_command
(0.0); the vector's 0..1 is `(cmd - open) / (closed - open)`, clipped. AgiBot World's raw 0 .. -0.91 is
rescaled to the same 0..1 by its converter, so both sources read "1 = closed".

UNVERIFIED (learned_models.md: "G2 joint order and gripper mapping verified on the robot" is still open):
that AgiBot World's waist_0..4 are our idx01..05 in the same order and sign, and that its arm joint
signs match the vendor URDF ours come from. Positional mapping only; check on a robot day.

    from roplay.factory.episodes.adapter import G2Adapter
    ad = G2Adapter(robot.profile)
    v = ad.to_vector(joints={...}, grippers={"left_tool": -0.785, "right_tool": 0.0})   # (21,)
    joints, ee = ad.from_vector(v)                         # {joint: rad}, {"left_tool": [cmd], ...}
    chunk = ad.to_chunk(model_output)                      # (K, 21) -> roplay.skills.manifest.ActionChunk
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from roplay.embodiment.profile import EmbodimentProfile, ParallelGripperSpec
from roplay.skills.manifest import ActionChunk

# the AgiBot World converter's names, in order (scripts/learn/abw_to_lerobot.py)
G2_NAMES: Tuple[str, ...] = tuple([f"{s}_arm_j{i}" for s in ("left", "right") for i in range(1, 8)]
                                  + ["left_gripper", "right_gripper"] + [f"waist_{i}" for i in range(5)])
DIM = len(G2_NAMES)  # 21
ARM_SLICE, GRIP_SLICE, WAIST_SLICE = slice(0, 14), slice(14, 16), slice(16, 21)
GRIPPERS = ("left_tool", "right_tool")  # profile.end_effectors keys, vector order


class G2Adapter:
    def __init__(self, profile: EmbodimentProfile):
        P = profile
        self.profile = P
        self.arm_joints: List[str] = list(P.arms["left"].joints) + list(P.arms["right"].joints)
        self.waist_joints: List[str] = list(P.groups["body"])
        if len(self.arm_joints) != 14 or len(self.waist_joints) != 5:
            raise ValueError(f"{P.embodiment_id}: not a G2 layout (arms {len(self.arm_joints)}, waist "
                             f"{len(self.waist_joints)})")
        self.joints: List[str] = self.arm_joints + self.waist_joints  # the 19 joints the vector commands
        self.grippers: Dict[str, ParallelGripperSpec] = {}
        for g in GRIPPERS:
            s = P.end_effectors.get(g)
            if not isinstance(s, ParallelGripperSpec):
                raise ValueError(f"{P.embodiment_id}: {g} is not a parallel gripper")
            self.grippers[g] = s

    # --- gripper ---
    def grip_unit(self, name: str, cmd: float) -> float:
        """Our command (or driver joint reading) -> 0 open .. 1 closed."""
        s = self.grippers[name]
        return float(np.clip((cmd - s.open_command) / (s.closed_command - s.open_command), 0.0, 1.0))

    def grip_command(self, name: str, unit: float) -> float:
        """0 open .. 1 closed -> our command (clipped into the gripper's range)."""
        s = self.grippers[name]
        u = float(np.clip(unit, 0.0, 1.0))
        return s.open_command + u * (s.closed_command - s.open_command)

    # --- vectors ---
    def to_vector(self, joints: Mapping[str, float], grippers: Mapping[str, float]) -> np.ndarray:
        """joints: every one of the 19 (arms, waist) in rad; grippers: {left_tool, right_tool} -> our command."""
        v = np.empty(DIM, np.float32)
        v[ARM_SLICE] = [joints[n] for n in self.arm_joints]
        v[GRIP_SLICE] = [self.grip_unit(g, grippers[g]) for g in GRIPPERS]
        v[WAIST_SLICE] = [joints[n] for n in self.waist_joints]
        return v

    def from_vector(self, v: Sequence[float]) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
        """(21,) -> ({joint: rad} for the 19 joints, {gripper: [our command]})."""
        v = np.asarray(v, np.float64).reshape(DIM)
        joints = dict(zip(self.arm_joints, map(float, v[ARM_SLICE]), strict=True))
        joints.update(zip(self.waist_joints, map(float, v[WAIST_SLICE]), strict=True))
        ee = {g: [self.grip_command(g, float(u))] for g, u in zip(GRIPPERS, v[GRIP_SLICE], strict=True)}
        return joints, ee

    def read_state(self, robot) -> np.ndarray:
        """The measured 21-d state of a Robot (joint readings; gripper driver joint readings)."""
        j = dict(zip(self.joints, robot.joint_positions(self.joints), strict=True))
        g = {n: float(robot.end_effector_state(n).position[0]) for n in GRIPPERS}
        return self.to_vector(j, g)

    def to_chunk(self, q: np.ndarray, last_grip: Optional[Mapping[str, float]] = None, eps: float = 1e-3,
                 **kw) -> ActionChunk:
        """A model's (K, 21) output -> an ActionChunk for roplay.skills.registry.run_policy (joint targets for the
        19 joints; a gripper command only on the steps where it changes by more than `eps` (0..1) from the one
        before, else None = leave it). last_grip: the 0..1 grip in force before the chunk (None: send step 0)."""
        q = np.asarray(q, np.float64).reshape(-1, DIM)
        prev = dict(last_grip) if last_grip is not None else {}
        ee: Dict[str, List[Optional[List[float]]]] = {g: [] for g in GRIPPERS}
        rows = []
        for v in q:
            j, cmd = self.from_vector(v)
            rows.append([j[n] for n in self.joints])
            for g, u in zip(GRIPPERS, v[GRIP_SLICE], strict=True):
                if g in prev and abs(float(u) - prev[g]) <= eps:
                    ee[g].append(None)
                else:
                    ee[g].append(cmd[g])
                    prev[g] = float(u)
        return ActionChunk(joints=list(self.joints), q=np.asarray(rows).reshape(len(rows), len(self.joints)),
                           ee=ee, **kw)

    def from_chunk(self, chunk: ActionChunk, grip_now: Mapping[str, float],
                   joints_now: Mapping[str, float]) -> np.ndarray:
        """An ActionChunk -> (K, 21): joints the chunk leaves out keep `joints_now`; a None gripper step keeps the
        last command (starting from `grip_now`, our command units)."""
        q = np.asarray(chunk.q, np.float64).reshape(-1, len(chunk.joints))
        cur_j, cur_g = dict(joints_now), dict(grip_now)
        out = np.empty((len(q), DIM), np.float32)
        for k, row in enumerate(q):
            cur_j.update(zip(chunk.joints, map(float, row), strict=True))
            for g in GRIPPERS:
                cmds = chunk.ee.get(g, ())
                if k < len(cmds) and cmds[k] is not None:
                    cur_g[g] = float(cmds[k][0])
            out[k] = self.to_vector(cur_j, cur_g)
        return out
