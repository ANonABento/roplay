"""Pure G2 numbers and math -- no GDK import, so it loads on the Mac and in tests.

g2common.py (robot-only) re-exports everything here. The hardware-agnostic stack reads the same
facts from configs/robots/agibot_g2_omnipicker.yaml; tests/test_embodiment.py checks they agree.
"""

from __future__ import annotations

import math

ARM_L = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
ARM_R = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
BODY = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
HEAD = [f"idx1{i}_head_joint{i}" for i in range(1, 4)]
GRIPPER = {"left": "idx31_gripper_l_inner_joint1", "right": "idx71_gripper_r_inner_joint1"}
GRIPPER_OPEN, GRIPPER_CLOSED = -0.785, 0.0  # rad; 0.0 squeezes (~22 effort)
# Measured 2026-11-26 (ruler, ~5 mm): opening is linear in angle, 150 mm/rad --
# -0.785/-0.6/-0.4/-0.2/0 rad -> 120/90/60/30/0 mm. The URDF's mimic-joint linkage predicts
# ~85 mm fully open (the spec says 120 mm), so don't derive widths from the URDF.
GRIPPER_M_PER_RAD = 0.150

LIMIT_MARGIN = 0.035  # rad; the controller's reactive "limit zone" raises errors inside it
# Extra caps: the elbow must not straighten; wrist diamond.
ELBOW_J4_MAX = -0.1
WRIST_DIAMOND = 1.92  # |j6| + |j7| per arm


def gripper_angle_for_width(width_m):
    """Commanded angle (rad) that opens the OmniPicker to width_m, clamped to its range."""
    return min(max(-width_m / GRIPPER_M_PER_RAD, GRIPPER_OPEN), GRIPPER_CLOSED)


def gripper_width_for_angle(angle_rad):
    return -angle_rad * GRIPPER_M_PER_RAD


def check_wrist_diamond(q_arm7: list[float]) -> bool:
    return abs(q_arm7[5]) + abs(q_arm7[6]) <= WRIST_DIAMOND


def quat_to_mat(x, y, z, w):
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(p / 100 * len(xs)) - 1)] if xs else float("nan")
