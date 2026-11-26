"""Shared helpers for the AgiBot G2 bring-up tools (run ON the robot's Thor).

    source ~/app/env.sh && python3 <tool>.py ...

Everything here talks to the vendor GDK (`agibot_gdk`, GDK 4.1.5, cp312) directly. No ROS,
no RRC. Facts these helpers rely on are recorded in docs/g2_robot.md.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager

import agibot_gdk as g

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


def gripper_angle_for_width(width_m):
    """Commanded angle (rad) that opens the OmniPicker to width_m, clamped to its range."""
    return min(max(-width_m / GRIPPER_M_PER_RAD, GRIPPER_OPEN), GRIPPER_CLOSED)


def gripper_width_for_angle(angle_rad):
    return -angle_rad * GRIPPER_M_PER_RAD

LIMIT_MARGIN = 0.035  # rad; the controller's reactive "limit zone" raises errors inside it
# Extra caps: the elbow must not straighten; wrist diamond.
ELBOW_J4_MAX = -0.1
WRIST_DIAMOND = 1.92  # |j6| + |j7| per arm


@contextmanager
def gdk():
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise RuntimeError("gdk_init failed")
    try:
        time.sleep(1.5)  # DDS discovery; reads before this return empty
        yield g
    finally:
        # GDK 4.1.5 sometimes aborts inside gdk_release ("corrupted double-linked list")
        # after all work is done; harmless to the robot.
        g.gdk_release()


def joints(robot) -> dict[str, dict]:
    return {s["name"]: s for s in robot.get_joint_states()["states"]}


def positions(robot, names) -> list[float]:
    d = joints(robot)
    return [d[n]["position"] for n in names]


def safe_limits(robot) -> dict[str, tuple[float, float]]:
    lim = {}
    for n, v in robot.get_joint_limits().items():
        lo, hi = v["min"] + LIMIT_MARGIN, v["max"] - LIMIT_MARGIN
        if n.endswith("_joint4") and "_arm_" in n:
            hi = min(hi, ELBOW_J4_MAX)
        lim[n] = (lo, hi)
    return lim


def health(robot) -> list[str]:
    """Empty list = healthy. Anything else is a reason to stop commanding."""
    bad = []
    m = robot.get_motion_control_status()
    if m.error_code != 0:
        bad.append(f"motion_control error {m.error_code} '{m.error_msg}'")
    w = robot.get_whole_body_status()
    for k in ("left_arm_error", "right_arm_error", "waist_error", "lift_error", "neck_error",
              "left_end_error", "right_end_error"):
        if w.get(k, 0):
            bad.append(f"{k}={w[k]}")
    for k in ("left_arm_estop", "right_arm_estop"):
        if w.get(k):
            bad.append(k)
    for n, s in joints(robot).items():
        if s["error_code"]:
            bad.append(f"{n} error_code={s['error_code']}")
    return bad


def check_wrist_diamond(q_arm7: list[float]) -> bool:
    return abs(q_arm7[5]) + abs(q_arm7[6]) <= WRIST_DIAMOND


class Servo:
    """100 Hz joint_servo_control streamer with clamping and a per-tick step cap.

    Starts from the MEASURED position of each joint; never jumps to an assumed pose.
    enable_low_latency stays False (True bypasses the controller's protections).
    """

    def __init__(self, robot, names, max_vel=0.3, rate=100.0):
        self.robot, self.names, self.rate = robot, list(names), rate
        self.max_step = max_vel / rate
        lim = safe_limits(robot)
        self.lim = [lim[n] for n in self.names]
        self.cmd = positions(robot, self.names)
        for n, q, (lo, hi) in zip(self.names, self.cmd, self.lim, strict=False):
            if not lo - 1e-3 <= q <= hi + 1e-3:
                raise RuntimeError(f"{n} starts at {q:+.4f}, outside safe range [{lo:+.4f}, {hi:+.4f}]")
        self.t_next = time.perf_counter()
        self.late = []  # seconds each tick was late

    def send(self, target):
        out = []
        for c, t, (lo, hi) in zip(self.cmd, target, self.lim, strict=False):
            t = min(max(t, lo), hi)
            out.append(c + max(-self.max_step, min(self.max_step, t - c)))
        self.cmd = out
        req = g.JointServoControlReq()
        req.control_period = 1.2 / self.rate
        req.joint_names = self.names
        req.joint_positions = out
        if self.robot.joint_servo_control(req) != 0:
            raise RuntimeError("joint_servo_control returned non-zero")
        self.t_next += 1.0 / self.rate
        now = time.perf_counter()
        self.late.append(max(0.0, now - self.t_next))
        if self.t_next > now:
            time.sleep(self.t_next - now)
        else:
            self.t_next = now  # fell behind; don't try to catch up with a burst


def quat_to_mat(x, y, z, w):
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(p / 100 * len(xs)) - 1)] if xs else float("nan")
