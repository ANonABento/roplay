"""Shared helpers for the AgiBot G2 bring-up tools (run ON the robot's Thor).

    source ~/app/env.sh && python3 <tool>.py ...

Everything here talks to the vendor GDK (`agibot_gdk`, GDK 4.1.5, cp312) directly. No ROS,
no RRC. Facts these helpers rely on are recorded in docs/g2_robot.md.
"""

from __future__ import annotations

import time
from contextlib import contextmanager

import agibot_gdk as g
import motion_gate
from motion_gate import MotionStopped  # noqa: F401  (re-exported for the tools)

from g2math import (  # noqa: F401  (re-exported for the tools)
    ARM_L, ARM_R, BODY, ELBOW_J4_MAX, GRIPPER, GRIPPER_CLOSED, GRIPPER_M_PER_RAD, GRIPPER_OPEN,
    HEAD, LIMIT_MARGIN, WRIST_DIAMOND, check_wrist_diamond, gripper_angle_for_width,
    gripper_width_for_angle, pct, quat_to_mat,
)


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


class Servo:
    """100 Hz joint_servo_control streamer with clamping and a per-tick step cap.

    Starts from the MEASURED position of each joint; never jumps to an assumed pose.
    enable_low_latency stays False (True bypasses the controller's protections).
    Checks the motion gate every tick: closed = keep sending the last command (hold still);
    PAUSE carries on once re-armed, STOP raises MotionStopped after the hold (motion_gate.py).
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
        self.held = None  # why the gate is holding the joints, or None

    def send(self, target):
        gate = motion_gate.state()
        if gate != self.held:
            print(f"[gate] {'HOLD ' + gate[0] + ': ' + gate[1] if gate else 'open again'}", flush=True)
            self.held = gate
        if gate:
            target = self.cmd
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
        if gate and gate[0] == "stop":
            raise MotionStopped(gate[1])
