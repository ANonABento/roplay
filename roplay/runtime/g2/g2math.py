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
# Joint speed (rad/s, any joint), for the standalone Thor scripts that run without the profile (g2common.Servo):
# NEAR_VEL = the profile's control.max_joint_vel_rad_s (tests/test_embodiment.py checks they agree); HARD_CEILING =
# roplay.embodiment.profile.HARD_CEILING_RAD_S, the one speed nothing can raise (code, never config)
NEAR_VEL = 0.3
HARD_CEILING = 2.0
# The vendor's arm joint limits, joints 1..7 (rad/s, rad/s^2): AgiBot's motion-control model files on the Thor
# (~/app/bin/motion-control/configuration/robot/G2_t2v2_crs/model/{left,right}_arm.yaml velocity / acceleration; = the
# profile's gesture_envelope.joints, tests/test_vendor_envelope.py pins them) and the arm firmware's speed limit
# (~/app/conf/hal/genie_arm_config/J*.xml link_velocity_limit; = speed_caps.arm_firmware_vel_limit_rad_s). The stop
# test's ramp exists to measure stops ABOVE HARD_CEILING (the evidence that lifts it): it may run a joint up to that
# joint's rated speed under the firmware's (RAMP_CEILING the fastest), its swing's acceleration inside the joint's.
VENDOR_ARM_VEL = (3.9, 3.9, 3.6, 3.6, 4.7, 4.7, 4.7)
VENDOR_ARM_ACC = (17.44, 17.44, 17.44, 20.0, 17.44, 17.44, 17.44)
ARM_FIRMWARE_VEL = 7.33
RAMP_CEILING = min(max(VENDOR_ARM_VEL), ARM_FIRMWARE_VEL)
# The rest of the maker's model files (same folder: waist.yaml, head_{yaw,roll,pitch}.yaml; = the profile's
# gesture_envelope torso / head rows, tests/test_vendor_safety.py pins them): rad/s
VENDOR_WAIST_VEL = 1.21
VENDOR_HEAD_VEL = 2.5
# The vendor's contact (external collision) detection (GDK Robot.get/set_collision_detection_config; thresholds in
# MC/wbc_observer/default.yaml): sensitivity 1 low, 2 medium, 3 high (mc_service_pb2 COLLISION_SENSITIVITY_*; the GDK
# docs: "1-3, higher is more sensitive"). Operator-mode gestures run under the vendor's per-joint limits only while it
# reads back ON at least at the sensitivity the vendor's own gestures run with: MEDIUM
# (~/app/conf/task_manager/guangtie/safety_conf.json passive_safety.collision_detection, read 12-12)
CONTACT_SENSITIVITY = {"low": 1, "medium": 2, "high": 3}
VENDOR_CONTACT_SENSITIVITY_MIN = CONTACT_SENSITIVITY["medium"]
VENDOR_CONTACT_CHECKOUT_MS = 10  # safety_conf.json passive_safety.collision_detection.checkout_time_out_ms


def vendor_joint_vel(name: str):
    """The maker's planning speed (rad/s) for joint `name` (an arm joint also under the firmware's), or None for a
    joint its model files do not rate here."""
    for arm in (ARM_L, ARM_R):
        if name in arm:
            return min(VENDOR_ARM_VEL[arm.index(name)], ARM_FIRMWARE_VEL)
    if name in BODY:
        return VENDOR_WAIST_VEL
    if name in HEAD:
        return VENDOR_HEAD_VEL
    return None


def contact_detection_ok(enabled, sensitivity, need: int = VENDOR_CONTACT_SENSITIVITY_MIN):
    """Why the vendor's contact detection as read back does not allow the vendor's limits (None: it does): it must
    be on, at `need` or more sensitive."""
    if not enabled:
        return "the vendor's contact detection is OFF"
    try:
        s = int(sensitivity)
    except (TypeError, ValueError):
        return f"the vendor's contact detection reads an unknown sensitivity {sensitivity!r}"
    if s < int(need):
        names = {v: k for k, v in CONTACT_SENSITIVITY.items()}
        return (f"the vendor's contact detection is on at {names.get(s, s)} ({s}), less sensitive than "
                f"{names.get(int(need), need)} ({need})")
    return None


def ramp_joint_cap(k: int) -> float:
    """The fastest the stop test's ramp may run arm joint k (1..7): its rated speed, under the firmware's."""
    return min(VENDOR_ARM_VEL[k - 1], ARM_FIRMWARE_VEL)


def swing_amp_for(peak: float, acc: float) -> float:
    """The smallest amplitude (rad) of a sine swing peaking at `peak` rad/s whose acceleration (peak^2 / amplitude)
    stays at `acc` rad/s^2."""
    return float(peak) ** 2 / float(acc)
# The head's vendor command (move_head_joint) takes its speed as about a mean, not a peak: measured 12-10 (a 0.3 rad
# yaw, positions every 10 ms in a parallel thread) commanded 0.30 -> peak 0.75 rad/s, 0.15 -> 0.39. Head commands go
# out at peak / HEAD_PEAK_RATIO so the real peak stays at the cap (= the profile's head_motion.command_peak_ratio;
# tests/test_embodiment.py checks they agree). Safety review 12-10, D3.
HEAD_PEAK_RATIO = 2.6


def head_command_vel(peak: float) -> float:
    """The speed to send move_head_joint for a real peak of `peak` rad/s."""
    return float(peak) / HEAD_PEAK_RATIO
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


# ---- base: resume a cancelled relative move (base_move.py) -------------------------------------
def yaw_of(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def base_pose_in_odom(t_odom_in_base, q_odom_in_base):
    """TF gives the odom frame's pose in base_link; return base_link's (x, y, yaw) in odom."""
    yaw = yaw_of(*q_odom_in_base)
    c, s = math.cos(yaw), math.sin(yaw)
    tx, ty = t_odom_in_base[0], t_odom_in_base[1]
    return -(c * tx + s * ty), -(-s * tx + c * ty), -yaw


def goal_in_odom(pose, dx, dy):
    """A relative move (dx, dy) in base_link from pose -> its target point in odom."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return x + c * dx - s * dy, y + s * dx + c * dy


def remaining_move(goal, pose, max_len=None):
    """What is left of the move to goal, as a relative move from pose (base_link frame).
    Clamped to max_len (the original move's length): a resume never goes further than asked."""
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    wx, wy = goal[0] - x, goal[1] - y
    dx, dy = c * wx + s * wy, -s * wx + c * wy
    n = math.hypot(dx, dy)
    if max_len is not None and n > max_len > 0:
        dx, dy = dx * max_len / n, dy * max_len / n
    return dx, dy


ARM_SPEED_WINDOW_S = 0.045  # s: the joint readings a stop's measured arm speed is fitted over (12-08)


def joint_vel_fit(samples, t_at, window_s=ARM_SPEED_WINDOW_S):
    """Each joint's measured velocity (rad/s, signed) at `t_at` from joint readings `samples` =
    [(t, [q per joint]), ...]: a least-squares line per joint over the readings within `window_s` before `t_at`
    (inclusive), i.e. a short finite difference that a single late reading can't swing. A reading identical to the
    one before is a stale joint state (the HAL hadn't updated) and is dropped. None with fewer than 2 readings.
    scripts/speed_ramp_check.py starts its stop rollout from it (offline)."""
    pts = sorted((t, list(q)) for t, q in samples if t_at - window_s - 1e-9 <= t <= t_at + 1e-9)
    pts = [p for k, p in enumerate(pts) if k == 0 or p[1] != pts[k - 1][1]]
    if len(pts) < 2:
        return None
    ts = [t for t, _ in pts]
    tm = sum(ts) / len(ts)
    stt = sum((t - tm) ** 2 for t in ts)
    if stt <= 0.0:
        return None
    out = []
    for j in range(len(pts[0][1])):
        qs = [q[j] for _, q in pts]
        qm = sum(qs) / len(qs)
        out.append(sum((t - tm) * (q - qm) for t, q in zip(ts, qs)) / stt)
    return out


def arm_speed_fit(samples, t_at, window_s=ARM_SPEED_WINDOW_S):
    """The arm's measured speed (rad/s, the fastest joint) at `t_at`: joint_vel_fit's largest magnitude (None
    with fewer than 2 fresh readings). Used for stop_test.py's `arm_speed` (live) and scripts/speed_ramp_check.py
    --from-trace (offline backfill)."""
    v = joint_vel_fit(samples, t_at, window_s)
    return None if v is None else max([0.0] + [abs(x) for x in v])
