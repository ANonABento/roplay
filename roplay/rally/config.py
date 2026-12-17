"""The `rally:` block of the robot profile, plus the arm limits the rally may use.

The speed cap is the profile's `control.max_joint_vel_rad_s`. Twin runs / tests may pass a higher
`vel_override` to simulate a faster arm (the speed decision is the user's, after a robot test);
nothing here ever writes the profile."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import yaml
from pydantic import BaseModel

from roplay.embodiment.profile import ROBOT_CONFIG_DIR, EmbodimentProfile


class RallyConfig(BaseModel):
    arm: str = "right"
    paddle_out_m: float = 0.12
    paddle_mount_deg: tuple = (0.0, 0.0)  # (tilt, twist) of the paddle in the gripper: tilt about the
    # blade's across axis (handle angled in the fingers, as a person's grip), twist about the handle
    paddle_mount_offset_m: float = 0.0  # run 6: the mount's bend this far past the TCP along the approach axis
    paddle_model: str = "site"  # run 6: "site" = today's massless paddle site (not in the self-body check);
    # "body" = the rigid paddle + adapter (roplay.rally.mount): its boxes in the IK's self-body check, its mass on the twin
    paddle_grip: str = "handle"  # run 7 (twin options): how the fingers hold the paddle (roplay.rally.mount):
    # "handle" = today (the paddle's own handle, or run 6's adapter grip block when tilted / offset);
    # "in_hand" = the paddle's own handle held at the mount's tilt / twist in the fingers (no adapter, offset 0);
    # "sleeve" = a printed sleeve: flat high-friction pad faces + fingertip pockets (a stop); on the straight handle,
    # on run 6's adapter grip block (tilt + offset), or clamped round the handle at the in-hand angle (tilt, offset 0);
    # run 8: grip B (pads on the handle's flat faces) = "in_hand" at twist 90; "tube" = the plain TPU tube as printed
    paddle_blade_box_m: Tuple[float, float, float] = (0.155, 0.155, 0.012)
    paddle_handle_box_m: Tuple[float, float, float] = (0.030, 0.100, 0.024)  # the profile sets it too; run 8's measured
    # handle (26 x 97.5 x 25 mm) is roplay.rally.mount.MEASURED_HANDLE_M, taken by the twin on request (--handle measured)
    table_clearance_m: float = 0.12
    net_clearance_m: float = 0.15
    person_reach_m: float = 1.10  # ASSUMED until robot day (= speed_caps.arm_reach_m)
    max_safe_ball_speed_ms: float = 6.5
    camera_rate_hz: float = 30.0
    pipeline_latency_s: float = 0.05
    post_contact_hold_s: float = 0.30
    serve_timeout_s: float = 10.0
    drift_check_pos_m: float = 0.02
    drift_check_angle_deg: float = 1.0
    drift_check_side_m: float = 0.06  # pp9: slide along the end line (check_held); 2x the ~3 cm still-robot repeat


def load_rally(profile: str | Path = "agibot_g2_omnipicker") -> RallyConfig:
    p = Path(profile)
    if not p.suffix:
        p = ROBOT_CONFIG_DIR / f"{profile}.yaml"
    return RallyConfig.model_validate(yaml.safe_load(p.read_text()).get("rally") or {})


def arm_speed(profile: EmbodimentProfile, vel_override: Optional[float] = None) -> float:
    """The joint speed the rally plans with: the profile's cap, or a twin-only override."""
    return float(vel_override) if vel_override else profile.control.max_joint_vel_rad_s
