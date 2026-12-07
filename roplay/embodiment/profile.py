"""Embodiment profile: everything robot-specific the stack needs, loaded from configs/robots/*.yaml.

Nothing above the robot layer may hard-code joint names, limits or gripper numbers -- it reads
them from here, so another robot or end effector only needs a new profile (+ a backend).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_CONFIG_DIR = REPO_ROOT / "configs" / "robots"


class UrdfSource(BaseModel):
    on_robot: Optional[str] = None
    public_xacro: Optional[str] = None
    arm_dynamics: Optional[str] = None  # identified arm link inertials (repo path), replace the public ones


class BaseSpec(BaseModel):
    type: Literal["fixed", "mobile"]
    verified: bool = False


class ControlSpec(BaseModel):
    joint_servo_rate_hz: float = Field(gt=0)
    pose_stream_rate_hz: float = Field(gt=0)
    watchdog_gap_s: float = Field(gt=0)
    max_joint_vel_rad_s: float = Field(gt=0)  # the cap; with two caps (roplay.robot.speed_cap) the NEAR one
    limit_margin_rad: float = Field(ge=0)
    # the CLEAR cap: only with a person watch that positively sees nobody within reach + the separation
    # distance (roplay.robot.speed_cap). Unset = max_joint_vel_rad_s: one cap, as before
    max_joint_vel_clear_rad_s: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _clear_not_below_near(self) -> "ControlSpec":
        if self.max_joint_vel_clear_rad_s is not None and self.max_joint_vel_clear_rad_s < self.max_joint_vel_rad_s:
            raise ValueError("control.max_joint_vel_clear_rad_s is below max_joint_vel_rad_s")
        return self

    def clear_cap(self) -> float:
        """Never below the near cap (a twin copy that raises max_joint_vel_rad_s raises both)."""
        return max(self.max_joint_vel_clear_rad_s or 0.0, self.max_joint_vel_rad_s)


class SpeedCapSpec(BaseModel):
    """Stop and separation numbers for the two-cap speed (roplay.robot.speed_cap). Defaults are twin
    assumptions until the robot-day ramp measures them (docs/robot_day_runbook.md)."""

    # what the governor COMMANDS: the envelope's slow-down rate (must stay within what the arm can follow)
    envelope_decel_rad_s2: float = Field(default=5.0, gt=0)
    # what the separation ASSUMES (StopModel, the larger of the two): braking after the lag, and an even decel
    # over the whole stop. From <= 0.35 rad/s data (docs/research/arm_lag_fit.md); robot day re-measures
    stop_brake_rad_s2: float = Field(default=3.6, gt=0)
    stop_even_decel_rad_s2: Optional[float] = Field(default=1.0, gt=0)
    tracking_lag_s: float = Field(default=0.075, ge=0)  # command -> motion at speed
    lever_m_per_rad: float = Field(default=2.14, gt=0)  # worst link-point m/s per joint rad/s (all at the cap)
    measured_stops: List[Tuple[float, float, float]] = Field(default_factory=list)  # (cap, stop m, stop s)
    person_speed_m_s: float = Field(default=1.6, gt=0)
    watch_latency_s: float = Field(default=0.10, ge=0)
    intrusion_m: float = Field(default=0.20, ge=0)  # C. ASSUMED until robot day
    detect_unc_m: float = Field(default=0.10, ge=0)  # Z_d. ASSUMED until robot day
    robot_unc_m: float = Field(default=0.05, ge=0)  # Z_r. ASSUMED until robot day
    arm_reach_m: float = Field(default=1.10, gt=0)  # ASSUMED until robot day
    clear_hold_s: float = Field(default=2.0, ge=0)  # ASSUMED until robot day
    watch_stale_s: float = Field(default=0.2, gt=0)  # ASSUMED until robot day
    near_link_speed_m_s: Optional[float] = Field(default=None, gt=0)  # link-point limit at NEAR (G2 profile: 0.25)


class SumAbsRule(BaseModel):
    joints: List[str]
    max: float = Field(gt=0)


class SafetyRules(BaseModel):
    max_position: Dict[str, float] = Field(default_factory=dict)
    sum_abs_max: List[SumAbsRule] = Field(default_factory=list)


class ArmSpec(BaseModel):
    joints: List[str]
    flange_frame: str
    end_effector: str
    impedance_kp: Optional[List[float]] = None
    impedance_kv: Optional[List[float]] = None


class ParallelGripperSpec(BaseModel):
    """1-DOF two-finger gripper commanded by a scalar; width is linear in the command."""

    type: Literal["parallel_gripper"]
    model: str
    joint: str
    open_command: float
    closed_command: float
    m_per_unit: float  # width_m = m_per_unit * (command - closed_command)
    max_width_m: float = Field(gt=0)
    squeeze_effort: Optional[float] = None

    def width_for_command(self, command: float) -> float:
        return self.m_per_unit * (command - self.closed_command)

    def command_for_width(self, width_m: float) -> float:
        cmd = self.closed_command + width_m / self.m_per_unit
        lo, hi = sorted((self.open_command, self.closed_command))
        return min(max(cmd, lo), hi)


# Union grows when other end effectors (dexterous hands, suction) get adapters.
EndEffectorSpec = Annotated[Union[ParallelGripperSpec], Field(discriminator="type")]


class Mount(BaseModel):
    parent: str
    t: Tuple[float, float, float]
    q: Optional[Tuple[float, float, float, float]] = None  # (x, y, z, w); None = not measured


class CameraSpec(BaseModel):
    size: Tuple[int, int]
    rate_hz: float
    intrinsics: Tuple[float, float, float, float]  # fx, fy, cx, cy
    mount: Mount
    depth_scale_m: Optional[float] = None
    registered_to_color: Optional[bool] = None
    distortion: Optional[Tuple[float, ...]] = None  # OpenCV k1, k2, p1, p2, k3 (None = pinhole)


class LidarSpec(BaseModel):
    model: str
    verified: bool = False  # model, specs and mount checked on the robot
    rate_hz: float
    points_per_scan: int
    h_fov_deg: Tuple[float, float]  # azimuth range in the sensor frame (+x forward, +z up)
    v_fov_deg: Tuple[float, float]  # elevation range
    range_m: Tuple[float, float]  # min, max
    range_sigma_m: float
    mount: Mount


class EmbodimentProfile(BaseModel):
    embodiment_id: str
    robot_model: str
    urdf: UrdfSource = Field(default_factory=UrdfSource)
    base_frame: str
    base: BaseSpec
    control: ControlSpec
    speed_caps: SpeedCapSpec = Field(default_factory=SpeedCapSpec)
    safety_rules: SafetyRules = Field(default_factory=SafetyRules)
    joints: Dict[str, Tuple[float, float]]
    groups: Dict[str, List[str]] = Field(default_factory=dict)
    arms: Dict[str, ArmSpec]
    end_effectors: Dict[str, EndEffectorSpec]
    cameras: Dict[str, CameraSpec] = Field(default_factory=dict)
    lidars: Dict[str, LidarSpec] = Field(default_factory=dict)
    # stance choice: cost per rad of moving each torso joint (unlisted: the chooser's default).
    # Higher = the robot avoids that motion (e.g. side roll looks odd and loads the arm).
    torso_motion_cost: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _references_exist(self) -> "EmbodimentProfile":
        known = set(self.joints)
        for name, arm in self.arms.items():
            missing = [j for j in arm.joints if j not in known]
            if missing:
                raise ValueError(f"arm {name}: unknown joints {missing}")
            if arm.end_effector not in self.end_effectors:
                raise ValueError(f"arm {name}: unknown end effector {arm.end_effector}")
        for j in self.safety_rules.max_position:
            if j not in known:
                raise ValueError(f"safety rule on unknown joint {j}")
        for rule in self.safety_rules.sum_abs_max:
            if any(j not in known for j in rule.joints):
                raise ValueError(f"sum_abs rule on unknown joints {rule.joints}")
        for gname, g in self.groups.items():
            if any(j not in known for j in g):
                raise ValueError(f"group {gname}: unknown joints")
        if any(j not in known for j in self.torso_motion_cost):
            raise ValueError("torso_motion_cost on unknown joints")
        return self

    def safe_range(self, joint: str) -> Tuple[float, float]:
        """Reported limits shrunk by the margin, then capped by per-joint rules."""
        lo, hi = self.joints[joint]
        m = self.control.limit_margin_rad
        lo, hi = lo + m, hi - m
        if joint in self.safety_rules.max_position:
            hi = min(hi, self.safety_rules.max_position[joint])
        return lo, hi


def load_profile(name_or_path: str | Path) -> EmbodimentProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = ROBOT_CONFIG_DIR / f"{name_or_path}.yaml"
    return EmbodimentProfile.model_validate(yaml.safe_load(p.read_text()))
