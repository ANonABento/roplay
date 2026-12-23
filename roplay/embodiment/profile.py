"""Embodiment profile: everything robot-specific the stack needs, loaded from configs/robots/*.yaml.

Nothing above the robot layer may hard-code joint names, limits or gripper numbers -- it reads
them from here, so another robot or end effector only needs a new profile (+ a backend).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
ROBOT_CONFIG_DIR = REPO_ROOT / "configs" / "robots"
# The one joint speed no profile, env or flag can raise (rad/s, any joint): code, never config. It is the code's copy
# of the recorded evidence, `evidence_ceiling` of the robot's profile (the fastest passing stop test there: the 12-08
# stop tests to 2.0, stops <= 168 ms), and tests pin the two equal (tests/test_vendor_envelope.py): recording a faster
# passing stop test fails them until this line and g2math.HARD_CEILING (the Thor's Servo) are raised to it in the same
# change, and nothing raises it without one. g2common.Servo.HARD_CEILING is the same number on the Thor
# (tests/test_dynamic_speed.py checks they agree)
HARD_CEILING_RAD_S = 2.0
SPEED_CLASSES = ("transit", "approach", "contact")
TWIN_MARKER = "control.twin_vel_override"  # see ControlSpec.twin_vel_override; refused in any profile on disk
# The vendor gesture envelope's parts (`gesture_envelope`): the arms' joints, and these profile groups
ENVELOPE_ARM = "arm"
ENVELOPE_GROUPS = {"torso": "body", "head": "head"}
ENVELOPE_PARTS = (ENVELOPE_ARM, *ENVELOPE_GROUPS)


def evidence_ceiling(profile) -> float:
    """The joint speed (rad/s) the profile's recorded evidence allows: the fastest cap among its measured stop tests
    that passed (speed_caps.measured_stops whose stop took at most speed_caps.stop_pass_s), never above the vendor
    gesture envelope's fastest part (`gesture_envelope`: the speeds the maker's own motions reach) nor the arm
    firmware's limit (speed_caps.arm_firmware_vel_limit_rad_s). No passing stop test recorded: the NEAR cap (nothing
    faster is shown to stop)."""
    sc = profile.speed_caps
    passed = [float(cap) for cap, _m, s in sc.measured_stops if float(s) <= float(sc.stop_pass_s)]
    out = max(passed, default=float(profile.control.max_joint_vel_rad_s))
    env = getattr(profile, "gesture_envelope", None)
    if env is not None:
        out = min(out, env.top_vel())
    if sc.arm_firmware_vel_limit_rad_s:
        out = min(out, float(sc.arm_firmware_vel_limit_rad_s))
    return out


def vendor_joint_limits(profile) -> Dict[str, "EnvelopePart"]:
    """{joint: its vendor limits} (user 12-12: "the vendor's numbers are way more valid than ours"): each joint of the
    profile's gesture_envelope at the maker's own planning speed and acceleration (its motion-control model files),
    an arm joint's speed also under the arm firmware's (speed_caps.arm_firmware_vel_limit_rad_s). What operator-mode
    gestures run under when the vendor's contact detection is on (roplay.runtime.g2.gesture_player, `vendor_use`):
    no HARD_CEILING_RAD_S, no operator joint cap, no link-point limit. Empty: the profile has no envelope."""
    env = getattr(profile, "gesture_envelope", None)
    if env is None:
        return {}
    fw = profile.speed_caps.arm_firmware_vel_limit_rad_s
    out = {}
    for j, lim in env.joints.items():
        v = float(lim.vel_rad_s)
        if fw and profile.envelope_part(j) == ENVELOPE_ARM:
            v = min(v, float(fw))
        out[j] = EnvelopePart(vel_rad_s=v, accel_rad_s2=float(lim.accel_rad_s2))
    return out


def speed_ceiling(profile) -> float:
    """The joint speed ceiling (rad/s) the shared checks (roplay.robot.safety / speed_cap / speed_policy) apply to
    `profile`: HARD_CEILING_RAD_S, lower when the profile's own evidence is (`evidence_ceiling`), or -- only on a
    twin's in-memory copy carrying control.twin_vel_override (never a profile file: load_profile refuses it) -- that
    simulated arm's speed, if higher. The real robot never asks this: RealG2 refuses a marked profile and clips at the
    bare HARD_CEILING_RAD_S, and the Thor Servo (roplay/runtime/g2/g2common.py) keeps its own code constant."""
    base = min(HARD_CEILING_RAD_S, evidence_ceiling(profile))
    tv = getattr(getattr(profile, "control", None), "twin_vel_override", None)
    return max(base, float(tv)) if tv else base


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
    # the NEAR cap (a person is, or may be, within reach: every robot unless a person watch or the operator-only
    # flag says otherwise; roplay.robot.speed_cap / speed_policy). Never above HARD_CEILING_RAD_S
    max_joint_vel_rad_s: float = Field(gt=0, le=HARD_CEILING_RAD_S)
    limit_margin_rad: float = Field(ge=0)
    # the CLEAR cap: only with a person watch that positively sees nobody within reach + the separation
    # distance (roplay.robot.speed_cap). Unset = the fastest speed class (`speed_classes`, the transit one), or
    # max_joint_vel_rad_s for a profile without classes. Never above HARD_CEILING_RAD_S
    max_joint_vel_clear_rad_s: Optional[float] = Field(default=None, gt=0, le=HARD_CEILING_RAD_S)
    # TWIN ONLY: a simulated arm faster than HARD_CEILING_RAD_S (ping pong what-ifs, roplay.rally.twin.RallyTwin). Set
    # only on an in-memory copy (model_copy, which skips validation); any validated source -- a profile file, a dict
    # -- carrying it is refused (below, and load_profile). speed_ceiling() reads it; the real robot never does
    twin_vel_override: Optional[float] = None

    @field_validator("twin_vel_override")
    @classmethod
    def _no_twin_marker(cls, v):
        if v is not None:
            raise ValueError(f"{TWIN_MARKER} is twin-only (an in-memory RallyTwin copy), never in a profile")
        return v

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
    # a measured stop passed when the arm halted within this (s): the stop test's own bar (stop_test.py LIMIT_MS;
    # tests/test_vendor_envelope.py pins them equal). evidence_ceiling counts only passing stops
    stop_pass_s: float = Field(default=0.4, gt=0)
    # the arm joints' firmware speed limit (rad/s; None: not known): evidence_ceiling never goes above it
    arm_firmware_vel_limit_rad_s: Optional[float] = Field(default=None, gt=0)
    person_speed_m_s: float = Field(default=1.6, gt=0)
    watch_latency_s: float = Field(default=0.10, ge=0)
    intrusion_m: float = Field(default=0.20, ge=0)  # C. ASSUMED until robot day
    detect_unc_m: float = Field(default=0.10, ge=0)  # Z_d. ASSUMED until robot day
    robot_unc_m: float = Field(default=0.05, ge=0)  # Z_r. ASSUMED until robot day
    arm_reach_m: float = Field(default=1.10, gt=0)  # ASSUMED until robot day
    clear_hold_s: float = Field(default=2.0, ge=0)  # ASSUMED until robot day
    watch_stale_s: float = Field(default=0.2, gt=0)  # ASSUMED until robot day
    near_link_speed_m_s: Optional[float] = Field(default=None, gt=0)  # link-point limit at NEAR (G2 profile: 0.25)
    # the link-point limit under the operator-only session flag (ROPLAY_OPERATOR_ONLY=1, roplay.robot.speed_policy):
    # only the operator at the e-stop is near. None = not set: the flag refuses to start until it is
    operator_link_speed_m_s: Optional[float] = Field(default=None, gt=0)
    # ping pong's real-arm top joint speed in the operator-only session (roplay.robot.speed_policy.rally_top; only the
    # rally robot path asks for it, per process: RealG2.use_rally_top). Every other program keeps session_top (the
    # transit class). None = session_top. Never above HARD_CEILING_RAD_S nor the stop-test evidence (rally_top)
    rally_top_rad_s: Optional[float] = Field(default=None, gt=0, le=HARD_CEILING_RAD_S)


class LookaheadSpec(BaseModel):
    """The command lookahead's lead (RealG2; roplay/runtime/g2/lead_adapt.py): where it starts, how it scales with
    speed, its bounds, and the online estimate's settings."""

    lead_s: float = Field(default=0.078, gt=0)  # every arm joint without its own value
    lead_per_joint_s: Dict[str, float] = Field(default_factory=dict)
    lead_by_speed: List[Tuple[float, float]] = Field(default_factory=list)  # [v rad/s, lead s]: the shape over speed
    bounds_s: Tuple[float, float] = (0.03, 0.15)  # (the code's arm_lookahead.TAU_MAX caps it too)
    adapt: bool = True  # learn online (ROPLAY_LEAD_FREEZE=1 freezes it for an A/B)
    adapt_rate: float = Field(default=0.02, gt=0, le=1)  # EMA weight of one clean sample
    adapt_min_speed_rad_s: float = Field(default=0.2, gt=0)  # a joint commanded slower than this: no sample

    @model_validator(mode="after")
    def _bounded(self) -> "LookaheadSpec":
        lo, hi = self.bounds_s
        if not 0 <= lo <= hi:
            raise ValueError("lookahead.bounds_s: need 0 <= lo <= hi")
        return self


class SpeedClass(BaseModel):
    """One phase's joint speed and acceleration (rad/s, rad/s^2, any joint), at CLEAR / operator-only."""

    vel_rad_s: float = Field(gt=0, le=HARD_CEILING_RAD_S)
    accel_rad_s2: float = Field(gt=0)


class SpeedClassSpec(BaseModel):
    """Phase-based speed (roplay.robot.speed_policy, docs/research/dynamic_speed.md): each planned segment is
    timed with its phase's class. NEAR caps every class at control.max_joint_vel_rad_s and near_accel_rad_s2."""

    transit: SpeedClass  # free space: the reach toward the pre-grasp, the carry, the way home
    approach: SpeedClass  # the last approach_dist_m into the pre-grasp / grasp, the lift-off, the lower into the bin
    contact: SpeedClass  # the fingers on the item: the lift probe, a put-back
    near_accel_rad_s2: float = Field(gt=0)  # NEAR: no class accelerates faster than this
    approach_dist_m: float = Field(default=0.10, ge=0)  # a transit move's last this-much (hand) is approach
    default: Literal["transit", "approach", "contact"] = "approach"  # a stream no caller classed
    lookahead_above_rad_s: float = Field(default=0.5, gt=0)  # RealG2: lookahead on by default above this session cap

    @model_validator(mode="after")
    def _ordered(self) -> "SpeedClassSpec":
        if not self.contact.vel_rad_s <= self.approach.vel_rad_s <= self.transit.vel_rad_s:
            raise ValueError("speed_classes: need contact <= approach <= transit")
        return self

    def get(self, name: str) -> SpeedClass:
        if name not in SPEED_CLASSES:
            raise ValueError(f"unknown speed class {name!r} (one of {SPEED_CLASSES})")
        return getattr(self, name)


class EnvelopePart(BaseModel):
    """A speed and an acceleration (rad/s, rad/s^2): one joint's limits, or what a part's motions reach."""

    vel_rad_s: float = Field(gt=0)
    accel_rad_s2: float = Field(gt=0)


class GestureEnvelopeSpec(BaseModel):
    """The robot maker's own motion limits: what operator-mode gestures are timed and checked under
    (roplay.factory.gesture.speeds, class `envelope`). Kept apart from the planners' speed classes (transit /
    approach / contact) and from NEAR, which it never changes.

    `joints`: each joint's planning speed and acceleration from the maker's motion-control model files (the limits its
    own planner and servo work to; `source` names the file per part). `used`: what the maker's own motions actually
    reach, per part (ENVELOPE_PARTS) and per set of files (its factory gestures, its dances), by `method`: evidence
    beside the limits, not limits themselves."""

    source: Dict[str, str]  # part -> the vendor file its joints' limits were read from
    method: str  # how `used` was measured (roplay.factory.gesture.vendor.envelope; configs/gestures/vendor_gestures.yaml)
    joints: Dict[str, EnvelopePart]
    used: Dict[str, Dict[str, EnvelopePart]] = Field(default_factory=dict)  # {set of files: {part: reached}}
    used_source: Dict[str, str] = Field(default_factory=dict)  # {set of files: where they are}

    def limit(self, joint: str) -> Optional[EnvelopePart]:
        return self.joints.get(joint)

    def top_vel(self) -> float:
        return max(j.vel_rad_s for j in self.joints.values())


class SumAbsRule(BaseModel):
    joints: List[str]
    max: float = Field(gt=0)


class SafetyRules(BaseModel):
    max_position: Dict[str, float] = Field(default_factory=dict)
    sum_abs_max: List[SumAbsRule] = Field(default_factory=list)
    # joint -> [lo, hi] rad the vendor's own command check accepts (its motion-control model file: a target past it
    # is refused); safe_range keeps inside it as well as inside the margin. Any joint may have one
    command_limits: Dict[str, Tuple[float, float]] = Field(default_factory=dict)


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
    lookahead: LookaheadSpec = Field(default_factory=LookaheadSpec)
    # phase-based speed; None (a profile without it): every class at the NEAR cap (one speed, as before)
    speed_classes: Optional[SpeedClassSpec] = None
    # the vendor gesture envelope (operator-mode gestures); None: a profile without one (no `envelope` class)
    gesture_envelope: Optional[GestureEnvelopeSpec] = None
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
        for j, (lo, hi) in self.safety_rules.command_limits.items():
            if j not in known:
                raise ValueError(f"command_limits on unknown joint {j}")
            if not lo < hi:
                raise ValueError(f"command_limits of {j}: need lo < hi, got [{lo}, {hi}]")
        if self.gesture_envelope is not None and (bad := [j for j in self.gesture_envelope.joints if j not in known]):
            raise ValueError(f"gesture_envelope on unknown joints {bad}")
        for rule in self.safety_rules.sum_abs_max:
            if any(j not in known for j in rule.joints):
                raise ValueError(f"sum_abs rule on unknown joints {rule.joints}")
        for gname, g in self.groups.items():
            if any(j not in known for j in g):
                raise ValueError(f"group {gname}: unknown joints")
        if any(j not in known for j in self.torso_motion_cost):
            raise ValueError("torso_motion_cost on unknown joints")
        if self.speed_classes is not None and self.control.max_joint_vel_clear_rad_s is None:
            # CLEAR runs the class speeds: its cap is the fastest class (never below NEAR)
            top = max(self.speed_classes.transit.vel_rad_s, self.control.max_joint_vel_rad_s)
            object.__setattr__(self.control, "max_joint_vel_clear_rad_s", top)
        return self

    def envelope_part(self, joint: str) -> Optional[str]:
        """The vendor gesture envelope's part a joint belongs to (ENVELOPE_PARTS; None: none)."""
        if any(joint in a.joints for a in self.arms.values()):
            return ENVELOPE_ARM
        return next((p for p, g in ENVELOPE_GROUPS.items() if joint in self.groups.get(g, [])), None)

    def safe_range(self, joint: str) -> Tuple[float, float]:
        """Reported limits shrunk by the margin and kept inside the vendor's command check, then capped by per-joint
        rules."""
        lo0, hi0 = self.joints[joint]
        m = self.control.limit_margin_rad
        lo, hi = lo0 + m, hi0 - m
        if (cmd := self.safety_rules.command_limits.get(joint)) is not None:
            lo, hi = max(lo, float(cmd[0])), min(hi, float(cmd[1]))
        if joint in self.safety_rules.max_position:
            hi = min(hi, self.safety_rules.max_position[joint])
        return lo, hi


def load_profile(name_or_path: str | Path) -> EmbodimentProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = ROBOT_CONFIG_DIR / f"{name_or_path}.yaml"
    raw = yaml.safe_load(p.read_text())
    if "twin_vel_override" in ((raw or {}).get("control") or {}):
        raise ValueError(f"{p}: {TWIN_MARKER} is twin-only (an in-memory RallyTwin copy), never in a profile file")
    return accel_overrides(EmbodimentProfile.model_validate(raw))


# Cycle-time cuts 12-21 (docs/research/cycle_time_1221.md "Cuts, 12-21"): acceleration settings, each DEFAULT OFF (unset =
# the profile file's numbers, byte for byte). P1: $ROPLAY_NEAR_ACCEL (rad/s^2) = speed_classes.near_accel_rad_s2 (file:
# 0.5); NEAR still runs every class at min(its own accel, this). Not on the robot before the in-air check with the user
# on the e-stop (the doc's protocol). P2 (bench only, nothing decided): $ROPLAY_APPROACH_ACCEL = the approach class's
# accel (file: 1.0). Both are bounded by the transit class's accel (2.0: what the arm already runs every day); a value
# that isn't a number in (0, that] stops the load (loud, never a silent default). Speeds, caps, link limits untouched.
NEAR_ACCEL_ENV = "ROPLAY_NEAR_ACCEL"
APPROACH_ACCEL_ENV = "ROPLAY_APPROACH_ACCEL"


def _accel_env(name: str, top: float) -> Optional[float]:
    import os

    v = (os.environ.get(name) or "").strip()
    if not v:
        return None
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"${name}={v!r} is not a number (rad/s^2)") from None
    if not 0.0 < x <= top:
        raise ValueError(f"${name}={x:g} rad/s^2 is outside (0, {top:g}] (the transit class's accel)")
    return x


def accel_overrides(prof: EmbodimentProfile) -> EmbodimentProfile:
    """The profile with $ROPLAY_NEAR_ACCEL / $ROPLAY_APPROACH_ACCEL applied (both unset: `prof` itself, unchanged)."""
    sc = prof.speed_classes
    if sc is None:
        return prof
    near = _accel_env(NEAR_ACCEL_ENV, sc.transit.accel_rad_s2)
    appr = _accel_env(APPROACH_ACCEL_ENV, sc.transit.accel_rad_s2)
    if near is None and appr is None:
        return prof
    up: Dict = {}
    if near is not None:
        up["near_accel_rad_s2"] = near
    if appr is not None:
        up["approach"] = sc.approach.model_copy(update={"accel_rad_s2": appr})
    return prof.model_copy(update={"speed_classes": sc.model_copy(update=up)})
