"""Core interface contracts for RoPlay (Pydantic v2): SkillPackage, PersonaProfile, MemoryState."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. SkillPackage Contract (Person A -> Person B handoff)
# ---------------------------------------------------------------------------

class SourceMetadata(BaseModel):
    video_uri: str  # "handwritten://..." until Vid2Sim produces the skill
    depth_mode: Optional[Literal["monocular_metric_depth", "rgbd", "none"]] = None
    clip_window_sec: Tuple[float, float]
    qa_confidence_score: float = Field(ge=0.0, le=1.0)


class PhysicalPriors(BaseModel):
    estimated_mass_kg: float = Field(gt=0.0)
    friction_coeff: Optional[float] = Field(default=None, gt=0.0)
    max_safe_grip_force_n: Optional[float] = Field(default=None, gt=0.0)
    prior_source: str = "handwritten"


class ObjectAbstraction(BaseModel):
    semantic_tags: List[str]
    primitive_type: Literal["cylinder", "box", "sphere", "mesh"]
    mesh_uri: Optional[str] = None
    dimensions_m: Dict[str, float]
    physical_priors: PhysicalPriors
    affordance_embedding: List[float] = Field(default_factory=list)


class ContactPoint(BaseModel):
    pos: Tuple[float, float, float]
    normal: Tuple[float, float, float]


class NetWrench(BaseModel):
    force_n: Tuple[float, float, float]
    torque_nm: Tuple[float, float, float]


class ContactAndForcePrimitives(BaseModel):
    grasp_strategy: str
    contact_points_obj_frame: List[ContactPoint]
    required_net_wrench_obj_frame: NetWrench


class TrajectoryWaypoint(BaseModel):
    t: float = Field(ge=0.0)
    pos: Tuple[float, float, float]
    quat: Tuple[float, float, float, float]  # (x, y, z, w)


class EmbodimentVerification(BaseModel):
    """What was verified for one embodiment (key = EmbodimentProfile.embodiment_id).

    Hand-written skills start as source="handwritten" with no sim numbers; never invent them.
    """

    source: Literal["handwritten", "vid2sim", "twin"] = "vid2sim"
    sim_success_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    domain_randomization_passed: bool = False
    pre_grasp_pose_obj_frame: List[float] = Field(min_length=7, max_length=7)
    hand_joint_targets_rad: Optional[List[float]] = None  # dexterous hands
    gripper_width_m: Optional[float] = None  # parallel/pinch grippers: finger gap at grasp
    # Grippers commanded by angle (AgiBot G2 OmniPicker: -0.785 open .. 0.0 closed) need the
    # width converted through a per-robot calibration table; when known, store the command here.
    gripper_angle_rad: Optional[float] = None


class ExpressionKeyframe(BaseModel):
    t: float = Field(ge=0.0)
    joint_targets_rad: Dict[str, float]


class SkillPackage(BaseModel):
    skill_id: str
    schema_version: str = "1.1.0"
    skill_type: Literal["manipulation", "expression"]
    source_metadata: SourceMetadata
    object_abstraction: Optional[ObjectAbstraction] = None
    contact_and_force_primitives: Optional[ContactAndForcePrimitives] = None
    object_trajectory_6dof: List[TrajectoryWaypoint] = Field(default_factory=list)
    verified_embodiments: Dict[str, EmbodimentVerification] = Field(default_factory=dict)
    retargeted_upper_body_keyframes: List[ExpressionKeyframe] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. PersonaProfile Contract (Cross-cutting behavioral config)
# ---------------------------------------------------------------------------

class OrchestratorPolicy(BaseModel):
    # What happens to the item in hand when the customer changes the order.
    interruption_strategy: Literal[
        "finish_current_first",  # Hothead: finishes what it holds, then switches
        "stash_and_confirm",     # Rookie: confirms the change, sets the item down neatly
        "discard_in_bin",        # Slacker: shortcut, item goes in the bin
    ]
    argues_back: bool = False          # pushes back verbally on changes
    confirms_changes: bool = False     # repeats the new order back before acting
    double_checks: bool = False        # re-scan before grasp, grip check after lift
    takes_shortcuts: bool = False      # nearest item, skips optional re-checks (never safety)
    escalation_threshold: int = Field(default=2, ge=1)  # interruptions before escalated behaviour
    system_prompt_addon: str = ""      # for the LLM planner later


class MemoryPolicy(BaseModel):
    spatial_decay_half_life_sec: float = Field(gt=0.0)
    forget_threshold: float = Field(default=0.4, ge=0.0, le=1.0)  # below -> MEMORY_MISS
    track_grudge: bool = False         # remembers and brings up past changes


class ExecutionStyle(BaseModel):
    velocity_scale: float = Field(gt=0.0, le=1.2)  # safety layer still caps absolute speed
    accel_scale: float = Field(default=1.0, gt=0.0, le=1.5)
    preferred_place_skill: str
    preferred_handover_skill: str = "slide_tray_forward"
    pre_motion_pause_sec: float = Field(default=0.0, ge=0.0)


class CharacterStyle(BaseModel):
    default_mood: str
    idle_clip: str
    interruption_clip: str
    escalated_clip: str
    error_clip: str
    handover_clip: str
    face_theme: str
    led_rgb: Tuple[int, int, int]
    lines: Dict[str, List[str]] = Field(default_factory=dict)  # event -> things it says


class PersonaProfile(BaseModel):
    persona_id: Literal["hothead", "rookie", "slacker"]
    display_name: str
    orchestrator: OrchestratorPolicy
    memory: MemoryPolicy
    execution: ExecutionStyle
    character: CharacterStyle


# ---------------------------------------------------------------------------
# 3. MemoryState Contract (Spatial decay + episodic grudge counter)
# ---------------------------------------------------------------------------

MEMORY_MISS = None  # recall_object returns this when the robot no longer trusts the pose


class ObjectMemoryEntry(BaseModel):
    object_id: str
    semantic_label: str
    last_known_pose: Tuple[float, float, float]  # (x, y, z) in the map frame
    initial_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    last_seen_ts: float  # seconds

    def current_confidence(self, now_ts: float, half_life_sec: float) -> float:
        dt = max(0.0, now_ts - self.last_seen_ts)
        return self.initial_confidence * 2.0 ** (-dt / half_life_sec)


class MemoryState(BaseModel):
    objects: Dict[str, ObjectMemoryEntry] = Field(default_factory=dict)
    # Episodic counters for the current order (fed to the planner every replan).
    active_order_id: Optional[str] = None
    interruption_count: int = 0
    stashed_items: List[str] = Field(default_factory=list)
    discarded_items: List[str] = Field(default_factory=list)

    def start_order(self, order_id: str) -> None:
        self.active_order_id = order_id
        self.interruption_count = 0
        self.stashed_items.clear()
        self.discarded_items.clear()

    def record_object(
        self,
        object_id: str,
        semantic_label: str,
        pose: Tuple[float, float, float],
        now_ts: float,
        confidence: float = 1.0,
    ) -> None:
        self.objects[object_id] = ObjectMemoryEntry(
            object_id=object_id,
            semantic_label=semantic_label,
            last_known_pose=pose,
            initial_confidence=confidence,
            last_seen_ts=now_ts,
        )

    def recall_object(
        self,
        object_id: str,
        now_ts: float,
        persona: PersonaProfile,
    ) -> Optional[ObjectMemoryEntry]:
        """The entry, or MEMORY_MISS if unknown or decayed below the persona's threshold."""
        entry = self.objects.get(object_id)
        if entry is None:
            return MEMORY_MISS
        conf = entry.current_confidence(now_ts, persona.memory.spatial_decay_half_life_sec)
        if conf < persona.memory.forget_threshold:
            return MEMORY_MISS
        return entry

    def forget_object(self, object_id: str) -> None:
        self.objects.pop(object_id, None)

    def record_interruption(self) -> int:
        self.interruption_count += 1
        return self.interruption_count

    def is_escalated(self, persona: PersonaProfile) -> bool:
        return self.interruption_count >= persona.orchestrator.escalation_threshold

    def record_stash(self, object_id: str) -> None:
        self.stashed_items.append(object_id)

    def record_discard(self, object_id: str) -> None:
        self.discarded_items.append(object_id)
        self.forget_object(object_id)
