"""Core Stage 0 interface contracts for RoPlay (Pydantic v2)."""

from __future__ import annotations

import math
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. SkillPackage Contract (Person A -> Person B handoff)
# ---------------------------------------------------------------------------

class SourceMetadata(BaseModel):
    video_uri: str
    clip_window_sec: Tuple[float, float]
    qa_confidence_score: float = Field(ge=0.0, le=1.0)


class ObjectAbstraction(BaseModel):
    semantic_tags: List[str]
    primitive_type: Literal["cylinder", "box", "sphere", "mesh"]
    dimensions_m: Dict[str, float]
    estimated_mass_kg: float = Field(gt=0.0)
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
    sim_success_rate: float = Field(ge=0.0, le=1.0)
    domain_randomization_passed: bool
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
    schema_version: str = "1.0.0"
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
    interruption_strategy: Literal[
        "stash_nearest_surface",
        "discard_in_bin",
        "complete_with_attitude",
    ]
    initiative_level: Literal["high", "low", "minimal"]
    escalation_threshold: int = Field(default=2, ge=1)


class MemoryPolicy(BaseModel):
    spatial_decay_lambda: float = Field(
        ge=0.0,
        description="Exponential decay constant (1/sec) for object pose confidence.",
    )
    forget_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    track_grudge: bool = False


class ExecutionStyle(BaseModel):
    velocity_scale: float = Field(gt=0.0, le=1.25)
    preferred_place_variant: Literal["quick_place", "drop_in_bin", "firm_slide"]
    pre_motion_pause_sec: float = Field(default=0.0, ge=0.0)


class CharacterStyle(BaseModel):
    default_mood: str
    idle_clip: str
    interruption_clip: str
    post_task_clip: Optional[str] = None
    face_theme: str


class PersonaProfile(BaseModel):
    persona_id: Literal["eager", "tired", "sassy"]
    display_name: str
    orchestrator: OrchestratorPolicy
    memory: MemoryPolicy
    execution: ExecutionStyle
    character: CharacterStyle


# ---------------------------------------------------------------------------
# 3. MemoryState Contract (Spatial decay + episodic grudge counter)
# ---------------------------------------------------------------------------

class ObjectMemoryEntry(BaseModel):
    object_id: str
    semantic_label: str
    last_known_pose: Tuple[float, float, float]  # (x, y, z) in counter frame
    initial_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    last_seen_ts: float  # epoch seconds

    def current_confidence(self, now_ts: float, decay_lambda: float) -> float:
        dt = max(0.0, now_ts - self.last_seen_ts)
        return self.initial_confidence * math.exp(-decay_lambda * dt)


class MemoryState(BaseModel):
    objects: Dict[str, ObjectMemoryEntry] = Field(default_factory=dict)
    interruptions_this_order: int = 0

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
        entry = self.objects.get(object_id)
        if entry is None:
            return None
        conf = entry.current_confidence(now_ts, persona.memory.spatial_decay_lambda)
        if conf < persona.memory.forget_threshold:
            return None
        return entry

    def record_interruption(self) -> int:
        self.interruptions_this_order += 1
        return self.interruptions_this_order
