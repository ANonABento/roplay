"""Core interface contracts for RoPlay (Pydantic v2): SkillPackage, PersonaProfile, MemoryState."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, model_validator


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
    """Object frame (all *_obj_frame fields): origin at the bottom centre of the object as it
    rests, z up, x / y along the object's own x / y size (dimensions_m)."""

    semantic_tags: List[str]
    primitive_type: Literal["cylinder", "box", "sphere", "mesh", "deformable"]
    mesh_uri: Optional[str] = None
    dimensions_m: Dict[str, float]  # cylinder: radius, height; box: x, y, z; deformable: flat x, y
    physical_priors: PhysicalPriors
    affordance_embedding: List[float] = Field(default_factory=list)
    # 1.2: turns about z that leave the object looking the same, so a skill made on one side
    # also works from the others. rot_z = any angle (cylinder), rot_z_90 (square box),
    # rot_z_180 (long box), none.
    symmetry: Literal["none", "rot_z", "rot_z_90", "rot_z_180"] = "none"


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


#  --- 1.2: keypoints + constraints ------------------------------------------------------------
# A skill names points on the object and says what must hold for them. Rigid objects: keypoints
# move together, positions are given on the source object and scale with its size. Deformables:
# keypoints are named parts (corner_tl, sleeve_l) that perception finds on the live object.


class Keypoint(BaseModel):
    name: str
    pos_obj_frame: Tuple[float, float, float]  # on the skill's source object (rigid); a rest-shape guess (deformable)
    desc: str = ""  # what it is, for perception / people ("near end, middle of the long face")


class Grasp(BaseModel):
    """One way to take hold. The planner tries every grasp x symmetry turn x tilt and keeps
    what rehearses clean; a skill lists the ways that make sense, not exact poses."""

    name: str
    kind: Literal["pinch", "push", "suction"] = "pinch"
    contacts: List[str] = Field(min_length=1, max_length=2)  # keypoint names
    approach_obj_frame: Tuple[float, float, float]  # direction the gripper moves in toward the contacts
    tilt_deg: Tuple[float, float] = (0.0, 0.0)  # allowed downward tilt of a side approach (min, max)
    pre_m: float = Field(default=0.09, ge=0.0)  # pre-grasp distance back along the approach
    # the TCP stops this far short of the contacts, along the untilted approach: half a finger's
    # thickness for a push, so the fingertips land against the face instead of in it
    standoff_m: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _seal_has_one_contact(self):
        if self.kind == "suction" and len(self.contacts) != 1:
            raise ValueError("a suction grasp needs one seal contact")
        return self


class Constraint(BaseModel):
    """What must hold during a stage.
    - follow: the keypoints move along `path` (offsets from where they were at the stage start,
      world axes, object yaw applied to x / y);
    - upright: the object's z axis stays within tol_deg of straight up;
    - on: `keypoints` end at `target` + `offset_m` (world axes) within tol_m; target is a station,
      an item, or "$<arg>" = bound from the tool call (e.g. "$where" in place(item, where));
    - release: the gripper opens at the end of the stage."""

    kind: Literal["follow", "upright", "on", "release"]
    keypoints: List[str] = Field(default_factory=list)
    path: List[TrajectoryWaypoint] = Field(default_factory=list)
    target: Optional[str] = None
    offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    tol_m: Optional[float] = Field(default=None, gt=0.0)
    tol_deg: Optional[float] = Field(default=None, gt=0.0)


class StageExpect(BaseModel):
    """The receipt check after a stage (the motion gate stops and reports on a mismatch)."""

    holding: Optional[bool] = None
    # finger gap minus the distance between the grasp's contact keypoints (scaled to the live
    # object) must end inside (min, max): (-0.02, 0.01) = squeezed up to 2 cm, at most 1 cm loose
    gap_vs_contacts_m: Optional[Tuple[float, float]] = None


class Stage(BaseModel):
    name: str  # approach / close / lift / carry / place / release / retreat ...
    constraints: List[Constraint] = Field(default_factory=list)
    expect: StageExpect = Field(default_factory=StageExpect)


class ExpressionKeyframe(BaseModel):
    t: float = Field(ge=0.0)
    joint_targets_rad: Dict[str, float]


class SkillPackage(BaseModel):
    skill_id: str
    schema_version: str = "1.2.0"
    skill_type: Literal["manipulation", "expression"]
    source_metadata: SourceMetadata
    object_abstraction: Optional[ObjectAbstraction] = None
    contact_and_force_primitives: Optional[ContactAndForcePrimitives] = None
    object_trajectory_6dof: List[TrajectoryWaypoint] = Field(default_factory=list)
    verified_embodiments: Dict[str, EmbodimentVerification] = Field(default_factory=dict)
    retargeted_upper_body_keyframes: List[ExpressionKeyframe] = Field(default_factory=list)
    # 1.2 (all optional, so 1.1 packages still load)
    keypoints: List[Keypoint] = Field(default_factory=list)
    grasps: List[Grasp] = Field(default_factory=list)
    stages: List[Stage] = Field(default_factory=list)

    def keypoint(self, name: str) -> Keypoint:
        for k in self.keypoints:
            if k.name == name:
                return k
        raise KeyError(f"{self.skill_id}: no keypoint {name!r}")

    @model_validator(mode="after")
    def _names_resolve(self):
        names = {k.name for k in self.keypoints}
        if len(names) != len(self.keypoints):
            raise ValueError(f"{self.skill_id}: duplicate keypoint names")
        used = [c for g in self.grasps for c in g.contacts]
        used += [k for s in self.stages for c in s.constraints for k in c.keypoints]
        missing = sorted(set(used) - names)
        if missing:
            raise ValueError(f"{self.skill_id}: unknown keypoints {missing}")
        return self


# ---------------------------------------------------------------------------
# 2. PersonaProfile Contract (Cross-cutting behavioral config)
# ---------------------------------------------------------------------------

ON_CHANGE = ("finish_current_first", "stash_and_confirm", "discard_in_bin")
# Face emotions the eyes can show (roplay/runtime/g2/face/eyes.py EMOTIONS) and the events a persona
# maps to them.
EMOTIONS = ("neutral", "happy", "smile", "sorry", "surprised", "confused", "annoyed", "tired", "excited", "flat")
FACE_EVENTS = ("idle", "greet", "interrupted", "escalated", "error", "handover")  # idle = the resting face
VERBOSITY_CHARS = {"short": 80, "normal": 160, "chatty": 280}  # the brain's soft cut per reply


class CharacterSpec(BaseModel):
    """How it talks. ``prompt`` is added after the role's prompt and never names the job."""

    prompt: str = ""
    mood: str = "neutral"  # one word for the roster card and the brain ("annoyed"); the face is body.face
    verbosity: Literal["short", "normal", "chatty"] = "normal"
    # event -> things it says: greet, interrupted, interrupted_escalated, stashed, error, handover.
    # greet is said at Go live; the rest are examples for the brain and instant reflex lines.
    lines: Dict[str, List[str]] = Field(default_factory=dict)


class BehaviourPolicy(BaseModel):
    """How it does the job (any job): the brain's rules and the tools' choices."""

    # What happens to the item in hand when the request changes.
    on_change: Literal["finish_current_first",  # Hothead: finishes what it holds, then switches
                       "stash_and_confirm",     # Rookie: confirms the change, sets the item down neatly
                       "discard_in_bin",        # Burnout: shortcut, item goes in the bin
                       ] = "stash_and_confirm"
    argues_back: bool = False          # pushes back verbally on changes
    confirms_changes: bool = False     # repeats the new request back before acting
    double_checks: bool = False        # talks through a retry (the retry itself is robot policy: tools._pick_again)
    takes_shortcuts: bool = False      # nearest item, skips optional re-checks (never safety)
    escalation_threshold: int = Field(default=2, ge=1)  # changes before escalated behaviour
    greets_first: bool = True          # says its greeting when a session starts


class MemoryPolicy(BaseModel):
    half_life_s: float = Field(default=300.0, gt=0.0)  # how fast it forgets where things are
    forget_threshold: float = Field(default=0.4, ge=0.0, le=1.0)  # below -> MEMORY_MISS (looks again)
    track_grudge: bool = False         # brings up past changes

    @property
    def spatial_decay_half_life_sec(self) -> float:  # the old name
        return self.half_life_s


class VoiceStyle(BaseModel):
    """How it sounds: one entry per TTS backend (roplay.voice.voices.VoiceSpec reads these)."""

    model_config = {"extra": "allow"}  # language, ... (VoiceSpec attributes)
    qwen3: Dict[str, Any] = Field(default_factory=dict)   # design / clone / quant, or speaker + instruct
    kokoro: Dict[str, Any] = Field(default_factory=dict)  # voice id + speed (fallback)
    fillers: List[str] = Field(default_factory=list)      # said when a reply is late; [] = the loop's
    barge_in: Literal["yield", "finish_clause"] = "yield"  # stop at once / finish the words in flight


class BodyClips(BaseModel):
    idle: str = ""
    interrupted: str = ""
    escalated: str = ""
    error: str = ""
    handover: str = ""

    def all(self) -> List[str]:
        return [c for c in (self.idle, self.interrupted, self.escalated, self.error, self.handover) if c]


class BodyStyle(BaseModel):
    """How it moves and looks. Speeds are factors on the skill's own; the motion gate still caps them."""

    speed: float = Field(default=1.0, gt=0.0, le=1.2)
    accel: float = Field(default=1.0, gt=0.0, le=1.5)
    pause_before_move_s: float = Field(default=0.0, ge=0.0, le=3.0)
    place_style: Literal["neat", "firm"] = "neat"        # roplay.orchestrator.tools.PLACE_STYLES
    handover_style: Literal["slide", "assertive"] = "slide"  # tools.HANDOVER_STYLES
    clips: BodyClips = Field(default_factory=BodyClips)  # gestures per event
    face: Dict[str, str] = Field(default_factory=dict)  # event (FACE_EVENTS) -> emotion (EMOTIONS)
    led_rgb: Optional[Tuple[int, int, int]] = None      # head LEDs; None = leave them

    @model_validator(mode="after")
    def _known(self):
        self.face = {k: v for k, v in self.face.items() if v}  # "" = no emotion for that event
        bad = {k: v for k, v in self.face.items() if k not in FACE_EVENTS or v not in EMOTIONS}
        if bad:
            raise ValueError(f"face: events {FACE_EVENTS} -> emotions {EMOTIONS}; got {bad}")
        if self.led_rgb is not None and not all(0 <= c <= 255 for c in self.led_rgb):
            raise ValueError("led_rgb: three 0-255 values")
        return self


def _migrate_persona(d: Dict[str, Any]) -> Dict[str, Any]:
    """The first persona format (orchestrator / execution / character-with-clips) -> this one."""
    if not isinstance(d, dict) or not ({"orchestrator", "execution"} & set(d)):
        return d
    d = dict(d)
    o, ex = dict(d.pop("orchestrator", None) or {}), dict(d.pop("execution", None) or {})
    ch = dict(d.pop("character", None) or {})
    mem = dict(d.pop("memory", None) or {})
    beh = {k: o[k] for k in ("argues_back", "confirms_changes", "double_checks", "takes_shortcuts",
                             "escalation_threshold") if k in o}
    if "interruption_strategy" in o:
        beh["on_change"] = o["interruption_strategy"]
    d["behaviour"] = {**beh, **(d.get("behaviour") or {})}
    d["character"] = {"prompt": o.get("system_prompt_addon", ""), "mood": ch.get("default_mood", "neutral"),
                      "lines": ch.get("lines") or {}}
    if "spatial_decay_half_life_sec" in mem:
        mem["half_life_s"] = mem.pop("spatial_decay_half_life_sec")
    d["memory"] = mem
    place = {"quick_place": "neat", "firm_drop_on_tray": "firm"}
    hand = {"slide_tray_forward": "slide", "slide_tray_forward_assertive": "assertive"}
    body = {"speed": ex.get("velocity_scale", 1.0), "accel": ex.get("accel_scale", 1.0),
            "pause_before_move_s": ex.get("pre_motion_pause_sec", 0.0),
            "place_style": place.get(ex.get("preferred_place_skill"), "neat"),
            "handover_style": hand.get(ex.get("preferred_handover_skill"), "slide"),
            "clips": {k: ch.get(f"{k}_clip", "") for k in ("idle", "error", "escalated", "handover")}
            | {"interrupted": ch.get("interruption_clip", "")}}
    if ch.get("led_rgb"):
        body["led_rgb"] = ch["led_rgb"]
    d["body"] = {**body, **(d.get("body") or {})}
    return d


class PersonaProfile(BaseModel):
    """Who the robot is, in any job: character, behaviour, memory, voice, body
    (docs/persona_role_scenario.md). One file per persona: configs/personas/<id>.yaml."""

    persona_id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    display_name: str
    summary: str = ""
    hidden: bool = False  # for tests and benches only: the console doesn't list it
    character: CharacterSpec = Field(default_factory=CharacterSpec)
    behaviour: BehaviourPolicy = Field(default_factory=BehaviourPolicy)
    memory: MemoryPolicy = Field(default_factory=MemoryPolicy)
    voice: VoiceStyle = Field(default_factory=VoiceStyle)
    body: BodyStyle = Field(default_factory=BodyStyle)

    @model_validator(mode="before")
    @classmethod
    def _old_format(cls, d):
        return _migrate_persona(d)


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
    # the item's long-term memory (roplay.storage.item_memory: mass, size, grasp outcomes), when it has one
    item_id: Optional[str] = None
    frame: str = "map"  # the pose's frame ("robot": the robot's floor frame where it was last seen)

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
        conf = entry.current_confidence(now_ts, persona.memory.half_life_s)
        if conf < persona.memory.forget_threshold:
            return MEMORY_MISS
        return entry

    def forget_object(self, object_id: str) -> None:
        self.objects.pop(object_id, None)

    def record_interruption(self) -> int:
        self.interruption_count += 1
        return self.interruption_count

    def is_escalated(self, persona: PersonaProfile) -> bool:
        return self.interruption_count >= persona.behaviour.escalation_threshold

    def record_stash(self, object_id: str) -> None:
        self.stashed_items.append(object_id)

    def record_discard(self, object_id: str) -> None:
        self.discarded_items.append(object_id)
        self.forget_object(object_id)


# ---------------------------------------------------------------------------
# 4. Perception -> brain: what was seen (camera pipeline, or the twin's truth until Phase 4)
# ---------------------------------------------------------------------------

class PerceivedObject(BaseModel):
    """One object as perception reports it, in the map frame. Shape is open-ended so unknown
    items still come through: primitive fits for simple shapes, keypoints for deformables
    (cloth corners), "unknown" = only the extents are trusted. Masks / point clouds stay with
    the perception module (arrays), referenced by object_id."""

    object_id: str  # stable per object while it's tracked ("fry_carton_0")
    label: str  # what it is, in words ("fry carton")
    station: Optional[str] = None  # where it was seen
    pose: Tuple[float, float, float, float]  # centre x, y, z (map) + yaw about z
    extents: Tuple[float, float, float]  # full x / y / z size in its own frame
    shape: Literal["cylinder", "box", "superquadric", "mesh", "keypoints", "unknown"] = "unknown"
    # shape "superquadric" (an upright one, roplay/sim/superquadric.py): its roundness (e1 vertical, e2
    # footprint); extents are its full size (2 x the half sizes), yaw its own
    roundness: Optional[Tuple[float, float]] = None
    keypoints: Dict[str, Tuple[float, float, float]] = Field(default_factory=dict)  # map frame
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    stamp: float = 0.0
    source: Literal["sim_truth", "camera"] = "camera"


# ---------------------------------------------------------------------------
# 5. Receipts: what every tool call returns to the brain
# ---------------------------------------------------------------------------

class Receipt(BaseModel):
    """What happened, and on failure where and why, in one line the LLM reads (`say`), plus
    numbers for logs and the twin's grader (`data`, never shown to the LLM)."""

    tool: str
    args: Dict[str, str] = Field(default_factory=dict)
    status: Literal["done", "failed", "refused", "stopped"]  # refused = nothing moved (bad name, not allowed)
    say: str  # "Holding fry_carton_0." / "Missed at close: gripper shut empty (2 mm). Arm back at ready."
    stage: Optional[str] = None  # the stage it stopped in (failed / stopped)
    data: Dict[str, Any] = Field(default_factory=dict)
    t_start: float = 0.0
    t_end: float = 0.0

    @property
    def ok(self) -> bool:
        return self.status == "done"
