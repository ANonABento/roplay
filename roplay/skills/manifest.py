"""The skill manifest and the skill interface (Track E, docs/research/skill_factory.md).

A skill is something the decider can call by name: it takes the perceived object(s) and arguments and a
robot, commands only through `robot.servo` / `robot.command_end_effector`, honours `Interrupted`, and
returns a `Receipt`. Two kinds share one manifest:

- `scripted`: code with `run(ctx) -> Receipt` (a planner, a scripted motion, a wrapper round a server).
- `policy`: a closed-loop learned policy with `act(obs) -> ActionChunk`; the registry's runner asks it for
  action chunks at a fixed rate and streams them (roplay.skills.registry.run_policy).

One YAML file per skill (the registry's folder). The manifest says what the decider sees (name, summary,
args), what the skill needs (cameras, items, hand), its safety mode (the action library's `rehearse` /
`monitor`, roplay.library.Safety), what it may command, which embodiments it is verified on (with the
measured rates, roplay.library.Rate), where its code and weights live, and which factory job made it.
Nothing here imports a policy or its weights: `entry` is a "module:attr" string resolved on first run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Protocol, Sequence, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from roplay.library import Rate, Safety
from roplay.robot.interface import CameraFrame, EndEffectorState, Robot
from roplay.storage.schemas import PerceivedObject, Receipt

# the decider-facing argument kinds a skill may declare (roplay.orchestrator.tools.Arg.kind): "item" is resolved
# to a PerceivedObject by the caller, "place" / "where" are the toolbox's enums, "text" is free text
ARG_KINDS = ("item", "place", "where", "text")
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
ENTRY_RE = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ManifestArg(_Strict):
    """One argument the decider fills in (becomes a roplay.orchestrator.tools.Arg)."""
    name: str
    kind: Literal["item", "place", "where", "text"]
    desc: str = Field(min_length=1)


class Needs(_Strict):
    """What must be true before the skill starts; the registry refuses (nothing moves) otherwise."""
    cameras: List[str] = Field(default_factory=list)  # profile.cameras keys the skill reads
    items: List[str] = Field(default_factory=list)  # object-library categories it is made for; empty = any
    hand: Literal["empty", "holding", "any"] = "any"
    # the skill plans on the scene the caller believes in now (the table, the bin, the items: a
    # roplay.sim.tabletop.TabletopMeas of a fresh look, or a roplay.sim.scene.Scene); it is handed over as
    # SkillContext.scene. A planner needs it; a camera-only policy does not
    scene: bool = False


class Commands(_Strict):
    """What the skill may command: the guard refuses anything else (roplay.skills.registry.GuardedRobot)."""
    joints: List[str] = Field(min_length=1)  # joint names, or "arm:<name>" for all of a profile arm's joints
    end_effectors: List[str] = Field(default_factory=list)  # profile.end_effectors keys
    timeout_s: float = Field(gt=0, le=600)  # a run longer than this is ended (failed, stage "monitor")
    # the per-joint speed the skill promises to stay under; never above the profile's cap (checked at run).
    # None = the profile's cap. A command over it is refused, never slowed down
    max_joint_vel_rad_s: Optional[float] = Field(default=None, gt=0)


class ObsSpec(_Strict):
    """How the policy's training frames were recorded (an episode-format student, roplay_episodes/1): the factory
    gate builds its observations with exactly these and refuses a run whose training dataset says otherwise
    (roplay.factory.student.obs_config). Unset = take it from the dataset's meta, else the recorder's defaults."""
    format: Literal["roplay_episodes/1"] = "roplay_episodes/1"
    fps: Optional[float] = Field(default=None, gt=0)  # the dataset's frame rate; must equal policy.rate_hz
    # (h, w) for the three colour cameras, or {dataset key or short name (head, wrist_left, wrist_right): (h, w)}
    image_size: Optional[Any] = None
    image_fit: Optional[Literal["squash", "crop"]] = None
    shadows: Optional[bool] = None  # the twin's colour shadows in the training frames (None: the dataset's, else on)


class PolicySpec(_Strict):
    """A closed-loop policy's timing: observation in, a chunk of `horizon` joint targets out at `rate_hz`.

    Synchronous (the defaults: no latency): `execute` of them streamed, then the next observation. Asynchronous
    (`latency_s` > 0, or latency_mode measured / real): the next chunk is asked for while the current one plays,
    `lead` = min(max_delay_steps, ceil(latency_s x rate_hz)) steps before `execute` of it have played; it replaces the
    current one at that boundary (or on arrival, if later), its steps already in the past dropped (by timestamp).
    A reply later than the current chunk's last step: the last target is held, and the run fails (stage "latency")
    once that hold passes `hold_timeout_s`. See roplay.skills.registry.run_policy.
    `chunk` / `exec_horizon` are accepted as the other names of `horizon` / `execute`."""
    rate_hz: float = Field(gt=0)  # action rate; any rate up to the servo rate (chunk steps are placed by time)
    horizon: int = Field(ge=1)  # targets per chunk (= chunk)
    execute: int = Field(ge=1)  # targets run before the next chunk takes over (= exec_horizon)
    max_delay_steps: int = Field(default=0, ge=0)  # the most steps of inference delay the schedule plans around
    # declared: latency_s of SIM time per call (deterministic twin runs; the call itself runs synchronously);
    # measured: the call's wall time, applied as sim time; real: the call runs aside while the servo stream goes on
    # (a robot whose servo paces in wall time; registry.run(real=True) always uses it)
    latency_mode: Literal["declared", "measured", "real"] = "declared"
    latency_s: float = Field(default=0.0, ge=0, le=5)  # declared latency; also the schedule's estimate (lead)
    hold_timeout_s: float = Field(default=0.5, gt=0, le=10)  # holding the last target longer than this: failed
    first_timeout_s: float = Field(default=5.0, gt=0, le=120)  # the first chunk (before anything moves)
    blend_steps: int = Field(default=0, ge=0)  # >0: cross-fade old -> new chunk over this many steps at a switch
    slew_frac: float = Field(default=0.0, ge=0, le=1)  # >0: each tick's step is cut to this share of the speed cap (follow slower, not refused)
    obs: Optional[ObsSpec] = None  # an episode-format student's recording settings (fps, image size, fit)

    @model_validator(mode="before")
    @classmethod
    def _names(cls, v):
        if isinstance(v, Mapping):
            v = dict(v)
            for alias, name in (("chunk", "horizon"), ("exec_horizon", "execute")):
                if alias in v:
                    if name in v and v[name] != v[alias]:
                        raise ValueError(f"{alias} ({v[alias]}) and {name} ({v[name]}) are the same setting and differ")
                    v[name] = v.pop(alias)
        return v

    @model_validator(mode="after")
    def _ok(self):
        if self.execute > self.horizon:
            raise ValueError(f"execute ({self.execute}) is more than horizon ({self.horizon})")
        if self.max_delay_steps > self.execute:
            raise ValueError(f"max_delay_steps ({self.max_delay_steps}) is more than execute ({self.execute})")
        if self.blend_steps > self.horizon:
            raise ValueError(f"blend_steps ({self.blend_steps}) is more than horizon ({self.horizon})")
        if self.obs is not None and self.obs.fps is not None and abs(self.obs.fps - self.rate_hz) > 1e-9:
            raise ValueError(f"obs.fps ({self.obs.fps:g}) is not rate_hz ({self.rate_hz:g}): a student acts at the "
                             f"rate its frames were recorded at")
        return self

    @property
    def is_async(self) -> bool:
        return self.latency_s > 0 or self.latency_mode != "declared"

    def lead_steps(self) -> int:
        """Steps before the execute boundary at which the next chunk is asked for."""
        import math

        return min(self.max_delay_steps, max(0, math.ceil(self.latency_s * self.rate_hz - 1e-9)))


class Verification(_Strict):
    """What was measured for one embodiment (key = EmbodimentProfile.embodiment_id). Unknown stays empty: never
    invent rates. `real_ok`: a person has cleared this skill for the real robot (monitor mode needs it)."""
    twin_eval: List[Rate] = Field(default_factory=list)
    real: List[Rate] = Field(default_factory=list)
    real_ok: bool = False
    note: Optional[str] = None


class Provenance(_Strict):
    """Which factory job made the skill ("handwritten" for code a person wrote)."""
    job: str = Field(min_length=1)  # the factory job id (its folder name), or "handwritten"
    made: Optional[str] = None  # date
    teacher: Optional[str] = None  # e.g. "roplay.sim.skills:SimSkills.pick"
    dataset: Optional[str] = None  # the episodes it was trained on
    commit: Optional[str] = None
    note: Optional[str] = None


class SkillManifest(_Strict):
    name: str  # the decider's tool name
    version: str = "0"  # commit or checkpoint hash
    summary: str = Field(min_length=1)  # the tool description the decider reads
    args: List[ManifestArg] = Field(default_factory=list)
    kind: Literal["scripted", "policy"]
    entry: str  # "module:attr": a Skill / Policy, or a factory taking the manifest; imported on first run
    weights: Optional[str] = None  # checkpoint path / URI the entry loads (policy); never opened here
    action: Optional[str] = None  # the action-library entry it implements (configs/library/actions/<action>.yaml)
    needs: Needs = Field(default_factory=Needs)
    safety: Safety  # mode: rehearse | monitor, guards: names from the action library's _guards.yaml
    commands: Commands
    policy: Optional[PolicySpec] = None
    params: Dict[str, Any] = Field(default_factory=dict)  # settings handed to the entry (e.g. a policy server's address)
    verified_embodiments: Dict[str, Verification] = Field(min_length=1)
    provenance: Provenance

    @field_validator("safety", mode="before")
    @classmethod
    def _mode_word(cls, v):
        if isinstance(v, Mapping) and v.get("mode") == "rehearsed":  # the brief's word for the library's "rehearse"
            v = {**v, "mode": "rehearse"}
        return v

    @model_validator(mode="after")
    def _ok(self):
        if not NAME_RE.match(self.name):
            raise ValueError(f"name {self.name!r}: lower case letters, digits and _ (2-40, starting with a letter)")
        if not ENTRY_RE.match(self.entry):
            raise ValueError(f"entry {self.entry!r} is not 'module:attr'")
        names = [a.name for a in self.args]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate argument names {names}")
        if (self.kind == "policy") != (self.policy is not None):
            raise ValueError("a 'policy' skill has a policy: block (rate_hz, horizon, execute); a 'scripted' one has none")
        if self.kind == "policy" and self.safety.mode != "monitor":
            raise ValueError("a closed-loop policy can't be rehearsed step for step: its safety mode is 'monitor'")
        return self

    def verified_on(self, embodiment_id: str) -> Optional[Verification]:
        return self.verified_embodiments.get(embodiment_id)


class ManifestError(ValueError):
    """A manifest that doesn't load: says which file, which field and why, in one message."""


def parse_manifest(data: Any, where: str = "manifest") -> SkillManifest:
    """Validate one manifest; a bad or unknown field raises ManifestError naming the field."""
    if not isinstance(data, Mapping):
        raise ManifestError(f"{where}: a manifest is a mapping of fields, got {type(data).__name__}")
    try:
        return SkillManifest.model_validate(dict(data))
    except ValidationError as e:
        lines = []
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "(manifest)"
            msg = err["msg"].removeprefix("Value error, ")
            got = "" if err["type"] in ("missing", "value_error") else f" (got {err.get('input')!r})"
            lines.append(f"{loc}: {msg}{got}")
        raise ManifestError(f"{where}: bad skill manifest: " + "; ".join(lines)) from None


# --- the interface ------------------------------------------------------------------------------------------
@dataclass
class SkillContext:
    """What a skill gets. `robot` is guarded (roplay.skills.registry.GuardedRobot): reads pass through; the only
    commands are servo / end_servo / command_end_effector / wait."""
    robot: Robot
    manifest: SkillManifest
    objects: Dict[str, PerceivedObject] = field(default_factory=dict)  # item argument name -> the object
    args: Dict[str, str] = field(default_factory=dict)  # every argument as the decider wrote it
    doing: Callable[[str], None] = lambda stage: None  # say which stage is running ("reach", "close", ...)
    scene: Any = None  # the scene the caller believes in now (manifest needs.scene); None when the skill asks for none
    real: bool = False  # the robot is the real one (registry.run(real=True)): a skill verified in the twin only may say no

    def receipt(self, status: str, say: str, stage: Optional[str] = None, **data: Any) -> Receipt:
        return Receipt(tool=self.manifest.name, args=dict(self.args), status=status, say=say, stage=stage, data=data)


@runtime_checkable
class Skill(Protocol):
    """A scripted / planner skill. `Interrupted` and `SafetyViolation` are NOT caught here: let them go up (the
    registry turns a reflex hold into a `stopped` receipt; a safety stop ends the session)."""

    def run(self, ctx: SkillContext) -> Receipt: ...


@dataclass(frozen=True)
class Observation:
    """What a policy sees each time it is asked (camera-only policies ignore `objects`)."""
    t: float  # seconds since the skill started (backend clock)
    joints: Dict[str, float]  # measured positions of the manifest's joints
    commanded: Dict[str, float]  # the last command per joint (what the next chunk must start from)
    end_effectors: Dict[str, EndEffectorState]
    frames: Dict[str, CameraFrame]  # needs.cameras
    objects: Dict[str, PerceivedObject]
    args: Dict[str, str]
    # the last command the runner sent per end effector this run (the Robot interface has no read-back for it)
    ee_commanded: Dict[str, List[float]] = field(default_factory=dict)


@dataclass
class ActionChunk:
    """Absolute joint targets at the policy's rate: q[k] is where the joints should be k+1 action steps from
    now, columns in `joints` order. `ee`: per end effector, one command per step (None = leave it)."""
    joints: Sequence[str]
    q: np.ndarray  # (steps, len(joints)) rad
    ee: Dict[str, Sequence[Optional[Sequence[float]]]] = field(default_factory=dict)
    done: bool = False  # the policy says the task is finished after this chunk's last step
    say: str = ""  # with done: the receipt line
    ok: bool = True  # with done: False = the policy gave up (a failed receipt)
    data: Dict[str, Any] = field(default_factory=dict)  # with done: receipt data (e.g. {"holding": id})


@runtime_checkable
class Policy(Protocol):
    """A closed-loop learned policy. Loaded on first use (its module is not imported before).

    Optional: `observe(obs) -> x`, called on the control thread at the observation instant (read anything else the
    policy needs then, e.g. render frames); `act` is then given `x` instead of `obs`. With latency_mode "real",
    `act` runs on another thread while the servo stream goes on: it must not touch the robot."""

    def reset(self, ctx: SkillContext) -> None: ...

    def act(self, obs: Observation) -> ActionChunk: ...
