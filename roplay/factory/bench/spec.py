"""What one bench run is, its key, and the parameters a skill declares.

**A run** (`RunSpec`): a skill of the catalog, a scene and how the robot starts in it (a gesture world and a start
pose -- one of the worlds' starts, the joints at an eyes look, or LIVE: the robot's joints as given in `joints`; a
table kind, a seed and the item), the speed (gestures: a class, or one joint speed in rad/s) and time scale,
the skill's own parameters,
and the boxes the person added. Its `key` is a hash of all of that and of the manifest file's bytes: "a passing
rehearsal of exactly this run" is a stored result under the same key.

**The params contract.** A skill may declare tunable numbers in its manifest (or its job), each as

    <name>: {min: <number>, max: <number>, default: <number>, step: <number>, unit: <text>, doc: <text>}

`declared_params` finds them in the manifest's `params` (directly, or one level down, e.g. `params.params` or
`params.tunables`): any mapping with numeric `min` and `max` is one (default: min; step, unit, doc optional). The
bench draws a slider per entry and hands the values to the skill as its call arguments (`args`, strings, as a
decider's arguments are). A skill that declares none gets none.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from roplay.embodiment.profile import HARD_CEILING_RAD_S

OBSTACLE_PREFIX = "bench_"  # the twin body name of a box the bench added (the page draws those itself)
MAX_OBSTACLES = 8
OBSTACLE_REACH_M = 3.0  # an added box's centre stays within this of the robot (x, y); the twin's room is 6 m wide
OBSTACLE_TOP_M = 2.5  # ... and its centre this high at most
MIN_SIDE_M, MAX_SIDE_M = 0.01, 3.0  # a side of an added box
MIN_TIME_SCALE, MAX_TIME_SCALE = 0.25, 200.0  # x slower than the source: what the bench accepts at all
SPEC_LIMIT_PARAMS = 32  # declared parameters a run may set
DECLARED_KEYS = ("min", "max")  # a mapping with both (numbers) is a declared parameter
DETECTED = "detected"  # the scene the robot perceived (an eyes look), beside the scenes made as data
AT_LOOK = "look"  # a start pose: the robot's joints when it took that look (the look's view records them)
# a start pose: the robot's joints as they are now (the console reads them from its live joint feed and sends them as
# the spec's `joints`): the rehearsal Play on robot needs, its way in from where the robot really stands
LIVE = "robot"
MAX_JOINTS = 40  # joints a LIVE start may name (the G2 has 22 + 2 grippers)
JOINT_ABS_MAX_RAD = 6.3  # a joint angle the spec accepts at all (one turn; the profile's safe ranges are far inside)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Obstacle(_Strict):
    """An axis-aligned box in the robot's floor frame (x ahead, y left, z up; metres), as the eyes' BoxMeas."""
    name: str = Field(pattern=r"^[a-z0-9_]{1,24}$")
    x: float = Field(ge=-OBSTACLE_REACH_M, le=OBSTACLE_REACH_M)
    y: float = Field(ge=-OBSTACLE_REACH_M, le=OBSTACLE_REACH_M)
    z: float = Field(ge=0.0, le=OBSTACLE_TOP_M)
    size: Tuple[float, float, float]

    @field_validator("size")
    @classmethod
    def _sides(cls, v):
        if not all(math.isfinite(s) and MIN_SIDE_M <= s <= MAX_SIDE_M for s in v):
            raise ValueError(f"each side of a box is {MIN_SIDE_M}..{MAX_SIDE_M} m")
        return v


class RunSpec(_Strict):
    """One bench run (module doc). Fields a skill's kind does not use are ignored by the run (a gesture has no item;
    an action is timed by its planner). `scene` DETECTED is the space the robot perceived: the eyes look `look`
    (its scene.yaml in the console's data folder, as the console's world view shows it)."""
    skill: str = Field(min_length=3, max_length=120)  # a catalog id: "<registry>/<name>"
    scene: str = Field(min_length=1, max_length=40)
    look: Optional[str] = Field(default=None, pattern=r"^\d{8}_\d{6}$")  # the eyes look of a DETECTED scene
    start: Optional[str] = Field(default=None, max_length=40)  # a gesture's start pose (catalog starts, or AT_LOOK)
    seed: int = Field(default=0, ge=0, le=1_000_000)  # the table's seed
    item: Optional[str] = Field(default=None, max_length=60)  # an action's item (None: the table's first task item)
    speed_class: str = Field(default="near", max_length=20)
    # one joint speed (rad/s) instead of the class (the console's speed slider): the tape re-timed under
    # roplay.factory.gesture.speeds.caps_at; at most the code's hard ceiling. None: the class
    speed_rad_s: Optional[float] = Field(default=None, gt=0.0, le=HARD_CEILING_RAD_S)
    time_scale: Optional[float] = Field(default=None, ge=MIN_TIME_SCALE, le=MAX_TIME_SCALE)  # None: the class's fastest
    params: Dict[str, float] = Field(default_factory=dict)
    obstacles: List[Obstacle] = Field(default_factory=list, max_length=MAX_OBSTACLES)
    # the LIVE start's joints {name: rad} (the robot's, as the console read them); only with start LIVE
    joints: Optional[Dict[str, float]] = None

    @model_validator(mode="after")
    def _ok(self):
        if (self.start == LIVE) != (self.joints is not None):
            raise ValueError(f"a start '{LIVE}' names the robot's joints (joints: {{name: rad}}), and only it does")
        if self.joints is not None:
            if not self.joints or len(self.joints) > MAX_JOINTS:
                raise ValueError(f"joints: 1..{MAX_JOINTS} of them")
            if not all(isinstance(k, str) and 0 < len(k) <= 60 for k in self.joints):
                raise ValueError("joints: names are short strings")
            if not all(math.isfinite(v) and abs(v) <= JOINT_ABS_MAX_RAD for v in self.joints.values()):
                raise ValueError(f"joints: finite angles within +-{JOINT_ABS_MAX_RAD} rad")
        if len(self.params) > SPEC_LIMIT_PARAMS:
            raise ValueError(f"at most {SPEC_LIMIT_PARAMS} parameters")
        if not all(math.isfinite(v) for v in self.params.values()):
            raise ValueError("parameter values are finite numbers")
        names = [o.name for o in self.obstacles]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate obstacle names {names}")
        if (self.scene == DETECTED) != (self.look is not None):
            raise ValueError(f"a {DETECTED} scene names its eyes look (look: <stamp>), and only it does")
        return self


def run_key(spec: RunSpec, manifest_digest: str) -> str:
    """The run's identity: the spec as given (canonical JSON) and the manifest's bytes."""
    body = json.dumps({"spec": spec.model_dump(mode="json"), "manifest": manifest_digest}, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:20]


# --- the params contract ------------------------------------------------------------------------------------------
class ParamSpec(_Strict):
    min: float
    max: float
    default: float
    step: Optional[float] = Field(default=None, gt=0)
    unit: str = ""
    doc: str = ""

    @model_validator(mode="after")
    def _range(self):
        if not (math.isfinite(self.min) and math.isfinite(self.max) and self.min < self.max):
            raise ValueError(f"min {self.min} must be under max {self.max}")
        if not self.min <= self.default <= self.max:
            raise ValueError(f"default {self.default} outside {self.min}..{self.max}")
        return self


def _declared(v: Any) -> bool:
    return isinstance(v, Mapping) and all(isinstance(v.get(k), (int, float)) and not isinstance(v.get(k), bool)
                                          for k in DECLARED_KEYS)


def declared_params(manifest: Mapping[str, Any]) -> Tuple[Dict[str, ParamSpec], List[str]]:
    """({name: ParamSpec} the manifest declares, problems): see the module doc. A declaration that does not hold
    together (min over max, a default outside) is a problem, named, and left out."""
    found: Dict[str, Any] = {}
    params = manifest.get("params") if isinstance(manifest.get("params"), Mapping) else {}
    for k, v in params.items():
        if _declared(v):
            found[str(k)] = v
        elif isinstance(v, Mapping):
            found.update({f"{k2}": v2 for k2, v2 in v.items() if _declared(v2)})
    out: Dict[str, ParamSpec] = {}
    problems: List[str] = []
    for name, v in found.items():
        data = {"default": v["min"], **{k: v[k] for k in ("min", "max", "default", "step", "unit", "doc") if k in v}}
        try:
            out[name] = ParamSpec.model_validate(data)
        except ValueError as e:
            problems.append(f"{name}: {str(e).splitlines()[-1].strip()}"[:200])
    return out, problems


def param_values(declared: Mapping[str, ParamSpec], given: Mapping[str, float]) -> Tuple[Dict[str, float], List[str]]:
    """(every declared parameter's value: the given one, else its default; problems). A value outside its range or a
    name the skill does not declare is a problem: refused, never clipped."""
    problems = [f"{k}: the skill declares no such parameter" for k in given if k not in declared]
    out: Dict[str, float] = {}
    for k, d in declared.items():
        v = float(given.get(k, d.default))
        if not d.min <= v <= d.max:
            problems.append(f"{k}: {v:g} is outside {d.min:g}..{d.max:g}{(' ' + d.unit) if d.unit else ''}")
        out[k] = v
    return out, problems


def as_args(values: Mapping[str, float]) -> Dict[str, str]:
    """The values as a skill's call arguments (strings, as a decider writes them)."""
    return {k: repr(float(v)) for k, v in values.items()}
