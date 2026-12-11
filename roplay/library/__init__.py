"""The object library and the action library (configs/library/), with schema validation.

    from roplay.library import load_objects, load_actions
    objs = load_objects()      # ObjectLibrary: categories, materials, estimation (the eyes' tier settings)
    acts = load_actions()      # {action name: Action}

Object library (configs/library/objects/): what a thing IS, hardware-agnostic. Category templates
(can, mug, sock roll, ...) with names, a geometry template, physics bands (each with a provenance and
an uncertainty), and semantic affordances. Never per-item answer keys.

Action library (configs/library/actions/): what the robot DOES with its hardware. Per action:
inputs / outputs, pre / postconditions, the success check used today, the safety mode, and the
implementations keyed by (impl id @ version, gripper profile) with their measured twin / real
success rates. Gripper-specific grasp rules live here, keyed by (action, gripper profile, object
category). Descriptive only for now: the skills code doesn't read it yet.

Neither library is ever written online: values change by a reviewed, versioned promotion
(docs/library.md). configs/venues/props.yaml is the twin's ANSWER KEY and is never read here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
LIBRARY_DIR = ROOT / "configs" / "library"
OBJECTS_DIR = LIBRARY_DIR / "objects"
ACTIONS_DIR = LIBRARY_DIR / "actions"

Provenance = Literal["literature", "vlm", "bench", "robot_log", "estimate"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- objects ------------------------------------------------------------------------------------------
class Band(_Strict):
    """One physical quantity: a value, or a [lo, hi] range when the category spans it (a full and an
    empty can look alike). Uncertainty: `std` if given, else (hi - lo) / 4 for a range, else the
    estimation settings' relative std for a single value."""
    value: Optional[float] = None
    range: Optional[Tuple[float, float]] = None
    std: Optional[float] = None
    provenance: Provenance
    source: Optional[str] = None  # citation / file the number came from
    note: Optional[str] = None

    @model_validator(mode="after")
    def _one(self):
        if (self.value is None) == (self.range is None):
            raise ValueError("a band has exactly one of value / range")
        if self.range is not None and not 0 <= self.range[0] <= self.range[1]:
            raise ValueError(f"bad range {self.range}")
        if self.value is not None and self.value < 0:
            raise ValueError("negative value")
        return self

    def legacy(self):
        """value, or [lo, hi] (what the eyes' tiers take)."""
        return self.value if self.value is not None else [self.range[0], self.range[1]]


class Tag(_Strict):
    value: str
    provenance: Provenance = "estimate"


class Geometry(_Strict):
    primitive: Optional[Literal["cylinder", "box", "sphere"]] = None
    nominal_dims: Optional[List[float]] = None  # cylinder [radius, height]; box [x, y, z] full; sphere [radius]
    mesh: Optional[str] = None  # configs/items/<mesh> when there is a vendor / scanned mesh
    provenance: Provenance = "estimate"

    @model_validator(mode="after")
    def _dims(self):
        if self.nominal_dims is not None:
            need = {"cylinder": 2, "box": 3, "sphere": 1}.get(self.primitive or "")
            if need is None or len(self.nominal_dims) != need or min(self.nominal_dims) <= 0:
                raise ValueError(f"nominal_dims {self.nominal_dims} don't fit primitive {self.primitive}")
        return self


class State(_Strict):
    """A discrete state of a category (can: empty | full). Never narrowed automatically."""
    mass_kg: Optional[Band] = None
    friction: Optional[Band] = None
    contents: Optional[Literal["solid", "hollow", "liquid"]] = None
    note: Optional[str] = None


class Category(_Strict):
    names: List[str] = Field(min_length=1)  # lower case; the eyes match them as phrases in a name
    geometry: Geometry = Field(default_factory=Geometry)
    mass_kg: Band
    friction: Band
    rigidity: Tag  # rigid | deformable | soft
    contents: Tag  # solid | hollow | liquid | varies
    states: Dict[str, State] = Field(default_factory=dict)
    affordances: List[str] = Field(default_factory=list)  # semantic: rim, handle, flat_faces, ...
    note: Optional[str] = None

    @model_validator(mode="after")
    def _tags(self):
        if self.rigidity.value not in ("rigid", "deformable", "soft"):
            raise ValueError(f"rigidity {self.rigidity.value}")
        if self.contents.value not in ("solid", "hollow", "liquid", "varies"):
            raise ValueError(f"contents {self.contents.value}")
        return self


class Material(_Strict):
    friction: Band
    density_kg_m3: Band
    words: List[str] = Field(default_factory=list)


class Estimation(_Strict):
    """How the eyes turn a sighting into physics (roplay/perception/eyes/physics.py tiers)."""
    catalogue: Dict[str, float]
    vlm: Dict[str, float]
    default: Dict[str, float]


class ObjectLibrary(_Strict):
    categories: Dict[str, Category]
    materials: Dict[str, Material]
    estimation: Estimation


def _yaml(path: Path) -> Any:
    return yaml.safe_load(path.read_text()) or {}


def _check_dir(d: Path) -> Path:
    d = Path(d).resolve()
    if "venues" in d.parts or d.name == "props.yaml":
        raise ValueError(f"{d}: the library never reads the venues' answer keys")
    return d


def load_objects_from(directory: str | Path = OBJECTS_DIR) -> ObjectLibrary:
    d = _check_dir(Path(directory))
    return ObjectLibrary(categories=_yaml(d / "categories.yaml").get("categories") or {},
                         materials=_yaml(d / "materials.yaml").get("materials") or {},
                         estimation=_yaml(d / "estimation.yaml"))


@lru_cache(maxsize=4)
def _objects_cached(directory: str) -> ObjectLibrary:
    return load_objects_from(directory)


def load_objects(directory: str | Path = OBJECTS_DIR) -> ObjectLibrary:
    return _objects_cached(str(directory))


def item_physics_config(directory: str | Path = OBJECTS_DIR) -> Dict[str, Any]:
    """The object library in the shape the eyes' physics tiers take (the old configs/item_physics.yaml:
    catalogue / vlm / default settings, materials, kinds)."""
    lib = load_objects(directory)
    kinds = {}
    for k, c in lib.categories.items():
        e: Dict[str, Any] = {"words": list(c.names), "mass_kg": c.mass_kg.legacy(), "friction": c.friction.legacy(),
                             "mass_provenance": c.mass_kg.provenance}
        if c.mass_kg.std is not None:
            e["mass_std"] = c.mass_kg.std
        if c.geometry.primitive in ("cylinder", "box"):
            e["shape"] = c.geometry.primitive
        if c.geometry.nominal_dims:
            e["dims"] = list(c.geometry.nominal_dims)
        if c.states:
            e["states"] = {s: st.mass_kg.legacy() for s, st in c.states.items() if st.mass_kg is not None}
        kinds[k] = e
    mats = {m: {"friction": x.friction.legacy(), "density": x.density_kg_m3.legacy(), "words": list(x.words)}
            for m, x in lib.materials.items()}
    est = lib.estimation
    return {"catalogue": dict(est.catalogue), "vlm": dict(est.vlm), "default": dict(est.default),
            "materials": mats, "kinds": kinds}


# --- actions ------------------------------------------------------------------------------------------
class Rate(_Strict):
    """A measured success rate: successes / n on a stated version, with its source. Unknown = null."""
    successes: Optional[int] = None
    n: Optional[int] = None
    version: Optional[str] = None  # commit / date it was measured on
    scope: Optional[str] = None  # what exactly was counted (e.g. "pick + drop in bin, 74 items")
    source: Optional[str] = None
    by_category: Dict[str, Tuple[int, int]] = Field(default_factory=dict)  # category: [successes, n]

    @model_validator(mode="after")
    def _ok(self):
        if (self.successes is None) != (self.n is None):
            raise ValueError("successes and n go together")
        if self.n is not None and not 0 <= self.successes <= self.n:
            raise ValueError("successes > n")
        for k, (s, n) in self.by_category.items():
            if not 0 <= s <= n:
                raise ValueError(f"{k}: {s}/{n}")
        return self


class Implementation(_Strict):
    id: str  # e.g. planner
    version: str  # commit the description is true at
    gripper_profile: str  # configs/robots/<profile>.yaml
    code: List[str] = Field(min_length=1)  # "module:Qualified.name" -- must exist (tests)
    skill_packages: List[str] = Field(default_factory=list)  # configs/skills/<id>.json it uses
    pre_check: bool  # rehearsed in the twin before it runs (safety mode rehearse)
    safety_mode: Optional[Literal["rehearse", "monitor"]] = None  # overrides the action's (e.g. a VLA: monitor)
    safety_guards: Optional[List[str]] = None  # overrides the action's guard list with safety_mode
    twin_eval: List[Rate] = Field(default_factory=list)  # batch twin runs (any implementation, incl. a VLA)
    real: List[Rate] = Field(default_factory=list)
    note: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.id}@{self.version}/{self.gripper_profile}"


class GraspRule(_Strict):
    """A gripper-specific rule, keyed by (action, gripper_profile, object category)."""
    gripper_profile: str
    categories: List[str] = Field(min_length=1)  # object library categories (or a shape class below)
    rule: str
    value: Optional[Dict[str, float]] = None
    provenance: Provenance
    source: str
    enforced_in_code: bool = False


class Safety(_Strict):
    mode: Literal["rehearse", "monitor"]
    guards: List[str] = Field(default_factory=list)  # names from guards.yaml


class Action(_Strict):
    name: str
    summary: str
    tool: Optional[str] = None  # the decider's tool name (roplay/orchestrator/tools.py TOOLS)
    inputs: Dict[str, str] = Field(default_factory=dict)
    outputs: Dict[str, str] = Field(default_factory=dict)
    preconditions: List[str] = Field(default_factory=list)
    postconditions: List[str] = Field(default_factory=list)
    success_check: Dict[str, str] = Field(default_factory=dict)  # backend (twin / real) -> what is checked
    safety: Safety
    implementations: List[Implementation] = Field(default_factory=list)
    grasp_rules: List[GraspRule] = Field(default_factory=list)
    note: Optional[str] = None


class Guard(_Strict):
    summary: str
    code: List[str] = Field(min_length=1)
    modes: List[Literal["rehearse", "monitor"]]
    source: Optional[str] = None


def load_guards(directory: str | Path = ACTIONS_DIR) -> Dict[str, Guard]:
    d = _check_dir(Path(directory))
    return {k: Guard.model_validate(v) for k, v in (_yaml(d / "_guards.yaml").get("guards") or {}).items()}


def load_actions(directory: str | Path = ACTIONS_DIR) -> Dict[str, Action]:
    d = _check_dir(Path(directory))
    guards = load_guards(d)
    out: Dict[str, Action] = {}
    for p in sorted(d.glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        a = Action.model_validate(_yaml(p))
        if a.name != p.stem:
            raise ValueError(f"{p}: name {a.name!r} != file name")
        for mode, gs, who in [(a.safety.mode, a.safety.guards, a.name)] + [
                (i.safety_mode or a.safety.mode, i.safety_guards if i.safety_guards is not None else a.safety.guards, i.key)
                for i in a.implementations]:
            bad = [g for g in gs if g not in guards or mode not in guards[g].modes]
            if bad:
                raise ValueError(f"{p} ({who}): guards {bad} unknown or not for mode {mode}")
        for i in a.implementations:
            if i.pre_check != ((i.safety_mode or a.safety.mode) == "rehearse"):
                raise ValueError(f"{p} ({i.key}): pre_check must be true exactly in safety mode rehearse")
        out[a.name] = a
    return out
