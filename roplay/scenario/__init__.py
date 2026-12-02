"""Scenarios: a ready-to-run setup -- role + persona + venue + what's on the tables, with an optional
scripted customer, success checks and run options (configs/scenarios/<id>.yaml;
docs/persona_role_scenario.md). Go live starts one; the sim and the bench play the scripted ones.

Picking a role and a persona with no scenario is the ad-hoc ``live`` scenario (``adhoc``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIR = ROOT / "configs" / "scenarios"


class Line(BaseModel):
    """One scripted customer line: said at a time (s from the start) or when the robot's activity
    starts with ``tool:stage`` ("pick:lift") -- ``roplay.orchestrator.reflex.ScriptedCustomer``."""

    at: Union[float, str] = 0.0
    say: str

    @field_validator("at")
    @classmethod
    def _trigger(cls, v):
        if isinstance(v, str) and not v.replace("_", "").replace(":", "").isalnum():
            raise ValueError(f"a trigger is a time or tool:stage, not {v!r}")
        if isinstance(v, (int, float)) and v < 0:
            raise ValueError("a time trigger is >= 0")
        return v


class Checks(BaseModel):
    """What success means (sim grader / bench; Setup's after-run card). Empty = nothing checked."""

    served: List[List[str]] = Field(default_factory=list)  # each hand-over's menu words, in order
    first_words_s: Optional[float] = Field(default=None, gt=0)  # every reply's first audio within this
    persona_way: bool = False  # a changed order's held item ended up where this persona puts it


class Options(BaseModel):
    """This scenario's run settings, over the console's session settings."""

    brain: Literal["tools", "llm", "echo"] = "tools"  # tools = the robot's Brain (decider on Edge-LLM)
    greet: Literal["auto", "on", "off"] = "auto"      # auto: the persona's greets_first
    filler_after_s: float = Field(default=0.8, ge=0.0, le=5.0)  # 0 = no fillers
    speculative_start: bool = True                     # start the brain on the peeked transcript
    endpoint: Optional[Literal["smart", "silence"]] = None  # None: the console's
    # demo 1 (role table_clear): the table job on a simulated robot or the real arm, and what's on
    # the table (a measured scene.yaml; re-capture it before every real run)
    arm: Literal["twin", "real"] = "twin"
    table_scene: str = "data/robot/a4/demo_table.yaml"

    @field_validator("greet", mode="before")
    @classmethod
    def _yaml_bool(cls, v):  # YAML reads a bare on / off as true / false
        return {True: "on", False: "off"}.get(v, v) if isinstance(v, bool) else v


class ScenarioProfile(BaseModel):
    scenario_id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    display_name: str
    summary: str = ""
    role: str
    persona: str = "default"    # the default; Setup can swap it
    venue: Optional[str] = None  # None: demo_booth
    # station -> {item kind: count} (+ "seed": int); empty = the venue's ranges (configs/venues/roles.yaml)
    scene: Dict[str, Any] = Field(default_factory=dict)
    customer: List[Line] = Field(default_factory=list)  # empty = a real person talks
    checks: Checks = Field(default_factory=Checks)
    options: Options = Field(default_factory=Options)
    persona_overrides: Dict[str, Any] = Field(default_factory=dict)  # sparse persona settings, this run only

    @property
    def live(self) -> bool:
        """A real person talks (no script)."""
        return not self.customer

    def script(self) -> List[Tuple[Union[float, str], str]]:
        """The customer lines as ``ScriptedCustomer`` takes them."""
        return [(ln.at, ln.say) for ln in self.customer]

    @model_validator(mode="after")
    def _resolves(self):
        problems = check_refs(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self


def check_refs(sc: ScenarioProfile) -> List[str]:
    """What doesn't exist: the role, persona, venue, a scene station, a served word, an override."""
    from roplay.persona import load_persona, persona_ids
    from roplay.role import ROLE_DIR, load_role

    out: List[str] = []
    if not (ROLE_DIR / f"{sc.role}.yaml").exists():
        return [f"no role {sc.role!r}"]
    role = load_role(sc.role)
    if sc.persona not in persona_ids():
        out.append(f"no persona {sc.persona!r}")
    elif sc.persona_overrides:
        try:
            load_persona(sc.persona, sc.persona_overrides)
        except Exception as e:  # noqa: BLE001
            out.append(f"persona_overrides: {str(e)[:200]}")
    venue = sc.venue or "demo_booth"
    vpath = ROOT / "configs" / "venues" / f"{venue}.yaml"
    if not vpath.exists():
        out.append(f"no venue {venue!r}")
    else:
        stations = set((yaml.safe_load(vpath.read_text()) or {}).get("stations") or {})
        kinds_cfg = yaml.safe_load((ROOT / "configs" / "venues" / "roles.yaml").read_text()) or {}
        kinds = {k for v in kinds_cfg.values() if isinstance(v, dict) for part in ("items", "clutter")
                 for k in (v.get(part) or {})}
        for st, items in sc.scene.items():
            if st == "seed":
                if not isinstance(items, int):
                    out.append("scene.seed: an integer")
                continue
            if st not in stations:
                out.append(f"scene: no station {st!r} in {venue}")
            elif not isinstance(items, dict) or not all(isinstance(n, int) and 0 <= n <= 10 for n in items.values()):
                out.append(f"scene.{st}: item kind -> count (0-10)")
            elif set(items) - kinds:
                out.append(f"scene.{st}: unknown items {sorted(set(items) - kinds)} (configs/venues/roles.yaml)")
    for order in sc.checks.served:
        bad = [w for w in order if w not in role.menu]
        if bad:
            out.append(f"checks.served: {bad} not on the {role.role_id} menu")
    return out


def scenario_ids() -> List[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def load_scenario(name_or_path: str | Path) -> ScenarioProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = SCENARIO_DIR / f"{name_or_path}.yaml"
    return ScenarioProfile.model_validate(yaml.safe_load(p.read_text()) or {})


def load_all() -> Dict[str, ScenarioProfile]:
    return {n: load_scenario(n) for n in scenario_ids()}


def adhoc(role: str, persona: str) -> ScenarioProfile:
    """A role and a persona picked in Setup with no scenario: live, the default options, no checks."""
    return ScenarioProfile(scenario_id="live", display_name="Live", role=role, persona=persona)


def persona_of(sc: ScenarioProfile, persona: Optional[str] = None, edits: Optional[Dict[str, Any]] = None):
    """The persona this scenario runs (``persona`` swaps it), with the operator's ``edits`` and the
    scenario's own overrides on top."""
    from roplay.persona import deep_merge, load_persona

    return load_persona(persona or sc.persona, deep_merge(edits or {}, sc.persona_overrides))
