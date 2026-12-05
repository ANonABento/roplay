"""Scenarios: what the robot does (configs/scenarios/<id>.yaml; docs/persona_role_scenario.md).

Two independent choices make a run: a scenario (the job: prompt, items, rules, tools, boosted words,
venue, what's on the tables, run options, scripted tests) and a persona (who the robot is,
configs/personas). Any persona works with any scenario.

There are four: ``default`` (chat only, no arm), ``fast_food``, ``cleanup``, ``ping_pong``. The job
part of a scenario (``job:``) is what used to be a role file; old role and scenario names still
resolve (``resolve``, ``ROLE_ALIASES``, ``SCENARIO_ALIASES``) with a deprecation line in the log.
Roles nobody runs are parked in configs/_parked/roles (benchmarks load them by name; nothing lists them).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIR = ROOT / "configs" / "scenarios"
PARKED_DIR = ROOT / "configs" / "_parked" / "roles"
DEFAULT_SCENARIO = "fast_food"  # the MVP's job, what load_role() with no name gives
log = logging.getLogger("roplay.scenario")

# old names -> the scenario that now holds the job (12-04: roles folded into scenarios)
ROLE_ALIASES = {"default": "default", "fast_food_counter": "fast_food", "table_clear": "cleanup",
                "tidy_up": "cleanup", "ping_pong": "ping_pong"}
SCENARIO_ALIASES = {"chat_only": "default", "counter_live": "fast_food", "counter_rush": "fast_food",
                    "counter_change_of_mind": "fast_food", "table_live": "cleanup", "tidy_live": "cleanup",
                    "ping_pong_live": "ping_pong"}


class Job(BaseModel):
    """The work itself, the brain's half of a scenario (was configs/roles/<id>.yaml). ``role_id`` and
    ``display_name`` are the scenario's (filled in by the loader); the rest is the scenario's ``job:``."""

    role_id: str = ""
    display_name: str = ""
    system_prompt: str  # the job and the setting, in the robot's second person
    greeting: str = ""
    vocab: List[str] = Field(default_factory=list)  # boosted word lists, configs/vocab/<name>.yaml
    hotwords: List[str] = Field(default_factory=list)  # extra boosted words for this job only
    # what can be asked for: word -> the item label perception reports ("fries" -> "fry carton").
    # The brain's order tool only accepts these words; another job is another menu.
    menu: Dict[str, str] = Field(default_factory=dict)
    # how the job is done, so no code names it: where asked-for items go ("tray": onto the tray at
    # the station that has one, then handed over; "bin": thrown away; or a station name), and what
    # finishes a request ("hand_over" slides the tray over; "none": done once everything is there).
    deliver: str = "tray"
    finish: str = "hand_over"
    words: Dict[str, str] = Field(default_factory=lambda: {"request": "order", "items": "menu"})
    rules: str = ""  # the job's own working rules for the decider (the general ones are in the brain)
    # where things are: station -> the item label kept there ("fries" -> "fry carton"); empty = one
    # station per menu word. `home`: where the robot works (the tray is there); `bin_at`: the bin.
    stations: Dict[str, str] = Field(default_factory=dict)
    # the job's own simple actions: tool name -> what it does ("put_lid": "Put lids on the hot drinks
    # on the tray."). Each becomes a tool with no arguments; the backend runs it as `do(name)` (a
    # backend that can't do it refuses -- a gap for the log, not a crash).
    actions: Dict[str, str] = Field(default_factory=dict)
    home: str = "counter"
    bin_at: str = "trash"

    def station_items(self) -> Dict[str, str]:
        return dict(self.stations) or {w: lab for w, lab in self.menu.items()}

    def places(self) -> List[str]:
        return [self.home] + list(self.station_items()) + [self.bin_at] + \
            ([self.deliver] if self.deliver not in ("tray", "bin", self.home) else [])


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
    """What success means (sim grader / bench). Empty = nothing checked."""

    served: List[List[str]] = Field(default_factory=list)  # each hand-over's menu words, in order
    first_words_s: Optional[float] = Field(default=None, gt=0)  # every reply's first audio within this
    persona_way: bool = False  # a changed order's held item ended up where this persona puts it


class Test(BaseModel):
    """A scripted customer and what success means, for the sim and the bench (not Go live)."""

    test_id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    summary: str = ""
    persona: Optional[str] = None  # the persona it was written for; None = any
    scene: Dict[str, Any] = Field(default_factory=dict)  # over the scenario's
    customer: List[Line] = Field(default_factory=list)
    checks: Checks = Field(default_factory=Checks)

    def script(self) -> List[Tuple[Union[float, str], str]]:
        """The customer lines as ``ScriptedCustomer`` takes them."""
        return [(ln.at, ln.say) for ln in self.customer]


class Options(BaseModel):
    """This scenario's run settings, over the console's session settings."""

    brain: Literal["tools", "llm", "echo"] = "tools"  # tools = the robot's Brain (decider on Edge-LLM)
    greet: Literal["auto", "on", "off"] = "auto"      # auto: the persona's greets_first
    filler_after_s: float = Field(default=0.8, ge=0.0, le=5.0)  # 0 = no fillers
    speculative_start: bool = True                     # start the brain on the peeked transcript
    endpoint: Optional[Literal["smart", "silence"]] = None  # None: the console's
    # the arm (cleanup, ping_pong): the default for Go live (Setup picks twin / real per run), and for
    # cleanup what's on the table (a measured scene.yaml; re-capture it before every real run)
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
    job: Job
    venue: Optional[str] = None  # configs/venues/<venue>.yaml; None: demo_booth
    # station -> {item kind: count} (+ "seed": int); empty = the venue's ranges (configs/venues/roles.yaml)
    scene: Dict[str, Any] = Field(default_factory=dict)
    options: Options = Field(default_factory=Options)
    tests: List[Test] = Field(default_factory=list)  # scripted customers for the sim / bench
    persona_overrides: Dict[str, Any] = Field(default_factory=dict)  # sparse persona settings, this run only

    @model_validator(mode="before")
    @classmethod
    def _job_names(cls, d):
        if isinstance(d, dict) and isinstance(d.get("job"), dict):
            d = {**d, "job": {**d["job"], "role_id": d.get("scenario_id", ""), "display_name": d.get("display_name", "")}}
        return d

    def test(self, test_id: str) -> Test:
        t = next((t for t in self.tests if t.test_id == test_id), None)
        if t is None:
            raise KeyError(f"{self.scenario_id} has no test {test_id!r} ({[t.test_id for t in self.tests]})")
        return t

    @model_validator(mode="after")
    def _resolves(self):
        problems = check_refs(self)
        if problems:
            raise ValueError("; ".join(problems))
        return self


def _scene_problems(scene: Dict[str, Any], venue: str, where: str = "scene") -> List[str]:
    out: List[str] = []
    vpath = ROOT / "configs" / "venues" / f"{venue}.yaml"
    stations = set((yaml.safe_load(vpath.read_text()) or {}).get("stations") or {})
    kinds_cfg = yaml.safe_load((ROOT / "configs" / "venues" / "roles.yaml").read_text()) or {}
    kinds = {k for v in kinds_cfg.values() if isinstance(v, dict) for part in ("items", "clutter")
             for k in (v.get(part) or {})}
    for st, items in scene.items():
        if st == "seed":
            if not isinstance(items, int):
                out.append(f"{where}.seed: an integer")
            continue
        if st not in stations:
            out.append(f"{where}: no station {st!r} in {venue}")
        elif not isinstance(items, dict) or not all(isinstance(n, int) and 0 <= n <= 10 for n in items.values()):
            out.append(f"{where}.{st}: item kind -> count (0-10)")
        elif set(items) - kinds:
            out.append(f"{where}.{st}: unknown items {sorted(set(items) - kinds)} (configs/venues/roles.yaml)")
    return out


def check_refs(sc: ScenarioProfile) -> List[str]:
    """What doesn't exist: the venue, a scene station or item, a test's persona or served word, an override."""
    from roplay.persona import load_persona, persona_ids

    out: List[str] = []
    if sc.persona_overrides:
        try:
            load_persona("default", sc.persona_overrides)
        except Exception as e:  # noqa: BLE001
            out.append(f"persona_overrides: {str(e)[:200]}")
    venue = sc.venue or "demo_booth"
    if not (ROOT / "configs" / "venues" / f"{venue}.yaml").exists():
        return out + [f"no venue {venue!r}"]
    out += _scene_problems(sc.scene, venue)
    for t in sc.tests:
        if t.persona and t.persona not in persona_ids():
            out.append(f"tests.{t.test_id}: no persona {t.persona!r}")
        out += _scene_problems(t.scene, venue, f"tests.{t.test_id}.scene")
        for order in t.checks.served:
            bad = [w for w in order if w not in sc.job.menu]
            if bad:
                out.append(f"tests.{t.test_id}.checks.served: {bad} not on the {sc.scenario_id} menu")
    return out


def scenario_ids() -> List[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def resolve(scenario: Optional[str] = None, role: Optional[str] = None) -> str:
    """The scenario id for a run from a new or an old name (--scenario / --role, the console):
    a scenario id as is; an old scenario or role name mapped, with a deprecation line."""
    ids = scenario_ids()
    if scenario and scenario != "live":
        if scenario in ids:
            return scenario
        if scenario in SCENARIO_ALIASES:
            log.warning("[scenario] %r is deprecated: it is now the %r scenario (docs/persona_role_scenario.md)",
                        scenario, SCENARIO_ALIASES[scenario])
            return SCENARIO_ALIASES[scenario]
        raise ValueError(f"no scenario {scenario!r} (configs/scenarios: {', '.join(ids)})")
    if role:
        if role in ids:
            return role
        if role in ROLE_ALIASES:
            log.warning("[scenario] role %r is deprecated: it is now the %r scenario (docs/persona_role_scenario.md)",
                        role, ROLE_ALIASES[role])
            return ROLE_ALIASES[role]
        raise ValueError(f"no scenario for role {role!r} (configs/scenarios: {', '.join(ids)})")
    return DEFAULT_SCENARIO


def load_scenario(name_or_path: str | Path) -> ScenarioProfile:
    p = Path(name_or_path)
    if not p.suffix:
        name = str(name_or_path)
        p = SCENARIO_DIR / f"{name if (SCENARIO_DIR / f'{name}.yaml').exists() else resolve(name)}.yaml"
    return ScenarioProfile.model_validate(yaml.safe_load(p.read_text()) or {})


def load_all() -> Dict[str, ScenarioProfile]:
    return {n: load_scenario(n) for n in scenario_ids()}


def load_job(name_or_path: str | Path = DEFAULT_SCENARIO) -> Job:
    """The job a brain runs: a scenario's (by id or file), a parked role's (configs/_parked/roles, for
    the benchmarks), a role file by path, or an old role name (mapped to its scenario, logged)."""
    p = Path(name_or_path)
    if p.suffix:
        d = yaml.safe_load(p.read_text()) or {}
        if "scenario_id" in d:
            return ScenarioProfile.model_validate(d).job
        return Job.model_validate(d)
    name = str(name_or_path)
    if (SCENARIO_DIR / f"{name}.yaml").exists():
        return load_scenario(name).job
    if (PARKED_DIR / f"{name}.yaml").exists():
        return Job.model_validate(yaml.safe_load((PARKED_DIR / f"{name}.yaml").read_text()))
    return load_scenario(resolve(role=name)).job


def persona_of(sc: ScenarioProfile, persona: str = "default", edits: Optional[Dict[str, Any]] = None):
    """The persona a run of this scenario gets: ``persona`` with the operator's ``edits`` and the
    scenario's own overrides on top."""
    from roplay.persona import deep_merge, load_persona

    return load_persona(persona, deep_merge(edits or {}, sc.persona_overrides))
