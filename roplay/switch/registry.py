"""The scenario registry for switching (configs/scenarios/switch/<id>.yaml; docs/research/scenario_switch.md).

A switchable scenario is data: which live session runs it (`session`: a configs/scenarios id that holds the job,
prompt, tools and allow list; `kind`: table / social / rally), the models it needs (GPU / CPU, est. sizes, kept warm
or not), the body posture it starts from, the processes it starts on entry, the line of context the brain gets, what
"done" means (for "finish X, then Y"), what a stop word does (stay, or go back to the stashed scenario), whether
leaving it keeps its session (stash) and where it may switch to.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
SWITCH_DIR = ROOT / "configs" / "scenarios" / "switch"
ALIASES = {"demo1": "demo1_tabletop", "cleanup": "demo1_tabletop", "tabletop": "demo1_tabletop", "idle": "social",
           "follow_me": "follow", "nav": "go_to", "pingpong": "ping_pong", "table_tennis": "ping_pong"}
BACK = "back"  # switch_scenario(to="back"): the stashed scenario, else social


class ModelSpec(BaseModel):
    name: str
    device: Literal["gpu", "cpu"] = "cpu"
    mem_gb: float = 0.0
    cpu_cores: float = 0.0
    load_s: float = 0.0  # declared cold start (est. until measured); the pool logs the measured one
    keep_warm: bool = False  # left loaded when the scenario is left (evicted only for room)
    owner: Literal["pool", "process"] = "pool"  # process: its process loads it (the rally stack's own subprocess)
    loader: Optional[str] = None  # "module:function" -> a handle (close() on unload); None: declared only
    note: str = ""


class ProcSpec(BaseModel):
    name: str
    how: Literal["nav", "rally_stack"]
    tool: str = ""  # how: nav -> the NavTools call (follow, go_to, find)
    args: Dict[str, str] = Field(default_factory=dict)
    parts: List[str] = Field(default_factory=list)
    stages: List[str] = Field(default_factory=list)
    mode: Literal["dry", "twin", "real"] = "dry"
    dry_stage_s: Dict[str, float] = Field(default_factory=dict)


class Posture(BaseModel):
    name: str = "none"
    est_s: float = 0.0
    note: str = ""


class ScenarioSpec(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]{1,40}$")
    session: str  # configs/scenarios/<session>.yaml
    kind: Literal["table", "social", "rally"]
    nav: bool = False
    display: str = ""
    words: List[str] = Field(default_factory=list)
    context: str = ""
    done_when: Literal["todo", "processes", "never"] = "processes"
    on_stop: Literal["stay", "back"] = "stay"
    stash: Literal["keep", "drop"] = "drop"
    posture: Posture = Field(default_factory=Posture)
    models: List[ModelSpec] = Field(default_factory=list)
    processes: List[ProcSpec] = Field(default_factory=list)
    allow: Optional[List[str]] = None  # None: the session scenario's own allow list
    switch_to: List[str] = Field(default_factory=list)

    @property
    def session_key(self) -> str:
        """Scenarios with the same key share one live session (follow / find / go_to / social: one SocialLive)."""
        return f"{self.session}{'+nav' if self.nav else ''}"


class Budget(BaseModel):
    gpu_mem_gb: float = 40.0
    cpu_cores: float = 2.1
    resident: List[ModelSpec] = Field(default_factory=list)


class Registry:
    def __init__(self, folder: Path = SWITCH_DIR):
        self.folder = Path(folder)
        self.specs: Dict[str, ScenarioSpec] = {}
        for p in sorted(self.folder.glob("*.yaml")):
            if p.stem.startswith("_"):
                continue
            s = ScenarioSpec.model_validate(yaml.safe_load(p.read_text()) or {})
            if s.id != p.stem:
                raise ValueError(f"{p.name}: id {s.id!r} is not the file's name")
            self.specs[s.id] = s
        b = self.folder / "_budget.yaml"
        self.budget = Budget.model_validate(yaml.safe_load(b.read_text()) or {}) if b.exists() else Budget()
        bad = [f"{s.id} -> {t}" for s in self.specs.values() for t in s.switch_to if t not in self.specs]
        if bad:
            raise ValueError(f"switch_to names no scenario: {bad}")

    def ids(self) -> List[str]:
        return list(self.specs)

    def get(self, name: str) -> ScenarioSpec:
        sid = self.resolve(name)
        if sid is None:
            raise KeyError(f"no switchable scenario {name!r} ({', '.join(self.specs)})")
        return self.specs[sid]

    def resolve(self, name: str) -> Optional[str]:
        """An id, an alias, a session scenario id ("cleanup") or one of a scenario's words ("ping pong"); else None."""
        w = " ".join(str(name or "").lower().replace("-", " ").split())
        key = w.replace(" ", "_")
        if key in self.specs:
            return key
        if key in ALIASES:
            return ALIASES[key]
        hits = [s.id for s in self.specs.values() for word in s.words if word in w]
        return hits[0] if hits else None


_REG: Optional[Registry] = None


def registry() -> Registry:
    global _REG
    if _REG is None:
        _REG = Registry()
    return _REG
