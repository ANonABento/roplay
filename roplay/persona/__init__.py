"""Personas: who the robot is, in any job (configs/personas/<id>.yaml; schema in roplay.storage.schemas,
definitions in docs/persona_role_scenario.md). Any file in the folder is a persona; the operator's
edits and copies ($ROPLAY_DATA/persona_edits.json) go on top with ``apply_edits``."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from roplay.storage.schemas import PersonaProfile

PERSONA_DIR = Path(__file__).resolve().parents[2] / "configs" / "personas"
ALIASES = {"slacker": "burnout"}  # old ids (bake-off results, scripts) -> the file


def persona_ids() -> List[str]:
    return sorted(p.stem for p in PERSONA_DIR.glob("*.yaml"))


def persona_dict(name: str) -> Dict[str, Any]:
    """The raw YAML of a persona ({} when there is no such file)."""
    name = ALIASES.get(name, name)
    p = PERSONA_DIR / f"{name}.yaml"
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    """``over`` on ``base``, dict by dict (lists and values are replaced)."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_persona(name_or_path: str | Path, overrides: Optional[Dict[str, Any]] = None) -> PersonaProfile:
    """A persona by id or path; ``overrides`` = sparse settings on top (an operator's edit, a scenario's)."""
    p = Path(name_or_path)
    if p.suffix:
        d = yaml.safe_load(p.read_text()) or {}
    else:
        d = persona_dict(str(name_or_path))
        if not d:
            raise FileNotFoundError(f"no persona {name_or_path!r} in {PERSONA_DIR}")
    if overrides:
        d = deep_merge(PersonaProfile.model_validate(d).model_dump(), overrides)
    return PersonaProfile.model_validate(d)


def load_all() -> Dict[str, PersonaProfile]:
    return {n: load_persona(n) for n in persona_ids()}
