"""Persona loading (Hothead / Rookie / Slacker); schema lives in roplay.storage.schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import yaml

from roplay.storage.schemas import PersonaProfile

PERSONA_DIR = Path(__file__).resolve().parents[2] / "configs" / "personas"
PERSONAS = ("hothead", "rookie", "slacker")


def load_persona(name_or_path: str | Path) -> PersonaProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = PERSONA_DIR / f"{name_or_path}.yaml"
    return PersonaProfile.model_validate(yaml.safe_load(p.read_text()))


def load_all() -> Dict[str, PersonaProfile]:
    return {n: load_persona(n) for n in PERSONAS}
