"""Skill library: loads SkillPackages (hand-written in configs/skills/ until Vid2Sim delivers)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from roplay.storage.schemas import SkillPackage

SKILL_DIR = Path(__file__).resolve().parents[2] / "configs" / "skills"


def load_skill(path: str | Path) -> SkillPackage:
    return SkillPackage.model_validate(json.loads(Path(path).read_text()))


def load_library(directory: str | Path = SKILL_DIR) -> Dict[str, SkillPackage]:
    skills = {}
    for p in sorted(Path(directory).glob("*.json")):
        s = load_skill(p)
        if s.skill_id in skills:
            raise ValueError(f"duplicate skill_id {s.skill_id} in {p}")
        skills[s.skill_id] = s
    return skills
