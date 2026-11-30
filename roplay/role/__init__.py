"""Roles: what job the robot is doing and where (configs/roles/*.yaml).

Kept apart from the persona (how it behaves, configs/personas) and the voice (how it sounds,
configs/voices.yaml), so the same stack runs any job: the fast-food counter is the MVP's role,
a reception desk or a shop floor is another YAML file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import yaml
from pydantic import BaseModel, Field

ROLE_DIR = Path(__file__).resolve().parents[2] / "configs" / "roles"
DEFAULT_ROLE = "fast_food_counter"  # the MVP


class RoleProfile(BaseModel):
    role_id: str
    display_name: str
    system_prompt: str  # the job and the setting, in the robot's second person
    greeting: str = ""
    vocab: List[str] = Field(default_factory=list)  # boosted word lists, configs/vocab/<name>.yaml
    hotwords: List[str] = Field(default_factory=list)  # extra words for this role only
    # what can be ordered: menu word -> the item label perception reports ("fries" -> "fry carton").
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


def load_role(name_or_path: str | Path = DEFAULT_ROLE) -> RoleProfile:
    p = Path(name_or_path)
    if not p.suffix:
        p = ROLE_DIR / f"{name_or_path}.yaml"
    return RoleProfile.model_validate(yaml.safe_load(p.read_text()))
