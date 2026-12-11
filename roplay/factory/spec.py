"""The factory's task spec: what is asked, with which items, how success is checked, and the route.

Written by the user (or later by the `cant_do` gap log) and kept as `spec.json` in the job folder.
The route is decided when the spec is written and its reason is recorded with it:

- `sim`: rigid items (pick, place, sort, push, drawers, simple insertion, handover). A teacher in
  the twin makes the training data.
- `planner`: rigid pick and place the planner already does. Nothing is trained: the planner itself is the
  skill, registered after it passes the gate in the twin (roplay/factory/planner/).
- `gesture`: a non-contact motion of the body (wave, nod, look around, a pose) taken from video or mocap of a
  person and retargeted to the robot: no items, nothing trained (roplay/factory/gesture/). `items` may be empty.
- `human_data`: food, cloth, tools held in the gripper, anything near a person. No sim teacher; the
  job stops at "needs human demos" (teleop) and says what is needed. Sim is for reach and transport
  only. Anything near a person also sets `safety_review`: a person reviews it before real trials.

    {"task_id": "stack_cups", "request": "stack these cups", "items": ["paper cup"],
     "success_check": "all cups in one stack, upright, nothing on the floor",
     "route": "sim", "route_reason": "rigid cups, pick and place only"}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Route = Literal["sim", "human_data", "planner", "gesture"]
ROUTES = ("sim", "human_data", "planner", "gesture")
NO_ITEM_ROUTES = ("gesture",)  # routes whose tasks handle nothing


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["factory.task/1"] = "factory.task/1"
    task_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_]*$")  # names the job folder and the skill
    request: str  # the request in words, as asked ("stack these cups")
    items: List[str] = Field(default_factory=list)  # the items involved, in words ("paper cup"); none: a gesture only
    success_check: str  # in words; the gate turns it into a sim-state check (a VLM is a second opinion at most)
    route: Route
    route_reason: str  # why this route (recorded, shown in the status)
    source: Literal["user", "cant_do"] = "user"
    safety_review: bool = False  # a person must review it before real trials (anything near a person)
    human_demos_wanted: Optional[int] = Field(default=None, ge=1)  # human_data route: how many demos, if known
    # per-stage settings, keyed by stage name; part of that stage's input hash (changing them re-runs it)
    stage_options: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    notes: str = ""

    @field_validator("request", "success_check", "route_reason")
    @classmethod
    def _words(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must say something (words, not empty)")
        return v.strip()

    @field_validator("items")
    @classmethod
    def _items(cls, v: List[str]) -> List[str]:
        v = [s.strip() for s in v]
        if not all(v):
            raise ValueError("an item is empty")
        return v

    @model_validator(mode="after")
    def _has_items(self):
        if not self.items and self.route not in NO_ITEM_ROUTES:
            raise ValueError(f"items: a {self.route!r} task names at least one item")
        return self

    def core(self) -> Dict[str, Any]:
        """What every stage's inputs depend on (a change here re-runs the whole job)."""
        return {"request": self.request, "items": self.items, "success_check": self.success_check,
                "route": self.route}


def load_spec(path: str | Path) -> TaskSpec:
    """A spec from a .json or .yaml file."""
    p = Path(path)
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        import yaml

        return TaskSpec.model_validate(yaml.safe_load(text))
    return TaskSpec.model_validate(json.loads(text))
