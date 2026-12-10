"""The brain's tool list from the skill registry's manifests (prototype; the live list is tools.py's TOOLS).

    from roplay.orchestrator.next.skilltools import load_offered, skill_tools, offer, Situation
    tools = skill_tools(load_offered())                                  # one SkillTool per manifest
    o = offer(tools, Situation("agibot_g2_omnipicker"), builtin=tb.specs)
    o.specs      # {tool name: ToolSpec} the decider is shown (an action's name, never two skills for one action)
    o.runs       # {tool name: the skill chosen to run it}
    o.gestures   # skills with no goal: offered as clips of the one `act` tool, and to the body-language lane
    o.hidden     # {skill: why it is not offered}

Three manifest fields are proposed here and read by `OfferedManifest` (a subclass, so today's manifests load
unchanged): `purpose` (action | gesture), `gate` (the factory gate's verdict) and `reports` (the receipt data a
refusal carries for the decider). The design doc has the diff that moves them into `SkillManifest`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, List, Literal, Mapping, Optional, Sequence, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from roplay.library import Rate
from roplay.orchestrator.tools import Arg, ToolSpec
from roplay.skills.manifest import ManifestError, Needs, SkillManifest
from roplay.skills.registry import MANIFEST_DIR

HANDWRITTEN = "handwritten"  # Provenance.job of code a person wrote (roplay.skills.manifest.Provenance)
ARM_PREFIX = "arm:"  # Commands.joints: "arm:<name>" = every joint of that profile arm
# the lower end of the 95 % interval on a measured rate ranks skills: 70/90 beats 1/1
CONFIDENCE_Z = 1.96
Purpose = Literal["action", "gesture"]
Verdict = Literal["pass", "fail", "none"]


class GateRecord(BaseModel):
    """What the factory gate said about this version (proposed manifest field `gate`)."""
    model_config = ConfigDict(extra="forbid")
    verdict: Verdict
    job: Optional[str] = None
    report: Optional[str] = None  # path of the gate's report in the job folder


class OfferedManifest(SkillManifest):
    """A SkillManifest plus the three proposed fields."""
    # action: has a goal the receipt can be checked against (an item moved); gesture: none (a wave, a nod)
    purpose: Purpose = "action"
    gate: Optional[GateRecord] = None
    # dotted paths into Receipt.data that a failed / refused run reports to the decider ("cause.bound")
    reports: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _gesture_has_no_goal(self):
        if self.purpose == "gesture":
            if self.action is not None:
                raise ValueError(f"a gesture implements no action (action: {self.action!r})")
            if items := [a.name for a in self.args if a.kind == "item"]:
                raise ValueError(f"a gesture handles no item (item arguments: {items})")
        return self


def load_offered(directory: str | Path = MANIFEST_DIR) -> List[OfferedManifest]:
    """Every manifest in the registry's folder (the registry's own rule: files starting with "_" are skipped)."""
    out = []
    for p in sorted(Path(directory).glob("*.yaml")):
        if p.name.startswith("_"):
            continue
        try:
            out.append(OfferedManifest.model_validate(yaml.safe_load(p.read_text())))
        except ValueError as e:
            raise ManifestError(f"{p}: {e}") from None
    return out


def gate_verdict(m: SkillManifest) -> Verdict:
    """The gate's verdict: the manifest's `gate` field when it has one. Without it (every manifest today), what
    the files can show: a manifest written by a factory job with measured rates passed, since the register stage
    writes only then (roplay/factory/planner/stages.py RegisterSkill); anything else has no verdict."""
    gate = getattr(m, "gate", None)
    if gate is not None:
        return gate.verdict
    measured = any(r.n for v in m.verified_embodiments.values() for r in v.twin_eval + v.real)
    return "pass" if m.provenance.job != HANDWRITTEN and measured else "none"


@dataclass(frozen=True)
class Situation:
    """What a choice between skills depends on."""
    embodiment_id: str
    real: bool = False  # the real robot (then real rates rank, and a monitor skill needs real_ok)
    holding: Optional[str] = None
    cameras: Optional[FrozenSet[str]] = None  # the robot's cameras; None = not checked
    category: Optional[str] = None  # the item's object-library category, when known
    require_gate: bool = True  # only skills with a passing gate verdict are offered


@dataclass(frozen=True)
class SkillTool:
    """One skill as the brain's harness sees it: the decider-facing spec plus what choosing needs."""
    spec: ToolSpec  # name, summary, args -- the same ToolSpec SkillRegistry.tool_specs() makes
    action: Optional[str]
    purpose: Purpose
    needs: Needs
    safety_mode: str
    guards: Tuple[str, ...]
    joints: Tuple[str, ...]  # what it may command (Commands.joints): its body parts
    end_effectors: Tuple[str, ...]
    verified: Mapping[str, Tuple[Rate, ...]]  # embodiment -> the twin rates of this version
    real: Mapping[str, Tuple[Rate, ...]]
    real_ok: FrozenSet[str]  # embodiments a person cleared
    gate: Verdict
    reports: Tuple[str, ...]
    version: str = "0"

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def tool(self) -> str:
        """The name the decider calls: the action it implements, else its own."""
        return self.action or self.name


def skill_tool(m: SkillManifest) -> SkillTool:
    ver = m.verified_embodiments
    return SkillTool(
        spec=ToolSpec(m.name, m.summary, tuple(Arg(a.name, a.kind, a.desc) for a in m.args)),
        action=m.action, purpose=getattr(m, "purpose", "action"), needs=m.needs, safety_mode=m.safety.mode,
        guards=tuple(m.safety.guards), joints=tuple(m.commands.joints), end_effectors=tuple(m.commands.end_effectors),
        verified={e: tuple(r for r in v.twin_eval if r.version in (None, m.version)) for e, v in ver.items()},
        real={e: tuple(r for r in v.real if r.version in (None, m.version)) for e, v in ver.items()},
        real_ok=frozenset(e for e, v in ver.items() if v.real_ok), gate=gate_verdict(m),
        reports=tuple(getattr(m, "reports", ())), version=m.version)


def skill_tools(manifests: Sequence[SkillManifest]) -> List[SkillTool]:
    return [skill_tool(m) for m in manifests]


# --- choosing between skills ----------------------------------------------------------------------------------
def why_not(t: SkillTool, s: Situation) -> Optional[str]:
    """Why skill `t` is not a candidate in situation `s` (None: it is). The registry's own check
    (SkillRegistry.check) still runs before anything moves; this only decides what is offered."""
    if s.embodiment_id not in t.verified:
        return f"not verified on {s.embodiment_id} (only on {', '.join(sorted(t.verified)) or 'nothing'})"
    if s.require_gate and t.gate != "pass":
        return "no gate pass on record" if t.gate == "none" else "failed its gate"
    if s.cameras is not None and (miss := [c for c in t.needs.cameras if c not in s.cameras]):
        return f"needs cameras this robot doesn't have: {', '.join(miss)}"
    if s.category is not None and t.needs.items and s.category not in t.needs.items:
        return f"not made for {s.category} (made for {', '.join(t.needs.items)})"
    if t.needs.hand == "empty" and s.holding:
        return f"needs an empty hand (holding {s.holding})"
    if t.needs.hand == "holding" and not s.holding:
        return "needs something in the hand"
    if s.real and t.safety_mode == "monitor" and s.embodiment_id not in t.real_ok:
        return "not cleared for the real robot (monitor mode, real_ok false)"
    return None


def _pooled(rates: Sequence[Rate], category: Optional[str]) -> Tuple[int, int]:
    """(successes, n) over `rates`; for `category` alone when every measured rate reports it."""
    measured = [r for r in rates if r.n]
    if category is not None and measured and all(category in r.by_category for r in measured):
        return (sum(r.by_category[category][0] for r in measured), sum(r.by_category[category][1] for r in measured))
    return sum(r.successes for r in measured), sum(r.n for r in measured)


def lower_bound(successes: int, n: int, z: float = CONFIDENCE_Z) -> float:
    """The Wilson interval's lower end on successes / n (0 when nothing was measured)."""
    if n <= 0:
        return 0.0
    p, z2 = successes / n, z * z
    return max(0.0, (p + z2 / (2 * n) - z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n))


def evidence(t: SkillTool, s: Situation) -> Tuple[int, int, str]:
    """(successes, n, "real" | "twin") that ranks `t` in `s`: real trials on the real robot when there are any,
    else the twin's."""
    if s.real:
        ok, n = _pooled(t.real.get(s.embodiment_id, ()), s.category)
        if n:
            return ok, n, "real"
    ok, n = _pooled(t.verified.get(s.embodiment_id, ()), s.category)
    return ok, n, "twin"


def rank(candidates: Sequence[SkillTool], s: Situation) -> List[SkillTool]:
    """Best first: the surest measured rate, then a rehearsed skill before a monitored one, then by name."""
    def key(t: SkillTool):
        ok, n, _ = evidence(t, s)
        return (-lower_bound(ok, n), t.safety_mode != "rehearse", t.name)
    return sorted(candidates, key=key)


@dataclass
class Offer:
    specs: Dict[str, ToolSpec] = field(default_factory=dict)  # what the decider is shown, by tool name
    runs: Dict[str, str] = field(default_factory=dict)  # tool name -> the skill that runs it
    also: Dict[str, List[str]] = field(default_factory=dict)  # tool name -> the other candidates, best first
    gestures: List[str] = field(default_factory=list)  # goal-less skills: clips of `act`, and the body lane's
    hidden: Dict[str, str] = field(default_factory=dict)  # skill -> why not


def offer(tools: Sequence[SkillTool], s: Situation, builtin: Optional[Mapping[str, ToolSpec]] = None) -> Offer:
    """What the brain is offered in situation `s`. One tool per action, run by the best candidate; a tool the
    toolbox already has under that name (pick, discard) keeps its own spec, so the decider's list doesn't change
    when a factory skill takes the action over. A skill with no action is a tool under its own name. A gesture
    is never a tool of its own."""
    builtin, out, groups = dict(builtin or {}), Offer(), {}
    for t in tools:
        if why := why_not(t, s):
            out.hidden[t.name] = why
        elif t.purpose == "gesture":
            out.gestures.append(t.name)
        else:
            groups.setdefault(t.tool, []).append(t)
    for name, cands in sorted(groups.items()):
        best, *rest = rank(cands, s)
        out.specs[name] = builtin.get(name) or ToolSpec(name, best.spec.desc, best.spec.args)
        out.runs[name] = best.name
        out.also[name] = [t.name for t in rest]
    out.gestures.sort()
    return out


# --- body parts: what may run at the same time -------------------------------------------------------------------
def joint_set(t: SkillTool, arms: Mapping[str, Sequence[str]]) -> FrozenSet[str]:
    """The joints `t` may command, "arm:<name>" spelled out (`arms`: profile arm -> its joints)."""
    out: List[str] = []
    for j in t.joints:
        out += list(arms[j[len(ARM_PREFIX):]]) if j.startswith(ARM_PREFIX) else [j]
    return frozenset(out)


def can_layer(a: SkillTool, b: SkillTool, arms: Mapping[str, Sequence[str]]) -> bool:
    """May `a` run while `b` runs? Only when they share no joint and no end effector."""
    return not (joint_set(a, arms) & joint_set(b, arms)) and not (set(a.end_effectors) & set(b.end_effectors))
