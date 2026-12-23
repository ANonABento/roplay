"""Skill sets per persona and scenario (docs/research/console_redesign_1213.md f8, milestone M6b; user 12-13 Q45-Q50).

One generic list of skill ids, on both sides, with different roles:

    scenario = what the situation needs and allows (capability)     configs/scenarios/<id>.yaml  `skills: {allow: [...]}`
    persona  = the character's style, an ALLOWLIST (Q47)             configs/personas/<id>.yaml   `skills: {allow: [...]}`

    effective = scenario allow  ∩  persona allow  ∩  what can run now (the robot's gestures, the session's tools, the
                known places)

An id is `<kind>:<name>`, kind one of KINDS (`gesture:wave`, `tool:go_to`, `place:kitchen`); a bare name is a
gesture. `<kind>:*` allows every one of that kind. Defaults (Q49): a scenario with no `skills:` allows its tools and
places but no gesture (a new skill joins no set until someone adds it, unless the scenario says `gesture:*`); a persona
with no set gets SAFE_DEFAULT (the five calm gestures, and no say over tools and places); a copied persona starts from
its base's set. The operator's edits live in $ROPLAY_DATA/skill_sets.json (a deploy never overwrites them) and are
shown as a diff from the config; `watched` records which ids were added after watching their preview (Q50: optional,
a card added unwatched is marked "not watched" -- it is not a safety gate: every play is still rehearsed and checked).

The voice session offers the brain ONLY the effective set (roplay.social.session_live: the `act` enum, the nav tools,
go_to's places) and refuses a call outside it as a visible event (`[voice] skillset {"refused": ...}` -> the console's
event spine, kind refusal, source brain). The bench's Play on robot is an operator action and stays outside any set.

Pure functions below; the file reads are in `load_*` / `read_*` (the console calls them off its event loop).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

KINDS = ("gesture", "tool", "place")
ANY = "*"
SAFE_DEFAULT = ("gesture:nod", "gesture:wave", "gesture:thinking", "gesture:bow", "gesture:rest", "tool:*", "place:*")
SCENARIO_DEFAULT = ("tool:*", "place:*")  # a scenario with no `skills:` (module doc): no gesture until one is added
EDITS = "skill_sets.json"  # $ROPLAY_DATA/
SESSION_FILE = "skill_set_session.json"  # $ROPLAY_DATA/: the effective set a Start session handed the voice process
SIDES = ("persona", "scenario")
ROOT = Path(__file__).resolve().parents[1]


# ---- ids -----------------------------------------------------------------------------------------------------------
def norm(x: Any) -> Optional[str]:
    """'wave' -> 'gesture:wave'; 'tool:go_to' stays; anything else (empty, an unknown kind) -> None."""
    s = str(x or "").strip()
    if not s:
        return None
    kind, sep, name = s.partition(":")
    if not sep:
        return f"gesture:{s}"
    return f"{kind}:{name}" if kind in KINDS and name else None


def norm_list(xs: Any) -> List[str]:
    out: List[str] = []
    for x in xs if isinstance(xs, (list, tuple)) else []:
        n = norm(x)
        if n and n not in out:
            out.append(n)
    return out


def kind_of(sid: str) -> str:
    return sid.partition(":")[0]


def name_of(sid: str) -> str:
    return sid.partition(":")[2]


def allows(allow: Iterable[str], sid: str) -> bool:
    """Does the list allow `sid` (by its id, or its kind's wildcard)?"""
    a = set(allow)
    return sid in a or f"{kind_of(sid)}:{ANY}" in a


# ---- the two sides -------------------------------------------------------------------------------------------------
def config_allow(raw: Mapping[str, Any], default: Sequence[str]) -> Optional[List[str]]:
    """A config's `skills:` ({allow: [...]} or a plain list) -> its allow list; None when it has none (the default)."""
    sk = raw.get("skills") if isinstance(raw, Mapping) else None
    if isinstance(sk, Mapping):
        sk = sk.get("allow")
    return norm_list(sk) if isinstance(sk, (list, tuple)) else None


def side(kind: str, sid: str, raw: Mapping[str, Any], edits: Mapping[str, Any], base: Optional[Mapping[str, Any]] = None,
         base_id: Optional[str] = None) -> Dict[str, Any]:
    """One side's set: {allow, source, config, watched}. source: edited / config / base:<id> / default. `base`: a copied
    persona's base config (Q49 c)."""
    default = SAFE_DEFAULT if kind == "persona" else SCENARIO_DEFAULT
    cfg = config_allow(raw, default)
    src = "config"
    if cfg is None and base is not None:
        cfg, src = config_allow(base, default), f"base:{base_id}"
    if cfg is None:
        cfg, src = list(default), "default"
    e = ((edits.get(kind) or {}).get(sid) or {}) if isinstance(edits, Mapping) else {}
    allow = norm_list(e["allow"]) if isinstance(e.get("allow"), list) else cfg
    watched = {k: bool(v) for k, v in (e.get("watched") or {}).items()} if isinstance(e.get("watched"), dict) else {}
    return {"allow": allow, "source": "edited" if isinstance(e.get("allow"), list) else src, "config": cfg, "watched": watched}


def diff(allow: Sequence[str], config: Sequence[str]) -> Dict[str, List[str]]:
    """The operator's edit as a diff from the config: added / removed ids."""
    return {"added": [x for x in allow if x not in config], "removed": [x for x in config if x not in allow]}


# ---- what can run now ----------------------------------------------------------------------------------------------
def effective(scenario_allow: Sequence[str], persona_allow: Sequence[str],
              catalog: Mapping[str, Optional[Sequence[str]]], why: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The effective set and why each other skill is not in it.

    `catalog`: per kind, the names that can run now (None: unknown -- that kind is not filtered by availability, e.g.
    places before the session knows its map). Returns {in, removed_by_persona, not_in_scenario, unavailable: [{id, why}],
    rows: [{id, kind, name, state, why}]} over every id the catalog or either list names (wildcards expanded). `why`: the
    catalog's own reason per id it leaves out (`gesture:rest` with no start pose saved), over the kind's generic one."""
    universe: List[str] = []
    for k in KINDS:
        for n in catalog.get(k) or []:
            universe.append(f"{k}:{n}")
    for sid in list(scenario_allow) + list(persona_allow):
        if not sid.endswith(":" + ANY) and sid not in universe:
            universe.append(sid)
    rows, out = [], {"in": [], "removed_by_persona": [], "not_in_scenario": [], "unavailable": []}
    why_out = why
    for sid in universe:
        k, n = kind_of(sid), name_of(sid)
        known = catalog.get(k)
        sc, pe = allows(scenario_allow, sid), allows(persona_allow, sid)
        if not sc:
            state, why = "not_in_scenario", "the scenario does not need or allow it"
        elif not pe:
            state, why = "removed_by_persona", "not in the persona's style"
        elif known is not None and n not in known:
            state, why = "unavailable", (why_out or {}).get(sid) or UNAVAILABLE.get(k, "not available now")
        else:
            state, why = "in", ""
        rows.append({"id": sid, "kind": k, "name": n, "state": state, "why": why})
        if state == "unavailable":
            out["unavailable"].append({"id": sid, "why": why})
        else:
            out[state].append(sid)
    out["rows"] = rows
    return out


UNAVAILABLE = {"gesture": "not in the robot's gesture registry", "tool": "this session has no such tool",
               "place": "not a known place"}


def names(eff: Mapping[str, Any], kind: str) -> List[str]:
    return [name_of(s) for s in eff.get("in") or [] if kind_of(s) == kind]


# ---- the session side (roplay.social.session_live) -----------------------------------------------------------------
class SessionSet:
    """The effective set as the voice session applies it: which gestures, tools and places the brain is offered, and
    why a call outside it is refused."""

    def __init__(self, allow_s: Sequence[str], allow_p: Sequence[str], persona: str = "", scenario: str = ""):
        self.scenario_allow, self.persona_allow = list(allow_s), list(allow_p)
        self.persona, self.scenario = persona, scenario

    def ok(self, sid: str) -> bool:
        return allows(self.scenario_allow, sid) and allows(self.persona_allow, sid)

    def gestures(self, offered: Sequence[str]) -> List[str]:
        return [g for g in offered if self.ok(f"gesture:{g}")]

    def tools(self, offered: Iterable[str]) -> List[str]:
        return [t for t in offered if self.ok(f"tool:{t}")]

    def places(self, known: Optional[Sequence[str]]) -> Optional[List[str]]:
        return None if known is None else [p for p in known if self.ok(f"place:{p}")]

    def refuses(self, tool: str, args: Mapping[str, Any]) -> Optional[Dict[str, str]]:
        """{id, why} when this call is outside the set (None: inside). `act`'s clip and go_to's place count too."""
        checks = [f"tool:{tool}"]
        if tool == "act" and args.get("clip"):
            checks.append(f"gesture:{args['clip']}")
        if tool == "go_to" and args.get("place"):
            checks.append(f"place:{args['place']}")
        for sid in checks:
            if not allows(self.scenario_allow, sid):
                return {"id": sid, "side": "scenario", "why": f"{name_of(sid)} is not in the {self.scenario or 'scenario'}'s skill set"}
            if not allows(self.persona_allow, sid):
                return {"id": sid, "side": "persona", "why": f"{name_of(sid)} is not in {self.persona or 'the persona'}'s skill set"}
        return None

    def as_dict(self) -> Dict[str, Any]:
        return {"persona": self.persona, "scenario": self.scenario, "scenario_allow": self.scenario_allow,
                "persona_allow": self.persona_allow}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "SessionSet":
        return cls(norm_list(d.get("scenario_allow")), norm_list(d.get("persona_allow")), str(d.get("persona") or ""),
                   str(d.get("scenario") or ""))


# ---- file reads (off the console's event loop) ---------------------------------------------------------------------
def read_edits(data: str) -> Dict[str, Any]:
    try:
        with open(os.path.join(data, EDITS)) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def write_edits(data: str, d: Mapping[str, Any]) -> None:
    path = os.path.join(data, EDITS)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _yaml(path: Path) -> Dict[str, Any]:
    try:
        d = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return {}
    return d if isinstance(d, dict) else {}


def persona_raw(pid: str, root: Path = ROOT) -> Dict[str, Any]:
    return _yaml(root / "configs" / "personas" / f"{pid}.yaml")


def scenario_raw(sid: str, root: Path = ROOT) -> Dict[str, Any]:
    return _yaml(root / "configs" / "scenarios" / f"{sid}.yaml")


def persona_side(pid: str, data: str, base: Optional[str] = None, root: Path = ROOT, edits: Optional[Mapping] = None) -> Dict[str, Any]:
    """A persona's set. `base`: the persona it is a copy of (persona_edits.json): a copy with no config and no edit of
    its own starts from its base's set as it is now, the base's edits included (Q49 c)."""
    edits = read_edits(data) if edits is None else edits
    raw = persona_raw(pid, root)
    own = side("persona", pid, raw, edits)
    if base and not raw and own["source"] == "default":
        b = persona_side(base, data, None, root, edits)
        return {**b, "source": f"base:{base}", "watched": dict(b["watched"])}
    return own


def scenario_side(sid: str, data: str, root: Path = ROOT, edits: Optional[Mapping] = None) -> Dict[str, Any]:
    edits = read_edits(data) if edits is None else edits
    return side("scenario", sid, scenario_raw(sid, root), edits)


def registry_gestures(registry: Optional[str]) -> Optional[List[str]]:
    """The gesture names in a registry folder (its manifests' file names), None when it can't be read."""
    if not registry:
        return None
    try:
        d = Path(os.path.expanduser(registry))
        return sorted(p.stem for p in d.glob("*.yaml"))
    except OSError:
        return None


def edit(data: str, kind: str, sid: str, add: Sequence[str] = (), remove: Sequence[str] = (), reset: bool = False,
         watched: Optional[Mapping[str, bool]] = None, current: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Change one side's set in $ROPLAY_DATA/skill_sets.json. `current`: its allow list now (the config's, or the
    edited one); reset: back to the config. Returns the new edit entry ({} after a reset)."""
    if kind not in SIDES:
        raise ValueError(f"a skill set is a persona's or a scenario's, not {kind!r}")
    d = read_edits(data)
    book = dict(d.get(kind) or {})
    e = dict(book.get(sid) or {})
    if reset:
        book.pop(sid, None)
    else:
        allow = norm_list(e.get("allow")) if isinstance(e.get("allow"), list) else list(current or [])
        for x in norm_list(list(add)):
            if x not in allow:
                allow.append(x)
        gone = set(norm_list(list(remove)))
        allow = [x for x in allow if x not in gone]
        w = dict(e.get("watched") or {})
        for k, v in (watched or {}).items():
            n = norm(k)
            if n:
                w[n] = bool(v)
        for x in gone:
            w.pop(x, None)
        e = {"allow": allow, **({"watched": w} if w else {})}
        book[sid] = e
    d[kind] = book
    write_edits(data, d)
    return book.get(sid, {})


def for_session(persona: str, scenario: str, data: str, path: Optional[str] = None, base: Optional[str] = None) -> SessionSet:
    """The set a voice session applies: the one the console handed it (`path`, written at Start session), else the
    configs and $ROPLAY_DATA's edits now (a session started by hand)."""
    if path:
        try:
            with open(path) as f:
                return SessionSet.from_dict(json.load(f))
        except (OSError, ValueError):
            pass
    pid = Path(persona).stem if persona.endswith((".yaml", ".yml")) else persona
    return SessionSet(scenario_side(scenario, data)["allow"], persona_side(pid, data, base)["allow"], pid, scenario)
