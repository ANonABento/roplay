"""The console's one skill list: every skill once, whatever folder or file it comes from (Library -> Skills).

A skill (docs/library.md) is anything the brain can call; an action has a goal and a checked outcome (planned:
code makes the motion, learned: a policy); a gesture has no goal. Three sources say what there is:

    registry rows    roplay.factory.bench.catalog.skills(): every manifest in every registry folder (the repo's,
                     the gesture registries one per speed class and round, $ROPLAY_BENCH_REGISTRIES)
    action library   configs/library/actions/*.yaml: the hand-written actions (pick, place, go_to, ...)
    decider tools    roplay/orchestrator/tools.py TOOLS: what the brain can call today

One entry per skill name: a gesture registered in several registries is one entry whose versions are listed newest
first (registered on the newest date, then the newest file); the newest is the one shown. An action-library entry is
one entry with its decider tool; a decider tool that is neither (say, order, fetch, ...) is its own entry. `brain`:
the decider's tool list has it today (the registry's own skills are offered to the decider only where a ToolBox
loads the registry; the live list is TOOLS).

`twin` says how the console shows it: "tape" (a gesture: its saved tape at once, a twin run for anything else),
"run" (a planned action the bench runs in the twin) or None, with `why_no_twin` in words.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

GESTURE, ACTION, OTHER = "gesture", "action", "other"
PLANNED, LEARNED = "planned", "learned"
TAPE, RUN = "tape", "run"
POLICY = "policy"  # a manifest's kind for a learned skill
HANDWRITTEN_NO_TWIN = "no twin run for this skill yet: it is hand-written code the bench does not run"
BRAIN_ONLY_NO_TWIN = "no twin run for this skill yet: a tool of the brain's own, not a registered skill"
VERSION_FIELDS = ("id", "source", "version", "made", "registered_at", "saved_speed_rad_s", "rates", "real_ok",
                  "runnable", "error", "duration_s", "group", "speed")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _version(row: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: row.get(k) for k in VERSION_FIELDS}
    out["params"] = len(row.get("params") or {})
    out["speed_class"] = (row.get("speed") or {}).get("class")
    return out


def newest_first(rows: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """Registered on the newest date first, then the newest file; a row that does not load goes last."""
    return sorted(rows, key=lambda r: (r.get("error") is None, str(r.get("made") or ""), float(r.get("registered_at") or 0.0)),
                  reverse=True)


def tool_words(desc: str) -> str:
    """A decider tool's description with its persona placeholders ("{who}") shown as such ("<who>")."""
    return _PLACEHOLDER.sub(lambda m: f"<{m.group(1).replace('_', ' ')}>", desc)


def _how(row: Mapping[str, Any]) -> Optional[str]:
    if row.get("kind") == GESTURE:
        return None
    return LEARNED if row.get("manifest_kind") == POLICY else PLANNED


def _twin(row: Mapping[str, Any]) -> tuple:
    if row.get("error"):
        return None, f"the manifest does not load: {row['error']}"
    if not row.get("runnable"):
        return None, f"no twin run for this skill yet: {row.get('why_not') or 'the bench does not run its kind'}"
    return (TAPE if row.get("kind") == GESTURE else RUN), None


def build(rows: Sequence[Mapping[str, Any]], actions: Mapping[str, Any], tools: Sequence[Any]) -> List[Dict[str, Any]]:
    """The entries (module doc), gestures first, then actions, then the rest; by name within each.

    rows: catalog rows; actions: {name: roplay.library ActionEntry}; tools: the decider's ToolSpecs."""
    tool_names = {t.name for t in tools}
    by_name: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        by_name.setdefault(str(r.get("name") or r["id"]), []).append(r)
    out: Dict[str, Dict[str, Any]] = {}
    for name, rs in by_name.items():
        vs = newest_first(rs)
        top = vs[0]
        kind = top.get("kind") if top.get("kind") in (GESTURE, ACTION) else (ACTION if top.get("manifest_kind") == POLICY
                                                                             else OTHER)
        twin, why = _twin(top)
        out[name] = {"id": name, "name": name, "kind": kind, "how": _how(top) if kind == ACTION else None,
                     "summary": top.get("summary") or "", "brain": name in tool_names, "tool": name if name in tool_names
                     else None, "handwritten": False, "skill": top["id"], "versions": [_version(v) for v in vs],
                     "twin": twin, "why_no_twin": why, "guards": list(top.get("guards") or []),
                     "safety_mode": top.get("safety_mode"), "implements": top.get("action"), "implemented_by": [],
                     "real_ok": bool(top.get("real_ok")), "error": top.get("error")}
    for k, a in actions.items():
        key = k if k not in out else f"action:{k}"
        out[key] = {"id": key, "name": k, "kind": ACTION, "how": PLANNED, "summary": a.summary,
                    "brain": bool(a.tool) and a.tool in tool_names, "tool": a.tool, "handwritten": True, "skill": None,
                    "versions": [], "twin": None, "why_no_twin": HANDWRITTEN_NO_TWIN, "guards": list(a.safety.guards),
                    "safety_mode": a.safety.mode, "implements": None,
                    "implemented_by": sorted(e["id"] for e in out.values() if e.get("implements") == k),
                    "real_ok": False, "error": None}
    covered = {e["tool"] for e in out.values() if e.get("tool")} | set(out)
    for t in tools:
        if t.name not in covered:
            out[t.name] = {"id": t.name, "name": t.name, "kind": OTHER, "how": None, "summary": tool_words(t.desc),
                           "brain": True, "tool": t.name, "handwritten": True, "skill": None, "versions": [],
                           "twin": None, "why_no_twin": BRAIN_ONLY_NO_TWIN,
                           "guards": [], "safety_mode": None, "implements": None, "implemented_by": [],
                           "real_ok": False, "error": None, "args": [f"{a.name} ({a.kind})" for a in t.args]}
    order = {GESTURE: 0, ACTION: 1, OTHER: 2}
    return sorted(out.values(), key=lambda e: (order[e["kind"]], e["name"]))


def entries(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """build() over the repo's action library and the decider's tools."""
    from roplay.library import load_actions
    from roplay.orchestrator.tools import TOOLS

    return build(rows, load_actions(), TOOLS)
