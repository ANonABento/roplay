"""What a receipt tells the decider beyond its sentence, and the row a failure leaves for the factory (prototype).

Today the decider's tool message is "[status] say" (brain.py, hear) and `Receipt.data` is for logs only, so a
planner refusal's cause and the stance it would work from reach the decider only if the sentence happens to say
them. `decider_text` adds the fields the skill's manifest declares (`reports`), as short "key=value" pairs.
`failure_row` is the log line that lets repeated failures be counted and turned into a factory job.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from roplay.storage.schemas import Receipt

FAILURE_SCHEMA = "brain.failure/1"
MISSING = object()


def dig(data: Mapping[str, Any], path: str) -> Any:
    """data["cause"]["bound"] for "cause.bound"; MISSING when any part is absent."""
    cur: Any = data
    for key in path.split("."):
        if not isinstance(cur, Mapping) or key not in cur:
            return MISSING
        cur = cur[key]
    return cur


def _short(v: Any) -> str:
    if isinstance(v, Mapping):
        return "(" + ", ".join(f"{k}={_short(x)}" for k, x in v.items()) + ")"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def reported(r: Receipt, reports: Sequence[str]) -> Dict[str, Any]:
    """The declared fields this receipt really carries (a None value counts as absent)."""
    out = {}
    for path in reports:
        v = dig(r.data or {}, path)
        if v is not MISSING and v is not None:
            out[path] = v
    return out


def decider_text(r: Receipt, reports: Sequence[str] = ()) -> str:
    """The tool message for the decider: "[status] say", plus the declared data of a run that did not finish."""
    head = f"[{r.status}] {r.say}"
    extra = reported(r, reports) if not r.ok else {}
    return head if not extra else head + "\n[why] " + "; ".join(f"{k}={_short(v)}" for k, v in extra.items())


def failure_row(r: Receipt, *, embodiment_id: str = "", label: Optional[str] = None,
                reports: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """One JSON line for a receipt that failed or was refused by a skill (None for anything else). Only fields
    that exist on receipts today: tool / args / status / stage / say / times, `data.skill` (the registry's:
    name, version, job), `data.error`, `data.steps` (a routine's), and the skill's declared `reports`."""
    if r.status not in ("failed", "refused"):
        return None
    d = r.data or {}
    skill = d.get("skill") or {}
    return {"schema": FAILURE_SCHEMA, "t": r.t_end, "tool": r.tool, "args": dict(r.args), "status": r.status,
            "stage": r.stage, "say": r.say, "item": label, "embodiment": embodiment_id,
            "skill": skill.get("name"), "version": skill.get("version"), "job": skill.get("job"),
            "why": reported(r, reports), "error": d.get("error"), "steps": d.get("steps")}


def failure_key(row: Mapping[str, Any]) -> Tuple:
    """What makes two failures "the same" for counting: the skill (or tool), the stage, the item, the first
    reported cause."""
    why = row.get("why") or {}
    return (row.get("skill") or row.get("tool"), row.get("stage"), row.get("item"),
            _short(next(iter(why.values()))) if why else None)


def repeated(rows: Iterable[Mapping[str, Any]], at_least: int) -> List[Tuple[Tuple, int]]:
    """Failure kinds seen `at_least` times, most frequent first: the candidates for a factory job."""
    counts = Counter(failure_key(r) for r in rows)
    return [(k, n) for k, n in counts.most_common() if n >= at_least]
