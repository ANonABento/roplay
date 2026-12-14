"""The voice session's tools as refusals every page sees (plan console_redesign_1213 g1, M8; user Q9: a toast plus a
sticky card on Live until the next action).

The tool brain logs each tool from start to end (roplay.voice.brain_link; parsed by voicelog.event as `{"k": "tool"}`).
Two of its endings are news the operator must see, with the reason and a fix, not only a row in the conversation's
full trace:
- `refused`: the tool never started (the staff had paused it: "fetch(item=cup) refused: system PAUSE (console)");
- `failed` / `error`: it started and could not finish; the tool's own words say why, and for a pick they carry the
  rehearsal's explain text ("Missed sock_roll_0 at lift: it slipped out. Gripper open, arm above the table.").
Each becomes ONE refusal event (source `tool`), to every page and the day file, like any other refusal. A tool that
ended `done` or `stopped` (the operator's own PAUSE / STOP) is not news: no event.

Cost: a few regex tests per tool END line (a handful a minute in a session); nothing on the robot's hot path. Lines the
console reads back from before it started are history (server.py keeps them, never ingests them): no event for them.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from roplay.runtime.g2.console import events

SOURCE = "tool"
NEWS = ("failed", "error")  # an end status that is news (done / stopped / interrupted are not)
TOOL_RX = re.compile(r"^(\w+)\((.*)\)$")  # "fetch(item=red can)" -> ("fetch", "item=red can")
# the fix for a tool's reason (first match), before the console's own table (events.fix_for): only for tool refusals,
# so a bench "rehearsed: ..." refusal keeps its own fix
TOOL_FIXES = [
    (re.compile(r"system PAUSE|console PAUSE", re.I), {"label": "Hold Space: resume, then ask again", "key": "Space"}),
    (re.compile(r"slipped|missed|no grip|approach|rehears|can't reach|cannot reach|not seen|no look", re.I),
     {"label": "Live → Pick: the look, the grips tried and the rehearsal", "page": "live"}),
]


def fix_of(why: str) -> Dict[str, Any]:
    for rx, fix in TOOL_FIXES:
        if rx.search(why or ""):
            return dict(fix)
    return events.fix_for(why, SOURCE)


def tool_name(what: str) -> str:
    """The tool's name without its arguments ("fetch(item=cup)" -> "fetch")."""
    m = TOOL_RX.match(what or "")
    return m.group(1) if m else (what or "tool")


def refusal_of(ev: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The refusal event's fields for a tool line, or None when the line is not news (pure; tested)."""
    if not ev or ev.get("k") != "tool":
        return None
    state, status, say = ev.get("state"), str(ev.get("status") or ""), str(ev.get("say") or "").strip()
    what = str(ev.get("what") or "tool")
    if state == "refused":
        why = f"{what} refused: {say or 'no reason given'}"
    elif state == "end" and status in NEWS:
        secs = ev.get("s")
        why = f"{what} {status}{f' after {float(secs):.1f} s' if secs is not None else ''}: {say or 'no reason given'}"
    else:
        return None
    return {"cmd": tool_name(what), "why": why, "fix": fix_of(say or why),
            "source": SOURCE, "by_page": None}


async def on_tool(console: Any, ev: Dict[str, Any]) -> None:
    """A `[voice] tool` line from the live voice loop: a refusal event when it is news."""
    r = refusal_of(ev)
    if r is not None:
        await console.emit("refusal", **r)
