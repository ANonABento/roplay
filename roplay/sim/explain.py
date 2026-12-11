"""Why a rehearsal said no, in words a person at the table can act on (pure: no sim, no I/O).

The rehearsal's verdict is precise and technical ("too close: gripper_r_outer_link4|bin 10 mm (needs
20) at pick:reach"); the brain paraphrased it as "I had a little trouble" (robot day 12-05), which
tells the person nothing. `plain_reason()` reads the rehearsal's own data -- the worst clearance
violation (which robot part, near what, in which stage) or, without one, what kind of failure its
`why` names -- and says what went wrong and what the person can do about it:

    plain_reason({"item": "obj_3", "violations": [{"pair": "gripper_r_outer_link4|bin", "kind": "world",
                  "stage": "pick:reach", "dist_m": 0.010, "need_m": 0.020}]})
    -> {"plain": "it's too close to the bin: my hand would come within 1 cm of it while reaching for it",
        "ask": "Could you move it a little away from the bin, toward me?", ...}

General by construction: it names the kind of thing (the bin, the table, another item, space the
camera couldn't see, my own arm) and the stage, never a particular item or pose.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

UNSEEN = "unseen space"


def _part(body: str) -> str:
    b = body.lower()
    if any(k in b for k in ("gripper", "finger", "hand", "palm", "_ee", "tool")):
        return "my hand"
    return "my arm"


def _thing(body: str, item: Optional[str], kind: str) -> str:
    """What the robot came near: bin / table / unseen / item (the one being picked) / other / self."""
    b = body.lower()
    if kind == "unseen" or b == UNSEEN:
        return "unseen"
    if kind == "self":
        return "self"
    if item and b == item.lower():
        return "item"
    if "bin" in b or "trash" in b:
        return "bin"
    if "table" in b or "counter" in b or "desk" in b:
        return "table"
    if any(k in b for k in ("floor", "wall", "shelf", "robot", "base", "torso", "head")):
        return "fixture"
    return "other"


def _doing(stage: str) -> str:
    s = (stage or "").lower()
    if s.startswith("pick"):
        return "grabbing it" if any(k in s for k in ("grasp", "close", "squeeze")) else \
            "lifting it" if "lift" in s else "reaching for it"
    if s.startswith(("discard", "drop", "place", "carry")):
        return "dropping it in the bin" if any(k in s for k in ("drop", "release", "open")) else \
            "moving back afterwards" if "retreat" in s else "carrying it to the bin"
    if "retreat" in s or "home" in s or "rest" in s:
        return "moving back afterwards"
    return "moving"


NEAR = {"bin": "the bin", "table": "the table", "other": "something next to it", "fixture": "something near it",
        "item": "it", "self": "my own body", "unseen": "space my camera couldn't see"}
ASK = {
    "bin": "Could you move it a little away from the bin, toward me?",
    "other": "Could you move it a little away from the other things?",
    "table": "Could you move it a bit closer to me?",
    "unseen": "Could you move it a bit toward me, out in the open where I can see all around it?",
    "self": "Could you move it a bit closer to me?",
    "fixture": "Could you move it a bit closer to me, away from the edge?",
    "item": "Could you move it a bit closer to me?",
}
# a failure without a clearance violation: what its `why` says, in order
WHY_KINDS: Sequence = (
    (r"too wide|too big|wider than", "it's too big for my gripper", "Could you give me something smaller?"),
    (r"isn't standing on the table|not on the table|can't see|no look", "I can't see it on the table any more",
     "Could you put it back on the table where I can see it?"),
    (r"can't reach|cannot reach|unreachable|out of reach|no (ik|reachable|grip|grasp|plan)|names no grip|no way",
     "I can't find a way to reach it from where it is", "Could you move it a bit closer to me?"),
    (r"crashed|error", "something went wrong when I practised it first", "Could you ask me again?"),
    (r"lost|slipped|dropped|missed", "it slipped when I practised it first", "Could you move it a little and ask me again?"),
)
# the scene's bin is a placeholder (the eyes saw none, BinMeas.fit.absent): checked before anything else, so "can't
# see the bin" is never heard as "can't see the item"
BIN_ABSENT_WHY = r"can't see the bin|no bin seen|bin_absent"
BIN_ABSENT = ("I can't see the bin, so there's nowhere for me to put it",
              "Could you put the bin where I can see it, by the table, and ask me again?")
FALLBACK = ("my practice run of it didn't work out", "Could you move it a little and ask me again?")


def plain_reason(rec: Dict[str, Any], item: Optional[str] = None) -> Dict[str, Any]:
    """`rec`: a rehearsal's record (RehearsedSkills.rehearse_pick: item, why, violations) or its raw
    output (with clearance.violations). Returns {plain, ask, near, stage, pair} -- `plain` starts
    lower case (it follows "Not started: "), `ask` is a whole sentence for the person."""
    item = item or rec.get("item")
    if rec.get("bin_absent") or re.search(BIN_ABSENT_WHY, str(rec.get("why") or ""), re.I):
        # (audit B2) no bin seen: nothing about the item or the reach -- the bin is what's missing
        return {"plain": BIN_ABSENT[0], "ask": BIN_ABSENT[1], "near": "bin", "stage": None, "pair": None}
    vs = rec.get("violations")
    if vs is None:
        vs = (rec.get("clearance") or {}).get("violations") or []
    vs = [v for v in vs if isinstance(v, dict) and v.get("pair")]
    why = str(rec.get("why") or "")
    if vs:
        v = min(vs, key=lambda v: float(v.get("dist_m", 0)) - float(v.get("need_m", 0)))
        part_body, _, thing_body = str(v["pair"]).partition("|")
        near = _thing(thing_body, item, str(v.get("kind", "")))
        part, doing = _part(part_body), _doing(str(v.get("stage", "")))
        dist = float(v.get("dist_m", 0.0))
        how = "would touch" if dist <= 0 else f"would come within {max(1, round(dist * 100))} cm of"
        if near == "unseen":
            plain = f"I can't see enough of the space around it: {part} would go where my camera couldn't see while {doing}"
        elif near == "self":
            plain = f"I can't find a clear way to reach it: {part} would come too close to the rest of me while {doing}"
        elif near == "table":
            plain = f"I can't find a clean way to reach it where it stands: {part} {how} the table while {doing}"
        elif near == "item":
            plain = f"I can't find a clean way to grab it: {part} {how} it while {doing}"
        else:
            plain = f"it's too close to {NEAR[near]}: {part} {how} {NEAR[near] if near in ('bin', 'table') else 'that'} " \
                    f"while {doing}"
        return {"plain": plain, "ask": ASK[near], "near": near, "stage": v.get("stage"), "pair": v["pair"]}
    for pat, plain, ask in WHY_KINDS:
        if re.search(pat, why, re.I):
            return {"plain": plain, "ask": ask, "near": None, "stage": None, "pair": None}
    return {"plain": FALLBACK[0], "ask": FALLBACK[1], "near": None, "stage": None, "pair": None}


def tell_line(reason: Dict[str, Any]) -> str:
    """The receipt's instruction to the brain: relay the reason and the ask, in plain words."""
    p = reason["plain"]
    return (f'Tell the person why, plainly and in your own words, and what they can do: "{p[0].upper()}{p[1:]}. '
            f'{reason["ask"]}" (Don\'t just say you had trouble.)')
