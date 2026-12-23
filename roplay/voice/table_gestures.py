"""Gestures in the table session (demo 1 on the real arm, 12-15): "wave", "nod", "bow" by voice beside the picks.

The cleanup session used to offer the persona's factory clips ('relaxed idle', 'open hand present', ...), which
nothing on the real robot plays: `act` came back "done in 0.0 s" and the robot claimed a gesture it didn't make. Here
the social session's real gesture player is attached to the table session instead:

    rg = roplay.runtime.g2.real_gestures.attach_real_gestures(table.skills, table.robot,
                                                              scene=table.gesture_scene, head_owner=...)

- **What is offered.** The gestures cleared for this robot (the player's `cleared()`, the vendor clips of
  configs/gestures/character.yaml `library` when cleared) narrowed to the persona x scenario skill set
  (configs/scenarios/cleanup.yaml `skills: allow`: wave, nod, bow). They become `act`'s enum and the system prompt's
  one gesture line (the persona's "Body clips" line goes); nothing offered: `act` is not offered at all, so the brain
  can't claim a move. Any clip that still reaches the real skills is refused (RehearsedSkills.act).
- **Where it is rehearsed.** `table.gesture_scene()`: the session's latest real look (the look the last pick adopted,
  else the measured table the session opened on) -- never an empty table made up for it. Each play is rehearsed in a
  twin of that from the robot's joints now and played through gesture_player with every check (RealGestures; the bow
  bows less with the table in front: its body-share fit).
- **One mover.** Every tool of a turn -- `act` and `fetch` alike -- runs one after another on the brain's turn and on
  the one motion thread (TableLive.call -> _on_motion), so a gesture and a pick can't overlap. On top,
  TableLive._one_mover refuses any moving or looking tool while a gesture plays (the skills' activity
  "gesture:<name>", which RealGestures sets while it moves) and `act` while anything else moves or while an arm
  gesture would swing a held item. While a gesture plays the ready plans, the early look and the read-back's look
  stand down (they read the same activity), and a look started before it is not used for a pick (the gesture counts
  as a move: TableLive._moves). The eyes' head sweeps and the gesture's head take turns through
  motion_gate.head_moving / wait_head (gesture_player registers its head; RealG2 waits for a look's).
- **A head start.** The cleared gestures are pre-rehearsed in the background from the robot's pose now
  (roplay.social.gesture_seam.PreRehearse, configs/social/session.yaml `prerehearse`) whenever no tool runs and
  nothing moves or looks (TableLive.gesture_busy): a "wave" right after a pick doesn't wait for its twin run.

Returns {kind, names, why} (also in the session record, out["gestures"]).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("roplay.voice")
ACT = "act"
CLIP_LINE = re.compile(r"^Body clips you can play with `act`: .*$\n?", re.M)  # brain.system_prompt's persona line
GESTURE_LINE = ("Gestures you can play with `act` on this robot: {names}. When the {who} asks for one, call act with it "
                "(it is rehearsed, then really played); say you did it only when act says done.")


def attach(table, skill_set=None, player: Optional[Callable] = None, registry_dir: Optional[str] = None,
           cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Attach the real gesture player to `table` (a TableLive; module doc). `player`: a stand-in for
    attach_real_gestures (tests); `registry_dir`: the gestures (default: session.yaml gestures.registry /
    $ROPLAY_GESTURE_REGISTRY); `cfg`: configs/social/session.yaml."""
    from roplay.social.gesture_seam import PreRehearse, load_real_player
    from roplay.social.speech_sight import load_session_config

    cfg = cfg or load_session_config()
    g = cfg["gestures"]
    reg = Path(os.path.expanduser(registry_dir or os.environ.get("ROPLAY_GESTURE_REGISTRY") or g["registry"]))
    out: Dict[str, Any] = {"kind": "none", "names": [], "why": ""}
    rg = None
    try:
        fn = player or load_real_player(g["real_player"])
        if fn is None:
            out["why"] = f"no gesture player on this branch ({g['real_player']})"
        else:
            rg = fn(table.skills, table.robot, scene=table.gesture_scene,
                    head_owner=getattr(table, "head_owner", None), registry_dir=reg)
    except Exception as e:  # noqa: BLE001 -- no gestures, never no session
        log.exception("[voice] gesture the player failed to attach")
        out["why"] = f"the gesture player failed to attach: {type(e).__name__}: {e}"
        rg = None
    names: List[str] = []
    if rg is not None:
        try:
            cleared = list(rg.cleared())
        except Exception as e:  # noqa: BLE001
            log.exception("[voice] gesture the registry could not be read")
            cleared, out["why"] = [], f"the gesture registry could not be read: {type(e).__name__}: {e}"
        if skill_set is not None:
            names = skill_set.gestures(cleared) if skill_set.ok(f"tool:{ACT}") else []
        else:
            names = cleared
        if not names and not out["why"]:
            out["why"] = ("no gesture is cleared for this robot (console Library)" if not cleared else
                          f"none of the cleared gestures ({', '.join(cleared)}) is in the skill set")
        table.brain.tb.skills = rg.acts  # act(<gesture>) -> RealGestures.play; any other clip -> refused
        table.gestures = rg
        out["kind"] = "real"
    offer(table.brain, names)
    out["names"] = names
    pc = cfg.get("prerehearse") or {}
    if rg is not None and names and pc.get("on", True):
        table.gesture_pre = PreRehearse(rg, table.robot, table.gesture_scene, pc, busy=table.gesture_busy)
        table.gesture_pre.start()
    table.out["gestures"] = dict(out)
    log.info("[voice] arm     gestures (%s): %s", out["kind"], ", ".join(names) or f"none ({out['why']})")
    if skill_set is not None:  # the console's skill-set view reads what the brain was offered (as the social session)
        tb = table.brain.tb
        log.info("[voice] skillset %s", json.dumps({"offered": {"tools": [n for n in tb.specs if n != "say"],
                                                                "gestures": names, "places": []},
                                                    "persona": skill_set.persona, "scenario": skill_set.scenario}))
    return out


def offer(brain, names: List[str]) -> None:
    """`act` plays exactly `names` (its enum) and the system prompt says so; none: `act` is not offered."""
    tb = brain.tb
    tb.clips = list(dict.fromkeys(names))
    if not tb.clips:
        tb.specs.pop(ACT, None)
    system = CLIP_LINE.sub("", brain.system)
    if tb.clips:
        system += "\n" + GESTURE_LINE.format(names=", ".join(tb.clips), who=brain.role.words.get("who", "person"))
    brain.system = system
