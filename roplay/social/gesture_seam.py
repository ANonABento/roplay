"""Who plays the brain's `act(<gesture>)` on this robot: one seam, so the social session and the gesture player
(branch robot-gesture-play) merge without touching each other.

    real robot  roplay.runtime.g2.gesture_player.attach_real_gestures(...)   (configs/social/session.yaml
                gestures.real_player). It is called with the keyword arguments it names among: brain, robot,
                skills, toolbox (brain.tb), registry (the gesture folder), scene (the table measurement the
                mirror was built from), head_owner, log. Whatever it returns,
                the gestures it can play are read from it (`names` / `gestures` / a list) or, failing that, from
                the clips the toolbox offers afterwards.
    twin        roplay.orchestrator.sight.attach_gestures (the body lane: the modular gestures, from the current pose)
    tests       any `player(brain, robot, skills) -> names`, passed in

The player module missing (this branch alone) or failing: no gestures, and `act` is not offered to the brain at all,
so it can't claim a move it didn't make (the system prompt says it can't move: session_live.social_system_prompt).

A `Gestures` comes back: `names` (what `act` may play), `kind` ("real" / "twin" / "fake" / "none"), `why` (no
player: why), `playing()` (a gesture is moving the arms or head now: the sight lane is blind meanwhile).
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger("roplay.voice")


@dataclass
class Gestures:
    names: List[str] = field(default_factory=list)
    kind: str = "none"
    why: str = ""
    handle: Any = None
    playing: Callable[[], bool] = lambda: False


def _names_of(handle, tb) -> List[str]:
    for attr in ("names", "gestures"):
        v = getattr(handle, attr, None)
        if callable(v):
            try:
                v = v()
            except TypeError:
                v = None
        if isinstance(v, dict):
            return [str(x) for x in v]
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v]
    if isinstance(handle, (list, tuple)):
        return [str(x) for x in handle]
    return [str(x) for x in (getattr(tb, "clips", None) or [])]


def _playing_of(handle) -> Callable[[], bool]:
    for attr in ("playing", "moving", "busy"):
        v = getattr(handle, attr, None)
        if v is None:
            continue
        if callable(v):
            return lambda f=v: bool(f())
        return lambda h=handle, a=attr: bool(getattr(h, a, False))
    return lambda: False


def load_real_player(spec: str) -> Optional[Callable]:
    """`module:function` -> the function, or None when the module is not there (this branch without the player)."""
    mod, _, fn = spec.partition(":")
    try:
        m = importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if e.name and mod.startswith(e.name):  # the player module itself is missing, not one of its imports
            return None
        raise
    return getattr(m, fn, None)


def call_with_known(fn: Callable, offer: Dict[str, Any]):
    """Call `fn` with the keyword arguments it names among `offer` (positional-only ones by name order)."""
    sig = inspect.signature(fn)
    if any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(**offer)
    kw = {n: offer[n] for n, p in sig.parameters.items() if n in offer and p.kind != p.POSITIONAL_ONLY}
    pos = [offer[n] for n, p in sig.parameters.items() if p.kind == p.POSITIONAL_ONLY and n in offer]
    missing = [n for n, p in sig.parameters.items() if p.default is p.empty and n not in offer
               and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    if missing:
        raise TypeError(f"{fn.__module__}.{fn.__name__} needs {missing}, the seam offers {sorted(offer)}")
    return fn(*pos, **kw)


def attach(brain, robot, skills, scene, cfg: Dict, *, real: bool, player: Optional[Callable] = None,
           head_owner=None) -> Gestures:
    """Gestures for this session (module doc)."""
    g = cfg["gestures"]
    reg = Path(os.path.expanduser(os.environ.get("ROPLAY_GESTURE_REGISTRY") or g["registry"]))
    if player is not None:  # tests: a fake player
        names = list(player(brain, robot, skills) or [])
        return Gestures(names, "fake")
    if real:
        try:
            fn = load_real_player(g["real_player"])
        except Exception as e:  # noqa: BLE001 -- no gestures, never no session
            return Gestures(why=f"the gesture player did not load: {type(e).__name__}: {e}")
        if fn is None:
            return Gestures(why=f"no gesture player on this branch ({g['real_player']})")
        offer = {"brain": brain, "robot": robot, "skills": skills, "toolbox": brain.tb, "registry": reg, "scene": scene,
                 "head_owner": head_owner, "log": log}
        try:
            handle = call_with_known(fn, offer)
        except Exception as e:  # noqa: BLE001
            log.exception("[voice] gesture the player failed to attach")
            return Gestures(why=f"the gesture player failed to attach: {type(e).__name__}: {e}")
        return Gestures(_names_of(handle, brain.tb), "real", handle=handle, playing=_playing_of(handle))
    from roplay.orchestrator.sight import attach_gestures

    body = attach_gestures(brain, robot, scene, {"gesture_registry": str(reg)})
    if body is None:
        return Gestures(why=f"no gestures in {reg}")
    return Gestures(list(body.gestures), "twin", handle=body, playing=lambda: bool(body.playing))
