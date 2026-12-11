"""What a persona changes in the live voice loop (docs/persona_role_scenario.md, the "live" settings):
reply length, the greeting, the face's emotions and how it yields when talked over. The brain-side
settings (behaviour, memory, place / hand-over style) act through ``roplay.orchestrator``; the body
speeds belong to the motion lane.
"""

from __future__ import annotations

import logging
import random
import threading
from typing import Callable, Optional

from roplay.storage.schemas import VERBOSITY_CHARS

log = logging.getLogger("roplay.voice")

# One line for the prompt per reply length (the brain's soft cut holds it: VERBOSITY_CHARS).
VERBOSITY_STYLE = {"short": "Keep every reply to one short sentence.", "normal": "",
                   "chatty": "You can chat a little: up to three sentences."}
FINISH_CLAUSE_S = 0.6  # barge_in: finish_clause -- how long the words in flight keep playing


def reply_style(persona) -> tuple:
    """-> (prompt line, soft_chars) for the persona's reply length (normal without a persona)."""
    v = persona.character.verbosity if persona is not None else "normal"
    return VERBOSITY_STYLE[v], VERBOSITY_CHARS[v]


def greet_line(persona, role, rng: random.Random = random, always: bool = False) -> str:
    """What it says when a session starts: the scenario's (role's) greeting when it has one, else one
    of the persona's greet lines. The scenario wins because it knows the job: 12-08 the rookie's
    "Hi! Welcome! What can I get you?" (a fast-food line) greeted the cleanup table instead of its
    "Hi! Want something off the table?". '' when the persona doesn't greet first (unless ``always``)."""
    if persona is not None and not persona.behaviour.greets_first and not always:
        return ""
    own = (getattr(role, "greeting", "") or "").strip()
    if own:
        return own
    lines = [x for x in ((persona.character.lines.get("greet") if persona is not None else None) or []) if x.strip()]
    return rng.choice(lines) if lines else ""


def emotion(persona, event: str) -> Optional[str]:
    """The face's emotion for an event (idle, greet, interrupted, escalated, error, handover), or None."""
    return (persona.body.face.get(event) or None) if persona is not None else None


def wire_face(face, persona, interrupt=None, hold_s: float = 3.0) -> None:
    """The persona's resting face, and its look when talked over."""
    if face is None or persona is None:
        return
    rest = emotion(persona, "idle")
    if rest:
        face.send(rest=rest, emotion=rest)
    cut = emotion(persona, "interrupted")
    if cut and interrupt is not None:
        interrupt.on("hold", lambda: face.send(emotion=cut, hold=hold_s))


def receipt_face(face, persona, world=None, hold_s: float = 3.0) -> Optional[Callable]:
    """For the tool brain (no mood tags): the face reacts to what the tools did -- a hand-over that
    worked, a failure, a change of order (escalated once the persona's threshold is reached)."""
    if face is None or persona is None or not persona.body.face:
        return None
    seen = [world.memory.interruption_count if world is not None else 0]

    def on_receipt(r) -> None:
        ev = None
        n = world.memory.interruption_count if world is not None else 0
        if n > seen[0]:
            ev = "escalated" if world.memory.is_escalated(persona) else "interrupted"
        elif r.status == "failed":
            ev = "error"
        elif r.tool == "hand_over" and r.ok:
            ev = "handover"
        seen[0] = n
        e = emotion(persona, ev) if ev else None
        if e:
            log.info("[voice] face    %s -> %s", ev, e)
            face.send(emotion=e, hold=hold_s)
    return on_receipt


def hold_hook(out, persona, delay_s: float = FINISH_CLAUSE_S) -> Callable[[], None]:
    """What a confirmed barge-in does to the speaker: stop now ("yield"), or let the words already
    playing run on for ``delay_s`` first ("finish_clause" -- the Hothead finishes its sentence).
    A resume (it was our echo, or a cough) before then cancels the delayed stop."""
    if persona is None or persona.voice.barge_in != "finish_clause":
        return out.pause
    pending: list = []

    def hold() -> None:
        t = threading.Timer(delay_s, out.pause)
        t.daemon = True
        pending.append(t)
        t.start()

    def resume() -> None:
        while pending:
            pending.pop().cancel()

    hold.cancel_pending = resume  # type: ignore[attr-defined]
    return hold
