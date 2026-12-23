"""One door for the social lane's sources: the pose watcher (fast, fixed events) and the glance (slow, open
question) give the same thing, a `Reaction`, so the lane can use either or both.

    class Sense(Protocol):
        name: str
        def look(self, rgb, t, now, states=(), arms_moving=False) -> List[Reaction]: ...
        def close(self) -> None: ...

    PoseSense   pose model -> Watcher rules -> the persona's responses table (configs/social/responses.yaml)
    GlanceSense Glancer (roplay.social.glance): gate, policy, the VLM's one-line answer
    SenseLane   the senses on each frame; a reaction asks the body lane for its gesture and tells the brain its note.
                With both: the pose watcher's events go first (they are fast); a glance's gesture that the pose
                watcher already answered within `dedupe_s` is dropped (the body lane also plays one gesture once
                within its own 5 s).

Nothing here sends a frame anywhere but to the local model; the brain only gets the reaction's text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence

import numpy as np

from roplay.social.glance import GESTURE, NOTE, SAY, Glancer
from roplay.social.responses import load_responses
from roplay.social.watcher import Watcher

DEDUPE_S = 5.0  # the body lane's own once-within window (configs/social/body_language.yaml repeat_gap_s)


@dataclass
class Reaction:
    t: float  # when it was decided
    source: str  # pose / glance
    what: str  # the event (pose: approached / waved / bowed / left) or the glance's answer kind
    gesture: str = ""
    say: str = ""
    note: str = ""
    began: Optional[float] = None  # when the motion began (pose), or the strip's oldest frame (glance)
    detail: str = ""


class Sense(Protocol):
    name: str

    def look(self, rgb: np.ndarray, t: float, now: float, states: Sequence[str] = (),
             arms_moving: bool = False) -> List[Reaction]: ...

    def close(self) -> None: ...


class PoseSense:
    """The pose watcher behind the common door: `source` a roplay.social.pose_source.PoseSource."""

    name = "pose"

    def __init__(self, source, persona: str = "", watcher: Optional[Watcher] = None):
        self.src, self.watcher = source, watcher or Watcher()
        self.table = load_responses(persona)
        self.last_people = 0

    def look(self, rgb, t, now, states=(), arms_moving=False) -> List[Reaction]:
        if arms_moving:
            self.watcher.interrupted(t)
            return []
        pf = self.src.detect(rgb, t)
        self.last_people = len(pf.people)
        out = []
        for e in self.watcher.feed(pf):
            if not e.accepted:
                continue
            row = self.table.get(e.kind, {})
            out.append(Reaction(now, self.name, e.kind, gesture=row.get("gesture") or "", note=row.get("note") or "",
                                began=e.began, detail=e.detail))
        return out

    def close(self) -> None:
        self.src.close()


class GlanceSense:
    """The glance behind the common door. `person_seen()`: another sense's view of whether someone is there (the
    pose model's last frame, the eyes' detection); None leaves the gate to the frame difference."""

    name = "glance"

    def __init__(self, glancer: Glancer, person_seen: Optional[Callable[[], Optional[bool]]] = None):
        self.g, self.person_seen = glancer, person_seen

    def look(self, rgb, t, now, states=(), arms_moving=False) -> List[Reaction]:
        self.g.see(rgb, t)
        g = self.g.tick(now, states, arms_moving, self.person_seen() if self.person_seen else None)
        if g is None or not g.acted:
            return []
        a = g.answer
        if a.kind not in (GESTURE, SAY, NOTE):
            return []
        return [Reaction(g.t, self.name, a.kind, gesture=a.gesture, say=a.say, note=a.text(), began=g.frames_t[0],
                         detail=a.raw.strip()[:120])]

    def close(self) -> None:
        self.g.close()


class SenseLane:
    """The senses on each frame, in order (put the pose sense first). `body`: the body lane (request(gesture, now,
    why)); `say`: (now, line) -> the voice; `tell`: (t, note) -> the brain's notes."""

    def __init__(self, senses: Sequence[Sense], body=None, say: Optional[Callable[[float, str], None]] = None,
                 tell: Optional[Callable[[float, str], None]] = None, dedupe_s: float = DEDUPE_S):
        self.senses, self.body, self.say, self.tell = list(senses), body, say, tell
        self.dedupe_s = dedupe_s
        self.log: List[Reaction] = []
        self._last_gesture: Dict[str, float] = {}

    def step(self, rgb: np.ndarray, t: float, now: float, states: Sequence[str] = (),
             arms_moving: bool = False) -> List[Reaction]:
        out = []
        for s in self.senses:
            for r in s.look(rgb, t, now, states, arms_moving):
                if r.gesture and now - self._last_gesture.get(r.gesture, -1e9) < self.dedupe_s:
                    r.detail = (r.detail + " | dropped: already answered").strip(" |")
                    self.log.append(r)
                    continue
                if r.gesture:
                    self._last_gesture[r.gesture] = now
                    if self.body is not None:
                        self.body.request(r.gesture, now, why=f"{r.source}: {r.what}")
                if r.say and self.say is not None:
                    self.say(now, r.say)
                if r.note and self.tell is not None:
                    self.tell(r.t, r.note)
                self.log.append(r)
                out.append(r)
        return out

    def close(self) -> None:
        for s in self.senses:
            s.close()
