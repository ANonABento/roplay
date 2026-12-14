"""Speech turns that see: the person's words go to the brain with the newest head-camera frame (checkpoint 1.5).

`SeeingDecider` wraps the brain's decider (outermost: around a PrefetchDecider, so the prefetched request and the one
`hear` sends carry the same picture and the prefetch still hits). For every request whose newest user message is the
person's line (`<Who>: ...` / `<Who> (just now): ...`, plain text), the frame is put in front of that line, in the
request only:

    [..history (text only)..]  user: [caption, <image>, "Person: how many fingers am I holding up?\\n[state]..."]

- **The history stays text only.** Brain.msgs never holds the picture: it is added to the copy of the messages the
  request sends, so the next turn's request has the same line as plain text again (`see` keeps sight turns the same
  way).
- **One frame per line.** The frame is taken once for a given line (the message's text) and reused for every request
  that carries that line: the prefetch and `hear`'s first decision, and the decisions after a tool in the same turn
  (the prefix stays byte for byte the same within the turn, so the server's cache keeps matching).
- **Which turns.** `rule: always` (configs/social/session.yaml speech_sight): every speech turn. No keyword test of
  the words (user decision 12-11: the model decides what in the picture matters). `off`: none.
- **Frame too old or none:** the line goes as plain text (the log says why, once per line).
- A sight turn's request (its last user message already carries frames) and a "[harness]" / "[sight]" line are left
  as they are.

Frames: `frames()` -> (t, rgb) or None, `clock()` the same clock as t. In a live session the sight lane's own reads
(`FrameTap` around the lane's frame source: no second camera read); in the twin, the twin's head camera.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "social" / "session.yaml"
_OWN = ("_inner", "_frames", "_clock", "_cfg", "_who", "_kept", "_lock", "seen", "on")
log = logging.getLogger("roplay.voice")


def load_session_config(path: Path | str = CONFIG) -> Dict:
    return yaml.safe_load(Path(path).read_text())


def speech_sight_on(cfg: Optional[Dict] = None) -> bool:
    """Is seeing on for speech turns? $ROPLAY_SPEECH_SIGHT (1 / 0) over session.yaml speech_sight.default, and the
    rule not `off`."""
    s = (cfg or load_session_config())["speech_sight"]
    v = os.environ.get(s.get("env", ""), "").strip().lower()
    on = True if v in ("1", "true", "on", "yes") else False if v in ("0", "false", "off", "no") else bool(s["default"])
    return on and s.get("rule", "always") != "off"


class FrameTap:
    """A frame source that remembers what it last returned: the sight lane reads through it (its own rate, only
    while the head is free and still) and speech turns take the newest of those reads -- one reader of the camera."""

    def __init__(self, frames: Callable[[], Optional[Tuple[float, np.ndarray]]]):
        self.inner = frames
        self.last: Optional[Tuple[float, np.ndarray]] = None

    def __call__(self) -> Optional[Tuple[float, np.ndarray]]:
        fr = self.inner()
        if fr is not None:
            self.last = fr
        return fr

    def newest(self) -> Optional[Tuple[float, np.ndarray]]:
        return self.last


def jpeg(rgb: np.ndarray, cfg: Dict) -> bytes:
    from roplay.social.glance import encode_jpeg

    s = cfg["speech_sight"]
    return encode_jpeg(rgb, int(s["long_side_px"]), int(s["jpeg_quality"]))


def image_part(jpeg_bytes: bytes) -> Dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode()}}


class SeeingDecider:
    """The brain's decider, with the newest head frame put in front of the person's line (module doc). Every other
    attribute (prefetch / peek / cancel / stop / last_gain_s / last_estimate_s ...) is the wrapped decider's, read and
    set through."""

    def __init__(self, inner, frames: Callable[[], Optional[Tuple[float, np.ndarray]]], clock: Callable[[], float],
                 who: str, cfg: Optional[Dict] = None, on: bool = True):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_frames", frames)
        object.__setattr__(self, "_clock", clock)
        object.__setattr__(self, "_cfg", cfg or load_session_config())
        object.__setattr__(self, "_who", who)
        object.__setattr__(self, "_kept", {})  # line text -> (jpeg | None, why, frame age s)
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "seen", [])  # per line: {"line", "attached", "why", "age_s"} (logs, tests, the bench)
        object.__setattr__(self, "on", on)

    # -- the one change to a request -----------------------------------------------------------------------------------
    def _is_line(self, content) -> bool:
        if not isinstance(content, str):
            return False
        return content.startswith(f"{self._who}:") or content.startswith(f"{self._who} (just now):")

    def _frame_for(self, line: str) -> Optional[bytes]:
        with self._lock:
            if line in self._kept:
                return self._kept[line][0]
            fr, why, age = self._frames(), "", None
            jp = None
            if fr is None:
                why = "no head frame"
            else:
                age = max(0.0, self._clock() - float(fr[0]))
                if age > float(self._cfg["speech_sight"]["max_age_s"]):
                    why = f"the newest head frame is {age:.1f} s old"
                else:
                    jp = jpeg(np.asarray(fr[1]), self._cfg)
            if len(self._kept) > 32:  # only the current lines matter
                self._kept.clear()
            self._kept[line] = (jp, why, age)
            rec = {"line": line.split("\n", 1)[0][:120], "attached": jp is not None, "why": why,
                   "age_s": None if age is None else round(age, 3)}
            self.seen.append(rec)
            if jp is None:
                log.info("[voice] sight   speech turn without a picture: %s", why)
            return jp

    def with_frame(self, messages: List[dict]) -> List[dict]:
        """The request's messages, the person's line with the frame in front (module doc); else as given."""
        if not self.on:
            return messages
        k = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"), None)
        if k is None or not self._is_line(messages[k].get("content")):
            return messages
        line = messages[k]["content"]
        jp = self._frame_for(line)
        if jp is None:
            return messages
        user = {**messages[k], "content": [{"type": "text", "text": self._cfg["speech_sight"]["caption"]},
                                            image_part(jp), {"type": "text", "text": line}]}
        return messages[:k] + [user] + messages[k + 1:]

    # -- the decider's surface -----------------------------------------------------------------------------------------
    def decide(self, messages, tools):
        return self._inner.decide(self.with_frame(messages), tools)

    def __getattr__(self, name: str) -> Any:
        """stream / open_chunks / prefetch: the wrapped decider's, with the frame put in (only if it has them: the
        brain checks `hasattr(decider, "stream" / "prefetch")`); anything else: the wrapped decider's as is."""
        fn = getattr(self._inner, name)
        if name in ("stream", "open_chunks", "prefetch"):
            def seeing(messages, tools, *a, **k):
                return fn(self.with_frame(messages), tools, *a, **k)
            return seeing
        return fn

    def __setattr__(self, name: str, value) -> None:
        if name in _OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self._inner, name, value)


def wrap(brain, frames: Callable[[], Optional[Tuple[float, np.ndarray]]], clock: Callable[[], float],
         cfg: Optional[Dict] = None) -> Optional[SeeingDecider]:
    """Speech turns on `brain` see (if on: speech_sight_on): its decider wrapped, one line in the system prompt.
    Returns the wrapper, or None (off: nothing changed)."""
    cfg = cfg or load_session_config()
    if not speech_sight_on(cfg):
        log.info("[voice] sight   speech turns: text only ($%s / session.yaml speech_sight)", cfg["speech_sight"]["env"])
        return None
    who = brain.role.words.get("who", "customer").capitalize()
    d = SeeingDecider(brain.decider, frames, clock, who, cfg)
    brain.decider = d
    line = cfg["speech_sight"].get("system_line")
    if line:
        brain.system += "\n" + line
    log.info("[voice] sight   speech turns see the newest head frame (rule %s, max age %.1f s)",
             cfg["speech_sight"]["rule"], float(cfg["speech_sight"]["max_age_s"]))
    return d
