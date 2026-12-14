"""The persona's table from a watcher event to a response (configs/social/responses.yaml), and the loop that runs
the watcher on the head camera's frames in the twin.

    frames (the eyes' own camera frames, `FrameTap`) -> pose source -> Watcher -> accepted event
        -> the persona's row: gestures to try (the body lane: roplay.orchestrator.next.body_lane) + a note for the brain

Nothing here calls the LLM or sends a frame anywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from roplay.social.watcher import WatchEvent, Watcher

TABLE = Path(__file__).resolve().parents[2] / "configs" / "social" / "responses.yaml"


def load_responses(persona: str, path: Path | str = TABLE) -> Dict[str, Dict]:
    d = yaml.safe_load(Path(path).read_text())
    rows = {k: dict(v) for k, v in d["default"].items()}
    for k, v in ((d.get("personas") or {}).get(persona) or {}).items():
        rows[k] = {**rows.get(k, {}), **v}
    return rows


class FrameTap:
    """The head camera's frames as the eyes get them: one camera, one owner. In the twin that is
    `robot.camera_frame(name)` (a frame per camera period, cached: asking again within a period returns the same
    frame, no second render). On the robot it would be the eyes' frame stream (the doc has the proposal); never a
    second open of the camera."""

    def __init__(self, robot, camera: str = "head_color"):
        self.r, self.camera = robot, camera
        self.last_stamp: Optional[float] = None

    def latest(self):
        f = self.r.camera_frame(self.camera)
        new = f.stamp != self.last_stamp
        self.last_stamp = f.stamp
        return f, new


@dataclass
class SocialRecord:
    t: float
    kind: str  # frame / event / response
    detail: Dict = field(default_factory=dict)


class SocialLoop:
    """The watcher at `rate_hz` on the twin's clock (an idle hook and a per-step hook both call `tick`), with the
    persona's responses. `body`: the body lane (request(gesture, now, why)); `tell`: (t, note) -> the brain's notes."""

    def __init__(self, tap: FrameTap, source, persona: str, body=None, tell: Optional[Callable[[float, str], None]] = None,
                 watcher: Optional[Watcher] = None, rate_hz: Optional[float] = None,
                 before_frame: Optional[Callable[[float], None]] = None, blind: Optional[Callable[[], bool]] = None):
        """`blind()`: the camera's view is the robot's own business now (its arms moving in front of it)."""
        self.tap, self.src, self.body, self.tell = tap, source, body, tell
        self.blind = blind
        self.watcher = watcher or Watcher()
        self.rate = float(rate_hz or self.watcher.R["rate_hz"])
        self.table = load_responses(persona)
        self.before_frame = before_frame  # e.g. pose the twin person for this instant
        self.next_t = 0.0
        self.log: List[SocialRecord] = []
        self.busy = False

    def tick(self, now: float) -> None:
        if self.busy or now + 1e-9 < self.next_t:
            return
        self.busy = True
        try:
            self.next_t = now + 1.0 / self.rate
            if self.before_frame is not None:
                self.before_frame(now)
            if self.blind is not None and self.blind():
                # the robot's own arm is moving in front of its camera: a person hidden by it is not a person who
                # bowed (twin, greeting run 2: a lost person during the robot's wave read as a bow). Nothing is read
                self.watcher.interrupted(now)
                self.log.append(SocialRecord(round(now, 3), "blind", {}))
                return
            f, _ = self.tap.latest()
            t0 = time.perf_counter()
            pf = self.src.detect(f.image, f.stamp)
            p = pf.main_person()
            self.log.append(SocialRecord(round(now, 3), "frame", {"people": len(pf.people), "model_ms": round(pf.model_ms, 1),
                                                                   "wall_ms": round((time.perf_counter() - t0) * 1e3, 1),
                                                                   "kp": {k: [round(float(x), 1) for x in v]
                                                                          for k, v in (p.kp.items() if p else [])},
                                                                   "conf": {k: round(v, 2) for k, v in (p.conf.items() if p else [])}}))
            for e in self.watcher.feed(pf):
                self._event(e, now)
        finally:
            self.busy = False

    def _event(self, e: WatchEvent, now: float) -> None:
        self.log.append(SocialRecord(round(now, 3), "event", {"kind": e.kind, "confidence": round(e.confidence, 2),
                                                              "began": round(e.began, 2), "accepted": e.accepted,
                                                              "why": e.why, "detail": e.detail}))
        if not e.accepted:
            return
        row = self.table.get(e.kind, {})
        g = row.get("gesture") or ""
        if g and self.body is not None:
            d = self.body.request(g, now, why=f"the person {e.kind}")
            self.log.append(SocialRecord(round(now, 3), "response", {"event": e.kind, "asked": g,
                                                                     "verdict": d.verdict, "gesture": d.gesture,
                                                                     "why": d.why}))
        if self.tell is not None and row.get("note"):
            self.tell(e.t, row["note"])
