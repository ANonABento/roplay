"""Sight turns in a live voice session (roplay.voice.table_live): OFF unless $ROPLAY_SIGHT=1, until the Thor checks
in docs/research/brain_skills_design.md ("The glance is the brain") have passed.

What it does when on: a daemon thread ticks a `SightLane` (roplay.orchestrator.sight) at the near gate's rate with
the conversation's own states (listening / deciding / speaking from the voice loop: `set_voice`, called by run.py;
looking from the table's eyes), and one lock keeps a sight turn and a speech turn apart: a line heard while a glance
runs waits for it to finish (glance_policy.yaml on_conversation: finish; the clip bench's collision estimate).

What it needs and what exists:
- frames: the head camera's colour and depth frames (registered, with the joints). The twin arm: the twin's own head
  camera (in-process rendering). The real arm: no frame stream exists yet (proposal W5 in the design doc: the eyes'
  capture hands frames over); without one the lane is not started and the log says so.
- when to look: the near gate (configs/social/glance_policy.yaml `near`): something changed within R since the last
  glance, at most once per gap; the robot's own body cut out (its model at the frame's joints). No pose model.
- the gesture player: none on the real robot (act stays as it is there); the twin arm has none in a live session
  either (BodyLane is the twin session builders'), so a sight turn's act is recorded as today.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

log = logging.getLogger("roplay.voice")
_voice: dict = {"interrupt": None, "respond": None}


def set_voice(interrupt, respond: Callable[[], Any]) -> None:
    """The voice loop's state holders (run.py): `interrupt` (roplay.voice.loop.Interrupt: busy = a reply is being
    written or played, paused = the person is talking over it) and `respond()` -> the live BrainVoice (_busy = inside
    a turn)."""
    _voice.update(interrupt=interrupt, respond=respond)


def voice_states() -> List[str]:
    out = []
    i, r = _voice["interrupt"], _voice["respond"]
    if i is not None:
        if getattr(i, "paused", False):
            out.append("listening")
        if getattr(i, "busy", False):
            out.append("speaking")
    if r is not None and getattr(r(), "_busy", False):
        out.append("deciding")
    return out


class SightLive:
    """The lane on its own thread (module doc)."""

    def __init__(self, lane, rate_hz: float, clock: Callable[[], float] = time.monotonic):
        self.lane, self.rate, self.clock = lane, rate_hz, clock
        self.lock = threading.RLock()  # a sight turn or a speech turn, never both
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        brain = lane.brain
        hear = brain.hear

        def heard(text, *a, **k):  # a line waits for a glance in flight (on_conversation: finish)
            with self.lock:
                try:
                    return hear(text, *a, **k)
                finally:
                    lane.turn_over(self.clock())
        brain.hear = heard

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="sight")
        self._thread.start()

    def _run(self) -> None:
        dt = 1.0 / self.rate
        while not self._stop.wait(dt):
            try:
                with self.lock:
                    self.lane.tick(self.clock())
            except Exception:  # noqa: BLE001 -- the social sense never takes the session down
                log.exception("[voice] sight   tick failed")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        self.lane.close()


def attach(table, arm: str, frames: Optional[Callable[[], Optional[Tuple[float, np.ndarray]]]] = None,
           depth: Optional[Callable[[], Any]] = None) -> Optional[SightLive]:
    """Sight turns for a live table session, if $ROPLAY_SIGHT=1 (default off here). `frames` / `depth`: the head
    camera's colour and depth frames (default: the twin's own camera on the twin arm; none on the real arm)."""
    from roplay.orchestrator.sight import (SightLane, load_sight_config, own_body_mask, switch, twin_arms_moving,
                                           twin_depth, twin_frames)

    cfg = load_sight_config()
    if not switch("sight", False, cfg):
        return None
    if frames is None and arm == "twin":
        twin, twin_d = twin_frames(table.robot), twin_depth(table.robot)
        stamp = {"t": 0.0}

        def frames():  # the twin's frame, stamped on the lane's (wall) clock: the live twin's clock stands between moves
            f = twin()
            stamp["t"] = time.monotonic()
            return (stamp["t"], f[1]) if f is not None else None

        def depth():  # read right after frames() (SightLane._frame): the same instant, the same stamp
            d = twin_d()
            d.t = stamp["t"]
            return d
    if frames is None:
        log.warning("[voice] sight   on ($ROPLAY_SIGHT=1) but there is no head-camera frame stream on the %s arm yet "
                    "(design doc W5): sight turns stay off", arm)
        return None
    brain = table.brain
    eyes_lock = getattr(table, "_eyes_lock", None)

    def states() -> List[str]:
        s = voice_states()
        if eyes_lock is not None and eyes_lock.locked():
            s.append("looking")
        return s

    lane = SightLane(brain, frames, depth, states, twin_arms_moving(table.skills), cfg=cfg, own=own_body_mask())
    live = SightLive(lane, lane.rate)
    live.start()
    log.info("[voice] sight   on: a sight turn when something changes within %.1f m, at most every %.0f s "
             "(configs/social/glance_policy.yaml)", lane.near_cfg.radius_m, lane.policy.gap_s)
    return live
