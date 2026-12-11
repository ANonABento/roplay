"""Sight turns in a live voice session (roplay.voice.table_live): OFF unless $ROPLAY_SIGHT=1, until the Thor checks
in docs/research/brain_skills_design.md ("The glance is the brain") have passed.

What it does when on: a daemon thread ticks a `SightLane` (roplay.orchestrator.sight) at the near gate's rate with
the conversation's own states (listening / deciding / speaking from the voice loop: `set_voice`, called by run.py;
looking from the table's eyes), and one lock keeps a sight turn and a speech turn apart: a line heard while a glance
runs waits for it to finish (glance_policy.yaml on_conversation: finish; the clip bench's collision estimate).

What it needs and what exists:
- frames: the head camera's colour and depth frames (registered, with the joints). The twin arm: the twin's own head
  camera (in-process rendering). The real arm: roplay.runtime.g2.head_feed (design W5): the voice process's one GDK
  head Camera (RealG2.head_camera, the in-hand check's), colour + the depth of its moment + the joints, read at the
  lane's rate only while the lane looks. A robot without that camera: the lane is not started and the log says so.
- the head (user decision 2026-12-10): idle, the glance owns it; a task or action that uses it holds it, and the lane
  takes no frame until it is free and still again (roplay.social.head_owner): holders here are another process's
  head move (motion_gate.head_busy: an eyes look's sweep / aim and its way back) and the eyes' look in this process
  (TableLive._eyes_lock); any other code claims it on `table.head_owner` (`with table.head_owner.holding(who):`).
  Skips say "head in use: <who>" / "head moving" / "head settling" (the console's Sight view).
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
           depth: Optional[Callable[[], Any]] = None, default: bool = False,
           arms_moving: Optional[Callable[[], bool]] = None) -> Optional[SightLive]:
    """Sight turns for a live session, if $ROPLAY_SIGHT=1 (`default`: off here; the social session passes True:
    roplay.social.session_live). `frames` / `depth`: the head camera's colour and depth frames (default: the twin's
    own camera on the twin arm; the head feed on the real arm). `arms_moving`: also blind while this says the robot
    moves (a gesture player's), besides the table skills' own activity."""
    from roplay.orchestrator.sight import (SightLane, head_arbiter, load_sight_config, own_body_mask, switch,
                                           twin_arms_moving)

    cfg = load_sight_config()
    if not switch("sight", default, cfg):
        return None
    if frames is None and arm == "real":
        frames, depth = real_frames(table.robot)
    if frames is None and arm == "twin":
        frames, depth = twin_live_frames(table.robot)
    if frames is None:
        log.warning("[voice] sight   on ($ROPLAY_SIGHT=1) but there is no head-camera frame stream on the %s arm: "
                    "sight turns stay off", arm)
        return None
    brain = table.brain
    eyes_lock = getattr(table, "_eyes_lock", None)

    def states() -> List[str]:
        s = voice_states()
        if eyes_lock is not None and eyes_lock.locked():
            s.append("looking")
        return s

    clock = time.monotonic  # the live thread's clock (SightLive)
    head = head_arbiter(table.robot, clock, head_sources(table))
    table.head_owner = head.owner  # where a task or action claims the head (module doc)
    skills_moving = twin_arms_moving(table.skills)

    def moving() -> bool:
        return skills_moving() or (arms_moving is not None and bool(arms_moving()))
    lane = SightLane(brain, frames, depth, states, moving, cfg=cfg, own=own_body_mask(), head=head)
    live = SightLive(lane, lane.rate, clock)
    live.start()
    log.info("[voice] sight   on (%s arm): a sight turn when something changes within %.1f m, at most every %.0f s "
             "(configs/social/glance_policy.yaml); only while nobody else uses the head and it is still "
             "(configs/social/head.yaml)", arm, lane.near_cfg.radius_m, lane.policy.gap_s)
    return live


def twin_live_frames(robot) -> Tuple[Callable, Callable]:
    """The twin arm's head colour + depth in a live session, stamped on the lane's (wall) clock: the live twin's own
    clock stands still between moves."""
    from roplay.orchestrator.sight import twin_depth, twin_frames

    twin, twin_d = twin_frames(robot), twin_depth(robot)
    stamp = {"t": 0.0}

    def frames():
        f = twin()
        stamp["t"] = time.monotonic()
        return (stamp["t"], f[1]) if f is not None else None

    def depth():  # read right after frames() (SightLane._frame): the same instant, the same stamp
        d = twin_d()
        d.t = stamp["t"]
        return d
    return frames, depth


def head_sources(table) -> List[Callable[[], Optional[str]]]:
    """Who else uses the head in a live session (module doc): another process's head move (the motion gate's record,
    the real robot only) and the eyes' look in this process."""
    from roplay.social.head_owner import load_head_config, lock_source, motion_gate_source

    out: List[Callable[[], Optional[str]]] = []
    busy = getattr(getattr(table.robot, "gate", None), "head_busy", None)
    if busy is not None:
        out.append(motion_gate_source(busy, load_head_config()["still"]["busy_who_cut"]))
    eyes_lock = getattr(table, "_eyes_lock", None)
    if eyes_lock is not None:
        out.append(lock_source(eyes_lock, "the eyes' look"))
    return out


def real_frames(robot) -> Tuple[Optional[Callable], Optional[Callable]]:
    """The real arm's head frames (roplay.runtime.g2.head_feed) as the lane's (frames, depth), or (None, None) when
    this robot has no head camera to share (the log says why)."""
    if not hasattr(robot, "head_camera"):
        log.warning("[voice] sight   this robot (%s) has no shared head camera (RealG2.head_camera)", type(robot).__name__)
        return None, None
    try:
        from roplay.runtime.g2.head_feed import real_feed

        feed = real_feed(robot)
    except Exception as e:  # noqa: BLE001 -- the social sense never takes the session down
        log.warning("[voice] sight   the head camera could not be opened: %s: %s", type(e).__name__, e)
        return None, None
    return feed.frames, feed.depth
