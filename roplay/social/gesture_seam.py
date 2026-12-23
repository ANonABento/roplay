"""Who plays the brain's `act(<gesture>)` on this robot, and keeping the first gesture of a chat from stalling.

    real robot  roplay.runtime.g2.real_gestures.attach_real_gestures(session, robot, scene=, head_owner=,
                registry_dir=) (configs/social/session.yaml gestures.real_player): the session's skills are wrapped so
                act(<registered gesture>) is rehearsed in the twin from where the robot is and played on the RealG2
                by the console's player. Offered to the brain: the gestures CLEARED for this robot (real_ok, cleared in
                the console's Library); an uncleared one is never offered. `scene` is required by the player (without
                it every gesture is refused): the session's table measurement (the newest eyes look the console
                passes, else the scenario's measured table).
    twin        roplay.orchestrator.sight.attach_gestures (the body lane: the modular gestures, from the current pose)
    tests       any `player(brain, robot, skills) -> names`, passed in

The player module missing or failing: no gestures, and `act` is not offered to the brain at all, so it can't claim a
move it didn't make (the system prompt says it can't move: session_live.social_system_prompt).

**Pre-rehearsal (real robot).** The first `act` of each gesture costs a twin rehearsal (~6 s for a nod on the Mac,
more on the Thor) the person would wait through. `PreRehearse` rehearses every cleared gesture from the robot's
current pose in a background thread (niced: the conversation comes first) at session start, after every gesture
played and every `refresh_s`, through the player's own rehearsal reuse (RealGestures._cached: same gesture, scene,
speed, joints within start_tol_rad, younger than rehearsal_max_age_s). A gesture asked while one is being rehearsed
waits for that one (one rehearsal at a time). Numbers: session.yaml `prerehearse`.

A `Gestures` comes back: `names` (what `act` may play), `kind` ("real" / "twin" / "fake" / "none"), `why` (no
player: why), `playing()` (a gesture is moving the robot now: the sight lane is blind meanwhile), `pre` (PreRehearse).
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from roplay.factory.gesture.skill import REST

log = logging.getLogger("roplay.voice")
GESTURE_ACTIVITY = "gesture:"  # real_gestures: the skills' activity while a gesture plays ("gesture:<name>")


@dataclass
class Gestures:
    names: List[str] = field(default_factory=list)
    kind: str = "none"
    why: str = ""
    handle: Any = None
    playing: Callable[[], bool] = lambda: False
    pre: Any = None


def load_real_player(spec: str) -> Optional[Callable]:
    """`module:function` -> the function, or None when the module is not there (a branch without the player)."""
    mod, _, fn = spec.partition(":")
    try:
        m = importlib.import_module(mod)
    except ModuleNotFoundError as e:
        if e.name and mod.startswith(e.name):  # the player module itself is missing, not one of its imports
            return None
        raise
    return getattr(m, fn, None)


class PreRehearse:
    """Keeps a passing rehearsal of every cleared gesture ready from the robot's current pose (module doc)."""

    def __init__(self, rg, robot, scene, cfg: Dict, busy: Callable[[], bool], clock: Callable[[], float] = time.monotonic):
        self.rg, self.robot, self.scene, self.cfg, self.busy, self.clock = rg, robot, scene, cfg, busy, clock
        self.lock = threading.Lock()  # one rehearsal at a time: this thread's and a play's
        self._kick = threading.Event()
        self._stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.done: List[Dict[str, Any]] = []  # each pass: {t, gesture, s, verdict}
        # where the robot rests for the next gesture, when something else moves it meanwhile (the idle layer's breath,
        # M4: roplay.social.idle_layer.IdleLayer.home -- a gesture takes the body back to there first); None: read the
        # robot's joints, as before
        self.pose: Callable[[], Optional[Dict[str, float]]] = lambda: None
        cached = rg._cached

        def locked(*a, **k):
            with self.lock:
                return cached(*a, **k)
        rg._cached = locked  # the player's own rehearsal path, serialised
        play = rg.play

        def played(clip):
            try:
                return play(clip)
            finally:
                self.kick()  # the robot moved: rehearse from where it is now
        rg.play = played

    def kick(self) -> None:
        self._kick.set()

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True, name="gesture-prerehearse")
        self.thread.start()
        self.kick()

    def stop(self) -> None:
        self._stop.set()
        self._kick.set()
        if self.thread is not None:
            self.thread.join(float(self.cfg["join_s"]))

    def _nice(self) -> None:
        try:  # Linux: a thread's own nice (servo_rt does the same); elsewhere nothing
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.cfg["nice"]))
        except (AttributeError, OSError):
            pass

    def _run(self) -> None:
        self._nice()
        while not self._stop.is_set():
            self._kick.wait(float(self.cfg["refresh_s"]))
            self._kick.clear()
            if self._stop.is_set():
                return
            time.sleep(float(self.cfg["settle_s"]))  # the robot still after its move before its joints are read
            try:
                self.pass_once()
            except Exception:  # noqa: BLE001 -- a head start, never a reason to fail the session
                log.exception("[voice] gesture pre-rehearsal failed")

    def pass_once(self) -> List[Dict[str, Any]]:
        """Rehearse (or find rehearsed) every cleared gesture from the joints now; stops early if the robot gets busy."""
        from roplay.runtime.g2 import gesture_player as GP

        out = []
        meas = self.rg.scene_now()
        if meas is None:
            return out
        rest = [REST] if callable(getattr(self.rg, "rest_on", None)) and self.rg.rest_on() else []
        for name in list(self.rg.cleared()) + rest:  # (rest too: after a stop it is the likely next move)
            if self._stop.is_set() or self.busy():
                break
            every = list(self.robot.profile.joints)
            joints = {j: float(v) for j, v in zip(every, self.robot.joint_positions(every))}
            if (rest := self.pose()) is not None:  # (the idle breathes around it: rehearse from it, M4)
                joints.update(rest)
            cn = getattr(self.rg, "class_now", None)  # (the class the next play rehearses at; no vendor call here)
            klass = cn() if callable(cn) else GP.class_for_mode(GP.speed_in_use(self.robot)["mode"])
            t0 = self.clock()
            # (a phased gesture, character controller M1: every piece -- the way in from here, the rest from their
            # join poses -- into the player's piece cache; any other: the whole gesture, as before)
            phased = callable(getattr(self.rg, "phased", None)) and self.rg.phased(name) is not None
            res = self.rg.warm(name, meas, joints, klass) if phased else self.rg._cached(name, meas, joints, klass)[0]
            rec = {"t": round(t0, 2), "gesture": name, "s": round(self.clock() - t0, 2), "verdict": res.get("verdict")}
            out.append(rec)
            if rec["s"] > float(self.cfg["log_over_s"]):  # a real rehearsal ran (a cache hit takes no time)
                log.info("[voice] gesture pre-rehearsed %s in %.1f s: %s", name, rec["s"], rec["verdict"])
        self.done += out
        return out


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
        try:
            rg = fn(SimpleNamespace(brain=brain), robot, scene=scene, head_owner=head_owner, registry_dir=reg)
            cleared = list(rg.cleared())
            # (`rest`, back to the console's start pose, goes with the cleared gestures: real_gestures.rest_on)
            rest = [REST] if cleared and callable(getattr(rg, "rest_on", None)) and rg.rest_on() else []
        except Exception as e:  # noqa: BLE001
            log.exception("[voice] gesture the player failed to attach")
            return Gestures(why=f"the gesture player failed to attach: {type(e).__name__}: {e}")
        acts = brain.tb.skills  # the player's wrapper (RealGestureActs): its activity is "gesture:<name>" while one plays

        def playing() -> bool:
            return (getattr(acts, "activity", "") or "").startswith(GESTURE_ACTIVITY)
        out = Gestures(cleared + rest, "real", why="" if cleared else "no gesture is cleared for this robot (console Library)",
                       handle=rg, playing=playing)
        pc = cfg.get("prerehearse") or {}
        if cleared and pc.get("on", True):
            out.pre = PreRehearse(rg, robot, scene, pc, busy=lambda: bool(getattr(acts, "activity", "")))
            out.pre.start()
        return out
    from roplay.orchestrator.sight import attach_gestures

    body = attach_gestures(brain, robot, scene, {"gesture_registry": str(reg)})
    if body is None:
        return Gestures(why=f"no gestures in {reg}")
    return Gestures(list(body.gestures), "twin", handle=body, playing=lambda: bool(body.playing))
