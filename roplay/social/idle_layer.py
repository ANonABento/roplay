"""The idle layer (character controller plan 12-12 §3 M4): the robot breathes -- a small torso and head motion around the
pose it rests in -- while nobody gestures and the glance does not need the head. The motion and its safety are
roplay.runtime.g2.idle (a box around the rest pose cleared in the twin, the breath rehearsed inside it, played slower
than rehearsed); this is the thread that plays it and gives the body up.

Who owns the body, in order (`why_not`; any reason: no breath starts, and a breath under way gives the body up):

    off          the session's switch (configs/social/session.yaml `idle_layer`; $ROPLAY_IDLE): the social session only
    gesture      a gesture is under way or waiting (the gesture runner's busy(); `paused` while one plays)
    stop         a gesture's stop holds the robot (RealGestures.stopped, M2): stop means stop
    head         someone else holds the head (roplay.social.head_owner: an eyes' look, a head gesture)
    glance       the glance needs a still head now (SightLane.wants_head: the conversation is quiet, so the lane
                 watches for a change -- user decision 2026-12-10: idle, the glance owns the head)
    talk         (before a breath only) the person is talking or the turn was cut: the robot keeps still

Giving the body up (`leave`, gesture_player.play's M4 hook): the breath brakes along its rows (as a stop does) and goes
home along the REHEARSED breath's rows at up to their pace (RealGestures.rewind_plan over IdlePlan.fast: the M2
rewind), so the next gesture starts from the rest pose its pre-rehearsal used. A gesture waits for that (`paused`,
at most idle.yield_wait_s); its own start check still decides.

A person's stop (the reflex hook, inside gesture_player.play) brakes the breath and HOLDS, as for any gesture: the
stop is kept as RealGestures.stopped, so a gesture asked next rewinds home first (M2). With nothing asked, the idle goes
home and breathes again only after idle.resume_quiet_s with no hold and no one talking.

Speed: nothing here is on the reply path. The thread polls flags (idle.poll_s); rehearsals run in it, in the background,
once per rest pose, scene and class (the piece cache).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional

log = logging.getLogger("roplay.voice")
WHO = "idle"  # the head owner's name for the idle while it breathes
LOG_KEEP = 200  # the idle's own log keeps this many entries (a breath every 5.7 s: ~19 min)


def switch(cfg: Dict[str, Any], char: Optional[Dict[str, Any]] = None) -> bool:
    """Is the idle layer on for this session? $<env> (1/0) wins, then the session's own `idle_layer.default`, then
    character.yaml idle.enabled (off: no other session breathes)."""
    sc = cfg.get("idle_layer") or {}
    env = os.environ.get(str(sc.get("env") or "ROPLAY_IDLE"))
    if env is not None and env.strip() != "":
        return env.strip() not in ("0", "false", "off", "no")
    if "default" in sc:
        return bool(sc["default"])
    return bool(((char or {}).get("idle") or {}).get("enabled", False))


def is_idle_stop(st) -> bool:
    """Is RealGestures.stopped the idle's own (a breath or its way home held by a person's stop)?"""
    from roplay.runtime.g2.idle import IDLE

    return st is not None and str(getattr(st.plan, "gesture", "")).startswith(IDLE)


class IdleLayer:
    """The idle thread (module doc). `rg`: RealGestures; `busy()` -> the gesture under way or waiting, else None;
    `head_owner`: the sight lane's HeadOwner; `wants_head()` -> the glance needs a still head now; `talk()` -> why
    the robot keeps still now (the person talks), else None."""

    def __init__(self, rg, robot, *, busy: Callable[[], Optional[str]] = lambda: None, head_owner=None,
                 wants_head: Optional[Callable[[], bool]] = None, talk: Optional[Callable[[], Optional[str]]] = None,
                 scene: Optional[Callable[[], Any]] = None, spec=None, nice: Optional[int] = None,
                 clock: Callable[[], float] = time.monotonic):
        from roplay.runtime.g2.idle import IdleSpec

        self.rg, self.robot, self.busy, self.head_owner = rg, robot, busy, head_owner
        self.wants_head, self.talk, self.clock, self.nice = wants_head, talk, clock, nice
        self.scene = scene or rg.scene_now
        self.spec = spec or IdleSpec.from_config(rg.char)
        self.on = True
        self.plan = None  # idle.IdlePlan of the current home
        self._plan_key: Optional[tuple] = None
        self.refused: Optional[str] = None  # why the last idle plan was refused
        self._refused_key: Optional[tuple] = None
        self._cv = threading.Condition()
        self._pauses = 0
        self.playing = False  # a breath or its way home is under way (the body is the idle's)
        self._quiet_since: Optional[float] = None
        self._stop = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.log: List[Dict[str, Any]] = []
        self.breaths = 0

    # --- who owns the body ---------------------------------------------------------------------------------------
    def why_not(self, starting: bool = False) -> Optional[str]:
        """Why the idle may not breathe now (module doc), else None. `starting`: also keep still while the person
        talks (a breath under way is held by their stop instead, inside the play)."""
        if self._stop.is_set():
            return "closing"
        if not self.on:
            return "off"
        if self._pauses:
            return "a gesture takes the body"
        try:
            if b := self.busy():
                return f"gesture {b}"
        except Exception:  # noqa: BLE001 -- a read that fails: the body is not ours
            return "gesture: unread"
        st = getattr(self.rg, "stopped", None)
        if st is not None and not is_idle_stop(st):
            return "a gesture's stop holds the robot"
        if self.head_owner is not None:
            other = [h.who for h in self.head_owner.holders() if h.who != WHO]
            if other:
                return f"head in use: {other[0]}"
        if self.wants_head is not None and self.wants_head():
            return "the glance needs the head"
        act = getattr(getattr(self.rg, "sk", None), "activity", "") or ""
        if act:
            return f"busy: {act}"
        if starting and self.talk is not None and (why := self.talk()):
            return why
        return None

    def leave(self) -> Optional[str]:
        """gesture_player.play's `leave` for a breath: the body is wanted elsewhere."""
        return self.why_not(starting=False)

    def home(self) -> Optional[Dict[str, float]]:
        """Where the robot rests while the idle owns it (the pre-rehearsal rehearses from here: every gesture starts
        here once the idle gave the body back), else None."""
        p = self.plan
        if p is not None and (self.playing or is_idle_stop(getattr(self.rg, "stopped", None))):
            return dict(p.home)
        return None

    @contextmanager
    def paused(self, who: str) -> Iterator[None]:
        """`who` (a gesture) takes the body: no breath starts meanwhile, and one under way is given up -- waited for at
        most yield_wait_s (its brake and its way home)."""
        with self._cv:
            self._pauses += 1
        try:
            t_end = time.monotonic() + self.spec.yield_wait_s
            with self._cv:
                while self.playing and time.monotonic() < t_end:
                    self._cv.wait(max(0.0, t_end - time.monotonic()))
                late = self.playing
            if late:
                log.warning("[voice] idle    %s waited %.1f s and the idle still holds the body: it goes on, its own "
                            "checks decide", who, self.spec.yield_wait_s)
            yield
        finally:
            with self._cv:
                self._pauses -= 1

    def wrap(self, play: Callable[[str], Any]) -> Callable[[str], Any]:
        """A gesture player that takes the body from the idle first (`paused`)."""
        def played(clip: str):
            with self.paused(f"gesture {clip}"):
                return play(clip)
        return played

    # --- the thread ----------------------------------------------------------------------------------------------
    def start(self) -> "IdleLayer":
        self.thread = threading.Thread(target=self._run, daemon=True, name="idle-layer")
        self.thread.start()
        return self

    def close(self, join_s: float) -> None:
        self._stop.set()
        with self._cv:
            self._cv.notify_all()
        if self.thread is not None:
            self.thread.join(join_s)

    def _note(self, what: str, **kw: Any) -> None:
        self.log.append({"t": round(self.clock(), 3), "what": what, **kw})
        del self.log[:-LOG_KEEP]

    def _run(self) -> None:
        if self.nice is not None:
            try:  # (Linux: the thread's own nice, as the pre-rehearsal's: the conversation and the arm come first)
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.nice))
            except (AttributeError, OSError):
                pass
        while not self._stop.wait(self.spec.poll_s):
            try:
                self.step()
            except Exception:  # noqa: BLE001 -- the idle is never the session's end
                log.exception("[voice] idle    step failed")
                self.plan = None

    def _busy(self, on: bool) -> None:
        with self._cv:
            self.playing = on
            self._cv.notify_all()

    def step(self) -> Optional[Dict[str, Any]]:
        """One look (module doc): breathe once, go home out of a held stop, or nothing. -> the play's record, if any."""
        if is_idle_stop(getattr(self.rg, "stopped", None)):
            return self._resume()
        if self.why_not(starting=True):
            return None
        self._busy(True)
        try:
            if self.why_not(starting=True):  # (asked meanwhile: a gesture's pause came first)
                return None
            plan = self._plan()
            if plan is None:
                return None
            rec = self._play(plan.played, leave=self.leave)
            if rec.get("ok"):
                self.breaths += 1
                return rec
            if rec.get("moved") and rec.get("left"):
                self._note("yield", why=rec["left"])
                self._home_from(plan, rec, plan.fast, plan.fast_s(self._s_end(rec)))
            elif rec.get("moved"):
                self._held(plan.fast, plan.fast_s(self._s_end(rec)), plan, rec)
            else:
                self._note("refused", why=rec.get("why"))
                log.info("[voice] idle    a breath was refused before moving: %s", rec.get("why"))
                self.plan = None
            return rec
        finally:
            self._busy(False)

    @staticmethod
    def _s_end(rec: Dict[str, Any]) -> float:
        b = rec.get("brake") or {}
        return float(b["s_end"]) if b.get("made") else float((rec.get("abort") or {}).get("at_tick") or 0)

    def _key(self, klass: str) -> tuple:
        return (klass, self.rg._scene_key(self.scene()))

    def _plan(self):
        """The idle plan for where the robot rests now (cached per home, scene and class); None: none here."""
        from roplay.runtime.g2 import gesture_player as GP
        from roplay.runtime.g2.idle import IdleRefused, names_for

        meas = self.scene()
        if meas is None:
            return None
        self.rg._settle_after_last()
        every = list(self.robot.profile.joints)
        joints = {j: float(v) for j, v in zip(every, self.robot.joint_positions(every))}
        self._use = GP.use_for_play(self.robot, self.rg.cfg)
        klass = GP.class_for_use(self._use)
        key = self._key(klass)
        tol = float(self.rg.cfg["start_tol_rad"])
        p = self.plan
        fresh = p is not None and time.time() - p.rehearsed_at <= float(self.rg.cfg["rehearsal_max_age_s"])
        if p is not None and fresh and key == self._plan_key and all(
                abs(joints.get(j, v) - v) <= tol for j, v in p.home.items()):
            return p
        home = {j: joints[j] for j in names_for(joints, self.robot.profile)}
        rkey = (key, tuple(round(v / tol) for v in home.values()))
        if self._refused_key == rkey:
            return None  # (refused here already: not rehearsed again until the robot rests elsewhere)
        try:
            p = self.rg.idle_plan(home, meas, klass)
        except IdleRefused as e:
            self.refused, self._refused_key, self.plan = str(e), rkey, None
            self._note("refused", why=str(e))
            log.info("[voice] idle    no idle here: %s", e)
            return None
        self.plan, self._plan_key, self.refused, self._refused_key = p, key, None, None
        self._note("cleared", **p.info)
        log.info("[voice] idle    cleared in the twin: box %s, breath %.2f s rehearsed, %.2f s played", p.info["box_s"],
                 p.info["breath_rehearsed_s"], p.info["breath_played_s"])
        return p

    def _play(self, plan, leave=None) -> Dict[str, Any]:
        """gesture_player.play `plan` with every check, the head held as the idle's meanwhile."""
        from roplay.runtime.g2 import gesture_player as GP

        token = self.head_owner.claim(WHO) if self.head_owner is not None else None
        try:
            use = getattr(self, "_use", None) or GP.use_for_play(self.robot, self.rg.cfg)
            rec = GP.play(self.robot, plan, self.rg.cfg, use=use, leave=leave,
                          log=lambda s: log.debug("[voice] idle    %s", s))
        finally:
            if token is not None:
                self.head_owner.release(token)
        if rec.get("moved"):
            self.rg._moved_end = self.robot.now()
        return rec

    def _home_from(self, plan, rec, fast, s: float) -> None:
        """Back home along the rehearsed rows from path parameter `s` of `fast` (the M2 rewind)."""
        from roplay.runtime.g2.real_gestures import Stopped

        st = Stopped(fast, s, plan.rehearsed_at, self.rg._scene_key(self.scene()))
        rw = self.rg.rewind_plan(st)
        if rw is None:
            return  # (at home already)
        back = self._play(rw)
        self._note("home", ok=bool(back.get("ok")), s=round(rw.duration_s, 3), why=back.get("why"))
        if not back.get("ok") and back.get("moved"):
            self._held(rw, self._s_end(back), plan, back)

    def _held(self, fast, s: float, plan, rec) -> None:
        """A person's stop held the idle on `fast` at `s`: kept as RealGestures.stopped (a gesture asked next rewinds
        home first, M2); the idle itself goes home after resume_quiet_s of quiet (`_resume`)."""
        from roplay.runtime.g2.real_gestures import Stopped

        self.rg.stopped = Stopped(fast, s, plan.rehearsed_at, self.rg._scene_key(self.scene()))
        self._quiet_since = None
        self._note("held", why=rec.get("why"))
        log.info("[voice] idle    held by a stop (%s): still until quiet", rec.get("why"))

    def _resume(self) -> Optional[Dict[str, Any]]:
        """Out of the idle's own held stop, once quiet for resume_quiet_s: home (rewind), then breathe again."""
        if self.why_not(starting=True):
            self._quiet_since = None
            return None
        now = self.clock()
        if self._quiet_since is None:
            self._quiet_since = now
        if now - self._quiet_since < self.spec.resume_quiet_s:
            return None
        self._busy(True)
        try:
            st, self.rg.stopped = self.rg.stopped, None
            if not is_idle_stop(st):  # (a gesture took it meanwhile)
                self.rg.stopped = st
                return None
            rw = self.rg.rewind_plan(st)
            if rw is None:
                return None
            back = self._play(rw)
            self._note("resume", ok=bool(back.get("ok")), why=back.get("why"))
            if not back.get("ok"):
                if back.get("moved"):
                    from roplay.runtime.g2.real_gestures import Stopped

                    self.rg.stopped = Stopped(rw, self._s_end(back), st.rehearsed_at, st.scene)
                else:  # (refused before moving: the robot is not where the stop left it -- left for a gesture's M0 way)
                    self.plan = None
            self._quiet_since = None
            return back
        finally:
            self._busy(False)


def attach(session, cfg: Dict[str, Any], *, char: Optional[Dict[str, Any]] = None) -> Optional[IdleLayer]:
    """The idle layer for a live social session (roplay.social.session_live.SocialLive), if its switch is on and the
    robot has the real gesture player (RealGestures: the twin rehearsal and the checked play). Wires the hand-offs:
    the gesture player takes the body first (`wrap`), the pre-rehearsal rehearses from the idle's home, the
    glance's need comes from the sight lane. None: no idle (said in the log)."""
    g = getattr(session, "gestures", None)
    rg = getattr(g, "handle", None)
    if rg is None or not callable(getattr(rg, "idle_plan", None)):
        log.info("[voice] idle    off: no real gesture player in this session")
        return None
    if not switch(cfg, char if char is not None else getattr(rg, "char", None)):
        log.info("[voice] idle    off (configs/social/session.yaml idle_layer, $ROPLAY_IDLE)")
        return None
    brain = session.brain
    runner = getattr(brain, "runner", None)
    lane = getattr(getattr(session, "sight", None), "lane", None)
    reflex = getattr(session, "reflex", None)
    events = getattr(rg, "events", None)

    def talk() -> Optional[str]:
        from roplay.social.voice_events import LISTENING

        if reflex is not None and callable(getattr(reflex, "cancelled", None)) and reflex.cancelled():
            return "the turn was cut"
        if events is not None and LISTENING in events.active():
            return "the person is talking"
        return None
    sc = cfg.get("idle_layer") or {}
    idle = IdleLayer(rg, session.robot, busy=(runner.busy if runner is not None else (lambda: None)),
                     head_owner=getattr(session, "head_owner", None),
                     wants_head=(lambda: lane.wants_head(time.monotonic())) if lane is not None else None,
                     talk=talk, nice=sc.get("nice"))
    # (every gesture, `rest` too, goes through RealGestures.play: off the turn from the runner, or in the turn when the
    # session plays gestures there -- the body is taken from the idle on either path)
    rg.play = idle.wrap(rg.play)
    pre = getattr(g, "pre", None)
    if pre is not None:
        pre.pose = idle.home
    log.info("[voice] idle    on: a breath of %.2f s around the rest pose (%s), cleared in the twin first", idle.spec.period_s,
             ", ".join(f"{j} {a:+.4f}" for j, a in idle.spec.joints.items()))
    return idle.start()
