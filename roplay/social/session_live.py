"""The social session (checkpoint 1.5): voice, brain, sight, gestures and chat, no table task.

The console starts it as scenario `social` (configs/scenarios/social.yaml) like any session (run.py: Start session,
RESET, the voice muted until GO; the dead-man is the console page's heartbeat, as always). It is its own module, not
a mode of the table session: no table, no eyes' looks, no picks, no read-back.

    the person speaks -> BrainVoice -> SocialBrain.hear:
        the request carries the newest head-camera frame in front of their line (roplay.social.speech_sight:
        "how many fingers am I holding up?" is answered from the picture; the history keeps text only)
        the brain answers with a line and/or act(<gesture>) -- the only tool it has (configs/social/session.yaml tools)
    something changes near the robot -> the sight lane (roplay.voice.sight_live, near gate, head feed) -> a sight turn
        (Brain.see): a line and/or a gesture, or nothing. ON in this mode only (session.yaml sight_default)
    act(<gesture>) -> the gesture lane (roplay.social.gesture_runner: off the turn, the reply and the next turn never
        wait for it; a stop word / "no" / a correction holds it, other speech doesn't) -> who plays it
        (roplay.social.gesture_seam): the real robot's gesture player (branch
        roplay.runtime.g2.real_gestures.attach_real_gestures: the cleared gestures, pre-rehearsed from the current
        pose), the twin's body lane, or none:
        then no gesture is offered and the brain is told it cannot move (it says so when asked to dance)

The real robot runs at the console's speed setting (run.py --speed: `operator` = the class speeds with only the
operator near, ROPLAY_OPERATOR_ONLY, exactly as the table session); the gesture player rehearses and plays at it.

    s = SocialLive.open(persona, decider, arm="twin")
    respond = BrainVoice(s.brain); ...; s.close(respond)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from roplay.factory.gesture.skill import REST
from roplay.orchestrator.brain import Brain
from roplay.orchestrator.tools import ToolBox
from roplay.social.speech_sight import FrameTap, load_session_config

log = logging.getLogger("roplay.voice")
DATA = Path(os.environ.get("ROPLAY_DATA", "/data/roplay"))
SCENARIO = "social"
STATION = "counter"  # the one place in the world model (nothing is fetched: the world is only the brain's bookkeeping)


class SocialToolBox(ToolBox):
    """The toolbox with only the session's tools (session.yaml `tools`): no table, so nothing to order or fetch.
    `act` validates its clip against the gestures this robot can play (ToolBox: an enum)."""

    def __init__(self, *a, tools=("act",), **k):
        super().__init__(*a, **k)
        self.specs = {n: s for n, s in self.specs.items() if n in tools}
        self.offered = dict(self.specs)  # every tool this session may offer (offer_gestures takes `act` out or back)
        self.actions = {}

    def todo(self) -> str:
        return "nothing"

    # --- the base (checkpoint 2: roplay.social.nav_lane sets `nav` when session.yaml `nav` is on; None: unchanged) --
    nav = None  # roplay.runtime.navigation.nav_tools.NavTools
    # --- the persona x scenario skill set (roplay.skillsets, console plan M6b): None = everything offered, as before --
    skill_set = None  # roplay.skillsets.SessionSet

    def choices(self, kind: str):
        """go_to's place: the nav's known places (an enum), not the world model's one station; only the skill set's."""
        if kind == "place" and self.nav is not None and "go_to" in self.specs:
            known = self.nav.places.names()
            if self.skill_set is not None:
                known = self.skill_set.places(known)
            return known or None
        return super().choices(kind)

    def _call(self, name: str, args):
        """A call outside the skill set is refused, said to the brain and logged as a refusal the console shows
        (`[voice] skillset {...}`); a nav tool goes to NavTools (names matched loosely there, never guessed); everything
        else as before."""
        from roplay.runtime.navigation.nav_tools import FIND_TOOL, NAV_TOOLS, nav_specs

        if self.skill_set is not None and name in self.offered:
            r = self.skill_set.refuses(name, args)
            if r is not None:
                choose = ", ".join(self.clips) if name == "act" else ", ".join(self.choices("place") or []) \
                    if name == "go_to" and r["id"].startswith("place:") else ", ".join(n for n in self.specs if n != "say")
                log.warning("[voice] skillset %s", json.dumps({"refused": r["id"], "side": r["side"], "tool": name,
                                                               "args": dict(args), "why": r["why"],
                                                               "persona": self.skill_set.persona,
                                                               "scenario": self.skill_set.scenario}))
                return self._refuse(name, args, f"{r['why']}." + (f" Choose: {choose}." if choose else ""))
        if self.nav is None or name not in NAV_TOOLS + (FIND_TOOL,) or name not in self.specs:  # (find: when offered)
            return super()._call(name, args)
        r = self.nav.call(name, args)
        if name == "remember_place" and r.status == "done":  # a new name joins go_to's enum and description
            self.specs.update({k: v for k, v in nav_specs(self.nav.places, getattr(self.nav, "finder", None) is not None).items()
                               if k in self.specs})
        return r


class SocialBrain(Brain):
    """The brain with the social state block (session.yaml `state`) instead of the table's order / hand / tray, and
    gestures that go with the words (`DeferredActs`: a gesture asked before any words of the turn plays once the turn
    has its words, not before them)."""

    cfg: Dict = {}
    body_moving: Callable[[], bool] = staticmethod(lambda: False)
    in_turn = False
    deferred: List[str] = []
    play_deferred: Callable[[str], Any] = staticmethod(lambda clip: None)
    runner = None  # roplay.social.gesture_runner.GestureRunner: gestures off the turn (defer_gestures), else None

    def hear(self, text: str):
        self._flush_late_lines()
        self.in_turn, self.deferred = True, []
        try:
            return super().hear(text)
        finally:
            self.in_turn = False
            todo, self.deferred = self.deferred, []
            for clip in todo:
                if self.cancel.is_set():  # the person cut in: their words come next, not the gesture
                    _log_skip(clip, "the turn was cut")
                    break
                r = self.play_deferred(clip)
                if self.runner is None and r is not None and owes_an_apology(r):  # (off the turn: gesture_ended)
                    self._own_up(clip)
            self._flush_late_lines()

    # --- a gesture that did not happen ------------------------------------------------------------------------------
    def gesture_job(self) -> Optional[str]:
        """The gesture under way or waiting ("act:<clip>"), else None: the barge-in treats it as a job
        (BrainVoice.tool_running): a stop word, "no" or a correction holds it, other speech is answered beside it."""
        g = self.runner.busy() if self.runner is not None else None
        if g:
            return f"act:{g}"
        nav = getattr(self, "nav", None)  # the base driving off the turn (nav_lane): the same job for the barge-in
        return nav.job() if nav is not None else None

    def gesture_ended(self, clip: str, r, halted: bool) -> None:
        """The runner's end hook (its own thread): own up to a gesture that genuinely did not happen; never to one the
        person stopped (they know: they stopped it)."""
        if halted or not owes_an_apology(r):
            if halted:
                log.info("[voice] social  %s held by the person: no apology", clip)
            return
        self._own_up(clip)

    def _own_up(self, clip: str) -> None:
        """A gesture that went with the words did not happen (refused, failed): the words may already have claimed it
        (robot 12-12: "Can you bow?" -> "I just did!", the bow refused). Say so at once, and keep it in the history.
        The line (session.yaml gesture_not_done_line) names no clip: "couldn't {clip}" read "couldn't thinking"."""
        line = self.cfg["gesture_not_done_line"]
        self.say_aside(line)
        log.info("[voice] social  %s did not happen: said %r", clip, line)

    def say_aside(self, line: str) -> None:
        """Say a line at once from off the turn (a gesture's apology, the base's "I'm at the shelf."), and keep it in
        the history (between turns, never inside one)."""
        if not line:
            return
        say_now = getattr(self, "progress", None)  # BrainVoice.say_now: in the turn being spoken, or on its own
        if callable(say_now):
            say_now(line)
        else:
            (self.speech or self.tb.skills.say)((" " if self.speech is not None else "") + line)
        off_turn = self.runner is not None or getattr(self, "nav", None) is not None
        if self.in_turn or off_turn:  # (another thread, or mid-turn: into the history between turns)
            with _LATE_LOCK:
                self._late = getattr(self, "_late", []) + [line]
        else:
            self.msgs.append({"role": "assistant", "content": line})

    def _flush_late_lines(self) -> None:
        """Lines said off the turn (an apology from the gesture thread) into the history, on the brain's own thread
        between turns: never in the middle of a turn's tool call and its result."""
        with _LATE_LOCK:
            late, self._late = getattr(self, "_late", []), []
        for line in late:
            self.msgs.append({"role": "assistant", "content": line})

    def said_this_turn(self) -> bool:
        return bool(getattr(self, "_said_turn", None))

    def _state(self, readback: bool = True) -> str:
        c = self.cfg
        nav = getattr(self, "nav", None)
        driving = nav.job() if nav is not None else None
        body = c["body_moving"] if self.body_moving() else c["body_free"]
        if driving and (c.get("nav") or {}).get("body_driving"):  # (nav_lane) the base under way
            body = c["nav"]["body_driving"].format(job=driving)
        out = c["state"].format(body=body)
        notes = getattr(self, "sight_notes", None)
        seen = notes.line() if notes is not None else ""
        return out + (f"\n{seen}" if seen else "")


_LATE_LOCK = threading.Lock()  # SocialBrain._late: lines said off the turn, waiting for the history
# a gesture's receipt statuses that mean the person (or the console) stopped it: never apologised for
STOPPED = ("stopped",)
STOP_KINDS = ("stop", "deadman", "interrupted")  # gesture_player abort kinds that are a stop, not a failure


def owes_an_apology(r) -> bool:
    """Did this gesture genuinely not happen (refused, not cleared, failed) -- not stopped by a person or the
    console's STOP? A stop that came before the first tick still reads "refused" from the player (nothing moved):
    its abort kind says it was a stop."""
    status = getattr(r, "status", "done")
    if status == "done" or status in STOPPED:
        return False
    kind = ((getattr(r, "data", None) or {}).get("abort") or {}).get("kind")
    return kind not in STOP_KINDS


def _log_skip(clip: str, why: str) -> None:
    log.info("[voice] social  deferred %s not played: %s", clip, why)


class DeferredActs:
    """The session's skills, with `act(<gesture>)` held back when the brain asks for it before saying anything this
    turn (Gemma 4 often answers a line after a gesture turn with the gesture call alone, then the words in a second
    decision: 3 of 3 on the Mac, 12-11 dry run and repro; played at once, the gesture ran its whole length before the
    words, 12 s of silence in the twin). Held back, the receipt says so, the brain writes its words, and the gesture
    plays as the turn ends (with the words, which the voice is speaking by then). With the gesture runner (session.yaml
    gesture_off_the_turn) every gesture goes to it and the receipt says it is under way. Anything else: the wrapped
    skills'."""

    def __init__(self, skills, brain, cfg: Dict, defer: bool = True):
        object.__setattr__(self, "_sk", skills)
        object.__setattr__(self, "_brain", brain)
        object.__setattr__(self, "_cfg", cfg)
        object.__setattr__(self, "_defer", defer)  # session.yaml gesture_with_words

    def act(self, clip: str):
        b = self._brain
        if self._defer and clip in b.tb.clips and b.in_turn and not b.said_this_turn():
            from roplay.storage.schemas import Receipt

            b.deferred.append(clip)
            log.info("[voice] social  %s asked before any words: it plays with them", clip)
            return Receipt(tool="act", args={"clip": clip}, status="done",
                           say=self._cfg["deferred_receipt"].format(clip=clip))
        if b.runner is not None and clip in b.tb.clips:
            return off_the_turn(b.runner, clip, self._cfg)
        return self._sk.act(clip)

    def __getattr__(self, name: str):
        return getattr(self._sk, name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self._sk, name, value)


def off_the_turn(runner, clip: str, cfg: Dict):
    """Hand `clip` to the gesture runner and answer the brain at once (session.yaml gesture_*_receipt)."""
    from roplay.social.gesture_runner import DROPPED, QUEUED
    from roplay.storage.schemas import Receipt

    verdict, why = runner.submit(clip)
    key = {QUEUED: "gesture_queued_receipt", DROPPED: "gesture_dropped_receipt"}.get(verdict, "gesture_started_receipt")
    return Receipt(tool="act", args={"clip": clip}, status="refused" if verdict == DROPPED else "done",
                   say=cfg[key].format(clip=clip, why=why), data={"lane": verdict, "why": why})


def defer_gestures(brain: SocialBrain, cfg: Dict) -> None:
    """Install DeferredActs over the session's skills (after the gesture player wrapped them), and with session.yaml
    `gesture_off_the_turn` the gesture runner (roplay.social.gesture_runner) under it: every gesture plays on its own
    thread, the turn goes on at once. Both off: nothing changes."""
    off = bool(cfg.get("gesture_off_the_turn", True))
    if not cfg.get("gesture_with_words", True) and not off:
        return
    inner = brain.tb.skills
    if off:
        from roplay.orchestrator.next.body_lane import load_body_policy
        from roplay.social.gesture_runner import GestureRunner

        # (layer: a head gesture over the hold of the one under way, when the player carries it -- M3; else None)
        brain.runner = GestureRunner(inner.act, load_body_policy(), on_end=brain.gesture_ended,
                                     layer=getattr(inner, "layer", None))
    brain.tb.skills = DeferredActs(inner, brain, cfg, defer=bool(cfg.get("gesture_with_words", True)))

    def play(clip: str):
        if brain.runner is not None:
            return off_the_turn(brain.runner, clip, cfg)
        r = inner.act(clip)
        log.info("[voice] social  %s played with the words: %s (%s)", clip, getattr(r, "status", "?"),
                 str(getattr(r, "say", ""))[:120])
        return r
    brain.play_deferred = play


def social_system_prompt(role, persona, gestures: List[str], cfg: Dict) -> str:
    """The job, the persona's character, what the body can do, the rules (session.yaml): nothing about tables."""
    from roplay.voice.persona_live import VERBOSITY_STYLE

    c = persona.character
    lines = [role.system_prompt.strip()]
    if c.prompt.strip():
        lines += ["", c.prompt.strip()]
    style = VERBOSITY_STYLE.get(c.verbosity, "")
    if style:
        lines.append(style)
    if c.mood and c.mood != "neutral":
        lines.append(f"Your mood: {c.mood}.")
    lines += ["", cfg["gestures_line"].format(gestures=", ".join(gestures)) if gestures else cfg["no_gestures_line"]]
    lines +=["", cfg["rules"].strip()]
    if role.rules.strip():
        lines.append(role.rules.strip())
    return "\n".join(lines)


def social_brain(persona, skills, decider, ears, cfg: Optional[Dict] = None, scenario: str = SCENARIO) -> SocialBrain:
    """A SocialBrain on these skills (twin or robot). Its gestures are set by `offer_gestures` once the player is
    attached; until then the prompt says it cannot move."""
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_persona
    from roplay.role import load_role

    cfg = cfg or load_session_config()
    p = persona if hasattr(persona, "behaviour") else load_persona(persona)
    role = load_role(scenario)
    w = WorldState([STATION], p, skills.lib)
    w.at = STATION
    skills.at = STATION
    tb = SocialToolBox(w, skills, clips=[], job=role, tray_at=STATION, tools=tuple(cfg["tools"]))
    b = SocialBrain(tb, decider, role, p, ears=ears)
    b.cfg = cfg
    offer_gestures(b, [], cfg)
    return b


def act_spec(spec, clips: List[str], cfg: Dict):
    """The `act` ToolSpec offered: with `rest` among the clips, its clip argument says what `rest` is for (session.yaml
    `rest_rule`; robot 12-12: the brain played `rest` as a filler on "Can you bow?", "So.", "Soft."). The rule sits on
    the enum the model picks from, not in a persona."""
    import dataclasses

    rule = cfg.get("rest_rule") if REST in clips else None
    if not rule:
        return spec
    args = tuple(dataclasses.replace(a, desc=f"{a.desc}. {rule}") if a.kind == "clip" else a for a in spec.args)
    return dataclasses.replace(spec, args=args)


def apply_skill_set(brain: SocialBrain, ss, gestures: Optional[List[str]] = None) -> Dict[str, Any]:
    """Offer only the persona x scenario skill set (roplay.skillsets, console plan M6b): its tools (the rest leave the
    brain's specs; they stay known, so a call to one is refused with why), its gestures (when `gestures` is given: the
    player's names, narrowed and offered with offer_gestures) and its places (SocialToolBox.choices). Returns what is
    offered, also logged as `[voice] skillset {"offered": ...}` for the console."""
    tb = brain.tb
    tb.skill_set = ss
    if gestures is not None:
        offer_gestures(brain, ss.gestures(gestures) if ss.ok("tool:act") else [], brain.cfg or {})
    for n in list(tb.specs):
        if n != "say" and not ss.ok(f"tool:{n}"):
            tb.specs.pop(n)
    out = {"tools": [n for n in tb.specs if n != "say"], "gestures": list(tb.clips) if "act" in tb.specs else [],
           "places": tb.choices("place") if "go_to" in tb.specs else []}
    log.info("[voice] skillset %s", json.dumps({"offered": out, "persona": ss.persona, "scenario": ss.scenario}))
    return out


def offer_gestures(brain: SocialBrain, names: List[str], cfg: Dict) -> None:
    """`act` plays exactly these (none: `act` is not offered at all), and the system prompt says so."""
    tb = brain.tb
    tb.clips = list(dict.fromkeys(names))
    if names and "act" in tb.offered:
        tb.specs["act"] = act_spec(tb.offered["act"], tb.clips, cfg)
    else:
        tb.specs.pop("act", None)
    brain.system = social_system_prompt(brain.role, brain.persona, list(tb.clips), cfg)


class SocialLive:
    """The social session behind a live voice session (run.py): `brain`, `reflex`, `close()` (module doc)."""

    def __init__(self, brain, skills, robot, reflex, real: bool, cfg: Dict):
        from roplay.voice.table_live import StampedEvent

        self.brain, self.skills, self.robot, self.reflex, self.real, self.cfg = brain, skills, robot, reflex, real, cfg
        self.sight = None
        self.seeing = None  # roplay.social.speech_sight.SeeingDecider (None: speech turns are text only)
        self.gestures = None  # roplay.social.gesture_seam.Gestures
        self._eyes_lock = None  # no eyes' looks in this session (sight_live reads it)
        self.idle = None  # roplay.social.idle_layer.IdleLayer (character controller M4), when its switch is on
        self.nav = None  # roplay.runtime.navigation.nav_tools.NavTools (roplay.social.nav_lane), when session.yaml nav is on
        self.out: Dict[str, Any] = {}
        self.t0 = time.time()
        self._closed = False
        if not isinstance(brain.cancel, StampedEvent):
            old, brain.cancel = brain.cancel, StampedEvent(reflex.clock)
            if old.is_set():
                brain.cancel.set("set before the session")
        cancel = brain.cancel
        # the person talks over a gesture: it holds (the robot's reflex hook), their words come next
        reflex.on_trip = lambda: cancel.set(f"hold: {reflex.last_why}") if not cancel.is_set() else None
        reflex.cancelled = lambda: cancel.is_set() and not reflex.system_cancel(cancel.set_at)
        reflex.cancel_why = lambda: (cancel.why or "") if cancel.is_set() else ""
        if real:
            brain.on_system = self.on_system

    # -- building ----------------------------------------------------------------------------------------------------
    @classmethod
    def open(cls, persona, decider, arm: str = "twin", scene_path: str = "data/robot/a4/demo_table.yaml",
             player: Optional[Callable] = None, frames: Optional[Callable] = None, depth: Optional[Callable] = None,
             cfg: Optional[Dict] = None, skill_set=None) -> "SocialLive":
        """`arm`: "twin" (a simulated robot; anywhere) or "real" (the Thor's GDK; the motion gate as the console set
        it). `scene_path`: the real robot's mirror (gestures are rehearsed against it). `player`: a fake gesture
        player (tests). `frames` / `depth`: the head camera's (default: the head feed on the real arm, the twin's
        camera on the twin). `skill_set`: the persona x scenario set (roplay.skillsets.SessionSet): the brain is offered
        only it (None: every gesture the player has, as before)."""
        from roplay.orchestrator.reflex import Ears
        from roplay.sim.tabletop import load, to_scene
        from roplay.social import gesture_seam, speech_sight
        from roplay.voice import sight_live
        from roplay.voice.table_live import LiveReflex

        from roplay.paths import repo_path

        cfg = cfg or load_session_config()
        scene_path = repo_path(scene_path)  # a relative one is the checkout's, whatever the cwd (roplay.paths)
        meas = load(scene_path)
        reflex = LiveReflex()
        if arm == "real":
            from roplay.runtime.g2.rehearsed import RehearsedSkills
            from roplay.voice.table_live import TORSO, _real_robot

            robot = _real_robot(to_scene(meas))
            sk = RehearsedSkills(robot, stationary=True, allow_torso=TORSO, arms=list(cfg["arms"]))
            from roplay.runtime.g2.arm_status import skills_extra

            robot.status_extra = skills_extra(sk)
        elif arm == "twin":
            from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
            from roplay.sim.robot import SimRobot
            from roplay.sim.skills import SimSkills

            robot = SimRobot(seed=0, scene=to_scene(meas, 0), sensor_noise=False, start_joints=_snapshot_joints(SNAPSHOT))
            sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(cfg["arms"]))
        else:
            raise ValueError(f"arm is twin or real, not {arm!r}")
        brain = social_brain(persona, sk, decider, Ears(), cfg)
        robot.reflex = reflex
        t = cls(brain, sk, robot, reflex, arm == "real", cfg)
        playing = lambda: t.gestures is not None and t.gestures.playing()  # noqa: E731 (set below)
        # 1. the head frames: one reader (the sight lane), its reads tapped for the speech turns; the lane also makes
        # the head's owner register (table.head_owner), which the gesture player may hold while it moves the head
        if frames is None and arm == "real":
            frames, depth = sight_live.real_frames(robot)
        if frames is None and arm == "twin":
            frames, depth = sight_live.twin_live_frames(robot)
        tap = FrameTap(frames) if frames is not None else None
        t.sight = sight_live.attach(t, arm, tap, depth, default=bool(cfg["sight_default"]),
                                    arms_moving=playing) if tap is not None else None
        # 2. who plays act(<gesture>) (gesture_seam), and the prompt that says what the body can do
        t.gestures = gesture_seam.attach(brain, robot, sk, meas, cfg, real=arm == "real", player=player,
                                         head_owner=getattr(t, "head_owner", None))
        offer_gestures(brain, t.gestures.names if skill_set is None else
                       (skill_set.gestures(t.gestures.names) if skill_set.ok("tool:act") else []), cfg)
        defer_gestures(brain, cfg)  # a gesture asked before any words plays with them, not before (DeferredActs)
        brain.body_moving = playing
        reflex.moving = lambda: bool(getattr(sk, "activity", "")) or playing()
        runner = brain.runner
        if runner is not None:  # gestures off the turn (gesture_runner): a person's stop holds the one under way
            cut = reflex.cancelled
            # (halted: from the stop until that gesture ends -- also while it is still being rehearsed, when no
            # tick has read a trip yet; a trip older than STALE_S is dropped)
            reflex.cancelled = lambda: cut() or runner.halted() is not None
            reflex.moving = lambda: bool(getattr(sk, "activity", "")) or playing() or runner.playing() is not None
            brain.stop_gesture = runner.stop  # BrainVoice: a stop word, "no" or a correction with no reply attached
        h = getattr(t.gestures, "handle", None)
        if h is not None and hasattr(h, "events"):  # a phased gesture's hold reads the voice's events (M1): flags only
            from roplay.social.voice_events import VoiceEvents

            h.events = VoiceEvents(next_act=(runner.waiting if runner is not None else lambda: False))
        if h is not None and hasattr(h, "requeue") and runner is not None:  # (M3: a layer not played goes after)
            h.requeue = runner.submit
        # (M4: the idle layer breathes while nothing else owns the body -- session.yaml idle_layer; off for the twin's
        # body lane, which has no rehearse-and-check player)
        from roplay.social import idle_layer

        t.idle = idle_layer.attach(t, cfg)
        t.out["idle"] = t.idle is not None
        log.info("[voice] social  %s arm; gestures (%s): %s", arm, t.gestures.kind,
                 ", ".join(t.gestures.names) or f"none ({t.gestures.why})")
        t.out["gestures"] = {"kind": t.gestures.kind, "names": t.gestures.names, "why": t.gestures.why}
        # (checkpoint 2: the base's go_to / follow / remember_place beside `act`, when session.yaml `nav` is on)
        from roplay.social import nav_lane

        t.nav = nav_lane.attach(t, cfg)
        if skill_set is not None:  # (after the nav lane: its tools and places are narrowed too; the gestures already are)
            t.out["skill_set"] = apply_skill_set(brain, skill_set)
        # 3. speech turns see (after the prompt is final: it adds one line to it)
        if tap is not None:
            newest = tap.newest if t.sight is not None else tap  # no lane: the speech turn reads the camera itself
            t.seeing = speech_sight.wrap(brain, newest, time.monotonic, cfg)
        else:
            log.warning("[voice] social  no head-camera frames on the %s arm: no sight turns, speech turns text only", arm)
        t.out.update(sight=t.sight is not None, speech_sight=t.seeing is not None)
        return t

    # -- what run.py's hooks read --------------------------------------------------------------------------------------
    def item_words(self) -> List[str]:
        """The barge-in's job words: there is no job here, so only stop words hold a gesture."""
        return []

    def on_system(self, what: str) -> None:
        """The console's PAUSE / RESUME (system_state.follow), as the table session: a cancel made while paused is
        the pause's and RESUME lifts it."""
        c = self.brain.cancel
        if what == "pause":
            self.reflex.paused_at = self.reflex.clock()
        elif what == "resume":
            if c.is_set() and self.reflex.system_cancel(getattr(c, "set_at", None)):
                c.clear()
            self.reflex.paused_at = None

    # -- the end -------------------------------------------------------------------------------------------------------
    def close(self, respond=None, join_s: float = 20.0) -> Dict[str, Any]:
        """No sight turn after the session; the brain's turn finished (a gesture ends where it was rehearsed to);
        the gesture player closed if it has a close(); the record written to $ROPLAY_DATA/social/."""
        if self._closed:
            return self.out
        self._closed = True
        if self.sight is not None:
            self.sight.stop()
        if self.idle is not None:  # (M4) no breath after the session; one under way ends where it was rehearsed to
            self.idle.close(join_s)
            self.out["idle_log"] = self.idle.log
        w = getattr(respond, "_worker", None)
        if isinstance(w, threading.Thread) and w.is_alive():
            w.join(join_s)
        if self.nav is not None:  # the base stops with the session
            self.nav.stop("the session is over")
            self.nav.wait(join_s)
            self.out["nav_log"] = list(self.nav.log)
            if callable(close := getattr(self.nav.driver, "close", None)):  # (real_nav: its pose thread; the fake's world)
                close()
            if callable(lane_close := getattr(getattr(self, "nav_link", None), "close", None)):
                lane_close()
        runner = getattr(self.brain, "runner", None)
        if runner is not None:  # nothing new starts; the gesture under way ends where it was rehearsed to
            runner.close(join_s)
            self.out["gesture_lane"] = runner.log
        pre = getattr(self.gestures, "pre", None)
        if pre is not None:
            pre.stop()  # no rehearsal after the session
        h = getattr(self.gestures, "handle", None)
        if h is not None and callable(getattr(h, "close", None)) and self.gestures.kind == "real":
            try:
                h.close()
            except Exception:  # noqa: BLE001 -- the record is still written
                log.exception("[voice] social  the gesture player's close failed")
        if pre is not None:
            self.out["prerehearsed"] = pre.done
        h_log = getattr(h, "log", None)
        if self.gestures is not None and self.gestures.kind == "real" and isinstance(h_log, list):
            self.out["gesture_requests"] = h_log
        self._save()
        return self.out

    def _save(self) -> None:
        self.out.update(started=self.t0, ended=time.time(), arm="real" if self.real else "twin",
                        turns=[{"heard": t.heard, "said": t.said, "calls": t.calls} for t in self.brain.turns],
                        speech_frames=list(getattr(self.seeing, "seen", []) or []),
                        sight=[{"t": r.t, "kind": r.kind, "said": r.said, "calls": r.calls, "seen": r.seen,
                                "latency_s": round(r.latency_s, 3)} for r in getattr(getattr(self.sight, "lane", None),
                                                                                      "results", [])])
        try:
            d = DATA / "social"
            d.mkdir(parents=True, exist_ok=True)
            p = d / f"{time.strftime('%Y%m%d_%H%M%S', time.localtime(self.t0))}_live_{self.out['arm']}.json"
            p.write_text(json.dumps(self.out, indent=1, default=str))
            log.info("[voice] social  session record %s", p)
        except OSError as e:
            log.warning("[voice] social  session record not written: %s", e)
