"""The demo-1 table job with the live lanes beside the brain, in the twin (prototype, 2026-12-10). Nothing here
changes the live brain: the same `Brain`, `table_brain`'s toolbox and prompt, with

- the interrupt lane (roplay.orchestrator.next.interrupts) in the reflex's hook, through a `TimeWarp`
  (soft pause / resume / halt) instead of the `Reflex`;
- `BrainEars`: the brain hears every line but chat answered beside the task;
- the body lane (roplay.orchestrator.next.body_lane): `act` plays a registered gesture through it, and the
  watcher's events (roplay.social) ask it for responses;
- a social note in the brain's state block (what was seen and answered without it).

    s = live_table_session(load(SCENE), "hothead", [(0.0, "Put the can in the bin, please.")], GoldDecider(...))
    s.run()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from roplay.orchestrator.brain import Brain, Turn
from roplay.orchestrator.next.interrupts import BrainEars, InterruptLane, LaneSettings, SideTalk, load_settings
from roplay.orchestrator.next.soft_pause import TimeWarp
from roplay.orchestrator.reflex import Ears, ScriptedCustomer, Trigger
from roplay.orchestrator.table_job import STATION, READBACK_RULE, TableToolBox, table_menu  # noqa: F401
from roplay.storage.schemas import Receipt

IDLE_STEP_S = 0.1  # s: the idle loop's step while something social may happen (a watcher event, a due reply)
SOCIAL_NOTES = 3  # the last few things seen / done without the brain, in its state block


class LiveToolBox(TableToolBox):
    """The table job's toolbox with `act` played by the body lane (a registered gesture) instead of only recorded."""

    body = None  # set by the session

    def _call(self, name, args):
        if name == "act" and self.body is not None:
            clip = args.get("clip", "")
            if clip in self.body.gestures:
                return self.body.from_brain(clip, self.skills.now())
        return super()._call(name, args)


class LiveBrain(Brain):
    """The Brain, with what the social lanes did since the last message in its state block (the brain is told
    afterwards; no frame and no LLM call is needed for it)."""

    notes: List[Tuple[float, str]]

    def _state(self) -> str:
        base = super()._state()
        notes = getattr(self, "notes", [])
        if not notes:
            return base
        now = self.tb.skills.now()
        seen = "; ".join(f"{now - t:.0f} s ago {what}" for t, what in notes[-SOCIAL_NOTES:])
        return base + f"\nSeen and done without you: {seen}."


# pick stages in which the fingers are on the item (SimSkills.pick treats a hold in these as "it's in the hand")
GRIP_STAGES = ("close", "lift", "probe", "put_back")


def holds_item(sk) -> bool:
    """The hand has the task's item: held after a pick, or a pick past the close (the twin's activity name)."""
    if getattr(sk, "held", None) is not None:
        return True
    parts = (getattr(sk, "activity", "") or "").split(":")
    return len(parts) >= 2 and parts[0] == "pick" and parts[1] in GRIP_STAGES


def live_table_brain(meas, persona, skills, decider, ears, role: str = "cleanup", gestures: Sequence[str] = ()) -> LiveBrain:
    """`table_job.table_brain`, with the live toolbox and brain classes and the registered gestures offered to `act`."""
    from roplay.orchestrator.world import WorldState
    from roplay.persona import load_persona
    from roplay.role import load_role

    p = persona if hasattr(persona, "behaviour") else load_persona(persona)
    menu = table_menu(meas)
    rl = load_role(role).model_copy(update={"menu": menu})
    w = WorldState([STATION], p, skills.lib)
    w.at = STATION
    skills.at = STATION
    clips = list(dict.fromkeys(list(p.body.clips.all()) + list(gestures)))
    tb = LiveToolBox(w, skills, clips=clips, stock={lab: STATION for lab in menu.values()}, job=rl, tray_at=STATION)
    b = LiveBrain(tb, decider, rl, p, ears=ears)
    b.notes = []
    if gestures:  # the persona's clips are named in the prompt; the gestures too, once (cached prefix)
        b.system += f"\nGestures you can play with `act` (with your line, e.g. a wave to a greeting): {', '.join(gestures)}."
    return b


@dataclass
class LiveSession:
    brain: LiveBrain
    customer: ScriptedCustomer
    lane: InterruptLane
    warp: TimeWarp
    skills: object
    robot: object
    body: object = None
    idle_hooks: List[Callable[[float], None]] = field(default_factory=list)  # called every IDLE_STEP_S while idle
    turns: List[Turn] = field(default_factory=list)
    wall_turn_s: List[float] = field(default_factory=list)

    @property
    def ears(self) -> BrainEars:
        return self.brain.ears

    def _busy(self) -> bool:
        side = self.lane.side
        return bool(side is not None and side.queue) or bool(self.body is not None and self.body.pending)

    def run(self, timeout: float = 900.0, until: Optional[float] = None) -> List[Turn]:
        """Like `Session.run`, plus: lines heard while idle go to the brain unsorted; replies beside the task come due;
        the body lane plays what it deferred; idle hooks run. `until`: keep the twin's clock going to this time."""
        sk = self.skills
        while sk.now() < timeout:
            now = sk.now()
            self.customer.poll(now, getattr(sk, "activity", ""))
            self.lane.mark_heard_while_idle(now)
            if self.lane.side is not None:
                self.lane.side.tick(now)
            for h in self.idle_hooks:
                h(now)
            if self.body is not None and self.body.pending:
                self.body.play_pending(now)
                continue
            lines = self.ears.take(now)
            if lines:
                self.turns.append(self.brain.hear(" ".join(lines)))
                continue
            more = until is not None and now < until
            if self.customer.done() and not self.ears.pending() and not self._busy() and not more:
                break
            nxt = [t for t in (self.ears.next_ready(), self.customer.next_time(),
                               self.lane.side.next_due() if self.lane.side else None, until) if t is not None]
            if not nxt and not self.idle_hooks:
                break
            step = max(0.05, min(nxt) - now) if nxt else IDLE_STEP_S
            if self.idle_hooks:
                step = min(step, IDLE_STEP_S)
            sk.wait(step)
        return self.turns


def live_table_session(meas, persona: str, script: Sequence[Tuple[Trigger, str]], decider, mode: str = "pause_rules",
                       seed: int = 0, start_joints: Optional[dict] = None, scene_extras: Sequence = (),
                       side_talk: bool = True, registry=None, body_policy=None, arms: Sequence[str] = ("right",),
                       settings: Optional[LaneSettings] = None, customer: Optional[ScriptedCustomer] = None,
                       decider_for=None) -> LiveSession:
    """The twin table job with the live lanes (module doc). `registry`: a SkillRegistry with gesture skills (the
    body lane plays them; None: no gestures). `mode`: the interrupt lane's (interrupts.MODES). `customer`: the
    scripted person (default: `script`). `decider_for(skills)`: a decider that needs the skills (the twin's clock)."""
    from roplay.persona import load_persona
    from roplay.runtime.g2.pick_place import SNAPSHOT, _snapshot_joints
    from roplay.sim.robot import SimRobot
    from roplay.sim.skills import SimSkills
    from roplay.sim.tabletop import pose_stds, to_scene

    robot = SimRobot(seed=seed, scene=to_scene(meas, seed), sensor_noise=False,
                     start_joints=start_joints or _snapshot_joints(SNAPSHOT), scene_extras=list(scene_extras))
    sk = SimSkills(robot, stationary=True, allow_torso=False, arms=list(arms))
    sk.pose_std = pose_stds(meas)
    p = load_persona(persona)
    customer = customer if customer is not None else ScriptedCustomer(list(script), Ears())
    if decider_for is not None:
        decider = decider_for(sk)
    body = None
    if registry is not None:
        from roplay.orchestrator.next.body_lane import BodyLane, load_body_policy

        body = BodyLane(registry, robot, sk, meas, body_policy or load_body_policy())
    gestures = list(body.gestures) if body is not None else []
    brain = live_table_brain(meas, p, sk, decider, None, gestures=gestures)
    if body is not None:
        brain.tb.body = body
        body.on_note = lambda t, what: brain.notes.append((t, what))
    side = SideTalk(decider, p.character.prompt.strip(), lambda text: sk.say(text),
                    who=brain.role.words.get("who", "person"), body=body) if side_talk else None
    menu = list(table_menu(meas))
    def on_hold(_line) -> None:  # a hold stops a layered gesture too
        if body is not None and body.overlay is not None:
            body.overlay.stop()

    lane = InterruptLane(customer, settings or load_settings(mode), p.behaviour.on_change, menu,
                         holding=lambda: holds_item(sk), activity=lambda: sk.activity,
                         side_talk=side, on_hold=on_hold)
    if body is not None:
        from roplay.orchestrator.next.body_lane import StepHub

        StepHub(robot, body.step)
    brain.ears = BrainEars(lane, brain)
    warp = TimeWarp(robot, lane.policy)
    robot.reflex = warp
    from roplay.orchestrator.next.failure_log import attach as log_failures

    log_failures(brain.tb)
    return LiveSession(brain, customer, lane, warp, sk, robot, body)


def said(robot) -> List[Tuple[float, str]]:
    """(time, text) of every line the robot said (the twin's log)."""
    return [(round(e.t, 3), e.data.get("text", "")) for e in robot.entries("say")]


def receipts(session: LiveSession) -> List[Receipt]:
    return list(session.brain.tb.log)
