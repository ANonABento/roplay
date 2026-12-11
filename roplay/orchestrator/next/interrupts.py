"""The interrupt lane: speech while the robot moves -> slow / halt / carry on, before the brain (twin prototype,
2026-12-10).

It replaces the reflex's "any voice holds" with:

    voice detected (VAD) ----> on_voice: pause (soft, resumable) | hold (today) | none
    partial words -----------> sorter (roplay.orchestrator.next.sorter): stop / change / chat / unsure
        stop   -> halt (hard hold; the brain gets the words, as today)
        change -> the persona's row (configs/social/interrupts.yaml): halt, or continue the current task
        chat   -> resume along the plan; the line is answered beside the task (`SideTalk`), never by re-calling it

The lane is the `policy` of a `TimeWarp` (roplay.orchestrator.next.soft_pause), asked every control tick while
anything moves, so the twin's clock is the only clock. What the brain hears goes through `BrainEars` (the
reflex's `Ears` contract: take / pending / next_ready): every line except chat already answered beside the task.

Modes (for the bench; `LaneSettings.mode`):
    today          hard hold on the voice, no sorting (the live behaviour)
    pause_rules    soft pause on the voice, rules on the partial words (the recommendation)
    moving_rules   no pause, rules on the partial words; a stop halts when its word is heard
    pause_decider  soft pause on the voice, the verdict when the decider has the whole line (transcript + one
                   decision): the "decider sorts" alternative. Its words are sorted by the same rules on the
                   whole line (the decider's own accuracy is measured apart: sort_bench)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from roplay.orchestrator.next.soft_pause import GO, HALT, PAUSE, Command
from roplay.orchestrator.next.sorter import CHANGE, CHAT, STOP, UNSURE, SortRules, Verdict, load_rules, sort, words_of
from roplay.orchestrator.reflex import DETECT_S, STALE_S, STT_S, WORD_S, Line, ScriptedCustomer

SETTINGS = Path(__file__).resolve().parents[3] / "configs" / "social" / "interrupts.yaml"
MODES = ("today", "pause_rules", "moving_rules", "pause_decider")
PARTIAL_LAG_S = 0.56  # the streaming recogniser's partial trails the audio (roplay.orchestrator.next.sort_bench)
DECIDER_S = 0.46  # one decision of the decider on the Thor, bake-off median (sort_bench.DECIDER_S)
BRAIN, SIDE = "brain", "side"


@dataclass
class LaneSettings:
    mode: str = "pause_rules"
    on_change: Dict[str, Dict[str, str]] = field(default_factory=dict)
    undecided: str = CHAT
    pause_max_s: float = 3.0
    partial_lag_s: float = PARTIAL_LAG_S
    decider_s: float = DECIDER_S

    @property
    def on_voice(self) -> str:
        return {"today": "hold", "pause_rules": "pause", "moving_rules": "none", "pause_decider": "pause"}[self.mode]


def load_settings(mode: str = "pause_rules", path: Path | str = SETTINGS) -> LaneSettings:
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: one of {MODES}")
    d = yaml.safe_load(Path(path).read_text())
    return LaneSettings(mode, dict(d["on_change"]), d.get("undecided", CHAT), float(d.get("pause_max_s", 3.0)))


@dataclass
class Heard:
    """One line as the lane follows it."""
    line: Line
    words: List[str]
    moving: Optional[bool] = None  # was something moving when the voice was detected (None: not yet)
    verdict: Optional[Verdict] = None
    verdict_t: Optional[float] = None
    route: str = ""  # brain / side ("": not decided: the brain, when its words are ready)
    action: str = ""  # what the arm did: halt / resume / continue / hold
    taken: bool = False

    def partial(self, now: float, lag: float) -> Tuple[List[str], bool]:
        """(the words a streaming recogniser has given by now, is the line over)."""
        if now + 1e-9 >= self.line.ready:  # the final transcript: every word (a short line's final can beat its partial)
            return list(self.words), True
        k = sum(1 for i in range(len(self.words)) if self.line.onset + (i + 1) * WORD_S + lag <= now + 1e-9)
        return self.words[:k], False


@dataclass
class LaneEvent:
    t: float
    what: str  # voice / verdict / halt / pause / resume / continue / side_reply / idle_line
    line: str
    detail: str = ""


class InterruptLane:
    """The lane (module doc). `holding()`: does the hand hold the task's item; `moving()`: is a motion running (the
    hook is only asked while one is, but the side talk's replies come due while idle too)."""

    def __init__(self, customer: ScriptedCustomer, settings: LaneSettings, persona_rule: str, menu: Sequence[str] = (),
                 holding: Callable[[], bool] = lambda: False, activity: Callable[[], str] = lambda: "",
                 side_talk: Optional["SideTalk"] = None, on_hold: Optional[Callable[[Line], None]] = None,
                 rules: Optional[SortRules] = None):
        self.customer, self.settings, self.rule = customer, settings, persona_rule
        self.menu, self.holding, self.activity = list(menu), holding, activity
        self.side, self.on_hold = side_talk, on_hold
        self.rules = rules or load_rules()
        self.heard: List[Heard] = []
        self.events: List[LaneEvent] = []

    # --- bookkeeping --------------------------------------------------------------------------------------------
    def _track(self) -> None:
        for ln in self.customer.ears.lines[len(self.heard):]:
            self.heard.append(Heard(ln, words_of(ln.text)))

    def _log(self, now: float, what: str, h: Heard, detail: str = "") -> None:
        self.events.append(LaneEvent(round(now, 3), what, h.line.text, detail))

    def mark_heard_while_idle(self, now: float) -> None:
        """Lines whose voice started while nothing moved: the brain's, no sorting, no pause later."""
        self._track()
        for h in self.heard:
            if h.moving is None and h.line.detected <= now:
                h.moving, h.route = False, BRAIN
                self._log(now, "idle_line", h)

    # --- the policy ---------------------------------------------------------------------------------------------
    def _verdict(self, h: Heard, now: float) -> Optional[Verdict]:
        s = self.settings
        if s.mode == "today":
            return None
        if s.mode == "pause_decider":
            if now + 1e-9 < h.line.ready + s.decider_s:
                return None
            return sort(h.words, final=True, menu=self.menu, rules=self.rules)
        words, final = h.partial(now, s.partial_lag_s)
        v = sort(words, final=final, menu=self.menu, rules=self.rules)
        if v.kind == UNSURE and final:
            return Verdict(s.undecided, len(words), True, "undecided")
        return None if v.kind == UNSURE else v

    def _act(self, h: Heard, v: Verdict, now: float) -> str:
        """The arm's answer to a verdict: halt / continue / resume."""
        if v.kind == STOP:
            return "halt"
        if v.kind == CHANGE:
            row = self.settings.on_change.get(self.rule, {"holding": "halt", "empty": "halt"})
            return row["holding" if self.holding() else "empty"]
        return "resume"

    def policy(self, now: float) -> Command:
        self.customer.poll(now, self.activity())
        self._track()
        if self.side is not None:
            self.side.tick(now)
        want = GO
        why = ""
        for h in self.heard:
            if h.line.detected > now + 1e-9 or h.route == BRAIN and h.action in ("halt", "hold", "continue"):
                continue
            if h.moving is None:  # the voice was just detected
                if now - h.line.detected > STALE_S:  # it started while nothing moved
                    h.moving, h.route = False, BRAIN
                    self._log(now, "idle_line", h)
                    continue
                h.moving = True
                self._log(now, "voice", h, self.settings.on_voice)
                if self.settings.on_voice == "hold":
                    h.route, h.action = BRAIN, "hold"
                    self._log(now, "halt", h, "voice (today's reflex)")
                    if self.on_hold:
                        self.on_hold(h.line)
                    return Command(HALT, f"customer started talking ({h.line.text!r})")
            if not h.moving or h.route == SIDE:
                continue
            old = h.verdict
            v = self._verdict(h, now)
            if v is not None and (old is None or v.kind != old.kind):
                h.verdict, h.verdict_t = v, now
                self._log(now, "verdict", h, f"{v.kind} after {v.words} words ({v.cue})" + (" final" if v.final else ""))
                act = self._act(h, v, now)
                if act == "halt":
                    h.route, h.action = BRAIN, "halt"
                    self._log(now, "halt", h, v.kind)
                    if self.on_hold:
                        self.on_hold(h.line)
                    return Command(HALT, f"{v.kind}: {h.line.text!r}")
                if act == "continue":
                    h.route, h.action = BRAIN, "continue"
                    self._log(now, "continue", h, f"{v.kind}: {self.rule}, holding={self.holding()}")
                    continue
                h.action = "resume"
                if v.final or v.kind == CHAT:
                    self._log(now, "resume", h, v.kind)
                if v.kind == CHAT and v.final and self.side is not None:
                    h.route = SIDE
                    self.side.answer(h.line, now, self.activity())
                    continue
            if h.verdict is None:
                if self.settings.on_voice == "pause":
                    if now > h.line.ready + self.settings.pause_max_s:
                        h.route, h.action = BRAIN, "halt"
                        self._log(now, "halt", h, "no verdict in time")
                        return Command(HALT, f"no verdict: {h.line.text!r}")
                    want, why = PAUSE, f"sorting {h.line.text!r}"
            elif h.verdict.kind == CHAT and not h.verdict.final and self.side is not None:
                # provisional chat: the arm goes on; the answer waits for the whole line (it may still turn)
                words, final = h.partial(now, self.settings.partial_lag_s)
                if final:
                    v2 = sort(h.words, final=True, menu=self.menu, rules=self.rules)
                    if v2.kind == CHAT:
                        h.verdict, h.route = v2, SIDE
                        self.side.answer(h.line, now, self.activity())
        return Command(want, why)

    # --- measures -----------------------------------------------------------------------------------------------
    def first(self, what: str, text: Optional[str] = None) -> Optional[LaneEvent]:
        return next((e for e in self.events if e.what == what and (text is None or e.line == text)), None)


class BrainEars:
    """What the brain hears (the reflex's `Ears` contract): every line but chat answered beside the task, each once
    its transcript is ready; and, at each take, what was said beside the task since the last one, as a note in the
    history (so the brain's context has it and it does not answer it again)."""

    def __init__(self, lane: InterruptLane, brain=None):
        self.lane, self.brain = lane, brain

    def _flush(self) -> None:
        side = self.lane.side
        if self.brain is None or side is None or not side.unsent:
            return
        who = self.brain._who()
        notes = "; ".join(f'{who} said "{x.heard}" and you answered "{x.said}"' for x in side.unsent)
        self.brain.msgs.append({"role": "user", "content": f"[while you worked] {notes}. Carry on.\n{self.brain._state()}"})
        side.unsent.clear()

    def _theirs(self) -> List[Heard]:
        self.lane._track()
        return [h for h in self.lane.heard if not h.taken and h.route != SIDE]

    def take(self, now: float) -> List[str]:
        self._flush()
        out = []
        for h in self._theirs():
            if h.line.ready <= now + 1e-9:
                if h.route == "" and h.verdict is not None and h.verdict.kind == CHAT and self.lane.side is not None:
                    continue  # (being answered beside the task)
                h.taken = True
                out.append(h.line.text)
        return out

    def pending(self) -> bool:
        return bool(self._theirs())

    def next_ready(self) -> Optional[float]:
        t = [h.line.ready for h in self._theirs()]
        return min(t) if t else None


def doing_words(activity: str) -> str:
    """The skills' activity name ("tool:stage:item_id", SimSkills._doing) in words for the side talk: the raw
    "pick:reach:can_0" read to Gemma as "organizing these files" (twin, 2026-12-10). -> "pick the can (step: reach)"."""
    parts = [p for p in (activity or "").split(":") if p]
    if not parts:
        return "a task"
    tool, rest = parts[0].replace("_", " "), parts[1:]
    item = re.sub(r"_\d+$", "", rest[-1]).replace("_", " ") if len(rest) >= 2 else ""
    step = rest[0].replace("_", " ") if rest else ""
    if not item and rest:  # "go_to:table": the one part is the place / the item
        return f"{tool} {step}"
    return f"{tool} the {item}" + (f" (step: {step})" if step else "") if item else tool


@dataclass
class Exchange:
    heard: str
    said: str
    t_heard: float  # the line's transcript was ready
    t_said: float  # the reply starts (twin clock)
    gesture: str = ""
    gesture_verdict: str = ""


class SideTalk:
    """Small talk answered while the task runs: one decider call with the persona and what the robot is doing, no
    task tools (only `act`, with the gestures the body lane allows now); spoken when the decision would be done (the
    transcript + one decision, twin clock). The words are the decider's: nothing canned."""

    SYSTEM = ("{persona}\nYou are busy: {doing}. The {who} says something that is small talk, not a new task. Answer "
              "in one short sentence and keep working. Do not start, stop or change the task. You may add one gesture "
              "with `act` if it fits ({gestures}); it plays when your body is free.")

    def __init__(self, decider, persona_prompt: str, say: Callable[[str], None], who: str = "person",
                 body=None, decider_s: float = DECIDER_S):
        self.decider, self.persona, self.say_fn, self.who = decider, persona_prompt, say, who
        self.body, self.decider_s = body, decider_s
        self.queue: List[Exchange] = []  # decided, not yet said
        self.done: List[Exchange] = []
        self.unsent: List[Exchange] = []  # said, not yet in the brain's history

    def answer(self, line: Line, now: float, doing: str) -> None:
        from roplay.orchestrator.decider import Decision

        # every gesture is offered: the body lane decides (now, a substitute, or later when the body is free)
        gestures = sorted(self.body.gestures) if self.body is not None else []
        tools = [{"type": "function", "function": {"name": "act", "description": "Play a gesture.", "parameters": {
            "type": "object", "properties": {"clip": {"type": "string", "enum": gestures or ["none"]}},
            "required": ["clip"]}}}]
        msgs = [{"role": "system", "content": self.SYSTEM.format(persona=self.persona, doing=doing_words(doing),
                                                                 who=self.who, gestures=", ".join(gestures) or "none")},
                {"role": "user", "content": f"{self.who.capitalize()}: {line.text}"}]
        d = self.decider.decide(msgs, tools) or Decision()
        if not (d.calls or d.tool):  # "Hi! `act(clip='wave')`": the gesture is played, not said
            from roplay.models.dialects import inline_call

            say, name, args = inline_call(d.say or "", ["act"])
            if name is not None:
                d = Decision(say, name, args, calls=[(name, args)])
        g = next((a.get("clip", "") for n, a in (d.calls or ([(d.tool, d.args)] if d.tool else [])) if n == "act"), "")
        t_said = max(now, line.ready) + self.decider_s
        self.queue.append(Exchange(line.text, (d.say or "").strip(), line.ready, t_said, g))

    def tick(self, now: float) -> None:
        while self.queue and self.queue[0].t_said <= now + 1e-9:
            x = self.queue.pop(0)
            if x.said:
                self.say_fn(x.said)
            if x.gesture and self.body is not None:
                x.gesture_verdict = self.body.request(x.gesture, now, why=f"side talk: {x.heard!r}").verdict
            self.done.append(x)
            self.unsent.append(x)

    def next_due(self) -> Optional[float]:
        return self.queue[0].t_said if self.queue else None
