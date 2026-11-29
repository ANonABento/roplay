"""The thinking lane: customer line in -> decide -> act -> receipt -> decide ... until the
decider stops calling tools. The prompt is a stable prefix (job, persona, rules, menu) so the
server can cache it; each new message carries the fresh state block.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import List, Optional

from roplay.orchestrator.decider import Decider, Decision
from roplay.orchestrator.tools import ToolBox
from roplay.role import RoleProfile
from roplay.storage.schemas import PersonaProfile, Receipt

RULES = """How you work:
- You act only through tools. Name places, items and styles from the lists you are given; never
  make up coordinates or ids.
- Speak by writing your short line as the reply text (never as a tool). At most one tool call per
  reply, after the line.
- Receipts tell you what really happened. Trust them over what you expected. If a receipt says
  something failed, decide what to do next (retry, look again, tell the customer).
- The moment the customer orders, write it down with `order` (don't just talk about it). Then
  `fetch` each item onto the tray. When everything ordered is on the tray, `hand_over` right away
  (don't ask if they want more -- they'll say). If the order changes, call `order` with the new one.
- Only order what the customer actually asked for. If they ask for something not on the menu, or
  just chat, answer in words without a tool.
- go_to / look / pick / recall only show up after something went wrong: use them to recover.
- When nothing more needs doing, just answer without a tool."""

RECOVERY_TOOLS = ("go_to", "look", "pick", "recall")

CHANGE_RULE = {
    "finish_current_first": "When the order changes while you hold an item, put that item on the tray "
                            "first (it stays there), then get the new one.",
    "stash_and_confirm": "When the order changes, repeat the new order back to confirm it. If you hold an "
                         "item, set it down neatly on the tray and say where it is, then get the new one.",
    "discard_in_bin": "When the order changes and you hold an item, throw it in the bin (discard), then "
                      "get the new one. Don't argue.",
}


def system_prompt(role: RoleProfile, persona: PersonaProfile) -> str:
    o = persona.orchestrator
    lines = [role.system_prompt.strip(), "", persona.orchestrator.system_prompt_addon.strip(), "",
             CHANGE_RULE[o.interruption_strategy]]
    if o.argues_back:
        lines.append("You push back verbally on changes, but you always do the job.")
    if o.confirms_changes:
        lines.append("You confirm every change out loud before acting.")
    if o.takes_shortcuts:
        lines.append("You take the easy way: nearest item, fewest steps.")
    lines += ["", f"Menu: {', '.join(role.menu)}.",
              f"Body clips you can play with `act`: {', '.join(sorted(set(_clips(persona))))}.", "", RULES]
    return "\n".join(lines)


def _clips(persona: PersonaProfile) -> List[str]:
    c = persona.character
    return [c.idle_clip, c.interruption_clip, c.escalated_clip, c.error_clip, c.handover_clip]


@dataclass
class Step:
    decision: Decision
    receipt: Optional[Receipt] = None


@dataclass
class Turn:
    heard: str
    steps: List[Step] = field(default_factory=list)
    interruptions: List[str] = field(default_factory=list)  # customer lines that came in mid-turn

    @property
    def said(self) -> List[str]:
        return [s.decision.say for s in self.steps if s.decision.say]

    @property
    def calls(self) -> List[str]:
        return [f"{s.decision.tool}({', '.join(f'{k}={v}' for k, v in s.decision.args.items())})"
                for s in self.steps if s.decision.tool]


class Brain:
    def __init__(self, toolbox: ToolBox, decider: Decider, role: RoleProfile, persona: PersonaProfile,
                 max_steps: int = 12, history: int = 24, ears=None):
        """ears: where customer lines that arrive mid-turn come from (`reflex.Ears`); they are
        given to the decider right after the receipt that was cut short."""
        self.tb, self.decider = toolbox, decider
        self.ears = ears
        self.role, self.persona = role, persona
        self.max_steps, self.history = max_steps, history
        self.system = system_prompt(role, persona)
        self.msgs: List[dict] = []
        self.turns: List[Turn] = []

    def _state(self) -> str:
        return "[state]\n" + self.tb.world.render(self.tb.skills.now()) + f"\nTo do (for the order on record): {self.tb.todo()}"

    def _hidden(self, turn: Turn) -> tuple:
        """Speech is the reply text; the step-by-step tools only appear once a routine or call in
        this turn failed or was refused (fewer choices = fewer wrong ones for a small model)."""
        trouble = any(s.receipt and s.receipt.status in ("failed", "refused") and not s.receipt.data.get("repeat")
                      for s in turn.steps)
        return ("say",) if trouble else ("say",) + RECOVERY_TOOLS

    def _unfinished(self, turn: Turn) -> bool:
        """The order on record isn't served yet, or the customer named menu items and nothing is
        written down."""
        o, w = self.tb.world.order, self.tb.world
        if not o.items:
            heard = " ".join([turn.heard] + turn.interruptions)
            return any(self.tb._menu_word(x.strip(".,!?")) for x in heard.lower().split())
        return not o.served or w.holding is not None

    def messages(self) -> List[dict]:
        recent = self.msgs[-self.history:]
        while recent and recent[0]["role"] == "tool":  # never start on an orphaned tool result
            recent = recent[1:]
        return [{"role": "system", "content": self.system}] + recent

    def hear(self, text: str) -> Turn:
        """One customer line, then decide / act until the decider answers without a tool."""
        turn = Turn(text)
        nudged = False
        self.msgs.append({"role": "user", "content": f"Customer: {text}\n{self._state()}"})
        for i in range(self.max_steps):
            d = self.decider.decide(self.messages(), self.tb.schemas(exclude=self._hidden(turn)))
            step = Step(d)
            turn.steps.append(step)
            if d.say:
                self.tb.skills.say(d.say)
            msg = {"role": "assistant", "content": d.say}
            if d.tool:
                cid = f"call_{len(self.msgs)}"
                msg["tool_calls"] = [{"id": cid, "type": "function",
                                      "function": {"name": d.tool, "arguments": json.dumps(d.args)}}]
            self.msgs.append(msg)
            if not d.tool:
                if not nudged and self._unfinished(turn):  # stopped with the order half done: say so, once
                    nudged = True
                    self.msgs.append({"role": "user", "content": "[harness] The order isn't finished. Carry on, "
                                                                 f"or say why not.\n{self._state()}"})
                    continue
                break
            prev = [x for x in turn.steps[:-1] if x.decision.tool]
            wanted = d.tool == "fetch" and self.tb.todo().startswith(f"fetch {self.tb._menu_word(d.args.get('item', ''))}")
            if prev and not wanted and (prev[-1].decision.tool, prev[-1].decision.args) == (d.tool, d.args) \
                    and prev[-1].receipt and (prev[-1].receipt.ok or prev[-1].receipt.data.get("repeat")):
                # (a second fetch of the same thing is no repeat when the order wants two)
                # the same call again right after it worked: skip it and say what's next (twice: stop)
                if prev[-1].receipt.data.get("repeat"):
                    break
                r = Receipt(tool=d.tool, args=d.args, status="refused", data={"repeat": True},
                            say=f"Skipped: you just did {d.tool} and it worked. To do: {self.tb.todo()}.")
            else:
                r = self.tb.call(d.tool, d.args)
            step.receipt = r
            self.msgs.append({"role": "tool", "tool_call_id": cid,
                              "content": f"[{r.status}] {r.say}\n{self._state()}"})
            if self.ears is not None:
                if r.status == "stopped":  # the reflex held the robot: wait for the words
                    nxt = self.ears.next_ready()
                    if nxt is not None and nxt > self.tb.skills.now():
                        self.tb.skills.wait(nxt - self.tb.skills.now())
                new = self.ears.take(self.tb.skills.now())
                if new:
                    heard = " ".join(new)
                    turn.interruptions.append(heard)
                    self.msgs.append({"role": "user", "content": f"Customer (just now): {heard}\n{self._state()}"})
        self.turns.append(turn)
        return turn
