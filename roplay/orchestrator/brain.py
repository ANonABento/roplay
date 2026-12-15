"""The thinking lane: customer line in -> decide -> act -> receipt -> decide ... until the
decider stops calling tools. The prompt is a stable prefix (job, persona, rules, menu) so the
server can cache it; each new message carries the fresh state block.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from roplay.models.dialects import settle
from roplay.orchestrator.decider import Decider, Decision
from roplay.orchestrator.tools import COSMETIC_TOOLS, ToolBox, dest_words
from roplay.role import RoleProfile
from roplay.storage.schemas import PersonaProfile, Receipt

# The general working rules (any job). The job's own rules come from its job file (role.rules)
# and go in the middle.
RULES_HEAD = """How you work:
- You act only through tools. Name places, items and styles from the lists you are given; never
  make up coordinates or ids.
- Speak by writing your short line as the reply text (never as a tool): one or two short
  sentences, each thing said once. At most one tool call per reply, after the line.
- Receipts tell you what really happened. Trust them over what you expected. If a receipt says
  something failed, decide what to do next (retry, look again, tell the {who})."""
RULES_TAIL = """- go_to / look / pick / recall only show up after something went wrong: use them to recover.
- When nothing more needs doing, just answer without a tool."""


def rules(role: RoleProfile) -> str:
    return "\n".join(x for x in (RULES_HEAD.format(who=role.words.get("who", "customer")), role.rules.strip(), RULES_TAIL)
                     if x)


RECOVERY_TOOLS = ("go_to", "look", "pick", "recall")
# words in a reply that claim the job is under way: with nothing written down, the harness nudges (VO-34)
CLAIMS = ("in the bin", "putting", "i'll put", "i will put", "getting it", "getting the", "grabbing", "fetching",
          "throwing", "binning", "on it")
NOT_CLAIMS = ("can't", "cannot", "can not", "won't", "only", "sorry", "?")  # a refusal or a question claims nothing
_log = logging.getLogger("roplay.brain")
# a reply saying a named thing isn't there (Brain._denied_unlooked; with eyes, only a look may say so)
DENIES = re.compile(r"\b(can'?t|cannot|can not|don'?t|do not|didn'?t|did not) (see|spot|find)\b"
                    r"|\b(isn'?t|is not|aren'?t|are not|not|no longer) on the table\b|\bthere'?s no \w+ (here|on)\b", re.I)
LOOK_SAYS_MISSING = ("none", "no_table", "ambiguous", "refused")  # a look's verdicts (TableLive._look_for) that may be relayed
DENY_NUDGE = ("You haven't looked for that: what you know of the table is from an earlier look (things move; 'thing' "
              "means not named yet). If the {who} named something to put in the bin, call order with their words now "
              "-- the fetch looks fresh and says if it isn't there. If they only asked a question, answer it without "
              "saying it isn't there.")
# The spoken line's cap per persona verbosity: (sentences, soft chars). An "Oh!" counts as a
# sentence. Uncapped, the Rookie said 6 sentences / 12 s, twice over ("I can only put things into
# the bin... I can only put things from the table into the bin", 12-04 robot day).
SAY_CAP = {"short": (2, 80), "normal": (3, 110), "chatty": (4, 200)}


def _norm_line(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", (text or "").lower()).split())

# How each persona handles a change while holding an item; {request} / {dest} come from the job.
CHANGE_RULE = {
    "finish_current_first": "When the {request} changes while you hold an item, put that item {dest} "
                            "first (it stays there), then get the new one.",
    "stash_and_confirm": "When the {request} changes, repeat the new {request} back to confirm it. If you hold an "
                         "item, set it down neatly {dest} and say where it is, then get the new one.",
    "discard_in_bin": "When the {request} changes and you hold an item, throw it in the bin (discard), then "
                      "get the new one. Don't argue.",
}


# The persona's line events the brain could get as examples (greet is said by the voice loop at start).
# Off: on the bake-off (Gemma, 2026-12-02) the examples were copied instead of acted on -- the Rookie said
# "I've put the fries on the side" and called no tool, used the change line for an added item; single
# decisions 95.3 % -> 92.2 %.
LINE_EXAMPLES = False
LINE_EVENTS = {"interrupted": "when the order changes", "interrupted_escalated": "when it changes again",
               "stashed": "after setting an item aside", "error": "when something fails", "handover": "at the hand-over"}


def system_prompt(role: RoleProfile, persona: PersonaProfile) -> str:
    o = persona.behaviour
    lines = [role.system_prompt.strip(), "", persona.character.prompt.strip(), "",
             CHANGE_RULE[o.on_change].format(request=role.words.get("request", "order"),
                                                         dest=dest_words(role.deliver))]
    if o.argues_back:
        lines.append("You push back verbally on changes, but you always do the job.")
    if o.confirms_changes:
        lines.append("You confirm every change out loud before acting.")
    if o.takes_shortcuts:
        lines.append("You take the easy way: nearest item, fewest steps.")
    from roplay.voice.persona_live import VERBOSITY_STYLE

    if VERBOSITY_STYLE[persona.character.verbosity]:
        lines.append(VERBOSITY_STYLE[persona.character.verbosity])
    if persona.character.mood and persona.character.mood != "neutral":
        lines.append(f"Your mood: {persona.character.mood}.")
    say_like = [(LINE_EVENTS[k], v) for k, v in persona.character.lines.items() if k in LINE_EVENTS and v]
    if say_like and LINE_EXAMPLES:  # the persona's own words, as examples (the brain still writes its own lines)
        lines.append("Things you say, in your own words: " + "; ".join(
            f"{when}: " + " / ".join('"' + x.replace("{new_item}", "[the new item]").replace("{old_item}", "[the old item]")
                                     + '"' for x in v[:2]) for when, v in say_like) + ".")
    lines += ["", f"{role.words.get('items', 'menu').capitalize()}: {', '.join(role.menu)}.",
              *([f"Body clips you can play with `act`: {', '.join(sorted(set(_clips(persona))))}."] if _clips(persona) else []),
              "", rules(role)]
    return "\n".join(lines)


def _clips(persona: PersonaProfile) -> List[str]:
    return persona.body.clips.all()


class _Peek:
    """A throwaway holder for ``stable_start``: work out a window without moving the real one."""

    def __init__(self, start: int):
        self._start = start


@dataclass
class Step:
    decision: Decision
    receipt: Optional[Receipt] = None  # the real tool's (``decision.tool``)
    shows: List[Receipt] = field(default_factory=list)  # body clips played with the line (COSMETIC_TOOLS)


@dataclass
class Turn:
    heard: str
    steps: List[Step] = field(default_factory=list)
    interruptions: List[str] = field(default_factory=list)  # customer lines that came in mid-turn
    readback: str = ""  # the order read-back this turn: "asked", or the answer's verdict (yes, no, other, ...)

    @property
    def said(self) -> List[str]:
        return [s.decision.say for s in self.steps if s.decision.say]

    @property
    def calls(self) -> List[str]:
        out = []
        for s in self.steps:
            for r in s.shows:
                out.append(f"{r.tool}({', '.join(f'{k}={v}' for k, v in r.args.items())})")
            if s.decision.tool:
                out.append(f"{s.decision.tool}({', '.join(f'{k}={v}' for k, v in s.decision.args.items())})")
        return out


class Brain:
    def __init__(self, toolbox: ToolBox, decider: Decider, role: RoleProfile, persona: PersonaProfile,
                 max_steps: int = 12, history: int = 24, ears=None, stream_speech: bool = True,
                 speech: Optional[Callable[[str], None]] = None):
        """ears: where customer lines that arrive mid-turn come from (`reflex.Ears`); they are
        given to the decider right after the receipt that was cut short.
        stream_speech: with a decider that can stream, each finished phrase goes to `say` while the
        model is still writing (the tool call comes after the line), so speech starts sooner.
        speech: the live voice instead of `skills.say` -- it gets the reply as raw text pieces cut at
        word ends (spaces kept), as soon as they are written, and groups them for the TTS itself
        (`roplay.voice.loop.clauses` cuts the first piece after a few words, not at the first comma).
        `cancel` (set by the voice on a barge-in) stops the reply being written and any tool after it."""
        self.speech = speech
        self.cancel = threading.Event()
        self.on_receipt: Optional[Callable[[Receipt], None]] = None  # each tool's result (the face reacts)
        self.tb, self.decider = toolbox, decider
        self.ears = ears
        self.stream_speech = stream_speech and hasattr(decider, "stream")
        self.role, self.persona = role, persona
        self.max_steps, self.history = max_steps, history
        self.system = system_prompt(role, persona)
        if hasattr(decider, "stop"):  # stop generating where the model starts the other side's line
            decider.stop = [f"{self._who()}:", f"{self._who()} ("]
        self.msgs: List[dict] = []
        self.turns: List[Turn] = []

    def _state(self, readback: bool = True) -> str:
        """The state block. `readback` False: as it will be once a waiting read-back is answered yes (no wait line)."""
        rb = getattr(self.tb, "readback", None)
        wait = rb.state_line(self.role.words.get("who", "customer")) if rb is not None and readback else ""
        notes = getattr(self, "sight_notes", None)  # what the pose watcher saw (roplay.orchestrator.sight); none: as before
        seen = notes.line() if notes is not None else ""
        # with eyes in the loop (an open menu) what the brain knows of the table is its last look's: said beside it
        note = getattr(self.tb, "state_note", "") if getattr(self.tb, "open_menu", False) else ""
        return "[state]\n" + self.tb.world.render(self.tb.skills.now()) + (f"\n{note}" if note else "") \
            + f"\nTo do (for the {self.role.words.get('request', 'order')} on record): {self.tb.todo()}" \
            + (f"\n{wait}" if wait else "") + (f"\n{seen}" if seen else "")

    def _denied_unlooked(self, turn: Turn) -> bool:
        """With eyes in the loop (an open menu), did this turn's reply say something isn't there without any tool
        and with no look just telling it so? Its picture of the table is a past look's (unnamed "thing"s, things
        moved since): only a look may say a named thing is missing (live 12-15: "Can you pick up the ball next?" ->
        no call, "I can't see a ball on the table."). The twin's closed menu is its truth: never nudged."""
        if not getattr(self.tb, "open_menu", False) or any(s.decision.tool for s in turn.steps):
            return False
        said = " ".join(turn.said)
        if not DENIES.search(said):
            return False
        last = next((r for r in reversed(self.tb.log) if r.tool not in ("say", "act", "order")), None)
        looked = last is not None and (last.data or {}).get("look") in LOOK_SAYS_MISSING
        return not looked

    def _who(self) -> str:
        return self.role.words.get("who", "customer").capitalize()

    def _own_words(self, say: str) -> str:
        """The robot's own line only: some models carry on writing the other side ("Customer: can I
        get a burger too?") and then act on it. Cut the reply where a "<Who>:" line starts."""
        m = re.search(rf"(?:^|\n|(?<=[.!?\s]))\s*{re.escape(self._who())}(?: \(just now\))?\s*:", say or "")
        return (say[:m.start()] if m else say or "").strip()

    def _decide_speaking(self, tools: List[dict], hold: bool = False) -> Decision:
        """Stream the decision; say each finished phrase (up to , . ! ? ; :) as soon as it's
        written. Text that may be the start of a "<Who>:" line waits for the next piece, so a line
        the model starts writing for the other side is never spoken (`_own_words` cuts it).
        hold: say nothing until the decision is complete, then only if it carries a real tool (else
        ``say`` comes back empty: nothing was spoken)."""
        t0 = time.time()
        n, soft = SAY_CAP.get(getattr(self.persona.character, "verbosity", "normal"), SAY_CAP["normal"])
        ds = self.decider.stream(self.messages(), tools, max_sentences=n, soft_chars=soft)
        full, spoken, first = "", 0, 0.0
        tags = (f"{self._who()}:", f"{self._who()} (just now):")

        def unsure_from(text: str) -> int:  # where a possible "<Who>:" start begins (len = none)
            for i in range(max(0, len(text) - len(tags[1]) - 1), len(text)):
                tail = text[i:].lstrip()
                if (i == 0 or text[i - 1] in " \n.!?") and tail and any(t.startswith(tail) for t in tags):
                    return i
            return len(text)

        def flush(text: str, upto: int):
            nonlocal spoken, first
            raw = text[spoken:upto]
            if spoken == 0:  # a step's first words: apart from the last step's ("burger.Getting it")
                raw = " " + raw.lstrip()
            piece = raw if self.speech is not None else raw.strip()
            if piece.strip():
                first = first or time.time() - t0
                (self.speech or self.tb.skills.say)(piece)
            spoken = upto

        said_before = [_norm_line(x) for x in getattr(self, "_said_turn", [])]

        def maybe_repeat(text: str) -> bool:  # still could be a line already said this turn: hold it
            n = _norm_line(text)
            return bool(n) and any(p.startswith(n) for p in said_before)

        cut_at = r"\s" if self.speech is not None else r"[,.!?;:](?=\s)"  # word ends / phrase ends
        for piece in ds:
            if self.cancel.is_set():
                break  # leaving the stream closes the request: the server stops generating
            full += piece
            safe = self._own_words(full)
            ready = safe[:unsure_from(safe)] if len(safe) == len(full.strip()) else safe
            ends = [m.start() if self.speech is not None else m.end() for m in re.finditer(cut_at, ready)]
            if spoken == 0 and maybe_repeat(ready):
                continue
            if ends and ends[-1] > spoken and not hold:
                flush(safe, ends[-1])
        d = (ds.decision if not self.cancel.is_set() else None) or Decision()
        safe = self._own_words(full)
        repeat = spoken == 0 and _norm_line(safe) in said_before  # the same line again (12-02: Rookie, twice)
        if hold and not self._split_calls(d)[1]:
            safe = ""  # the answer was already given: a held line with no real tool is padding
        if not self.cancel.is_set() and not repeat:
            flush(safe, len(safe))
        if safe.strip() and not repeat and hasattr(self, "_said_turn"):
            self._said_turn.append(safe)
        d.say, d.first_say_s = safe, first
        return d

    def _harness_says(self, turn: "Turn", line: str) -> None:
        """A line the harness says itself (the read-back): spoken, in the history as the robot's, one step."""
        (self.speech or self.tb.skills.say)((" " if self.speech is not None else "") + line)
        self.msgs.append({"role": "assistant", "content": line})
        turn.steps.append(Step(Decision(line)))
        if hasattr(self, "_said_turn"):
            self._said_turn.append(line)

    def see(self, strip):
        """A turn triggered by sight instead of speech (roplay.orchestrator.sight.see): the frames go with this one
        request; a line and/or one `act`, or nothing (the history untouched). Returns a SightResult."""
        from roplay.orchestrator.sight import see

        return see(self, strip)

    def interrupted(self, heard: str) -> None:
        """The customer talked over the reply: the history keeps only the words they heard, ending in
        a dash (as the voice brain does), and the tool call that came with it never ran."""
        for i in range(len(self.msgs) - 1, -1, -1):
            m = self.msgs[i]
            if m["role"] == "assistant":
                heard = (heard or "").rstrip("-").strip()
                m["content"] = heard + " \u2014" if heard else ""
                if i == len(self.msgs) - 1:  # its tool never ran (a tool that ran keeps its call + result)
                    m.pop("tool_calls", None)
                break

    def _hidden(self, turn: Turn) -> tuple:
        """Speech is the reply text; the step-by-step tools only appear once a routine or call in
        this turn failed or was refused (fewer choices = fewer wrong ones for a small model)."""
        trouble = any(s.receipt and s.receipt.status in ("failed", "refused") and not s.receipt.data.get("repeat")
                      for s in turn.steps)
        return ("say",) if trouble else ("say",) + RECOVERY_TOOLS

    def _unfinished(self, turn: Turn) -> bool:
        """The order on record isn't served yet, or the customer named menu items and nothing is
        written down -- or (an open menu, which starts empty) the reply claims the job ("Putting the cup in
        the bin!") and no tool ran (audit VO-34). A modal "can" ("Can you...") never names the can: 12-08 it
        did, and every such turn cost an extra decision."""
        from roplay.voice.loop import _words, is_modal, names_item

        o, w = self.tb.world.order, self.tb.world
        rb = getattr(self.tb, "readback", None)
        if rb is not None and rb.pending is not None:  # waiting for the person's answer to the read-back
            return False
        if not o.items:
            if o.changes and o.changes[-1].endswith("-> nothing"):  # called off: nothing to finish
                return False
            heard = " ".join([turn.heard] + turn.interruptions)
            words = _words(heard)
            if any(self.tb._menu_word(x) for k, x in enumerate(words) if not is_modal(words, k)):
                return True
            if names_item(heard, [m for m in self.tb.menu if " " in m]):  # "soda can", "white cube"
                return True
            if self.tb.open_menu and not any(s.decision.tool for s in turn.steps):
                said = " ".join(turn.said).lower()
                if any(c in said for c in CLAIMS) and not any(n in said for n in NOT_CLAIMS):
                    _log.info("[brain] the reply claims the job (%r) but nothing is written down: nudge", said[:80])
                    return True
            return False
        return not o.served or w.holding is not None

    def prepare(self, text: str) -> bool:
        """Start the first decision for this line before the line is final (the voice calls it with
        the words heard so far while the end of the turn is being confirmed). Sends exactly the
        request ``hear(text)`` will send first, so ``hear`` takes it over if the line doesn't change;
        nothing is said or done until then. False if the decider can't prefetch."""
        if not hasattr(self.decider, "prefetch") or not self.stream_speech:
            return False
        yes = self._plain_yes(text)
        # (12-11 profiling #19) words that answer a waiting read-back with a plain yes: asked with the state as it
        # will be after the yes (nothing waits), so `hear` can take the answer over instead of asking again
        user = {"role": "user", "content": f"{self._who()}: {text}\n{self._state(readback=not yes)}"}
        msgs = self.msgs + [user]
        from roplay.voice.loop import stable_start

        start = stable_start(msgs, _Peek(getattr(self, "_start", 0)), self.history, 0)
        window = [{"role": "system", "content": self.system}] + msgs[start:]
        self._prepared = (text, user, "after_yes") if yes else (text, user)
        self.decider.prefetch(window, self.tb.schemas(exclude=self._hidden(Turn(text))))
        return True

    def _plain_yes(self, text: str) -> bool:
        """Do these words answer the waiting read-back with a yes that confirms it as it stands (said, not expired,
        not the "did you mean ...?" question, whose yes swaps a word)?"""
        rb = getattr(self.tb, "readback", None)
        p = getattr(rb, "pending", None)
        if p is None or p.asked == "seen" or not p.said_out:
            return False
        stale = getattr(rb, "stale_yes", None)
        if stale(text) if callable(stale) else rb.clock() - p.t > rb.expire_s:
            return False
        from roplay.orchestrator.readback import classify

        return classify(text, list(p.items) + list(p.fix.values())) == "yes"

    def messages(self) -> List[dict]:
        """System prompt + recent messages. The window's start jumps (``stable_start``) instead of
        sliding one message per step, so the server's prefix cache keeps matching between jumps;
        it always starts on a customer line, never on an orphaned tool result."""
        from roplay.voice.loop import stable_start

        return [{"role": "system", "content": self.system}] + self.msgs[stable_start(self.msgs, self, self.history, 0):]

    def _split_calls(self, d: Decision) -> tuple:
        """(body clips to play with the line, the real tool or None, its args). A clip written first
        never hides a real call after it (the dialect's ``tool`` is just the first call)."""
        every = list(getattr(d, "calls", None) or [])
        if d.tool and (d.tool, d.args) not in every:  # a wrapper decider swapped the call: it wins
            every = [(d.tool, d.args)] + [c for c in every if c[0] in COSMETIC_TOOLS]
        shows = [(n, dict(a)) for n, a in every if n in COSMETIC_TOOLS]
        real = next(((n, dict(a)) for n, a in every if n not in COSMETIC_TOOLS), None)
        return shows, (real[0] if real else None), (real[1] if real else {})

    def _tell(self, r: Receipt) -> None:
        if self.on_receipt is not None:
            try:
                self.on_receipt(r)
            except Exception:  # noqa: BLE001 -- decoration: never a reason to fail the turn
                pass

    def hear(self, text: str) -> Turn:
        """One customer line, then decide / act until the decider answers without a tool."""
        turn = Turn(text)
        self._said_turn: List[str] = []  # lines spoken this turn: a step repeating one isn't said again
        nudged = just_nudged = False
        rb = getattr(self.tb, "readback", None)
        if rb is not None and rb.pending is not None:  # the answer to a read-back (roplay.orchestrator.readback)
            v = rb.answer(text, self.tb)
            turn.readback = v.kind
            if v.say:  # the harness answers (asks again, the order dropped): one line, the turn ends, no decider
                prepared, self._prepared = getattr(self, "_prepared", None), None
                if prepared is not None and hasattr(self.decider, "cancel"):
                    self.decider.cancel()
                self.msgs.append({"role": "user", "content": f"{self._who()}: {text}\n{self._state()}"})
                self._harness_says(turn, v.say)
                self.turns.append(turn)
                return turn
            prep = getattr(self, "_prepared", None)
            if v.kind in ("yes", "fix") and prep is not None and not (
                    v.kind == "yes" and len(prep) > 2 and prep[2] == "after_yes" and prep[0] == text):
                # the prefetched decision was asked with the read-back still waiting ("nothing moves before
                # their yes"); the yes changed that: ask again with the state as it is now. (One asked as after a
                # plain yes to these very words -- `prepare` -- is taken over.)
                if hasattr(self.decider, "cancel"):
                    self.decider.cancel()
                self._prepared = None
        prepared, self._prepared = getattr(self, "_prepared", None), None
        if prepared is not None and prepared[0] == text:  # same state block as the prefetched request
            self.msgs.append(prepared[1])
        else:
            if prepared is not None and hasattr(self.decider, "cancel"):
                self.decider.cancel()
            self.msgs.append({"role": "user", "content": f"{self._who()}: {text}\n{self._state()}"})
        for i in range(self.max_steps):
            if i and self.cancel.is_set():  # cut in during the last tool (the arm held): their words come next
                break
            tools = self.tb.schemas(exclude=self._hidden(turn))
            # after the harness nudge, a turn that already answered speaks again only to go with a real
            # tool ("Getting the can now." + fetch): "carry on or say why not" with no tool got padding
            # ("I'm sorry! I'm just waiting for your instructions...", 12-08) -- the why was said already.
            hold, just_nudged = just_nudged and bool(turn.said), False
            if self.stream_speech:
                d = self._decide_speaking(tools, hold=hold)
            else:
                d = settle(self.decider.decide(self.messages(), tools), tools)  # the speech rule (dialects)
                d.say = self._own_words(d.say)
                if hold and not self._split_calls(d)[1]:
                    d.say = ""
                if d.say:
                    (self.speech or self.tb.skills.say)(d.say)
            step = Step(d)
            turn.steps.append(step)
            msg = {"role": "assistant", "content": d.say}
            if self.cancel.is_set():  # the customer cut in: no tool, no nudge; their words come next
                self.msgs.append(msg)
                break
            if hold and not self._split_calls(d)[1]:  # nothing to add after the nudge: the turn is over
                d.tool, d.args = None, {}
                self.msgs.append(msg)
                break
            # body clips (COSMETIC_TOOLS) play now, with the line; only a real tool earns another round.
            # A line + a clip is a finished answer: asking again only got a second, filler one (12-08).
            shows, d.tool, d.args = self._split_calls(d)
            silent = not (d.say or "").strip()
            cid = f"call_{len(self.msgs)}"
            calls = [(f"{cid}_{k}", n, a) for k, (n, a) in enumerate(shows)] + ([(cid, d.tool, d.args)] if d.tool else [])
            if calls:
                msg["tool_calls"] = [{"id": i, "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                                     for i, n, a in calls]
            self.msgs.append(msg)
            for k, (n, a) in enumerate(shows):
                r = self.tb.call(n, a)
                step.shows.append(r)
                self._tell(r)
                again = silent and not d.tool and k == len(shows) - 1  # nothing said yet: they get the state
                self.msgs.append({"role": "tool", "tool_call_id": f"{cid}_{k}",
                                  "content": f"[{r.status}] {r.say}" + (f"\n{self._state()}" if again else "")})
            if shows and not d.tool and silent:
                if any(x.shows and not x.decision.tool and not (x.decision.say or "").strip() for x in turn.steps[:-1]):
                    break  # clips twice and still no words: stop, don't loop on decoration
                continue  # a clip and no words yet: the decider still gets to speak
            if not d.tool:
                if not nudged and self._denied_unlooked(turn):  # "I don't see a ball" with no look: look, once
                    nudged = just_nudged = True
                    _log.info("[brain] the reply says something isn't there (%r) with no look: nudge", turn.said[-1:])
                    self.msgs.append({"role": "user", "content": "[harness] " + DENY_NUDGE.format(
                        who=self.role.words.get("who", "customer")) + f"\n{self._state()}"})
                    continue
                if not nudged and self._unfinished(turn):  # stopped with the order half done: say so, once
                    nudged = just_nudged = True
                    self.msgs.append({"role": "user", "content": f"[harness] The {self.role.words.get('request', 'order')} isn't finished. Carry on, "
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
            self._tell(r)
            self.msgs.append({"role": "tool", "tool_call_id": cid,
                              "content": f"[{r.status}] {r.say}\n{self._state()}"})
            if (r.data or {}).get("readback_while") and not self.cancel.is_set():
                # D8: the order said back as the arm starts -- the decider goes on to fetch in this turn; a no or a
                # correction is a barge-in (the arm holds, their words come next)
                turn.readback = turn.readback or "while_moving"
                self._harness_says(turn, r.data["readback_while"])
            if (r.data or {}).get("readback"):
                if not self.cancel.is_set():
                    # the order was written down: the harness reads it back and the person answers next (no motion
                    # first)
                    turn.readback = turn.readback or "asked"
                    self._harness_says(turn, r.data["readback"])
                    break
                # the person cut in before the read-back was said: whatever they said is no yes to it
                # (ReadBack.unsaid: a yes gets the read-back said, not motion)
                if rb is not None:
                    rb.unsaid()
            if self.ears is not None:
                if r.status == "stopped":  # the reflex held the robot: wait for the words
                    nxt = self.ears.next_ready()
                    if nxt is not None and nxt > self.tb.skills.now():
                        self.tb.skills.wait(nxt - self.tb.skills.now())
                new = self.ears.take(self.tb.skills.now())
                if new:
                    heard = " ".join(new)
                    turn.interruptions.append(heard)
                    self.msgs.append({"role": "user", "content": f"{self._who()} (just now): {heard}\n{self._state()}"})
        else:  # (no break: every step used) -- the turn ends here, whatever is left (VO-35: never silently)
            _log.error("[brain] max_steps (%d) reached; to do: %s", self.max_steps, self.tb.todo())
        self.turns.append(turn)
        return turn
