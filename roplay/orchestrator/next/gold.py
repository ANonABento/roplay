"""A stand-in decider for scripted twin runs of the live lanes: rules on the messages, reacting to receipts and to
what the person said, the way the table bench's gold lists are written but reactive (no LLM, no service).

It answers the brain (tool calls from the "To do" line and the person's words) and the side talk (one short line,
maybe a gesture). Its lines are placeholders for the decider's own words; a real run uses the decider. Not a
model of how well Gemma does any of this: that is the bake-off's job.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from roplay.orchestrator.decider import Decision
from roplay.orchestrator.next.sorter import CHANGE, STOP, sort, words_of

# small talk -> a reply (first match wins); stands in for the decider's own words in the twin
SMALL_TALK: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("weather",), "I've been indoors all day, but it looks bright out there!"),
    (("heavy",), "About as heavy as a full can, so not much."),
    (("name",), "I'm the table helper."),
    (("thank", "thanks"), "You're welcome!"),
    (("hi", "hello", "morning", "afternoon"), "Hi there, nice to meet you!"),
    (("day", "going", "doing"), "Pretty good, thanks for asking!"),
)
GREETINGS = ("hi", "hello", "hey", "morning", "afternoon", "evening")
THANKS = ("thank", "thanks")


def _last_text(messages: List[dict], role: str) -> Tuple[int, str]:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == role:
            return i, messages[i].get("content") or ""
    return -1, ""


def _todo(text: str) -> str:
    m = re.search(r"To do \(for the [^)]*\): (.*)", text)
    return m.group(1).strip() if m else ""


def _clips(tools: Sequence[dict]) -> List[str]:
    for t in tools or []:
        f = t.get("function", {})
        if f.get("name") == "act":
            return list(f.get("parameters", {}).get("properties", {}).get("clip", {}).get("enum", []))
    return []


def small_talk(text: str) -> str:
    w = set(words_of(text))
    for keys, reply in SMALL_TALK:
        if any(k in w or any(x.startswith(k) for x in w) for k in keys):
            return reply
    return "Ha, good question!"


class GoldDecider:
    """`decide(messages, tools)` (the Decider protocol) and `stream` through ScriptedDecider's adapter. `menu`: the
    item words of the job; `greet_gesture`: the clip played with a greeting when the `act` tool offers it."""

    def __init__(self, menu: Sequence[str], greet_gesture: str = "wave", aliases: Optional[Dict[str, str]] = None):
        self.menu = sorted(menu, key=len, reverse=True)
        self.aliases = dict(aliases or {})  # a short word -> the menu word ("sock" -> "sock roll")
        self.greet_gesture = greet_gesture
        self.calls = 0

    # the brain streams; ScriptedDecider's adapters turn one Decision into a stream
    def open_chunks(self, messages, tools):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).open_chunks(messages, tools)

    def stream(self, messages, tools, max_sentences: int = 3, soft_chars: int = 160):
        from roplay.orchestrator.decider import ScriptedDecider

        return ScriptedDecider(lambda m: self.decide(m, tools)).stream(messages, tools, max_sentences, soft_chars)

    def _named(self, text: str) -> List[str]:
        t = " " + " ".join(words_of(text)) + " "
        out = []
        for m in sorted(list(self.menu) + list(self.aliases), key=len, reverse=True):
            word = self.aliases.get(m, m)
            if f" {m} " in t and not any(m in o for o in out) and word not in out:
                out.append(word)
        return out

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        self.calls += 1
        system = messages[0].get("content", "") if messages else ""
        if "You are busy:" in system:  # the side talk
            _, said = _last_text(messages, "user")
            line = said.split(":", 1)[-1]
            clips = _clips(tools)
            w = set(words_of(line))
            calls = [("act", {"clip": "nod"})] if "nod" in clips and w & set(THANKS) else \
                [("act", {"clip": self.greet_gesture})] if self.greet_gesture in clips and w & set(GREETINGS) else []
            return Decision(small_talk(line), calls[0][0] if calls else None, calls[0][1] if calls else {}, calls=calls)
        last = messages[-1] if messages else {"role": "user", "content": ""}
        text = last.get("content") or ""
        todo = _todo(text)
        if last["role"] == "tool":
            status = text[1:text.index("]")] if text.startswith("[") else ""
            if status == "stopped":
                return Decision("")  # the words come next
            return self._next(todo, system, done_line=status == "done")
        if text.startswith("[harness]"):
            return self._next(todo, system, done_line=False)
        if text.startswith("[while you worked]"):  # a note after a receipt: the receipt decides
            _, tool_text = _last_text(messages, "tool")
            return self._next(todo, system, done_line=tool_text.startswith("[done]"))
        heard = text.split("\n", 1)[0].split(":", 1)[-1].strip()
        v = sort(heard, final=True, menu=self.menu)
        named = self._named(heard)
        w = set(words_of(heard))
        if v.kind == STOP and not named:
            return Decision("Okay, I'll stop there.", "order", {"items": "nothing"})
        if named and (v.kind == CHANGE or "bin" in w or "put" in w or "please" in w):
            line = "Okay, changing that." if v.kind == CHANGE and v.cue not in self.menu else "Sure."
            return Decision(line, "order", {"items": ", ".join(named)})
        if w & set(GREETINGS):
            clips = _clips(tools)
            calls = [("act", {"clip": self.greet_gesture})] if self.greet_gesture in clips else []
            return Decision(small_talk(heard), calls[0][0] if calls else None, calls[0][1] if calls else {}, calls=calls)
        order = re.search(r"^Order: ([^(\n]*)", text, re.M)
        wanted = [x.strip() for x in (order.group(1) if order else "").split(",") if x.strip() and x.strip() != "none yet"]
        if "just now" in text.split("\n", 1)[0] and wanted and (todo.startswith("fetch") or "cut in" in todo):
            return Decision(small_talk(heard), "fetch", {"item": wanted[0]})  # chat after a hold: answer, carry on
        return Decision(small_talk(heard))

    def _next(self, todo: str, system: str, done_line: bool) -> Decision:
        if todo.startswith("fetch "):
            item = todo[len("fetch "):].split(" (")[0].strip()
            return Decision("", "fetch", {"item": item})
        m = re.match(r"(?:the \w+ cut in while )?you hold (\S+)", todo)
        if m:
            held = m.group(1).rstrip(":,.;")
            if "throw it in the bin" in system or "put that item in the bin" in system:
                return Decision("", "discard", {"item": held})
            return Decision("I'll set that back down.", "place", {"item": held, "where": "table"})
        if todo.startswith("discard "):
            return Decision("", "discard", {"item": todo.split()[1]})
        if todo.startswith("nothing") and done_line:
            return Decision("Done, it's in the bin.")
        return Decision("")
