"""How a brain model writes its replies: the per-model parsing that turns raw text into what the
robot says and does (docs/research/landscape/modular_brain.md, migration step 4).

A dialect has two jobs, both on an OpenAI-style assistant reply:

    d = dialect("gemma4")
    d.parse_message(msg, tool_names)   # the whole reply -> Decision(say, tool, args)
    d.spoken_part(text, final)         # while streaming: the part of the reply safe to speak so far
    d.extra                            # request fields the model needs (merged under the yaml's `extra`)

Formats it knows (a dialect switches on the ones its model writes):

- `qwen`:   <think>...</think> blocks; a call written into the text as <tool_call>{json}</tool_call>
            (Qwen's own format, when the server doesn't convert it).
- `gemma4`: Gemma 4's markup leaking through TensorRT Edge-LLM -- the thinking channel
            (<|channel>thought...<channel|>, or a bare "thought" line), <turn|> ends the reply, end
            tokens, and its native call <|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>; <think>
            blocks too (it improvises thinking tags now and then).
- every dialect: the server's structured `tool_calls`, a call written as a plain line
  (order(items="towel"), `act{clip: 'x'}` -- for an offered tool only), and call syntax / a cut-off
  call stub is never spoken.

`auto` (the default) switches all of them on: it is exactly the combined parser `decider.py` had
before dialects (tests/test_dialects.py proves byte-identical decisions and spoken text). Use a
model's own dialect (configs/models.yaml `dialect:`) once the corpus check passes on its replies.
Stdlib only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
# Gemma 4's own format, when the server has no parser for it (TensorRT Edge-LLM):
#   <|tool_call>call:order{items:<|"|>1 burger<|"|>,n:2}<tool_call|>
_GEMMA_CALL = re.compile(r"<\|tool_call>\s*call:([\w.-]+)\s*\{(.*?)\}\s*<tool_call\|>", re.S)
_GEMMA_ARG = re.compile(r'(\w+)\s*:\s*(?:<\|"\|>(.*?)<\|"\|>|([^,}]*))', re.S)
_GEMMA_JUNK = re.compile(r"<\|tool_call>.*|<\|tool_response>.*|<tool_call\|>", re.S)
# Gemma 4 also leaks its chat markup through Edge-LLM: an (often empty) thinking channel even with
# thinking off -- "<|channel>thought\n...<channel|>" or just "thought\n<channel|>" -- and "<turn|>"
# at the end of its turn. Never speak any of it.
_GEMMA_THOUGHT = re.compile(r"(?:<\|channel>\s*thought\b|\A\s*thought\s*\n).*?<channel\|>", re.S)
_GEMMA_MARK_SRC = r"<\|?(?:channel|turn)\|?>"
_END_MARK_SRC = r"<(?:eos|bos|pad|end_of_turn|start_of_turn)>|</s>"  # end tokens
# while streaming: a reply that may still be opening Gemma's thinking channel
_GEMMA_THOUGHT_OPENING = re.compile(r"\s*(?:<\|channel>|thought\s*(?:\n|$)|t(?:h(?:o(?:u(?:g(?:h)?)?)?)?)?$)")
# Gemma's bare thinking-channel word on a line of its own with no closing mark
# ("I don't see a banana.\n\nthought")
_THOUGHT_LINE = re.compile(r"(?m)^[ \t]*thought[ \t]*$\n?")
# Gemma's call syntax with its opening tag already eaten (a second call in one reply, 12-02 capture):
# 'call:fetch{item:<|"|>burger<|"|>}<tool_call|>' must never be spoken
_BARE_GEMMA_CALL = re.compile(r"(?:^|(?<=\s))call:[\w.-]+\s*\{")
# A tool call written as plain text on its own line: order(items="towel") / fetch(item=fries)
_TEXT_CALL = re.compile(r"(?:^|\n)\s*`?([a-z_]+)\(([^()\n]*)\)`?\s*(?=\n|$)")
_TEXT_ARG = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,]*))""")
# ... or brace style, often in backticks: `act{clip: 'slouched_idle'}` (Gemma, table job 2026-12-01)
_BRACE_CALL = re.compile(r"(?:^|\n)\s*`?([a-z_]+)\s*\{([^{}\n]*)\}`?\s*(?=\n|$)")
_BRACE_ARG = re.compile(r"""(\w+)\s*:\s*(?:"([^"]*)"|'([^']*)'|([^,}]*))""")
# what's left of a call cut off at the end ("Fine.\n\n`act")
_STUB = re.compile(r"\n\s*`[a-z_]*\s*\Z")
# while streaming: a tool call written as a plain line starts
_LINE_CALL_START = re.compile(r"(?:^|\n)\s*(?:`|[a-z_]+\s*[({])")

GEMMA_TAG_STARTS = ("<|tool_call>", "<|channel>", "<channel|>", "<turn|>", "<tool_call|>", "<|tool_response>", '<|"|>')


@dataclass(frozen=True)
class Dialect:
    """One model family's reply format. The switches pick the formats it parses (see the module)."""

    name: str
    qwen: bool = False   # <tool_call>{json}</tool_call>
    gemma: bool = False  # thinking channel, <turn|>, <|tool_call>call:...<tool_call|>
    think: bool = False  # <think>...</think> blocks
    extra: Dict[str, object] = field(default_factory=dict)  # request fields; the yaml's `extra` wins

    def __post_init__(self):
        marks = ([_GEMMA_MARK_SRC] if self.gemma else []) + [_END_MARK_SRC]
        object.__setattr__(self, "_mark", re.compile("|".join(marks)))
        starts: Tuple[str, ...] = (("<tool_call>",) if self.qwen else ()) + (("<think>",) if self.think else ()) \
            + (GEMMA_TAG_STARTS if self.gemma else ())
        object.__setattr__(self, "tag_starts", starts)

    def clean(self, text: str, final: bool = True) -> str:
        """Model markup out of a reply: <think> blocks, Gemma's thinking channel and turn marks (the
        reply ends at <turn|>). While streaming (not final), an unclosed thinking block holds
        everything back."""
        if self.think:
            text = _THINK.sub("", text)
        if self.gemma:
            text = _GEMMA_THOUGHT.sub("", text)
            i = text.find("<turn|>")
            if i >= 0:
                text = text[:i]
            if not final and _GEMMA_THOUGHT_OPENING.match(text):
                return ""  # a thinking channel may be opening: wait for it to close
        text = self._mark.sub("", text)
        return _THOUGHT_LINE.sub("", text) if self.gemma else text

    def parse_message(self, msg: dict, tool_names: Iterable[str] = ()):
        """An OpenAI-style assistant message -> Decision. Takes the first tool call (all of them in ``calls``); else a call
        written into the text in this dialect's formats, or -- for one of `tool_names` only -- as a
        plain line like order(items="towel")."""
        from roplay.orchestrator.decider import Decision

        text = self.clean(msg.get("content") or "").strip()
        calls = msg.get("tool_calls") or []
        name, args = None, {}
        every = []
        for c in calls:
            fn = c.get("function") if isinstance(c, dict) else None
            fn = fn if isinstance(fn, dict) else {}
            a = fn.get("arguments") or {}
            try:
                a = json.loads(a) if isinstance(a, str) and a.strip() else (a if isinstance(a, dict) else {})
            except ValueError:
                a = {}
            a = a if isinstance(a, dict) else {}  # ("[1]", "burger": not an object -- a call with none)
            if fn.get("name") and isinstance(fn.get("name"), str):
                every.append((fn["name"], {k: str(v) for k, v in a.items()}))
        if calls:
            # the model's own output: arguments that aren't JSON, or aren't an object ('{"item": "burg', "burger",
            # [1]), go on as a call with none -- the toolbox answers "fetch needs 'item'" and the model tries again.
            # Raising here ended the turn (and the voice loop's reply) on one bad token
            fn = calls[0].get("function") if isinstance(calls[0], dict) else None
            fn = fn if isinstance(fn, dict) else {}
            name = fn.get("name") if isinstance(fn.get("name"), str) else None
            a = fn.get("arguments") or {}
            if isinstance(a, str):
                try:
                    a = json.loads(a) if a.strip() else {}
                except ValueError:
                    a = {}
            args = a if isinstance(a, dict) else {}
        else:
            if self.qwen:
                m = _TOOL_TAG.search(text)
                if m:
                    try:
                        d = json.loads(m.group(1))
                        if isinstance(d, dict) and isinstance(d.get("name"), str):
                            name = d["name"]
                            args = d.get("arguments") if isinstance(d.get("arguments"), dict) else {}
                    except ValueError:
                        pass
                    text = _TOOL_TAG.sub("", text).strip()
            if self.gemma:
                for g in (_GEMMA_CALL.finditer(text) if name is None else ()):  # every call (act + fetch)
                    a = {k: (q if q is not None else b.strip()) for k, q, b in _GEMMA_ARG.findall(g.group(2))}
                    every.append((g.group(1), {k: str(v) for k, v in a.items()}))
                if every:
                    name, args = every[0]
                text = _GEMMA_JUNK.sub("", text).strip()
            t = _TEXT_CALL.search(text) if name is None else None
            if t and t.group(1) in set(tool_names):
                name = t.group(1)
                args = {k: next((v for v in (q, q2, b.strip()) if v), "") for k, q, q2, b in _TEXT_ARG.findall(t.group(2))}
                text = (text[:t.start()] + text[t.end():]).strip()
            b = _BRACE_CALL.search(text) if name is None else None
            if b and b.group(1) in set(tool_names):
                name = b.group(1)
                args = {k: next((v for v in (q, q2, x.strip()) if v), "") for k, q, q2, x in _BRACE_ARG.findall(b.group(2))}
                text = (text[:b.start()] + text[b.end():]).strip()
        text = _STUB.sub("", _BRACE_CALL.sub("", text)).strip()  # never speak call syntax, known tool or not
        args = {k: str(v) for k, v in (args or {}).items()}
        return Decision(say=text, tool=name, args=args, calls=every or ([(name, args)] if name else []))

    def spoken_part(self, content: str, final: bool = False) -> str:
        """The part of a reply being streamed that is safe to speak so far: markup dropped, cut where
        a tool call written into the text starts, and (until ``final``) a trailing "<..." that may
        still become one of this dialect's tags held back."""
        text = self.clean(content, final)
        t = _LINE_CALL_START.search(text)
        if t:
            text = text[:t.start()]
        if self.gemma:
            g = _BARE_GEMMA_CALL.search(text)
            if g:
                text = text[:g.start()]
        for tag in self.tag_starts:
            i = text.find(tag)
            if i >= 0:
                text = text[:i]
        j = text.rfind("<")
        if not final and j >= 0 and any(t.startswith(text[j:]) for t in self.tag_starts):
            text = text[:j]
        return text.lstrip()


AUTO = Dialect("auto", qwen=True, gemma=True, think=True)
# Gemma 4 keeps <think> handling: it improvises thinking tags now and then ("<thought\n>Are you
# serious? ..." in a bake-off), and holding back a trailing "<th" keeps its streamed pieces auto's.
DIALECTS: Dict[str, Dialect] = {d.name: d for d in (
    AUTO, Dialect("qwen", qwen=True, think=True), Dialect("gemma4", gemma=True, think=True))}


def dialect(name=None) -> Dialect:
    """A dialect by name (None / "" -> auto); a Dialect passes through."""
    if isinstance(name, Dialect):
        return name
    try:
        return DIALECTS[name or "auto"]
    except KeyError:
        raise KeyError(f"unknown brain dialect {name!r}; have {sorted(DIALECTS)}") from None


# A call to an offered tool written in backticks after the line, on the same line: "Hi! `act(clip='wave')`" (Gemma 4,
# the side talk's own request, twin 2026-12-10: the call was spoken and never played). Not part of `parse_message`,
# whose replies are held byte for byte to the old parser on the stored corpus; a caller that sees it opts in.
_INLINE_CALLS = ((re.compile(r"`([a-z_]+)\(([^()`\n]*)\)`"), _TEXT_ARG),
                 (re.compile(r"`([a-z_]+)\s*\{([^{}`\n]*)\}`"), _BRACE_ARG))


def inline_call(text: str, tool_names: Iterable[str]) -> Tuple[str, Optional[str], Dict[str, str]]:
    """(the text without the call, the tool, its args) for the first backticked call to one of `tool_names` in `text`;
    (text, None, {}) when there is none. Prose with brackets is never a call (backticks and an offered tool only)."""
    names = set(tool_names)
    for pat, arg in _INLINE_CALLS:
        for m in pat.finditer(text or ""):
            if m.group(1) in names:
                args = {k: next((v for v in (q, q2, x.strip()) if v), "") for k, q, q2, x in arg.findall(m.group(2))}
                return (text[:m.start()] + text[m.end():]).strip(), m.group(1), args
    return text, None, {}
