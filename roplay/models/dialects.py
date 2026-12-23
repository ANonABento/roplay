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
- every dialect, the one speech rule (`written_calls`, 2026-12-11): a call written into the text anywhere -- in
  backticks after the line ("Hi! `act(clip='wave')`"), on a line of its own, in a code block, Gemma's
  `call:name{...}` with its opening tag eaten -- runs as a call when it names an offered tool with valid args
  (the request's schemas: required, known, enum), and is never spoken either way; nor is a line that is only an
  offered tool's name ("...today!\\n\\nact"). While streaming, `spoken_part` holds back whatever may still
  become one of those. Prose with brackets ("I'll act fast (promise)") is untouched.

`auto` (the default) switches all of them on: it is the combined parser `decider.py` had before
dialects, plus the speech rule (tests/test_dialects.py: byte-identical decisions and spoken text to the
frozen old parser on every stored reply, except the listed replies where the old parser spoke code). Use a
model's own dialect (configs/models.yaml `dialect:`) once the corpus check passes on its replies.
Stdlib only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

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


# --- the speech rule: a call written into the text is run or dropped, never spoken ------------------------------------
# Gemma 4 writes calls into its line now and then: "Hi! `act(clip='wave')`" (the side talk, twin 12-10), three in a row
# ("do it yourself. `order(items='cereal')` `fetch(item='cereal')` `act(...)`", Thor bake-off), a ```json block```
# (Thor tools run), its own call with the opening tag eaten ("call:fetch{item:<|"|>fries<|"|>}", Thor rush run), or --
# streamed -- the tool's name alone on the last line ("...today!\n\nact": the name went out before the "(" arrived).
_FENCE = re.compile(r"```[^\n`]*\n?(.*?)(?:```|\Z)", re.S)  # a code block (or one cut off at the end)
_TICKED = re.compile(r"`([^`\n]+)`[ \t]*")  # a backticked span on one line (+ the gap after it)
_SHAPE = re.compile(r"\s*([a-z_]+)(?:\(([^()]*)\)|\s*\{([^{}]*)\})\s*\Z")  # name(k=v, ...) / name{k: v, ...}
_OWN_LINE = re.compile(r"(?m)^[ \t]*([a-z_]+)(?:\(([^()\n]*)\)|[ \t]*\{([^{}\n]*)\})[ \t]*(?:\n|\Z)")
_NAME_LINE = re.compile(r"(?m)^[ \t]*`?([a-z_]+)`?[ \t]*(?:\n|\Z)")  # a line that is only a word (an offered tool's?)
# Gemma's own call with its opening tag eaten (+ the made-up tool response after it, never speech)
_EATEN_CALL = re.compile(r"(?:^|(?<=\s))call:([\w.-]+)\s*\{(.*?)\}(?:\s*<tool_call\|>)?(?:\s*<\|tool_response>.*)?",
                         re.S)
_CUT_TICK = re.compile(r"`[a-z_]+(?:[({][^`\n]*)?\Z")  # a backticked call cut off at the end ("`act(clip='apo")
# an offered one-parameter tool, a colon and its value, anywhere in the line: "act:nod" / "act: shake_head" (robot
# 12-12: a persona's short replies ended "Four, obviously. act:nod" on every turn, no native call, and the voice said
# "Act. Nod.")
_COLON_CALL = re.compile(r"(?<![\w.])([a-z_]+):[ \t]*([A-Za-z0-9_-]+)")
# while streaming: the reply ends in what may still become one ("... act", "... act:", "... act: sha")
_COLON_TAIL = 64  # chars: longer than any tool name + ': ' + a value
_COLON_SO_FAR = re.compile(r"(?:(?<=\s)|^)([a-z_]+)(:[ \t]*[A-Za-z0-9_-]*)?\Z")  # a word of its own
_STUB_LINE = re.compile(r"(?m)^[ \t]*`[a-z_]*[ \t]*(?:\n|\Z)")  # a line that is a call's cut-off start ("`act")
# while streaming: the reply's last line so far is one lowercase word, maybe Gemma's "call:<name>" -- a call's name
# being written ("act" of "act(", "wash" of an unknown "wash(", "call:fetch"): held back until it is a word of the line
_LAST_WORD = re.compile(r"(?:^|\n)[ \t]*([a-z_]+)(:[\w.-]*)?\Z")
_EATEN_OPENING = re.compile(r"(?:^|(?<=\s))call:(?:[\w.-]|\Z)")  # Gemma's call, tag eaten, being written
_CALL_WORD_SO_FAR = re.compile(r"(?:^|(?<=\s))c(?:a(?:l(?:l)?)?)?\Z")  # "call" of "call:" so far
_INDENT = re.compile(r"\n[ \t]+\Z")  # a new line's indent so far (" thought" may follow: Gemma's word, dropped)
GEMMA_CALL_WORD = "call"


def offered(tools) -> Dict[str, Optional[dict]]:
    """The tools offered with a request, as {name: its parameters schema}: from the request's OpenAI-style schemas
    (the tool registry's: ToolBox.schemas), a mapping as is, or plain names (None: any args pass)."""
    if isinstance(tools, Mapping):
        return dict(tools)
    out: Dict[str, Optional[dict]] = {}
    for t in tools or ():
        if isinstance(t, str):
            out[t] = None
        elif isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            if isinstance(fn.get("name"), str):
                p = fn.get("parameters")
                out[fn["name"]] = p if isinstance(p, dict) else None
    return out


# (tool, parameter) pairs whose enum only lists the usual values: the tool itself resolves the words people use and
# refuses an unknown one out loud, so a call written into the text with another value is still a call (nav4 review:
# go_to's place -- "the drink shelf" (an alias), "the moon" -- was dropped silently, the robot said nothing, while the
# same call made natively reached NavTools). Registered by the tool's owner (roplay.social.nav_lane.wire).
_OPEN_ENUMS: set = set()


def open_enum(tool: str, param: str) -> None:
    """Let `tool`'s `param` take a value off its enum in a written call (the tool resolves it; see _OPEN_ENUMS)."""
    _OPEN_ENUMS.add((tool, param))


def valid_args(params: Optional[dict], args: Mapping[str, str], name: Optional[str] = None) -> bool:
    """Do `args` fit the tool's parameters schema: every required one given, no unknown one, an enum's value one of its
    values (unless tool `name` opened that enum: `open_enum`)? No schema: yes."""
    if not isinstance(params, dict):
        return True
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    if any(not str(args.get(k, "")).strip() for k in params.get("required") or ()):
        return False
    if props and any(k not in props for k in args):
        return False
    return all(not isinstance((props.get(k) or {}).get("enum"), list) or (name, k) in _OPEN_ENUMS
               or str(v) in map(str, props[k]["enum"]) for k, v in args.items())


def _args(arg_re, body: str) -> Dict[str, str]:
    return {k: next((v for v in (q, q2, x.strip()) if v), "") for k, q, q2, x in arg_re.findall(body or "")}


def _shape(span: str) -> Optional[Tuple[str, Dict[str, str]]]:
    """'act(clip="wave")' / "act{clip: 'wave'}" -> ("act", {"clip": "wave"}); None: not call-shaped."""
    m = _SHAPE.match(span)
    if not m:
        return None
    return m.group(1), (_args(_TEXT_ARG, m.group(2)) if m.group(2) is not None else _args(_BRACE_ARG, m.group(3)))


def _one_param(params: Optional[dict]) -> Optional[str]:
    """The tool's one parameter (its only property, or its only required one), else None."""
    if not isinstance(params, dict):
        return None
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    req = [k for k in params.get("required") or () if isinstance(k, str)]
    if len(props) == 1:
        return next(iter(props))
    return req[0] if len(req) == 1 else None


def _code_span(span: str) -> bool:
    """Is a backticked span code (a call)? A word in backticks stays ("use the `fetch` routine": a mention)."""
    return _shape(span) is not None


def written_calls(text: str, tools=()) -> Tuple[str, List[Tuple[str, Dict[str, str]]]]:
    """THE speech rule, for every reply on every path (main turns, side talk, sight turns; whole or streamed -- see
    `Dialect.spoken_part`): (the text to speak, the calls written into it). A call written into the text -- a code
    block, a backticked call anywhere, a call on a line of its own, Gemma's call with its opening tag eaten -- is one of
    the calls when it names one of the offered `tools` (`offered`) with valid args (`valid_args`); either way it leaves
    the speech, as does a line that is only an offered tool's name (backticked or not), and a backticked call cut off
    at the end. Nothing else is touched: the text comes back as is when there is nothing to take out."""
    tools = offered(tools)
    found: List[Tuple[str, Dict[str, str]]] = []

    def take(name: str, args: Dict[str, str]) -> str:
        if name in tools and valid_args(tools[name], args, name) and (name, args) not in found:
            found.append((name, args))
        return ""

    def fence(m) -> str:
        for line in m.group(1).splitlines():
            c = _shape(line.strip("` \t"))
            if c:
                take(*c)
        return ""

    def ticked(m) -> str:
        c = _shape(m.group(1))
        return take(*c) if c else m.group(0)

    def own_line(m) -> str:
        take(m.group(1), _args(_TEXT_ARG, m.group(2)) if m.group(2) is not None else _args(_BRACE_ARG, m.group(3)))
        return "\n" if m.group(0).endswith("\n") else ""

    out = _FENCE.sub(fence, text) if "```" in text else text
    out = _TICKED.sub(ticked, out) if "`" in out else out
    out = _EATEN_CALL.sub(lambda m: take(m.group(1), {k: q or b.strip() for k, q, b in _GEMMA_ARG.findall(m.group(2))}),
                          out)
    out = _OWN_LINE.sub(own_line, out)

    def colon(m) -> str:
        """"act:nod": an offered tool whose one parameter is a closed list (an enum), a colon and one of its values ->
        a call; written tight ("act:dance") it is code either way and leaves the speech. Prose stays: "your order:
        burger, fries" (an open parameter), "act: now" (a space and no such value)."""
        name, value = m.group(1), m.group(2)
        param = _one_param(tools.get(name)) if name in tools else None
        enum = ((tools[name].get("properties") or {}).get(param) or {}).get("enum") if param else None
        if not isinstance(enum, list):
            return m.group(0)
        if value in map(str, enum):
            take(name, {param: value})
            return ""
        return "" if not m.group(0)[len(name) + 1:].startswith((" ", "\t")) else m.group(0)

    out = _COLON_CALL.sub(colon, out) if ":" in out else out
    out = _NAME_LINE.sub(lambda m: ("\n" if m.group(0).endswith("\n") else "") if m.group(1) in tools else m.group(0),
                         out)
    out = _STUB_LINE.sub(lambda m: "\n" if m.group(0).endswith("\n") else "", out)
    m = _CUT_TICK.search(out)
    if m and out[out.rfind("\n", 0, m.start()) + 1:m.start()].count("`") % 2 == 0:  # (it opens: not a closing one)
        out = out[:m.start()]
    return (text if out == text else out.strip()), found


def _code_start(text: str, names, final: bool) -> int:
    """While streaming: where the first thing `written_calls` may take out of the speech starts (len: none) -- a code
    block, a backticked span still open or holding code, a line that is only an offered tool's name, Gemma's "call:",
    and (until `final`) a last line that may still become a call (one lowercase word so far: "ac" of "act(") or Gemma's
    thinking word (an indent so far). What is held back comes out with the next piece once it is plain words."""
    cut = len(text)
    i = text.find("```")
    if i >= 0:
        cut = i
    i = text.find("`")
    while 0 <= i < cut:
        j = text.find("`", i + 1)
        if j < 0 or "\n" in text[i:j] or _code_span(text[i + 1:j]):
            cut = i
            break
        i = text.find("`", j + 1)
    for m in _NAME_LINE.finditer(text, 0, cut):
        if m.group(0).endswith("\n") and m.group(1) in names:  # (a whole line: the last one is below)
            cut = max(0, m.start() - 1)  # from the line break before it, as a call's line is cut
            break
    m = _LAST_WORD.search(text)
    if m and m.start() < cut:  # a line that is one lowercase word so far: held until it is a word of the line
        word, colon = m.group(1), m.group(2)
        if (not final and colon is None) or (final and colon is None and word in names) \
                or (colon is not None and word == GEMMA_CALL_WORD):
            cut = m.start()
    for m in _COLON_CALL.finditer(text, 0, cut):  # "act:nod" anywhere in a line, if written_calls takes it out
        if m.group(1) in names and written_calls(m.group(0), names)[0] != m.group(0):
            cut = m.start()
            break
    tail0 = max(0, len(text) - _COLON_TAIL)  # (only the end can still become one: scan a short tail, not the reply)
    m = None if final else _COLON_SO_FAR.search(text, tail0)
    if m and m.start() < cut and any(n.startswith(m.group(1)) for n in names) and (m.group(2) is None
                                                                                  or m.group(1) in names):
        cut = m.start()  # "... a" / "... act" / "... act: sha" at the end: held until it is plain words or a call
    m = None if final else _INDENT.search(text)
    if m and m.start() < cut:
        cut = m.start()
    m = _EATEN_OPENING.search(text) or (None if final else _CALL_WORD_SO_FAR.search(text))
    if m and m.start() < cut:
        cut = m.start()
    return cut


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
            if (t or b) and name is not None and not every and not valid_args(offered(tool_names).get(name), args, name):
                name, args = None, {}  # a plain-text call with bad args (the speech rule): dropped, as it is not said
        text = _STUB.sub("", _BRACE_CALL.sub("", text)).strip()  # never speak call syntax, known tool or not
        args = {k: str(v) for k, v in (args or {}).items()}
        found = every or ([(name, args)] if name else [])
        text, written = written_calls(text, tool_names)  # the speech rule: whatever call syntax is left
        if not calls:  # (the model's structured calls stand as made: a call also written into the text only leaves it)
            found = found + [c for c in written if c not in found]
            if name is None and found:
                name, args = found[0]
        return Decision(say=text, tool=name, args=args, calls=found)

    def spoken_part(self, content: str, final: bool = False, tool_names: Iterable[str] = ()) -> str:
        """The part of a reply being streamed that is safe to speak so far: markup dropped, cut where
        a tool call written into the text starts (the speech rule's: `written_calls`, for the offered
        `tool_names`), and (until ``final``) a trailing "<..." that may still become one of this
        dialect's tags, or a last line that may still become a call, held back."""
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
        text = text[:_code_start(text, offered(tool_names), final)]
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


def settle(decision, tools=()):
    """A Decision made anywhere (a wrapped or scripted decider, a test's stand-in) under the speech rule: the calls
    written into its line (`written_calls`) taken out of it, and run when it has no call of its own. A decision parsed
    by a dialect comes back the same (its line has nothing left to take out)."""
    say, written = written_calls(decision.say or "", tools)
    if say == (decision.say or ""):
        return decision
    decision.say = say
    if not (decision.calls or decision.tool) and written:
        decision.tool, decision.args = written[0]
        decision.calls = list(written)
    return decision
