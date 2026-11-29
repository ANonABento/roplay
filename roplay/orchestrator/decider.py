"""The decider: one LLM call per step returns what to say and at most one tool call.

`OpenAIDecider` talks to any local OpenAI-style chat server with function calling (llama.cpp
server on the Thor, Ollama on the Mac); stdlib only. `ScriptedDecider` replays fixed decisions
for tests and for the twin's scripted runs.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Union


@dataclass
class Decision:
    say: str = ""
    tool: Optional[str] = None
    args: Dict[str, str] = field(default_factory=dict)
    latency_s: float = 0.0
    raw: dict = field(default_factory=dict)


class Decider(Protocol):
    def decide(self, messages: List[dict], tools: List[dict]) -> Decision: ...


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_message(msg: dict) -> Decision:
    """An OpenAI-style assistant message -> Decision. Takes the first tool call; also accepts a
    tool call written into the text as <tool_call>{...}</tool_call> (Qwen's own format, when the
    server doesn't convert it)."""
    text = (msg.get("content") or "").strip()
    calls = msg.get("tool_calls") or []
    name, args = None, {}
    if calls:
        fn = calls[0].get("function", {})
        name = fn.get("name")
        a = fn.get("arguments") or {}
        args = json.loads(a) if isinstance(a, str) and a.strip() else (a if isinstance(a, dict) else {})
    else:
        m = _TOOL_TAG.search(text)
        if m:
            try:
                d = json.loads(m.group(1))
                name, args = d.get("name"), d.get("arguments") or {}
            except ValueError:
                pass
            text = _TOOL_TAG.sub("", text).strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return Decision(say=text, tool=name, args={k: str(v) for k, v in (args or {}).items()})


class OpenAIDecider:
    def __init__(self, url: str = "http://127.0.0.1:11434/v1/chat/completions", model: str = "qwen3.5:4b",
                 temperature: float = 0.2, max_tokens: int = 200, timeout: float = 60.0, extra: Optional[dict] = None):
        self.url, self.model = url, model
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.extra = dict(extra or {})

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        body = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto",
                "temperature": self.temperature, "max_tokens": self.max_tokens, "stream": False,
                "cache_prompt": True, **self.extra}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        d = parse_message(out["choices"][0]["message"])
        d.latency_s = time.time() - t0
        d.raw = out.get("usage", {})
        return d


class ScriptedDecider:
    """Fixed decisions in order (tests, scripted twin runs); or a function of the messages."""

    def __init__(self, script: Union[Sequence[Decision], Callable[[List[dict]], Decision]]):
        self.script = script
        self.i = 0

    def decide(self, messages: List[dict], tools: List[dict]) -> Decision:
        if callable(self.script):
            return self.script(messages)
        if self.i >= len(self.script):
            return Decision()
        d = self.script[self.i]
        self.i += 1
        return d
