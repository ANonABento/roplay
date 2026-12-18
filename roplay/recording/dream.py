"""Brain turns -> a replay set for dreaming: every model request exactly as the brain sent it, with what it got back.

    export(session_dirs, out_jsonl)      # one line per model request
    replay_body(case)                    # the request body to send another model (same messages, tools, params)

A case:
    {"case": "<session>/<request id>", "session", "id", "t", "turn", "via": "stream" | "decide",
     "messages": [...],  "tools": [...],      exactly as sent: system prompt text, the state block in the user line,
                                              images re-inlined as the same data: URLs (byte-identical JSON)
     "params": {model, temperature, max_tokens, stop, extra, dialect, decider},
     "reply": {content, tool_calls, finish_reason, usage, complete, t_first, latency_s},   what our brain answered
     "context": {heard (the STT final of the turn), receipts (tool results in the turn), barge cuts and operator
                 actions within the turn},
     "labels": the session's labels (outcome, quality, mistakes, corrections),
     "models": the session's slot=model@version list, "persona": {...}}

The teacher replays `messages` + `tools` with its own params; scoring teacher vs ours on the same input is the
dreaming loop (docs/research/session_recorder.md). A request the brain cancelled (a prefetch whose line changed,
a barge-in) keeps `reply.complete = false`: the scorer should skip or down-weight it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from roplay.recording.reader import SessionReader


def cases(session_dir) -> List[Dict[str, Any]]:
    s = SessionReader(session_dir)
    sid = s.meta.get("id") or Path(session_dir).name
    turns: Dict[Any, Dict[str, Any]] = {}
    for e in s.events("brain.turn"):
        d = turns.setdefault(e.get("turn"), {})
        d[e.get("phase")] = e
    results = s.events("tool.result")
    cuts = s.events("barge.cut") + s.events("operator.system")
    finals = s.events("stt.final")
    out = []
    for r in s.requests():
        rep = r.get("reply") or {}
        span = turns.get(r.get("turn"), {})
        t0 = span.get("start", {}).get("t", r["t"])
        t1 = span.get("end", {}).get("t", r["t"])
        heard = next((f.get("text") for f in reversed(finals) if f["t"] <= t0 + 1e-6), None)
        ctx = {"turn_text": span.get("start", {}).get("text"), "heard": heard,
               "receipts": [{k: x.get(k) for k in ("t", "tool", "status", "say")} for x in results if t0 <= x["t"] <= t1],
               "interruptions": [{k: x.get(k) for k in ("t", "k", "mode", "why", "source", "text")}
                                 for x in cuts if t0 <= x["t"] <= t1]}
        reply = {k: rep.get(k) for k in ("content", "tool_calls", "finish_reason", "usage", "complete", "t_first",
                                         "calls", "tool", "args")} if rep else None
        if rep:
            reply["latency_s"] = round(rep["t"] - r["t"], 4)
        out.append({"case": f"{sid}/{r['id']}", "session": sid, "id": r["id"], "t": r["t"], "turn": r.get("turn"),
                    "via": r.get("via"), "messages": r["messages"], "tools": r["tools"], "params": r.get("params"),
                    "reply": reply, "context": ctx, "labels": s.labels, "models": s.meta.get("models"),
                    "persona": s.meta.get("persona")})
    return out


def export(session_dirs: Iterable, out_jsonl, complete_only: bool = False) -> Dict[str, Any]:
    out = Path(out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    with open(out, "w", encoding="utf-8") as f:
        for d in session_dirs:
            for c in cases(d):
                if complete_only and not (c["reply"] or {}).get("complete"):
                    skipped += 1
                    continue
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                n += 1
    return {"out": str(out), "cases": n, "skipped_incomplete": skipped}


def replay_body(case: Dict[str, Any], model: str = "", **over: Any) -> Dict[str, Any]:
    """The OpenAI-style body to send a teacher the same input (OpenAIDecider's body, stream off)."""
    p = dict(case.get("params") or {})
    body = {"model": model or p.get("model"), "messages": case["messages"], "tools": case["tools"],
            "tool_choice": "auto", "temperature": p.get("temperature"), "max_tokens": p.get("max_tokens"),
            "stream": False, **({"stop": p["stop"]} if p.get("stop") else {}), **(p.get("extra") or {}), **over}
    return {k: v for k, v in body.items() if v is not None}
