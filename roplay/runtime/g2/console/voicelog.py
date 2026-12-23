"""Turn the voice loop's log lines into console events (pure functions, no I/O).

The voice loop already writes one line per stage (`[voice] stt  184 ms ... text='Up.'`), so the
console reads the log instead of the voice loop publishing anything: it costs the voice loop
nothing and works on a loop that is already running.
"""

from __future__ import annotations

import ast
import json
import re
import time
from typing import Any, Dict, Optional

_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),(\d{3}) (.*)$")
_KV = re.compile(r"(\w+)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|\S+)")
_STR = r"('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")"
_ERR = re.compile(r"Traceback|\b(error|exception|failed)\b", re.I)
_WARN = re.compile(r"warn|disconnected|nothing from|not saved|not cached|timeout|timed out|no answer|"
                   r"taken by another|fell back|fallback", re.I)


def _lit(s: str) -> Any:
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def kv(s: str) -> Dict[str, Any]:
    """`backend='nemotron' audio_s=0.64 text='Up.'` -> {'backend': 'nemotron', 'audio_s': 0.64, ...}"""
    return {k: _lit(v) for k, v in _KV.findall(s)}


def _ms(rest: str) -> Optional[float]:
    m = re.match(r"\s*(-?\d+) ms", rest)
    return float(m.group(1)) if m else None


def event(src: str, msg: str) -> Optional[Dict[str, Any]]:
    """One `[voice] <stage> ...` message -> an event dict for the conversation, or None."""
    m = re.match(r"\[voice\] (\w+)\s*(.*)$", msg)
    if not m:
        return None
    stage, rest = m.group(1), m.group(2)
    if stage == "speech" and (t := re.match(r"turn (\d+) started", rest)):
        return {"k": "speech", "turn": int(t.group(1))}
    if stage == "partial":
        return {"k": "partial", "text": _lit(rest.strip())}
    if stage == "endturn" and src == "board" and rest.endswith("-> end"):
        return {"k": "endturn"}
    if stage == "stt":
        d = kv(rest)
        return {"k": "heard", "text": str(d.get("text", "")), "ms": _ms(rest), "backend": d.get("backend"),
                "lag_s": d.get("lag_s")}
    if stage == "recheck" and (r := re.match(_STR + r" -> " + _STR + r"\s*(.*)$", rest)):
        return {"k": "recheck", "from": _lit(r.group(1)), "to": _lit(r.group(2)), "kept": "ignored" in r.group(3),
                "why": r.group(3).strip()}
    if stage == "skip":
        return {"k": "skip", "why": rest.strip()}
    if stage == "speaker" and (g := re.match(r"gap\s+(\d+) ms", rest)):
        return {"k": "gap", "ms": int(g.group(1))}
    if stage == "replywav" and (w := re.match(r"(reply_[\d_]+\.wav) ([\d.]+) s", rest)):
        return {"k": "replywav", "name": w.group(1), "s": float(w.group(2))}
    if stage == "llm1st":
        return {"k": "llm1st", "ms": _ms(rest)}
    if stage == "tts1st":  # the first audio chunk of a reply synthesised (loop.speak / the streamed reply)
        return {"k": "tts1st", "ms": _ms(rest), "audio_s": kv(rest).get("seconds")}
    if stage == "level":  # the mic's short-window level, a few times a second (segment.py LEVEL_HZ)
        d = kv(rest)
        return {"k": "level", "rms": d.get("mic_rms"), "p": d.get("speech_p")}
    if stage == "respond":
        return {"k": "reply", "text": str(kv(rest).get("reply", "")), "ms": _ms(rest)}
    if stage == "greet" and (g := re.match(_STR + r"(?: \(source=(\w+)\))?\s*$", rest)):
        # the opening line and where it came from: llm / cache / scenario / persona (roplay.voice.greeting)
        return {"k": "greet", "text": str(_lit(g.group(1))), "source": g.group(2) or ""}
    if stage == "turn" and (t := re.match(r"end-of-speech -> first reply audio ([\d.]+) s", rest)):
        return {"k": "speaking", "first_s": float(t.group(1))}
    if stage == "turn" and (t := re.match(r"end-of-speech -> reply finished ([\d.]+) s", rest)):
        return {"k": "done", "s": float(t.group(1))}
    if stage == "barge":
        c = re.match(r"cut after ([\d.]+) s of speech; customer heard " + _STR + r" \(of " + _STR + r"\)", rest)
        if c:
            return {"k": "cut", "after_s": float(c.group(1)), "heard": _lit(c.group(2)), "of": _lit(c.group(3))}
        return {"k": "barge", "msg": rest.strip()}
    if stage == "tool":  # the tool brain's tools, from start to end (roplay.voice.brain_link): the arm at work
        if (t := re.match(r"(.+?) started(?:; said " + _STR + r")?\s*$", rest)):
            return {"k": "tool", "what": t.group(1), "state": "start", "said": _lit(t.group(2)) if t.group(2) else ""}
        if (t := re.match(r"(.+?) still running \((\d+) s\): saying " + _STR + r"\s*$", rest)):
            return {"k": "tool", "what": t.group(1), "state": "progress", "s": float(t.group(2)), "line": _lit(t.group(3))}
        if (t := re.match(r"(\w+\(.*?\)) refused: (.*)$", rest)):  # never started: the staff had paused it (brain_link)
            return {"k": "tool", "what": t.group(1), "state": "refused", "say": t.group(2).strip()}
        # the end: "<what> <status> in X s", and after a failure / stop the tool's own words (brain_link:
        # "fetch(item=can) failed in 74.2 s: Missed can at lift: it slipped out.")
        if (t := re.match(r"(.+?) (\w+) in ([\d.]+) s(?:: (.*))?\s*$", rest)):
            out = {"k": "tool", "what": t.group(1), "state": "end", "status": t.group(2), "s": float(t.group(3))}
            if t.group(4):
                out["say"] = t.group(4).strip()
            return out
    if stage == "lag":
        return {"k": "lag", "msg": rest.strip()}
    if stage == "skillset" and rest.lstrip().startswith("{"):  # offered / refused (roplay.social.session_live, M6b)
        try:
            d = json.loads(rest)
        except ValueError:
            return None
        return {"k": "skillset", **d} if isinstance(d, dict) else None
    if stage == "sight" and rest.lstrip().startswith("{"):  # a glance / a skipped one / a note (roplay.orchestrator.sight)
        try:
            d = json.loads(rest)
        except ValueError:
            return None
        if isinstance(d, dict):
            d["sight"] = d.pop("kind", "")
            return {"k": "sight", **d}
    if stage == "brain":
        h = re.match(r"heard " + _STR + r" -> calls (\[.*?\])(?: \(prefetch hit, started (\d+) ms early\))?\s*$", rest)
        if h:  # the tool brain's turn: what it did (roplay.voice.brain_link)
            calls = _lit(h.group(2))
            return {"k": "calls", "heard": _lit(h.group(1)), "calls": calls if isinstance(calls, list) else [],
                    "early_ms": int(h.group(3)) if h.group(3) else None}
        if rest.startswith("prefetch on "):
            return {"k": "prefetch", "text": _lit(rest[len("prefetch on "):].strip())}
        d = kv(rest)
        if "persona" not in d and "role" not in d:
            return {"k": "brain", "msg": rest.strip()}
        return {"k": "persona", "persona": d.get("persona"), "role": d.get("role"), "scenario": d.get("scenario"),
                "brain": "tools" if rest.startswith("tools") else "llm"}
    if stage == "vocab" and (n := re.search(r"\((\d+) words\)", rest)):
        return {"k": "vocab", "n": int(n.group(1))}
    if stage == "mic" and "speech_p_max" in rest:
        d = kv(rest)
        return {"k": "mic", "rms": d.get("mic_rms_max"), "p": d.get("speech_p_max")}
    if stage == "ready":
        return {"k": "ready"}
    if stage == "step" and (t := re.match(r"(\w+) (ok|fail): ?(.*)$", rest)):  # a start-up step (run.py step())
        return {"k": "step", "id": t.group(1), "ok": t.group(2) == "ok", "detail": t.group(3).strip()}
    if stage == "system":  # the voice following the motion gate (roplay.voice.system_state)
        if (t := re.match(r"(PAUSE|RESUME|STOP|MUTED|GO) \((.*)\)", rest)):
            mode = {"PAUSE": "pause", "RESUME": "run", "STOP": "stop", "MUTED": "muted", "GO": "run"}[t.group(1)]
            return {"k": "system", "mode": mode, "why": t.group(2)}
        if rest.startswith("session over"):
            return {"k": "system", "mode": "over", "why": rest[len("session over"):].strip(" ()")}
    if stage == "eyes" and rest.startswith("stages "):  # a look's per-stage times (eyes_look.log_stages)
        d = kv(rest[len("stages "):])  # (the look's stamp read as text: 20261205_171028 is an int to Python)
        times = {k: float(v) for k, v in d.items() if k != "look" and isinstance(v, (int, float))}
        look = re.search(r"\blook=(\S+)", rest)
        return {"k": "look_times", "times": times, "look": look.group(1) if look else None}
    if stage == "arm" and (t := re.match(r"rehearsal (\S+) (PASS|FAIL) (.*)$", rest)):  # rehearsed._timing_line
        d = kv(t.group(3))
        return {"k": "rehearse_times", "item": t.group(1), "ok": t.group(2) == "PASS",
                **{k: float(d[k]) for k in ("plan", "rehearse", "total") if isinstance(d.get(k), (int, float))},
                "tries": int(d.get("tries") or 1) if isinstance(d.get("tries"), (int, float)) else 1}
    if stage == "front":
        if (f := re.match(r"cpu ([\d.]+)% of one core, link (\w+)", rest)):
            return {"k": "front", "cpu": float(f.group(1)), "link": f.group(2)}
        if "disconnected" in rest or "nothing from" in rest:
            return {"k": "front", "link": "down"}
        if "connected from" in rest:
            return {"k": "front", "link": "up"}
    return None


def parse(line: str) -> Optional[Dict[str, Any]]:
    """A log line -> {"at": epoch s, "ts": "HH:MM:SS.mmm", "src", "lvl", "msg", "ev"}; None for a blank line.
    A line without a timestamp (a traceback's body) keeps at=None and is shown as-is."""
    line = line.rstrip("\n")
    if not line.strip():
        return None
    m = _LINE.match(line)
    at, ts, msg = None, "", line
    if m:
        at = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) + int(m.group(2)) / 1e3
        ts, msg = f"{m.group(1)[11:]}.{m.group(2)}", m.group(3)
    src = "voice"
    if msg.startswith("[board] "):
        src, msg = "board", msg[8:]
    elif not msg.startswith("[voice]"):
        src = "other"
    stage = re.match(r"\[voice\] (\w+)", msg)
    if stage and stage.group(1) in ("stt", "tts", "tts1st", "llm1st", "respond", "partial", "skip", "recheck",
                                                "tool", "sight"):
        lvl = "info"  # these carry the customer's words, which may say anything ("error", "failed")
        if stage.group(1) == "tool" and (re.search(r" (failed|refused|error|stopped) in [\d.]+ s(?:: |$)", msg)
                                         or re.match(r"\[voice\] tool\s+\S+.*? refused: ", msg)):
            lvl = "warn"  # a pick that failed is the job's news, not a software error
    elif stage and stage.group(1) == "greet" and re.match(r"\[voice\] greet\s+['\"]", msg):
        lvl = "info"  # the robot's own words, which may say anything
    elif stage and stage.group(1) == "step":
        lvl = "error" if re.match(r"\[voice\] step\s+\w+ fail", msg) else "info"
    else:
        lvl = "error" if _ERR.search(msg) else "warn" if _WARN.search(msg) else "info"
    return {"at": at, "ts": ts, "src": src, "lvl": lvl, "msg": msg, "ev": event(src, msg)}
