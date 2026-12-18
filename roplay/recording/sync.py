"""Inspect a recorded session: does everything line up on the one clock, and what followed what.

    report(session_dir) -> {"streams": {...}, "chains": [...], "summary": {...}}
    lines(report)       -> the human-readable version (scripts/record/session.py inspect <id>)

Per stream: how much, at what real rate, how regular (audio: the sample clock's fitted rate vs nominal, drift in ppm,
chunk jitter; state: sample interval p50 / p99 and gaps; video: frame interval). Per brain turn (and per heard
utterance): the chain on the one clock -- words end -> model request -> first token -> tool call -> first joint
move / first TTS audio -- so a voice reply and the gesture it triggered can be compared directly (e.g. "TTS onset
0.42 s after the wave's first joint move").
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from roplay.recording.reader import CONTINUOUS, SessionReader


def _q(x, p) -> Optional[float]:
    return float(np.percentile(x, p)) if len(x) else None


def _first_after(xs: List[float], t: float, within: float = 30.0) -> Optional[float]:
    for x in xs:
        if t - 1e-6 <= x <= t + within:
            return x
    return None


def report(session_dir, move_thresh: float = 0.005, tts_thresh: float = 0.02) -> Dict[str, Any]:
    s = SessionReader(session_dir)
    streams: Dict[str, Any] = {}
    for name in s.audio_streams():
        pcm, rate = s.audio(name)
        idx = s.audio_index(name)
        d = {"seconds": round(len(pcm) / float(rate), 3), "rate": rate, "channels": int(pcm.shape[1]) if pcm.ndim == 2 else 1,
             "chunks": int(len(idx))}
        if name in CONTINUOUS and len(idx) > 1:
            f = s.clock_fit(name)
            d.update(rate_eff=round(f["rate_eff"], 2), drift_ppm=round(1e6 * (f["rate_eff"] / rate - 1), 1),
                     jitter_ms_p50=round(f["jitter_ms_p50"], 2), jitter_ms_p99=round(f["jitter_ms_p99"], 2))
        streams[f"audio/{name}"] = d
    t, rows, cols = s.state()
    if len(t) > 1:
        dt = np.diff(t)
        streams["robot/state"] = {"rows": int(len(t)), "hz": round((len(t) - 1) / float(t[-1] - t[0]), 2),
                                  "interval_ms_p50": round(1e3 * _q(dt, 50), 2), "interval_ms_p99": round(1e3 * _q(dt, 99), 2),
                                  "gaps_over_3x": int(np.sum(dt > 3 * np.median(dt))), "columns": len(cols)}
    for cam in s.cameras():
        ft = s.frame_times(cam)
        info = s.camera_info(cam)
        d = {"frames": int(len(ft)), "kind": info.get("kind"), "encoder": info.get("encoder"),
             "cpu_encode": info.get("cpu_encode")}
        if len(ft) > 1:
            dt = np.diff(ft)
            d.update(fps=round((len(ft) - 1) / float(ft[-1] - ft[0]), 2), interval_ms_p50=round(1e3 * _q(dt, 50), 1),
                     interval_ms_p99=round(1e3 * _q(dt, 99), 1))
        streams[f"video/{cam}"] = d
    tts = s.onsets("tts", tts_thresh) if "tts" in s.audio_streams() else []
    calls = s.events("tool.call")
    reqs = {e["id"]: e for e in s.events("llm.request")}
    reps = {e["id"]: e for e in s.events("llm.reply")}
    chains: List[Dict[str, Any]] = []
    for e in s.events("brain.turn"):
        if e.get("phase") != "start":
            continue
        t0 = e["t"]
        end = next((x["t"] for x in s.events("brain.turn") if x.get("turn") == e.get("turn") and x.get("phase") == "end"),
                   None)
        first_req = next((r for r in reqs.values() if r.get("turn") == e.get("turn")), None)
        rep = reps.get(first_req["id"]) if first_req else None
        call = next((c for c in calls if c.get("turn") == e.get("turn")), None)
        move = s.first_move(call["t"], move_thresh) if len(t) and call else None  # (a turn with no tool moves nothing)
        onset = _first_after(tts, t0)
        c = {"turn": e.get("turn"), "text": e.get("text"), "t_turn": round(t0, 4),
             "request_after_s": _r(first_req["t"] - t0) if first_req else None,
             "first_token_after_s": _r(rep["t_first"] - t0) if rep and rep.get("t_first") is not None else None,
             "tool": call.get("tool") if call else None, "tool_args": call.get("args") if call else None,
             "tool_after_s": _r(call["t"] - t0) if call else None,
             "first_move_after_s": _r(move - t0) if move is not None else None,
             "tool_to_first_move_s": _r(move - call["t"]) if move is not None and call else None,
             "tts_onset_after_s": _r(onset - t0) if onset is not None else None,
             "tts_minus_move_s": _r(onset - move) if onset is not None and move is not None else None,
             "turn_s": _r(end - t0) if end is not None else None}
        chains.append(c)
    heard = []
    for f in s.events("stt.final"):
        te = f.get("t_end", f["t"])
        onset = _first_after(tts, te)
        move = s.first_move(te, move_thresh) if len(t) else None
        heard.append({"text": f.get("text"), "backend": f.get("backend"), "t_end": _r(te),
                      "words_to_first_audio_s": _r(onset - te) if onset is not None else None,
                      "words_to_first_move_s": _r(move - te) if move is not None else None})
    summ = s.meta.get("summary") or {}
    return {"session": s.meta.get("id"), "duration_s": summ.get("duration_s"), "streams": streams, "chains": chains,
            "heard": heard, "cost": {k: summ.get(k) for k in ("bytes", "mb_per_min", "writer_cpu_pct_of_core",
                                                                "max_queued_mb", "dropped", "hook_errors", "broken")},
            "sampler": summ.get("sampler"), "events": len(s.events()), "models": s.meta.get("models")}


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(float(x), 4)


def lines(rep: Dict[str, Any]) -> List[str]:
    out = [f"session {rep['session']}: {rep.get('duration_s')} s, {rep['events']} sidecar lines"]
    for k, d in rep["streams"].items():
        out.append(f"  {k:22s} " + ", ".join(f"{a}={b}" for a, b in d.items()))
    for c in rep["chains"]:
        out.append(f"  turn {c['turn']} {c['text']!r}: request +{c['request_after_s']} s, first token "
                   f"+{c['first_token_after_s']} s, tool {c['tool']} +{c['tool_after_s']} s, first move "
                   f"+{c['first_move_after_s']} s (tool->move {c['tool_to_first_move_s']} s), TTS onset "
                   f"+{c['tts_onset_after_s']} s (TTS - move {c['tts_minus_move_s']} s)")
    for h in rep["heard"]:
        out.append(f"  heard {h['text']!r} ({h['backend']}): words->first audio {h['words_to_first_audio_s']} s, "
                   f"words->first move {h['words_to_first_move_s']} s")
    out.append(f"  cost: {rep['cost']}; sampler: {rep.get('sampler')}")
    return out
