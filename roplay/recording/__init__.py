"""The synchronized session recorder (docs/research/session_recorder.md).

One recorder per live session, one clock (time.monotonic, with a wall-clock anchor): mic audio (raw + beamformed),
the robot's own voice as played (echo reference), STT partials/finals, every model request and reply complete
enough to replay, tool calls and receipts, the robot's state at 30 Hz, the head camera (+ depth) frames the session
reads anyway, operator actions (console PAUSE / RESUME / STOP / Go) and barge-in cuts, the log lines (gate and
rehearsal verdicts, pick receipts), plus outcome label slots. Written under $ROPLAY_RECORD_DIR (default
~/roplay_data/sessions/<id>/); nothing ever leaves the machine.

Off by default: $ROPLAY_RECORD=1 turns it on (until it is measured on the Thor). Off, nothing here is imported by the
session and nothing is wrapped. On, every hook is one deque append; a writer thread at nice 15 does the rest; any
failure in the recorder is logged once and the session goes on unrecorded.

    rec = record_session(table, "social", models=[...])   # run.py, beside processes.observe_session
    attach_voice(seg=seg, out=out, listener=listener)    # run.py, once per process (routes to the current session)
    watch_system(system, interrupt)                       # run.py, per session (polled by the writer)
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("roplay.voice")
ENV = "ROPLAY_RECORD"
ON = ("1", "on", "true", "yes")
DIR_ENV = "ROPLAY_RECORD_DIR"
DEFAULT_DIR = "~/roplay_data/sessions"
HZ_ENV = "ROPLAY_RECORD_HZ"  # robot state rate (default 30)
CAMS_ENV = "ROPLAY_RECORD_CAMS"  # twin only: cameras rendered on purpose ("head_color:10,left_wrist_color:5")
AUDIO_ENV = "ROPLAY_RECORD_AUDIO"  # "1" (default when recording): mic + TTS audio; "0": no audio files at all
RAW_ENV = "ROPLAY_RECORD_RAW_MIC"  # "1" (default): the 6-channel HAL capture too; "0": the beamformed mono only

_current = None
_lock = threading.Lock()


def enabled() -> bool:
    return os.environ.get(ENV, "0").strip().lower() in ON


def root() -> Path:
    return Path(os.environ.get(DIR_ENV) or DEFAULT_DIR).expanduser()


def current():
    """The live session's recorder, or None (off, between sessions, or broken)."""
    r = _current
    return r if r is not None and not r.closed and not r.broken else None


def _flag(env: str, default: str = "1") -> bool:
    return os.environ.get(env, default).strip().lower() in ON


def start(scenario: str = "", meta: Optional[Dict[str, Any]] = None, **kw):
    """A new recorder, made current (the previous one, if any, is closed). None when off or on failure."""
    global _current
    if not enabled():
        return None
    from roplay.recording import retention
    from roplay.recording.session import SessionRecorder

    try:
        with _lock:
            if _current is not None and not _current.closed:
                _current.close()
            _current = SessionRecorder(kw.pop("root", None) or root(), scenario, meta, **kw)
    except Exception:  # noqa: BLE001 -- the recorder never stops a session starting
        log.exception("[voice] record  not started")
        return None
    rec = _current
    threading.Thread(target=retention.prune_quietly, args=(rec.root, rec.id), daemon=True, name="rec-prune").start()
    return rec


def record_session(session, scenario: str, models: Optional[List[Any]] = None, persona: Any = None,
                   **kw) -> Optional[Any]:
    """The recorder for this live session (TableLive / SocialLive / RallyLive: duck-typed): its brain, tools, robot
    state, head frames; `session.close` also closes the recorder. None when off; any failure is logged and the
    session runs unrecorded."""
    if not enabled():
        return None
    from roplay.recording import taps

    brain = getattr(session, "brain", None)
    meta = {"models": models if models is not None else getattr(session, "models", None),
            "persona": _persona(persona, brain), "role": getattr(getattr(brain, "role", None), "role_id", None),
            "arm": "real" if getattr(session, "real", False) else "twin",
            "recorder": {"state_hz": float(os.environ.get(HZ_ENV, "30")), "audio": _flag(AUDIO_ENV),
                         "raw_mic": _flag(RAW_ENV), "cams": os.environ.get(CAMS_ENV, "")}}
    rec = start(scenario, meta, **kw)
    if rec is None:
        return None
    seen: List[str] = []

    def wrap(what: str, fn, *a) -> None:
        try:
            fn(*a)
            seen.append(what)
        except Exception:  # noqa: BLE001 -- that part simply isn't recorded
            log.exception("[voice] record  %s not tapped", what)

    if brain is not None:
        wrap("model requests", lambda: taps.tap_decider(brain.decider, rec))
        wrap("brain turns + tools", lambda: taps.tap_brain(brain, rec))
        sysp = getattr(brain, "system", None)
        if isinstance(sysp, str):
            rec.meta["system_prompt_chars"] = len(sysp)
    robot = getattr(session, "robot", None)
    lane = getattr(getattr(session, "sight", None), "lane", None)
    if robot is not None and hasattr(robot, "profile"):
        wrap("robot state", lambda: taps.StateSampler(rec, robot, hz=float(os.environ.get(HZ_ENV, "30"))))
        real = hasattr(robot, "g2") and hasattr(robot, "robot")
        if not real and hasattr(robot, "camera_frame"):
            wrap("twin cameras", lambda: taps.tap_camera_frame(
                robot, rec, skip=("head_color", "head_depth") if lane is not None else ()))
            spec = taps.parse_cams(os.environ.get(CAMS_ENV, ""))
            if spec:
                wrap("camera poll", lambda: taps.CameraPoller(rec, robot, spec))
    if lane is not None:
        wrap("head frames (sight lane)", lambda: taps.tap_lane(lane, rec))
    wrap("log lines", lambda: _log_tap())
    close = getattr(session, "close", None)
    if callable(close):
        def closed(*a, **k):
            out = None
            try:
                out = close(*a, **k)
                return out
            finally:
                try:
                    s = rec.close({"session_close": _small(out)})
                    log.info("[voice] record  OFF session %s: %.0f s, %.1f MB (%.2f MB/min), writer %.2f%% of a core, "
                             "%d model requests%s", rec.id, s.get("duration_s", 0), s.get("bytes", 0) / 1e6,
                             s.get("mb_per_min", 0), s.get("writer_cpu_pct_of_core", 0), s.get("llm_requests", 0),
                             f"; BROKEN {s['broken']}" if s.get("broken") else "")
                except Exception:  # noqa: BLE001
                    log.exception("[voice] record  close failed")
        session.close = closed
    session.recorder = rec
    rec.meta["tapped"] = seen
    rec._write_meta()
    log.info("[voice] record  ON session %s -> %s (%s; $%s=0 turns it off)", rec.id, rec.dir, ", ".join(seen), ENV)
    return rec


def _persona(persona, brain) -> Optional[Dict[str, Any]]:
    p = persona if persona is not None else getattr(brain, "persona", None)
    if p is None:
        return None
    if isinstance(p, str):
        return {"id": p}
    out = {"id": getattr(p, "persona_id", None) or getattr(p, "id", None) or getattr(p, "name", None)}
    for k in ("version", "name"):
        v = getattr(p, k, None)
        if isinstance(v, (str, int, float)):
            out[k] = v
    return out


def _small(out) -> Any:
    if isinstance(out, dict):
        return {k: v for k, v in out.items() if isinstance(v, (str, int, float, bool, type(None)))}
    return None


_LOG_TAP = None


def _log_tap() -> None:
    """One handler on "roplay" per process, routing to the current recorder."""
    global _LOG_TAP
    if _LOG_TAP is None:
        from roplay.recording.taps import LogTap

        _LOG_TAP = LogTap(current)
        logging.getLogger("roplay").addHandler(_LOG_TAP)


_VOICE = {"attached": False}


def attach_voice(seg=None, out=None, listener=None) -> List[str]:
    """The voice's audio and STT, tapped once per process; each sample goes to the current session's recorder
    (none between sessions: dropped). Off: nothing is wrapped."""
    if not enabled() or _VOICE["attached"]:
        return []
    from roplay.recording import taps

    _VOICE["attached"] = True
    got: List[str] = []
    audio = _flag(AUDIO_ENV)
    for what, ok, fn in (("mic", audio and seg is not None, lambda: _tap_seg(seg)),
                         ("speaker", audio and out is not None, lambda: taps.tap_speaker(out, current)),
                         ("stt", listener is not None, lambda: taps.tap_listener(listener, current))):
        if not ok:
            continue
        try:
            fn()
            got.append(what)
        except Exception:  # noqa: BLE001
            log.exception("[voice] record  %s not tapped", what)
    log.info("[voice] record  voice taps: %s", ", ".join(got) or "none")
    return got


def _tap_seg(seg) -> None:
    from roplay.recording import taps

    if _flag(RAW_ENV):
        taps.tap_segmenter(seg, current)
    else:  # the beamformed mono only (no 6-channel raw)
        feed = seg.feed
        taps.tap_segmenter(seg, current)
        seg.feed = feed


def watch_system(system=None, interrupt=None) -> None:
    """This session's operator state and barge-in cuts, read by the writer (nothing added on their paths)."""
    rec = current()
    if rec is None:
        return
    from roplay.recording import taps

    try:
        if system is not None:
            taps.poll_system(rec, system)
        if interrupt is not None:
            taps.poll_interrupt(rec, interrupt)
    except Exception:  # noqa: BLE001
        log.exception("[voice] record  system watch not attached")
