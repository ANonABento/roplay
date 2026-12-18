"""SessionRecorder: one session's synchronized record, on one clock (docs/research/session_recorder.md).

Hooks (called from the session's own threads: the mic callback, the speaker worker, the brain's turn, the sampler)
only append one tuple to a deque: no lock, no I/O, no serialisation, no copy of audio or pixels. A writer thread
("recorder", nice 15 on Linux) drains the deque every `period_s` and does all the work (JSON, files, the encoder
pipe). A hook never raises: any error inside one is counted and dropped. If the writer fails (disk full, a bug), the
recorder marks itself broken, logs once, and every hook becomes a no-op: the session goes on unrecorded.

The clock: `time.monotonic()` (the session's anchor `mono0`, with the wall clock `wall0` read at the same moment).
Every time in the files is seconds since `mono0`. A source that stamps with the wall clock (the speaker's play
time, an utterance's begin) is moved onto the monotonic clock at the moment it is handed over
(`mono = now_mono - (now_wall - t_wall)`), so a wall-clock step during the session does not shift what was before.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence

import numpy as np

from roplay.recording import streams as S

log = logging.getLogger("roplay.voice")
MAX_QUEUE = 50_000  # items waiting for the writer; above it new items are dropped (counted): memory stays bounded
MAX_FRAMES_QUEUED = 90  # camera frames waiting for the writer (~6 s at 15 Hz); above it frames are dropped
LABELS_TEMPLATE = {"success": None, "quality": None, "mistakes": [], "corrections": [], "notes": "",
                   "labelled_by": None, "labelled_at": None}
DATA_URL = "data:image/"


def _sha(b: bytes) -> str:
    return hashlib.sha1(b).hexdigest()[:16]


def new_id(root: Path, scenario: str, wall: float) -> str:
    base = time.strftime("%Y%m%d_%H%M%S", time.localtime(wall)) + (f"_{scenario}" if scenario else "")
    sid, k = base, 1
    while (Path(root) / sid).exists():
        k += 1
        sid = f"{base}_{k}"
    return sid


class SessionRecorder:
    def __init__(self, root: Path, scenario: str = "", meta: Optional[Dict[str, Any]] = None,
                 period_s: float = 0.2, writer: bool = True, nice: Optional[int] = 15,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time,
                 encoder: Optional[str] = None, depth_decim: int = 2):
        self.clock, self.wall = clock, wall
        self.mono0, self.wall0 = clock(), wall()
        self.root = Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.id = new_id(self.root, scenario, self.wall0)
        self.dir = self.root / self.id
        self.dir.mkdir(parents=True)
        self.scenario, self.period_s, self.nice = scenario, period_s, nice
        self.encoder_force, self.depth_decim = encoder, depth_decim
        self.meta: Dict[str, Any] = {
            "format": "roplay_session/1", "id": self.id, "scenario": scenario, "host": socket.gethostname(),
            "clock": {"kind": "monotonic", "mono0": self.mono0, "wall0": self.wall0,
                      "wall0_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(self.wall0))},
            "times": "seconds since clock.mono0 (time.monotonic) in every file",
            **(meta or {})}
        self._q: Deque[tuple] = deque()
        self._frames_queued = 0
        self.dropped: Dict[str, int] = {}
        self.hook_errors = 0
        self.broken = ""
        self.closed = False
        self._ids = iter(range(1, 1 << 62))
        self.turn: Optional[int] = None  # the brain turn running now (set by the brain hook), for llm requests
        self._audio: Dict[str, S.AudioStream] = {}
        self._video: Dict[str, Any] = {}
        self._state: Optional[S.StateStream] = None
        self._events = S.JsonLines(self.dir / "events.jsonl")
        self._blobs: set = set()
        self._encoder: Optional[str] = None
        self.stats: Dict[str, Any] = {"writer_cpu_s": 0.0, "max_queue": 0, "max_queued_bytes": 0, "drains": 0,
                                      "events": 0, "llm_requests": 0}
        self._pollers: List[Callable[[], None]] = []  # writer-side reads (system state, barge cuts): attribute reads
        self._closers: List[Callable[[], Optional[Dict[str, Any]]]] = []  # sampler threads etc., stopped at close
        (self.dir / "labels.json").write_text(json.dumps(LABELS_TEMPLATE, indent=1))
        self._write_meta()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if writer:
            self._thread = threading.Thread(target=self._run, daemon=True, name="recorder")
            self._thread.start()

    # ---- the clock -----------------------------------------------------------------------------------------------
    def now(self) -> float:
        """Session time now (s since mono0)."""
        return self.clock() - self.mono0

    def from_wall(self, t_wall: float) -> float:
        """A wall-clock stamp -> session time (read at the hand-over: a later wall-clock step doesn't move it)."""
        return (self.clock() - (self.wall() - float(t_wall))) - self.mono0

    # ---- hooks: one deque append each, never raise ---------------------------------------------------------------
    def _put(self, item: tuple, what: str) -> None:
        if self.broken or self.closed:
            return
        if len(self._q) >= MAX_QUEUE:
            self.dropped[what] = self.dropped.get(what, 0) + 1
            return
        self._q.append(item)

    def event(self, kind: str, t: Optional[float] = None, **fields: Any) -> None:
        try:
            self._put(("e", self.now() if t is None else t, kind, fields), "event")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1

    def audio(self, stream: str, t: float, rate: int, channels: int, pcm: bytes, note: str = "") -> None:
        """`pcm`: int16 little-endian, interleaved; `t`: session time of its first sample (as best known)."""
        try:
            self._put(("a", stream, t, rate, channels, pcm, note), "audio")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1

    def frame(self, cam: str, t: float, img: np.ndarray, depth: bool = False) -> None:
        try:
            if self._frames_queued >= MAX_FRAMES_QUEUED:
                self.dropped["frame"] = self.dropped.get("frame", 0) + 1
                return
            self._frames_queued += 1
            self._put(("d" if depth else "f", cam, t, img), "frame")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1

    def state_columns(self, columns: Sequence[str], meta: Optional[Dict[str, Any]] = None) -> None:
        self._put(("cols", list(columns), dict(meta or {})), "state")

    def state(self, t: float, row: np.ndarray) -> None:
        try:
            self._put(("s", t, row), "state")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1

    def llm_request(self, via: str, messages: List[dict], tools: Any, params: Dict[str, Any]) -> int:
        """A model request as sent (the messages shallow-copied by the caller's hook); returns its id."""
        rid = next(self._ids)
        try:
            self._put(("req", rid, self.now(), via, messages, tools, params, self.turn), "llm")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1
        return rid

    def llm_reply(self, rid: int, t_first: Optional[float], body: Dict[str, Any]) -> None:
        try:
            self._put(("rep", rid, t_first, self.now(), body), "llm")
        except Exception:  # noqa: BLE001
            self.hook_errors += 1

    def poll(self, fn: Callable[[], None]) -> None:
        """A read the writer thread does every drain (attribute reads of the session's objects only)."""
        self._pollers.append(fn)

    def on_close(self, fn: Callable[[], Optional[Dict[str, Any]]]) -> None:
        self._closers.append(fn)

    # ---- the writer ----------------------------------------------------------------------------------------------
    def _run(self) -> None:
        if self.nice is not None and sys.platform.startswith("linux"):
            try:  # this thread's own nice (Linux: a thread is a task): the conversation and the arm come first
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), int(self.nice))
            except (AttributeError, OSError):
                pass
        while not self._stop.wait(self.period_s):
            self.drain()

    def drain(self) -> int:
        """Write everything queued (the writer thread; tests call it directly with writer=False)."""
        if self.broken:
            self._q.clear()
            return 0
        c0 = time.thread_time()
        n = 0
        try:
            for fn in list(self._pollers):
                try:
                    fn()
                except Exception:  # noqa: BLE001 -- a poll is a record, never a reason to stop
                    self.hook_errors += 1
            self.stats["max_queue"] = max(self.stats["max_queue"], len(self._q))
            qb = sum(getattr(x[5], "nbytes", None) or len(x[5]) for x in list(self._q) if x[0] == "a") + sum(
                getattr(x[3], "nbytes", 0) for x in list(self._q) if x[0] in ("f", "d"))
            self.stats["max_queued_bytes"] = max(self.stats["max_queued_bytes"], qb)
            while self._q:
                item = self._q.popleft()
                self._write(item)
                n += 1
            self._events.flush()
        except Exception as e:  # noqa: BLE001 -- the recorder stops; the session does not
            self.broken = f"{type(e).__name__}: {e}"
            log.exception("[voice] record  writer failed: recording stops, the session goes on")
            self._q.clear()
        self.stats["writer_cpu_s"] += time.thread_time() - c0
        self.stats["drains"] += 1
        return n

    def _write(self, item: tuple) -> None:
        tag = item[0]
        if tag == "e":
            _, t, kind, fields = item
            if kind == "log":
                from roplay.recording.taps import format_log

                fields = format_log(dict(fields))
                if fields is None:
                    return
            self._events.write({"t": round(t, 6), "k": kind, **fields})
            self.stats["events"] += 1
        elif tag == "a":
            _, stream, t, rate, ch, pcm, note = item
            st = self._audio.get(stream)
            if st is None:
                st = self._audio[stream] = S.AudioStream(self.dir / "audio" / f"{stream}.wav", rate, ch, note)
            st.write(t, rate, ch, pcm)
        elif tag in ("f", "d"):
            _, cam, t, img = item
            self._frames_queued = max(0, self._frames_queued - 1)
            vs = self._video.get(cam)
            if vs is None:
                if tag == "d":
                    vs = S.DepthStream(self.dir / "video", cam, self.depth_decim)
                else:
                    from roplay.recording import video

                    if self._encoder is None:
                        self._encoder = video.pick(self.root, self.encoder_force)
                        self.meta["video_encoder"] = self._encoder
                        if self._encoder in video.CPU_ENCODERS:
                            log.warning("[voice] record  video encoder %s encodes on the CPU (red flag on the Thor: "
                                        "no hardware encoder found)", self._encoder)
                    if self._encoder == "off":
                        self.dropped["frame_video_off"] = self.dropped.get("frame_video_off", 0) + 1
                        return
                    vs = video.VideoStream(self.dir / "video", cam, self._encoder)
                self._video[cam] = vs
            vs.write(t, img)
        elif tag == "cols":
            if self._state is None:
                self._state = S.StateStream(self.dir / "robot", item[1], item[2])
        elif tag == "s":
            if self._state is not None:
                self._state.write(item[1], item[2])
        elif tag == "req":
            self._write_request(item)
        elif tag == "rep":
            _, rid, t_first, t_end, body = item
            self._events.write({"t": round(t_end, 6), "k": "llm.reply", "id": rid,
                                "t_first": None if t_first is None else round(t_first, 6), **_reply(body)})

    # ---- brain requests: the system prompt and tool list stored once (by hash), images as frame files ------------
    def _blob(self, kind: str, text: str) -> str:
        b = text.encode("utf-8")
        h = _sha(b)
        if h not in self._blobs:
            p = self.dir / "brain" / kind / f"{h}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_bytes(b)
            self._blobs.add(h)
        return f"{kind}/{h}.json"

    def _image(self, url: str) -> Optional[Dict[str, str]]:
        head, _, data = url.partition(",")
        if not head.endswith(";base64"):
            return None
        raw = base64.b64decode(data)
        if base64.b64encode(raw).decode() != data:  # not the canonical encoding: keep it inline (exact replay)
            return None
        ext = head[len(DATA_URL):].split(";")[0] or "bin"
        h = _sha(raw)
        p = self.dir / "brain" / "frames" / f"{h}.{ext}"
        if h not in self._blobs:
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.write_bytes(raw)
            self._blobs.add(h)
        return {"$frame": f"frames/{h}.{ext}", "prefix": head + ","}

    def _message(self, m: dict) -> dict:
        out = dict(m)
        c = m.get("content")
        if m.get("role") == "system" and isinstance(c, str):
            out["content"] = {"$blob": self._blob("prompts", json.dumps(c))}
        elif isinstance(c, list):
            parts = []
            for p in c:
                url = (p.get("image_url") or {}).get("url") if isinstance(p, dict) and p.get("type") == "image_url" else None
                ref = self._image(url) if isinstance(url, str) and url.startswith(DATA_URL) else None
                if ref is not None:
                    q = dict(p)
                    q["image_url"] = {**{k: v for k, v in p["image_url"].items() if k != "url"}, "url": ref}
                    parts.append(q)
                else:
                    parts.append(p)
            out["content"] = parts
        return out

    def _write_request(self, item: tuple) -> None:
        _, rid, t, via, messages, tools, params, turn = item
        rec = {"t": round(t, 6), "k": "llm.request", "id": rid, "via": via, "turn": turn,
               "messages": [self._message(m) for m in messages],
               "tools": {"$blob": self._blob("tools", json.dumps(tools))} if tools is not None else None,
               "params": params}
        self._events.write(rec)
        self.stats["llm_requests"] += 1

    # ---- the end -------------------------------------------------------------------------------------------------
    def _write_meta(self) -> None:
        p = self.dir / "meta.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.meta, indent=1, default=str))
        os.replace(tmp, p)

    def close(self, outcome: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Stop the samplers and the writer, write the rest, close every file; the summary (also in meta.json)."""
        if self.closed:
            return self.meta.get("summary", {})
        extra: Dict[str, Any] = {}
        for fn in list(self._closers):
            try:
                got = fn()
                if isinstance(got, dict):
                    extra.update(got)
            except Exception:  # noqa: BLE001
                self.hook_errors += 1
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self.drain()
        self.closed = True
        dur = self.now()
        files: Dict[str, Any] = {}
        for name, st in self._audio.items():
            files[f"audio/{name}"] = _safe(st.close)
        for name, vs in self._video.items():
            files[f"video/{name}"] = _safe(vs.close)
        if self._state is not None:
            files["robot/state"] = _safe(self._state.close)
        self._events.close()
        nbytes = S.dir_bytes(self.dir)
        per_min = 60.0 / max(dur, 1e-6)
        summary = {"duration_s": round(dur, 3), "bytes": nbytes, "mb_per_min": round(nbytes / 1e6 * per_min, 3),
                   "writer_cpu_s": round(self.stats["writer_cpu_s"], 4),
                   "writer_cpu_pct_of_core": round(100 * self.stats["writer_cpu_s"] / max(dur, 1e-6), 3),
                   "events": self.stats["events"], "llm_requests": self.stats["llm_requests"],
                   "max_queue": self.stats["max_queue"], "max_queued_mb": round(self.stats["max_queued_bytes"] / 1e6, 3),
                   "dropped": dict(self.dropped), "hook_errors": self.hook_errors, "broken": self.broken,
                   "files": files, **extra}
        self.meta["summary"] = summary
        self.meta["ended_wall"] = self.wall()
        if outcome:
            self.meta["outcome"] = outcome
        _safe(self._write_meta)
        return summary


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def merge_chunks(chunks: List[dict]) -> Dict[str, Any]:
    """Streamed OpenAI-style chunks -> the assistant message they spell (content, tool calls), usage, finish."""
    content, calls, finish, usage = [], {}, None, None
    for c in chunks or []:
        if not isinstance(c, dict):
            continue
        usage = c.get("usage") or usage
        for ch in c.get("choices") or []:
            d = ch.get("delta") or ch.get("message") or {}
            if d.get("content"):
                content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                i = tc.get("index", len(calls))
                cur = calls.setdefault(i, {"id": tc.get("id"), "type": "function",
                                           "function": {"name": "", "arguments": ""}})
                f = tc.get("function") or {}
                if f.get("name"):
                    cur["function"]["name"] += f["name"]
                if f.get("arguments"):
                    cur["function"]["arguments"] += f["arguments"]
                if tc.get("id"):
                    cur["id"] = tc["id"]
            finish = ch.get("finish_reason") or finish
    return {"content": "".join(content), "tool_calls": [calls[k] for k in sorted(calls)], "finish_reason": finish,
            "usage": usage, "chunks": len(chunks or [])}


def _reply(body: Dict[str, Any]) -> Dict[str, Any]:
    if "chunks" in body:
        out = merge_chunks(body["chunks"])
        out["complete"] = bool(body.get("complete", True))
        return out
    return body
