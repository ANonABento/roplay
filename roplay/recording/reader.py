"""Read a recorded session back: everything on the session clock (seconds since the session's monotonic anchor).

    s = SessionReader("~/roplay_data/sessions/20261217_101500_social")
    s.meta, s.labels
    s.events("stt.final")                       # sidecar lines of a kind (or all)
    pcm, rate = s.audio("tts"); t = s.sample_times("tts")      # int16 (n, ch) and each sample's session time
    t, rows, cols = s.state()                    # the robot's sampled state
    t, frames = s.frames("head")                 # decoded RGB frames and their times
    s.requests()                                 # every model request, rebuilt exactly as sent, with its reply

Audio sample times: a stream that runs continuously (the mics) maps sample -> time by a straight-line fit over its
chunks' times (the sample clock: transport jitter averages out; the line is shifted to the earliest-arriving chunks,
since a delay can only add); a stream with gaps (the TTS: one run per reply) maps each chunk by its own time.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from roplay.recording import streams as S

CONTINUOUS = ("mic", "mic_raw")


class SessionReader:
    def __init__(self, path):
        self.dir = Path(path).expanduser()
        self.meta: Dict[str, Any] = json.loads((self.dir / "meta.json").read_text())
        try:
            self.labels: Dict[str, Any] = json.loads((self.dir / "labels.json").read_text())
        except (OSError, ValueError):
            self.labels = {}
        self._events: Optional[List[Dict[str, Any]]] = None

    # ---- the sidecar ---------------------------------------------------------------------------------------------
    def events(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        if self._events is None:
            self._events = []
            p = self.dir / "events.jsonl"
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            self._events.append(json.loads(line))
                        except ValueError:  # a torn last line (a killed process)
                            pass
            self._events.sort(key=lambda e: e.get("t", 0.0))
        if kind is None:
            return list(self._events)
        return [e for e in self._events if e.get("k") == kind or (kind.endswith(".") and e.get("k", "").startswith(kind))]

    # ---- audio ---------------------------------------------------------------------------------------------------
    def audio_streams(self) -> List[str]:
        d = self.dir / "audio"
        return sorted({p.stem for p in d.glob("*.wav")} | {p.stem for p in d.glob("*.flac")}) if d.is_dir() else []

    def audio(self, stream: str) -> Tuple[np.ndarray, int]:
        """(int16 samples (n, channels), rate). Reads a crashed session's file too (sizes from the file); a compacted
        stream (.flac, `session.py compact`) is decoded with ffmpeg."""
        p = self.dir / "audio" / f"{stream}.wav"
        if not p.is_file() and p.with_suffix(".flac").is_file():
            import subprocess

            b = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(p.with_suffix(".flac")),
                                "-f", "wav", "-c:a", "pcm_s16le", "-"], capture_output=True, check=True).stdout
            b = b[:36] + b[b.find(b"data"):]  # (ffmpeg may add a LIST chunk: keep the 44-byte layout)
        else:
            b = p.read_bytes()
        import struct

        ch, rate = struct.unpack("<HI", b[22:28])
        data = np.frombuffer(b[44: 44 + (len(b) - 44) // (2 * ch) * 2 * ch], "<i2")
        return data.reshape(-1, ch), int(rate)

    def audio_index(self, stream: str) -> np.ndarray:
        return S.read_audio_idx(self.dir / "audio" / f"{stream}.idx")

    def clock_fit(self, stream: str) -> Dict[str, float]:
        """The stream's sample clock: t(s) = t0 + s / rate_eff, fitted over its chunks; residual jitter in ms."""
        idx = self.audio_index(stream)
        _, rate = self.audio(stream) if (self.dir / "audio" / f"{stream}.wav").is_file() else (None, 16000)
        if len(idx) < 2:
            t0 = float(idx["t"][0]) if len(idx) else 0.0
            return {"t0": t0, "rate_eff": float(rate), "jitter_ms_p50": 0.0, "jitter_ms_p99": 0.0, "chunks": len(idx)}
        s, t = idx["s0"].astype(np.float64), idx["t"].astype(np.float64)
        A = np.stack([np.ones_like(s), s], 1)
        (a, b), *_ = np.linalg.lstsq(A, t, rcond=None)
        res = t - (a + b * s)
        a += float(np.percentile(res, 2))  # the earliest arrivals: least delayed
        res = t - (a + b * s)
        return {"t0": float(a), "rate_eff": float(1.0 / b) if b > 0 else float(rate),
                "jitter_ms_p50": float(1e3 * np.percentile(np.abs(res), 50)),
                "jitter_ms_p99": float(1e3 * np.percentile(np.abs(res), 99)), "chunks": int(len(idx))}

    def sample_times(self, stream: str, mode: Optional[str] = None) -> np.ndarray:
        """Each sample's session time ("fit": the sample clock; "chunk": each chunk's own time + offset / rate)."""
        pcm, rate = self.audio(stream)
        n = len(pcm)
        mode = mode or ("fit" if stream in CONTINUOUS else "chunk")
        if mode == "fit":
            f = self.clock_fit(stream)
            return f["t0"] + np.arange(n) / f["rate_eff"]
        idx = self.audio_index(stream)
        t = np.full(n, np.nan)
        for row in idx:
            s0, k = int(row["s0"]), int(row["n"])
            t[s0: s0 + k] = row["t"] + np.arange(min(k, n - s0)) / float(rate)
        return t

    def onsets(self, stream: str, thresh: float = 0.05, min_gap_s: float = 0.3, channel: int = 0) -> List[float]:
        """Times where the stream's level first crosses `thresh` (of full scale) after `min_gap_s` of quiet."""
        pcm, _ = self.audio(stream)
        if not len(pcm):
            return []
        x = np.abs(pcm[:, channel].astype(np.float32) / 32768.0)
        t = self.sample_times(stream)
        out: List[float] = []
        last = -1e9
        for i in np.flatnonzero(x >= thresh):
            ti = float(t[i])
            if ti - last >= min_gap_s:
                out.append(ti)
            last = ti
        return out

    # ---- robot ---------------------------------------------------------------------------------------------------
    def state(self) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        d = self.dir / "robot"
        if not (d / "state.json").is_file():
            return np.zeros(0), np.zeros((0, 0), np.float32), []
        cols = json.loads((d / "state.json").read_text())["columns"]
        t = S.read_f8(d / "state_t.f8")
        b = (d / "state.f4").read_bytes()
        rows = np.frombuffer(b[: len(b) // (4 * len(cols)) * 4 * len(cols)], "<f4").reshape(-1, len(cols))
        n = min(len(t), len(rows))
        return t[:n], rows[:n], cols

    def first_move(self, after: float, thresh: float = 0.005, cols: Optional[List[str]] = None) -> Optional[float]:
        """The first state sample after `after` where any joint (state.* or head.*) moved more than `thresh` rad
        from where it was at `after`."""
        t, rows, names = self.state()
        if not len(t):
            return None
        use = [i for i, c in enumerate(names) if (cols is None and c.startswith(("state.", "head."))
                                                   and "gripper" not in c) or (cols is not None and c in cols)]
        k0 = int(np.searchsorted(t, after))
        if k0 >= len(t):
            return None
        ref = rows[max(0, k0 - 1), use]
        moved = np.flatnonzero(np.max(np.abs(rows[k0:, use] - ref), axis=1) > thresh)
        return float(t[k0 + moved[0]]) if len(moved) else None

    # ---- video ---------------------------------------------------------------------------------------------------
    def cameras(self) -> List[str]:
        d = self.dir / "video"
        return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []

    def camera_info(self, cam: str) -> Dict[str, Any]:
        return json.loads((self.dir / "video" / f"{cam}.json").read_text())

    def frame_times(self, cam: str) -> np.ndarray:
        return S.read_f8(self.dir / "video" / f"{cam}.idx")

    def frames(self, cam: str) -> Tuple[np.ndarray, List[np.ndarray]]:
        info = self.camera_info(cam)
        t = self.frame_times(cam)
        if info.get("kind") == "depth":
            h, w = info["shape"]
            b = (self.dir / "video" / info["file"]).read_bytes()
            arr = np.frombuffer(b[: len(b) // (2 * h * w) * 2 * h * w], "<u2").reshape(-1, h, w)
            n = min(len(t), len(arr))
            return t[:n], list(arr[:n])
        from roplay.recording.video import read_frames

        fr = read_frames(self.dir / "video", cam)
        n = min(len(t), len(fr))
        return t[:n], fr[:n]

    # ---- brain ---------------------------------------------------------------------------------------------------
    def blob(self, ref: str) -> Any:
        return json.loads((self.dir / "brain" / ref).read_text(encoding="utf-8"))

    def _message(self, m: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(m)
        c = m.get("content")
        if isinstance(c, dict) and "$blob" in c:
            out["content"] = self.blob(c["$blob"])
        elif isinstance(c, list):
            parts = []
            for p in c:
                url = (p.get("image_url") or {}).get("url") if isinstance(p, dict) else None
                if isinstance(url, dict) and "$frame" in url:
                    raw = (self.dir / "brain" / url["$frame"]).read_bytes()
                    q = dict(p)
                    q["image_url"] = {**{k: v for k, v in p["image_url"].items() if k != "url"},
                                      "url": url["prefix"] + base64.b64encode(raw).decode()}
                    parts.append(q)
                else:
                    parts.append(p)
            out["content"] = parts
        return out

    def requests(self) -> List[Dict[str, Any]]:
        """Every model request with its messages and tools rebuilt exactly as sent, and its reply (or None)."""
        replies = {e["id"]: e for e in self.events("llm.reply")}
        out = []
        for e in self.events("llm.request"):
            r = dict(e)
            r["messages"] = [self._message(m) for m in e.get("messages") or []]
            tools = e.get("tools")
            r["tools"] = self.blob(tools["$blob"]) if isinstance(tools, dict) and "$blob" in tools else tools
            r["reply"] = replies.get(e["id"])
            out.append(r)
        return out
