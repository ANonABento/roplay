"""The session's files, one writer each, all written from the recorder's writer thread (never from a hook).

Every stream keeps its own time index on the session clock (seconds since the session's monotonic anchor), so a
reader can put any sample, frame or row on the one clock without trusting a nominal rate:

    audio/<stream>.wav   16-bit PCM, the channels as received (the header's sizes are patched at close; a crashed
                         session's file is still read: the reader takes the size from the file)
    audio/<stream>.idx   per received chunk: t (f8, the chunk's time on the session clock), s0 (i8, its first
                         sample), n (i4, samples) -- the reader fits t = a + s / rate over these (the sample clock)
    robot/state.f4       float32 rows (robot/state.json names the columns), robot/state_t.f8 the row times
    video/<cam>.mkv|.h264|<cam>/<k>.jpg  the encoded frames (video.py picks the encoder), video/<cam>.idx: t (f8) per
                         frame, video/<cam>.json: size, encoder, frames
    video/<cam>.u16      depth frames as raw uint16 (decimated by `decim`), same .idx / .json
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

AUDIO_IDX = np.dtype([("t", "<f8"), ("s0", "<i8"), ("n", "<i4")])


def _wav_header(rate: int, channels: int, data_bytes: int) -> bytes:
    block = channels * 2
    return (b"RIFF" + struct.pack("<I", 36 + data_bytes) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, channels, rate,
            rate * block, block, 16) + b"data" + struct.pack("<I", data_bytes))


class AudioStream:
    """One audio stream: int16 PCM chunks appended as they come, each with its session time."""

    def __init__(self, path: Path, rate: int, channels: int, note: str = ""):
        self.path, self.rate, self.channels, self.note = Path(path), int(rate), int(channels), note
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "wb")
        self.f.write(_wav_header(self.rate, self.channels, 0))
        self.idx = open(self.path.with_suffix(".idx"), "wb")
        self.samples = 0
        self.skipped = 0  # chunks of another rate / channel count than the stream's first (counted, not written)

    def write(self, t: float, rate: int, channels: int, pcm) -> None:
        if isinstance(pcm, np.ndarray):  # float samples in [-1, 1] (a hook hands them over unconverted)
            pcm = (np.clip(pcm.astype(np.float32, copy=False), -1, 1) * 32767).astype("<i2").tobytes()
        if int(rate) != self.rate or int(channels) != self.channels:
            self.skipped += 1
            return
        n = len(pcm) // (2 * self.channels)
        if n <= 0:
            return
        self.f.write(pcm[: n * 2 * self.channels])
        self.idx.write(np.array([(t, self.samples, n)], AUDIO_IDX).tobytes())
        self.samples += n

    def close(self) -> Dict[str, Any]:
        data = self.samples * 2 * self.channels
        try:
            self.f.seek(0)
            self.f.write(_wav_header(self.rate, self.channels, data))
        finally:
            self.f.close()
            self.idx.close()
        info = {"rate": self.rate, "channels": self.channels, "samples": self.samples,
                "seconds": round(self.samples / float(self.rate), 3), "skipped_chunks": self.skipped, "note": self.note}
        self.path.with_suffix(".json").write_text(json.dumps(info))
        return info


class StateStream:
    """The robot's sampled state: float32 rows, float64 times."""

    def __init__(self, folder: Path, columns: Sequence[str], meta: Optional[Dict[str, Any]] = None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.folder, self.columns = folder, list(columns)
        (folder / "state.json").write_text(json.dumps({"columns": self.columns, **(meta or {})}))
        self.rows = open(folder / "state.f4", "wb")
        self.times = open(folder / "state_t.f8", "wb")
        self.n = 0

    def write(self, t: float, row: np.ndarray) -> None:
        r = np.asarray(row, np.float32).reshape(-1)
        if len(r) != len(self.columns):
            return
        self.rows.write(r.tobytes())
        self.times.write(np.float64(t).tobytes())
        self.n += 1

    def close(self) -> Dict[str, Any]:
        self.rows.close()
        self.times.close()
        return {"rows": self.n, "columns": len(self.columns)}


class DepthStream:
    """Depth frames as raw uint16 (no CPU encode), decimated by `decim` (every decim-th pixel in each axis)."""

    def __init__(self, folder: Path, cam: str, decim: int = 2):
        self.folder, self.cam, self.decim = Path(folder), cam, max(1, int(decim))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.f = open(self.folder / f"{cam}.u16", "wb")
        self.idx = open(self.folder / f"{cam}.idx", "wb")
        self.shape: Optional[tuple] = None
        self.n = self.dropped = 0

    def write(self, t: float, img: np.ndarray) -> None:
        d = np.asarray(img)
        if d.dtype != np.uint16:
            d = d.astype(np.uint16)
        if self.decim > 1:
            d = d[:: self.decim, :: self.decim]
        if self.shape is None:
            self.shape = tuple(d.shape)
        if tuple(d.shape) != self.shape:
            self.dropped += 1
            return
        self.f.write(np.ascontiguousarray(d).tobytes())
        self.idx.write(np.float64(t).tobytes())
        self.n += 1

    def close(self) -> Dict[str, Any]:
        self.f.close()
        self.idx.close()
        info = {"kind": "depth", "file": f"{self.cam}.u16", "shape": list(self.shape or ()), "dtype": "uint16",
                "decim": self.decim, "frames": self.n, "dropped_other_size": self.dropped}
        (self.folder / f"{self.cam}.json").write_text(json.dumps(info))
        return info


class JsonLines:
    """The sidecar: one JSON object per line, flushed at every drain (a crash loses at most one drain's lines)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = open(self.path, "a", encoding="utf-8")
        self.n = 0

    def write(self, obj: Dict[str, Any]) -> None:
        self.f.write(json.dumps(obj, ensure_ascii=False, default=_jsonable) + "\n")
        self.n += 1

    def flush(self) -> None:
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def _jsonable(o: Any) -> Any:
    """Anything a hook handed over that json can't write: numpy numbers / arrays, dataclasses, else its str()."""
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size <= 64 else f"<array {o.shape} {o.dtype}>"
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict

        try:
            return asdict(o)
        except Exception:  # noqa: BLE001
            pass
    if isinstance(o, (set, frozenset, tuple)):
        return list(o)
    return str(o)


def dir_bytes(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def read_audio_idx(path: Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        return np.zeros(0, AUDIO_IDX)
    b = p.read_bytes()
    return np.frombuffer(b[: len(b) // AUDIO_IDX.itemsize * AUDIO_IDX.itemsize], AUDIO_IDX)


def read_f8(path: Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        return np.zeros(0)
    b = p.read_bytes()
    return np.frombuffer(b[: len(b) // 8 * 8], "<f8")


def list_dirs(folder: Path) -> List[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_dir()) if Path(folder).is_dir() else []
