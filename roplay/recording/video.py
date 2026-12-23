"""Camera frames -> video files, encoded by the machine's hardware encoder in its own process.

The recorder's writer thread only pipes raw RGB bytes into the encoder process (a memcpy; the pipe write releases
the GIL). Which encoder (first that works, probed once per machine and cached in `<sessions>/.encoder.json`):

| name         | where                    | how                                                             | CPU encode? |
|--------------|--------------------------|-----------------------------------------------------------------|-------------|
| nvv4l2       | Jetson (Thor)            | gst-launch-1.0: rawvideoparse ! nvvidconv ! nvv4l2h264enc        | no (NVENC)  |
| nvenc        | NVIDIA dGPU / Thor ffmpeg| ffmpeg -c:v h264_nvenc                                          | no (NVENC)  |
| videotoolbox | Mac                      | ffmpeg -c:v h264_videotoolbox                                   | no          |
| x264         | anywhere with ffmpeg     | ffmpeg -c:v libx264 -preset ultrafast, 1 thread, nice 19         | YES (flag)  |
| jpeg         | fallback                 | cv2.imencode on the writer thread                               | YES (flag)  |

$ROPLAY_RECORD_ENCODER forces one (or `off`: no video). A CPU encoder is logged as a red flag at the session start
(speed above all: the Thor has 3 cores for us). The container is Matroska (.mkv): a session cut short still plays up
to its last frame. `video/<cam>.idx` holds each frame's true time; the container's own timestamps are nominal.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("roplay.voice")
ENV = "ROPLAY_RECORD_ENCODER"
ORDER = ("nvv4l2", "nvenc", "videotoolbox", "x264", "jpeg")
CPU_ENCODERS = ("x264", "jpeg")
NOMINAL_FPS = 15  # the container's nominal rate (true times are in the .idx)


def _nice19() -> None:  # (preexec_fn: the encoder process runs below everything of ours)
    try:
        os.nice(19)
    except OSError:
        pass


def ffmpeg_argv(enc: str, w: int, h: int, out: str, fps: int = NOMINAL_FPS) -> List[str]:
    codec = {"nvenc": ["-c:v", "h264_nvenc", "-preset", "p1", "-tune", "ll", "-b:v", "2M"],
             "videotoolbox": ["-c:v", "h264_videotoolbox", "-b:v", "2M", "-realtime", "1"],
             "x264": ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "28",
                      "-threads", "1"]}[enc]
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", *codec, "-pix_fmt", "yuv420p",
            "-f", "matroska", out]


def gst_argv(w: int, h: int, out: str, fps: int = NOMINAL_FPS) -> List[str]:
    return ["gst-launch-1.0", "-q", "-e", "fdsrc", "fd=0", f"blocksize={w * h * 3}", "!", "rawvideoparse",
            f"width={w}", f"height={h}", "format=rgb", f"framerate={fps}/1", "!", "nvvidconv", "!",
            "video/x-raw(memory:NVMM),format=NV12", "!", "nvv4l2h264enc", "bitrate=2000000", "!", "h264parse", "!",
            "matroskamux", "!", "filesink", f"location={out}"]


def argv_for(enc: str, w: int, h: int, out: str) -> Optional[List[str]]:
    if enc == "nvv4l2":
        return gst_argv(w, h, out)
    if enc in ("nvenc", "videotoolbox", "x264"):
        return ffmpeg_argv(enc, w, h, out)
    return None


def _trial(enc: str, folder: Path) -> bool:
    """Encode 3 small frames; True if the encoder made a non-empty file."""
    if enc == "jpeg":
        try:
            import cv2  # noqa: F401

            return True
        except ImportError:
            return False
    exe = "gst-launch-1.0" if enc == "nvv4l2" else "ffmpeg"
    if shutil.which(exe) is None:
        return False
    out = folder / f".trial_{enc}.mkv"
    argv = argv_for(enc, 64, 64, str(out))
    try:
        p = subprocess.run(argv, input=np.zeros((3, 64, 64, 3), np.uint8).tobytes(), capture_output=True, timeout=20)
        ok = p.returncode == 0 and out.is_file() and out.stat().st_size > 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    try:
        out.unlink()
    except OSError:
        pass
    return ok


def pick(folder: Path, force: Optional[str] = None) -> str:
    """The encoder to use on this machine: $ROPLAY_RECORD_ENCODER, else the cached probe, else the first of ORDER
    that encodes a trial clip (the probe runs on the writer thread at the first frame, once per machine)."""
    want = (force or os.environ.get(ENV, "")).strip().lower()
    if want:
        return want
    folder = Path(folder)
    cache = folder / ".encoder.json"
    host = socket.gethostname()
    try:
        d = json.loads(cache.read_text())
        if d.get("host") == host and d.get("encoder") in ORDER:
            return d["encoder"]
    except (OSError, ValueError):
        pass
    folder.mkdir(parents=True, exist_ok=True)
    got = "jpeg"
    for enc in ORDER:
        if enc == "nvv4l2" and not sys.platform.startswith("linux"):
            continue
        if enc == "videotoolbox" and sys.platform != "darwin":
            continue
        if _trial(enc, folder):
            got = enc
            break
    try:
        cache.write_text(json.dumps({"host": host, "encoder": got, "at": time.time()}))
    except OSError:
        pass
    return got


class VideoStream:
    """One camera: RGB frames to the encoder process (or JPEG files), each frame's time to the .idx."""

    def __init__(self, folder: Path, cam: str, encoder: str, every: int = 1):
        self.folder, self.cam, self.encoder = Path(folder), cam, encoder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.idx = open(self.folder / f"{cam}.idx", "wb")
        self.proc: Optional[subprocess.Popen] = None
        self.size: Optional[tuple] = None
        self.n = self.dropped = 0
        self.file = ""
        self.failed = ""

    def _start(self, w: int, h: int) -> None:
        if self.encoder == "jpeg":
            (self.folder / self.cam).mkdir(exist_ok=True)
            self.file = f"{self.cam}/"
            return
        self.file = f"{self.cam}.mkv"
        argv = argv_for(self.encoder, w, h, str(self.folder / self.file))
        if argv is None:
            raise ValueError(f"unknown encoder {self.encoder!r}")
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL, preexec_fn=_nice19 if os.name == "posix" else None)

    def write(self, t: float, rgb: np.ndarray) -> None:
        if self.failed:
            self.dropped += 1
            return
        a = np.asarray(rgb)
        if a.ndim != 3 or a.shape[2] != 3:
            self.dropped += 1
            return
        if a.dtype != np.uint8:
            a = np.clip(a, 0, 255).astype(np.uint8)
        h, w = a.shape[:2]
        if self.size is None:
            self.size = (h, w)
            self._start(w, h)
        if (h, w) != self.size:
            self.dropped += 1
            return
        try:
            if self.encoder == "jpeg":
                import cv2

                ok, b = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    self.dropped += 1
                    return
                (self.folder / self.cam / f"{self.n:06d}.jpg").write_bytes(b.tobytes())
            else:
                self.proc.stdin.write(np.ascontiguousarray(a).tobytes())  # type: ignore[union-attr]
        except (OSError, ValueError) as e:  # the encoder died: stop this camera, keep the session
            self.failed = f"{type(e).__name__}: {e}"
            self.dropped += 1
            return
        self.idx.write(np.float64(t).tobytes())
        self.n += 1

    def close(self) -> Dict[str, Any]:
        if self.proc is not None:
            try:
                self.proc.stdin.close()  # type: ignore[union-attr]
                self.proc.wait(timeout=20)
            except (OSError, subprocess.SubprocessError, ValueError):
                self.proc.kill()
        self.idx.close()
        info = {"kind": "color", "file": self.file, "encoder": self.encoder, "cpu_encode": self.encoder in CPU_ENCODERS,
                "size_hw": list(self.size or ()), "frames": self.n, "dropped": self.dropped, "failed": self.failed}
        (self.folder / f"{self.cam}.json").write_text(json.dumps(info))
        return info


def read_frames(folder: Path, cam: str) -> List[np.ndarray]:
    """Every frame of a camera as RGB uint8 (tests, the inspect tool; fine for minutes, not hours)."""
    folder = Path(folder)
    info = json.loads((folder / f"{cam}.json").read_text())
    import cv2

    out: List[np.ndarray] = []
    if info["encoder"] == "jpeg":
        for p in sorted((folder / cam).glob("*.jpg")):
            out.append(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB))
        return out
    cap = cv2.VideoCapture(str(folder / info["file"]))
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out
