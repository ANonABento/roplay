"""Thor side of the speaker path: WAV -> voice board (adb) -> GDK ``play_audio``.

The vendor ``play_tts`` needs AgiBot's cloud (unreachable for us); ``play_audio`` plays files that
sit on the voice board under /agibot/data/var/hal_audio/file/. A worker thread pushes and plays
chunks in order, so TTS can synthesize sentence 2 while sentence 1 plays.

``play_audio`` doesn't tell us when playback ends, so we schedule the next chunk at
call-time + duration + ``gap_s``. Measure and tune on the robot.
"""

from __future__ import annotations

import logging
import os
import queue
import subprocess
import tempfile
import threading
import time

from roplay.voice.audio import resample, write_wav
from roplay.voice.types import Audio

log = logging.getLogger("roplay.voice")
BOARD = "10.42.0.111:5555"
BOARD_DIR = "/agibot/data/var/hal_audio/file"
RATE = 16000


class G2Speaker:
    def __init__(self, interaction, board: str = BOARD, gap_s: float = 0.15, slots: int = 4):
        self.ia, self.board, self.gap_s, self.slots = interaction, board, gap_s, slots
        self.tmp = tempfile.mkdtemp(prefix="roplay_say_")
        self.q: "queue.Queue[Audio]" = queue.Queue()
        self.idle = threading.Event()
        self.idle.set()
        self.n = 0
        subprocess.run(["adb", "connect", board], check=False, capture_output=True, timeout=10)
        threading.Thread(target=self._worker, daemon=True).start()

    def play(self, audio: Audio) -> None:
        self.idle.clear()
        self.q.put(audio)

    def wait(self) -> None:
        self.idle.wait()

    def _push(self, audio: Audio) -> str:
        name = f"roplay_{self.n % self.slots}.wav"  # rotate so a playing file is never overwritten
        self.n += 1
        local = os.path.join(self.tmp, name)
        write_wav(local, resample(audio, RATE))
        r = subprocess.run(["adb", "-s", self.board, "push", local, f"{BOARD_DIR}/{name}"],
                           capture_output=True, timeout=10)
        if r.returncode:  # board may have dropped the adb session
            subprocess.run(["adb", "connect", self.board], capture_output=True, timeout=10)
            subprocess.run(["adb", "-s", self.board, "push", local, f"{BOARD_DIR}/{name}"],
                           check=True, capture_output=True, timeout=10)
        return f"{BOARD_DIR}/{name}"

    def _worker(self):
        free_at = 0.0
        while True:
            audio = self.q.get()
            try:
                t0 = time.perf_counter()
                path = self._push(audio)
                t_push = time.perf_counter() - t0
                delay = free_at - time.time()
                if delay > 0:
                    time.sleep(delay)
                t_call = time.time()
                self.ia.play_audio(path)
                free_at = t_call + audio.seconds + self.gap_s
                log.info("[voice] play    push %.0f ms, call %.0f ms, %.2f s audio", 1e3 * t_push,
                         1e3 * (time.time() - t_call), audio.seconds)
            except Exception:
                log.exception("[voice] playback failed")
            finally:
                if self.q.empty():
                    delay = free_at - time.time()
                    if delay > 0:
                        time.sleep(delay)
                    if self.q.empty():
                        self.idle.set()
