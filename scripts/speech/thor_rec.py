"""Record the G2's raw mic (6 ch: 4 mics + 2 speaker references) for a set time; optionally have the robot talk
from its own speaker meanwhile. Audio only: no motion API is imported or called. Run on the Thor from a scratch dir,
with the voice process OFF (it would own the speaker):

    source ~/roplay_git/roplay/runtime/g2/voice/env.sh
    python3 thor_rec.py --seconds 300 --out rec/s1_l1 [--robot-lines robot/ --robot-gap 0.4 2.5]

Uses the repo's HalMic / HalSpeaker (roplay/runtime/g2/voice/hal_audio.py) read-only from ~/roplay_git. The speaker's
volume is left as it is (no SetVolume). Writes <out>.wav (16 kHz, 6 ch, S16LE, as the HAL sends it), <out>.frames.json
(per HAL frame: arrival wall time, samples) and, with --robot-lines, <out>.robot.json (per line: id, wall time its
first chunk was handed to the HAL, seconds).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import wave

import numpy as np

sys.path.insert(0, os.path.expanduser("~/roplay_git"))


class Writer:
    def __init__(self, path):
        self.w = None
        self.path = path
        self.frames = []
        self.lock = threading.Lock()
        self.on = True

    def feed(self, rate, ch, t, pcm):
        if not self.on:
            return
        with self.lock:
            if self.w is None:
                self.w = wave.open(self.path, "wb")
                self.w.setnchannels(ch)
                self.w.setsampwidth(2)
                self.w.setframerate(rate)
                self.ch, self.rate = ch, rate
            self.w.writeframes(pcm)
            self.frames.append((round(t, 4), len(pcm) // (2 * ch)))

    def close(self):
        with self.lock:
            self.on = False
            if self.w is not None:
                self.w.close()


def read_wav(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0, w.getframerate()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robot-lines", default="")
    ap.add_argument("--robot-gap", type=float, nargs=2, default=(0.4, 2.5))
    ap.add_argument("--robot-start", type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    from roplay.runtime.g2.voice.hal_audio import HalMic, HalNode
    wr = Writer(a.out + ".wav")
    HalMic(wr, HalNode.get())
    t0 = time.time()
    spoken = []
    if a.robot_lines:
        from roplay.runtime.g2.voice.hal_audio import HalSpeaker
        from roplay.voice.types import Audio
        spk = HalSpeaker(volume=None)
        files = sorted(f for f in os.listdir(a.robot_lines) if f.endswith(".wav"))
        r = random.Random(int(t0))
        time.sleep(a.robot_start)
        while time.time() - t0 < a.seconds - 6:
            f = r.choice(files)
            x, sr = read_wav(os.path.join(a.robot_lines, f))
            spk.mark()
            spk.play(Audio(x, sr))
            spk.wait()
            t1 = spk.played[0][0] if spk.played else None
            spoken.append(dict(id=f[:-4], t=t1, seconds=round(len(x) / sr, 3)))
            time.sleep(r.uniform(*a.robot_gap))
    left = a.seconds - (time.time() - t0)
    if left > 0:
        time.sleep(left)
    wr.close()
    json.dump(dict(t0=t0, frames=wr.frames), open(a.out + ".frames.json", "w"))
    if spoken:
        json.dump(spoken, open(a.out + ".robot.json", "w"), indent=1)
    n = sum(k for _, k in wr.frames)
    print(json.dumps(dict(out=a.out, frames=len(wr.frames), samples=n, seconds=round(n / 16000, 2),
                          wall=round(time.time() - t0, 2), robot_lines=len(spoken))), flush=True)
    os._exit(0)  # rclpy's executor threads: don't wait on them


if __name__ == "__main__":
    raise SystemExit(main())
