"""A fake session with known ground truth, to measure the recorder's sync error (tests, scripts/record/sync_check.py).

Each source runs on its own thread in real time, through the same taps a live session uses, and plants one marker at
a time it notes itself (the truth):

| source                      | tapped through                        | marker                         | truth                          |
|-----------------------------|---------------------------------------|--------------------------------|--------------------------------|
| mic (6 ch, 20 ms chunks)    | tap_segmenter (Segmenter.feed shape)  | an impulse at a known sample   | capture time of that sample    |
|                             |                                       |                                | (chunks arrive late, jittered) |
| speaker (100 ms chunks)     | tap_speaker (HalSpeaker._publish)     | a click inside one chunk       | that sample's scheduled play   |
| robot (FakeRobot, G2)       | StateSampler (its own thread, `hz`)   | one joint steps by 0.3 rad     | the moment it was set          |
| head camera (15 Hz reads)   | tap_lane (SightLane.frames shape)     | frames turn white              | the read that first saw white  |
| decider (ScriptedDecider)   | tap_decider                           | one request                    | the call's start               |

`run()` returns each marker's error (recovered time on the session clock - truth), in seconds.
"""

from __future__ import annotations

import random
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

RATE = 16000


class FakeSegmenter:
    """The HAL mic's consumer (roplay.runtime.g2.voice.segment.Segmenter's feed / _window shape)."""

    def __init__(self):
        self.fed = 0

    def feed(self, rate, channels, t, pcm):
        x = np.frombuffer(pcm, "<i2").reshape(-1, channels)
        self._window(x[:, :4].mean(axis=1).astype(np.float32) / 32768.0, t)
        self.fed += 1

    def _window(self, w, t):
        pass


class FakeHalSpeaker:
    """roplay.runtime.g2.voice.hal_audio.HalSpeaker's publishing: play times from `play_until`, kept in `played`."""

    RATE = RATE

    def __init__(self):
        self.played: list = []
        self.play_until = 0.0

    def _publish(self, chunk: bytes) -> None:
        now = time.time()
        t_play = max(self.play_until, now)
        self.play_until = t_play + len(chunk) / (2.0 * RATE)
        self.played.append((t_play, len(chunk) / (2.0 * RATE)))


class FakeLane:
    def __init__(self):
        self.white_from: Optional[float] = None  # monotonic
        self.reads: list = []  # (monotonic read time, white?)

    def frames(self):
        now = time.monotonic()
        white = self.white_from is not None and now >= self.white_from
        self.reads.append((now, white))
        return now, np.full((48, 64, 3), 255 if white else 0, np.uint8)


def run(root, seconds: float = 2.5, hz: float = 50.0, jitter_ms: float = 5.0, seed: int = 0,
        encoder: Optional[str] = None) -> Dict[str, Any]:
    from roplay.embodiment.profile import load_profile
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.recording import taps
    from roplay.recording.reader import SessionReader
    from roplay.recording.session import SessionRecorder
    from roplay.robot.fake import FakeRobot

    rng = random.Random(seed)
    rec = SessionRecorder(Path(root), "fake", {"fake": True}, period_s=0.1, encoder=encoder)
    robot = FakeRobot(load_profile("agibot_g2_omnipicker"))
    seg, spk, lane = FakeSegmenter(), FakeHalSpeaker(), FakeLane()
    taps.tap_segmenter(seg, rec)
    taps.tap_speaker(spk, rec)
    taps.tap_lane(lane, rec)
    dec = ScriptedDecider([Decision("Hello!")])
    taps.tap_decider(dec, rec)
    taps.StateSampler(rec, robot, hz=hz)
    truth: Dict[str, float] = {}
    stop = threading.Event()
    from roplay.factory.episodes.adapter import G2Adapter

    joint = G2Adapter(robot.profile).arm_joints[3]  # (an arm joint of the G2 vector)

    def mic():
        n, ch = 320, 6
        t_start = time.time()
        imp = int(RATE * seconds * 0.4)
        truth["mic_wall"] = t_start + imp / RATE
        s0 = 0
        while not stop.is_set() and s0 < RATE * seconds:
            due = t_start + (s0 + n) / RATE + rng.uniform(0, jitter_ms) / 1e3  # arrives after its last sample
            d = due - time.time()
            if d > 0:
                time.sleep(d)
            x = np.zeros((n, ch), "<i2")
            if s0 <= imp < s0 + n:
                x[imp - s0, :] = 20000
            seg.feed(RATE, ch, time.time(), x.tobytes())
            s0 += n

    def speaker():
        n = 1600
        k_click = int(seconds * 10 * 0.5)
        for k in range(int(seconds * 10)):
            if stop.is_set():
                break
            x = np.zeros(n, "<i2")
            if k == k_click:
                x[400] = 20000
            spk._publish(x.tobytes())
            if k == k_click:
                truth["tts_wall"] = spk.played[-1][0] + 400 / RATE
            time.sleep(n / RATE * 0.95)

    def camera():
        while not stop.is_set():
            lane.frames()
            time.sleep(1 / 15.0)

    th = [threading.Thread(target=f, daemon=True) for f in (mic, speaker, camera)]
    for x in th:
        x.start()
    time.sleep(seconds * 0.3)
    truth["move_mono"] = time.monotonic()
    robot.q[joint] = robot.q[joint] + 0.3
    time.sleep(seconds * 0.1)
    lane.white_from = time.monotonic()
    time.sleep(seconds * 0.1)
    truth["llm_mono"] = time.monotonic()
    chunks, _ = dec.open_chunks([{"role": "user", "content": "hi"}], [])
    for _ in chunks:
        pass
    for x in th[:2]:  # the mic and the speaker run out by themselves; then the camera stops
        x.join(timeout=seconds + 5)
    stop.set()
    th[2].join(timeout=2)
    summary = rec.close()
    s = SessionReader(rec.dir)
    m0 = s.meta["clock"]["mono0"]
    w0 = s.meta["clock"]["wall0"]
    err: Dict[str, Any] = {}
    # mic: the impulse's sample, timed by the stream's sample clock
    pcm, _ = s.audio("mic_raw")
    i = int(np.argmax(np.abs(pcm[:, 0])))
    err["mic_raw_s"] = float(s.sample_times("mic_raw")[i] - (truth["mic_wall"] - w0))
    pcm, _ = s.audio("mic")
    i = int(np.argmax(np.abs(pcm[:, 0])))
    err["mic_beamformed_s"] = float(s.sample_times("mic")[i] - (truth["mic_wall"] - w0))
    pcm, _ = s.audio("tts")
    i = int(np.argmax(np.abs(pcm[:, 0])))
    err["tts_s"] = float(s.sample_times("tts")[i] - (truth["tts_wall"] - w0))
    mv = s.first_move(truth["move_mono"] - m0 - 0.5, thresh=0.1)
    err["joint_step_s"] = None if mv is None else float(mv - (truth["move_mono"] - m0))
    ft, frames = s.frames("head")
    k = next((j for j, f in enumerate(frames) if f.mean() > 128), None)
    first_white_read = next((t for t, w in lane.reads if w), None)
    err["camera_vs_its_read_s"] = None if k is None else float(ft[k] - (first_white_read - m0))
    err["camera_vs_flash_s"] = None if k is None else float(ft[k] - (lane.white_from - m0))
    req = s.events("llm.request")
    err["llm_request_s"] = float(req[0]["t"] - (truth["llm_mono"] - m0)) if req else None
    return {"errors": err, "summary": summary, "dir": str(rec.dir), "hz": hz, "jitter_ms": jitter_ms}
