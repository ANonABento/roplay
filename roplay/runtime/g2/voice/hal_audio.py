"""G2 audio I/O straight from the Thor through the voice board's audio HAL (no vendor agent).

The HAL (``aima-audiohal-app`` on the voice board) is the only vendor piece we keep:

* mic:     ``/aima/hal/audio/capture``  -- 16 kHz S16LE, 6 ch (4 mics + 2 speaker reference),
           ~33 Hz. Fed to ``segment.Segmenter`` (our VAD, muted while the speaker plays).
* speaker: ``RequestAudioFocus`` (answers in ~10-30 ms) -> 16 kHz mono S16LE PCM on
           ``/aima/hal/audio/playback`` in 100 ms chunks, paced at real time ->
           ``AbandonAudioFocus`` fired without waiting: on GDK 4.1.5 it never answers (measured
           5 s timeouts every time), and nothing else uses the speaker once the agent is off.
* volume:  ``SetVolume`` (0-100), served by the HAL.

The vendor agent (``agibot-agent.service``, ~1.3 cores + 1 GB on the voice board) is not
needed for any of this and is stopped. Run on the Thor with ROS 2 kilted + aimdk_msgs on the
path and the GDK DDS profile (``env.sh`` sets all of it).
"""

from __future__ import annotations

import logging
import os
import queue
import threading
import time
from typing import Optional

import numpy as np

from roplay.voice.audio import resample, to_pcm16
from roplay.voice.types import Audio

log = logging.getLogger("roplay.voice")

CAPTURE = "/aima/hal/audio/capture"
PLAYBACK = "/aima/hal/audio/playback"
FOCUS_RESPONSE = "/aima/hal/audio/focus_response"
REQUEST_FOCUS = "/aimdk_5Fmsgs/srv/RequestAudioFocus"
ABANDON_FOCUS = "/aimdk_5Fmsgs/srv/AbandonAudioFocus"
SET_VOLUME = "/aimdk_5Fmsgs/srv/SetVolume"
RATE = 16000
CHUNK = 3200  # bytes = 100 ms of 16 kHz mono S16LE
LEAD_S = 0.25  # keep at most this much audio queued in the HAL ahead of real time
TAIL_MARGIN_S = 0.02  # end-of-audio ramp: added only this close to running dry
GAP_LOG_S = 0.04  # log silences inside a reply longer than this (the TTS or LLM fell behind)
GAP_WITHIN_S = 1.5  # audio resuming within this of the last ending counts as the same reply
# Debug: each reply as the speaker got it (late audio = the silence it left), one WAV per reply
# ($ROPLAY_REPLY_WAV dir; the newest KEEP_WAVS kept). A few hundred KB per reply, written once it ends.
REPLY_WAV_DIR = os.environ.get("ROPLAY_REPLY_WAV") or None
KEEP_WAVS = 30
HAL_LATENCY_S = 0.12  # publish -> sound, measured via the reference loopback: 75-200 ms


class HalNode:
    """One rclpy node for the process, spun on a background thread."""

    _inst: Optional["HalNode"] = None

    def __init__(self):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor

        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("roplay_voice")
        self._clients = {}
        self.exe = MultiThreadedExecutor(num_threads=3)
        self.exe.add_node(self.node)
        threading.Thread(target=self.exe.spin, daemon=True).start()

    @classmethod
    def get(cls) -> "HalNode":
        if cls._inst is None:
            cls._inst = HalNode()
        return cls._inst

    def call_nowait(self, srv_type, name: str, req) -> None:
        """Fire a request without waiting for (or keeping) the reply."""
        cli = self._clients.get(name)
        if cli is None:
            cli = self._clients[name] = self.node.create_client(srv_type, name)
        if cli.service_is_ready():
            cli.call_async(req)
        else:
            log.warning("[voice] %s not ready; request dropped", name)

    def call(self, srv_type, name: str, req, timeout: float = 5.0):
        cli = self.node.create_client(srv_type, name)
        try:
            if not cli.wait_for_service(timeout_sec=timeout):
                raise TimeoutError(f"service {name} not available")
            fut = cli.call_async(req)
            t0 = time.time()
            while not fut.done() and time.time() - t0 < timeout:
                time.sleep(0.005)
            if not fut.done():
                raise TimeoutError(f"no reply from {name} in {timeout:.0f} s")
            return fut.result()
        finally:
            self.node.destroy_client(cli)


class HalMic:
    """Subscribe to the raw capture and hand every frame to ``segmenter.feed``."""

    def __init__(self, segmenter, node: Optional[HalNode] = None):
        from aimdk_msgs.msg import AudioCapture
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        self.seg, self.hal = segmenter, node or HalNode.get()
        self.frames = 0
        qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        self.hal.node.create_subscription(AudioCapture, CAPTURE, self._cb, qos)
        log.info("[voice] mic     subscribed to %s (HAL raw, 4 mics + 2 ref)", CAPTURE)

    def _cb(self, m) -> None:
        self.frames += 1
        try:
            self.seg.feed(int(m.info.sample_rate) or RATE, int(m.info.channels) or 6, time.time(), bytes(m.data.data))
        except Exception:  # noqa: BLE001 -- raised into rclpy's spin it ends the mic for good (a deaf robot)
            self.errors = getattr(self, "errors", 0) + 1
            if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                log.exception("[voice] mic     frame %d failed (%d so far; still listening)", self.frames, self.errors)


class HalSpeaker:
    """AudioOut through the HAL: focus per reply, paced 100 ms PCM chunks, release when idle."""

    def __init__(self, pkg_name: str = "roplay", priority: int = 6, volume: Optional[int] = 50,
                 node: Optional[HalNode] = None, idle_release_s: Optional[float] = None,
                 on_chunk=None):
        """``idle_release_s``: give the speaker focus back after this much idle time; None =
        keep it (we are the only audio user once the vendor agent is off; re-requesting costs
        ~10-260 ms on the next reply). ``on_chunk(t_play, rms)``: called per 100 ms chunk with
        the wall time it starts playing (before HAL latency) and its loudness -- drives the face."""
        from aimdk_msgs.msg import AudioPlayback, FocusResponse
        from aimdk_msgs.srv import AbandonAudioFocus, RequestAudioFocus, SetVolume
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

        self.hal = node or HalNode.get()
        self.on_chunk = on_chunk
        self.pkg, self.priority, self.idle_release_s = pkg_name, priority, idle_release_s
        self.Msg, self.Req, self.Abandon, self.Vol = AudioPlayback, RequestAudioFocus, AbandonAudioFocus, SetVolume
        qos = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self.pub = self.hal.node.create_publisher(AudioPlayback, PLAYBACK, qos)
        self.hal.node.create_subscription(FocusResponse, FOCUS_RESPONSE, self._on_focus, qos)
        self.q: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self.has_focus = False
        self.play_until = 0.0  # wall time the last queued sample finishes
        self.done = threading.Event()  # set when everything queued has finished playing
        self.done.set()
        self.token = 0
        self._first_audio_at = 0.0
        self.cancel_gen = 0  # bumped by cancel(): chunks of an older generation are dropped
        self.paused = False  # pause(): stop publishing, keep the queue (barge-in until decided)
        self.gain = 1.0  # duck(): play on, quieter, while a possible barge-in is checked
        self.played: list = []  # (t_play, seconds) of chunks published since mark()
        self.last = 0  # last sample published: != 0 means the speaker would stop mid-wave (a pop)
        self.rec: list = []  # (t_play, pcm) of the reply playing now, for REPLY_WAV_DIR
        threading.Thread(target=self._worker, daemon=True).start()
        if volume is not None and volume >= 0:
            self.set_volume(volume)

    # -- control ---------------------------------------------------------------------------
    def set_volume(self, volume: int) -> None:
        req = self.Vol.Request()
        req.audio_volume = int(max(0, min(100, volume)))
        res = self.hal.call(self.Vol, SET_VOLUME, req)
        log.info("[voice] volume  set %d -> %s", volume, getattr(res, "audio_volume", "?"))

    def _focus(self, srv, name):
        req = srv.Request()
        req.focus_requester.pkg_name = self.pkg
        req.focus_requester.priority = self.priority
        req.focus_requester.priority_weight = 0
        res = self.hal.call(srv, name, req)
        return bool(res.focus_response.focus_gain)

    def _on_focus(self, msg) -> None:
        if msg.pkg_name == self.pkg and not msg.focus_gain and self.has_focus:
            log.warning("[voice] speaker focus taken by another source")
            self.has_focus = False

    # -- AudioOut --------------------------------------------------------------------------
    def play(self, audio: Audio) -> None:
        a = resample(audio, RATE)
        self.done.clear()
        self.q.put(to_pcm16(Audio(np.clip(a.samples, -1, 1), RATE)))

    def wait(self) -> None:
        self.q.join()
        self.done.wait()

    def cancel(self) -> None:
        """Barge-in: drop everything queued and stop the utterance in progress. Up to LEAD_S
        (+ HAL latency) of audio already handed to the HAL still plays out."""
        self.cancel_gen += 1
        self.paused, self.gain = False, 1.0
        while True:
            try:
                self.q.get_nowait()
                self.q.task_done()
            except queue.Empty:
                break
        self.play_until = min(self.play_until, time.time() + LEAD_S)

    def pause(self) -> None:
        """Stop sending audio but keep everything queued (up to LEAD_S already sent plays out)."""
        self.paused = True

    def duck(self, gain: float = 0.3) -> None:
        """Keep talking, quieter (-10 dB): a maybe-barge-in that turns out to be our own echo or
        a cough then costs a dip, not a gap."""
        self.gain = gain

    def resume(self) -> None:
        self.paused, self.gain = False, 1.0

    def mark(self) -> None:
        """Start counting played audio for a new reply (see ``heard_s``)."""
        self.played = []

    def heard_s(self, t_cut: float) -> float:
        """Seconds of audio since ``mark()`` that had actually reached the room by ``t_cut``."""
        return sum(max(0.0, min(d, t_cut - (t + HAL_LATENCY_S))) for t, d in self.played)

    @property
    def first_audio_at(self) -> float:
        return self._first_audio_at

    # -- worker ----------------------------------------------------------------------------
    def _worker(self) -> None:
        while True:
            # poll finely while audio is still buffered ahead, so the end ramp lands just in time
            ahead = self.play_until - time.time()
            try:
                pcm = self.q.get(timeout=0.01 if self.last != 0 and ahead > 0 else 0.05)
            except queue.Empty:
                now = time.time()
                if now >= self.play_until - TAIL_MARGIN_S:
                    # really running dry (end of a reply, or the TTS fell behind): land on zero, no
                    # click. Not while audio is still buffered: a ramp to zero slipped between two
                    # chunks of one word sounded like a clip cut short (11-30 "stutter").
                    self._tail()
                if not self.done.is_set() and self.q.empty() and now >= self.play_until and not self.paused:
                    self.done.set()
                if self.rec and now >= self.play_until + GAP_WITHIN_S:
                    self._save_reply()
                if (self.idle_release_s is not None and self.has_focus and self.done.is_set()
                        and now >= self.play_until + self.idle_release_s):
                    self._release()
                continue
            try:
                self._play_pcm(pcm)
            except Exception:  # noqa: BLE001 -- a failed reply must not kill the speaker
                log.exception("[voice] speaker playback failed")
            finally:
                self.q.task_done()

    def _play_pcm(self, pcm: bytes) -> None:
        gen = self.cancel_gen
        if not self.has_focus:
            t0 = time.perf_counter()
            if not self._focus(self.Req, REQUEST_FOCUS):
                raise RuntimeError("HAL did not grant audio focus")
            self.has_focus, self.token = True, self.token + 1
            self.play_until = time.time()
            log.info("[voice] focus   granted in %.0f ms", 1e3 * (time.perf_counter() - t0))
        if self.play_until <= time.time():  # speaker idle: this chunk starts a new utterance
            self._first_audio_at = time.time()
        for i in range(0, len(pcm), CHUNK):
            chunk = pcm[i:i + CHUNK]
            ahead = self.play_until - time.time()
            if ahead > LEAD_S:
                time.sleep(ahead - LEAD_S)
            if self.paused or self.cancel_gen != gen:
                self._tail()
            while self.paused and self.cancel_gen == gen:  # barge-in being decided: hold
                time.sleep(0.01)
                self.play_until = max(self.play_until, time.time())
            if self.cancel_gen != gen:  # barge-in while we waited: drop the rest
                return
            if self.gain != 1.0:
                chunk = (np.frombuffer(chunk, dtype="<i2") * self.gain).astype("<i2").tobytes()
            self._publish(chunk)

    def _tail(self) -> None:
        """Audio stopping on a non-zero sample pops; follow it with a 10 ms ramp to zero."""
        if self.last == 0 or not self.has_focus:
            self.last = 0
            return
        ramp = (self.last * np.linspace(1.0, 0.0, RATE // 100 + 1)[1:]).astype("<i2")
        self.last = 0
        self._publish(ramp.tobytes())

    def _publish(self, chunk: bytes) -> None:
        if True:
            msg = self.Msg()
            msg.stamps = self.hal.node.get_clock().now().to_msg()
            msg.info.channels, msg.info.sample_rate, msg.info.size = 1, RATE, len(chunk)
            msg.info.sample_format, msg.info.coding_format = "S16LE", "pcm"
            msg.data.data = chunk
            msg.pkg_name, msg.token_id = self.pkg, f"roplay-{self.token}"
            now = time.time()
            gap = now - self.play_until
            if GAP_LOG_S < gap < GAP_WITHIN_S and self.played:  # silence inside this reply
                log.info("[voice] speaker gap %4.0f ms inside the reply (audio arrived late)", 1e3 * gap)
            self.pub.publish(msg)
            self.last = int(np.frombuffer(chunk[-2:], dtype="<i2")[0]) if len(chunk) >= 2 else 0
            t_play = max(self.play_until, now)
            self.play_until = t_play + len(chunk) / (2.0 * RATE)
            self.played.append((t_play, len(chunk) / (2.0 * RATE)))
            if REPLY_WAV_DIR:
                self.rec.append((t_play, chunk))
            if self.on_chunk is not None:
                try:
                    x = np.frombuffer(chunk, dtype="<i2").astype(np.float32) / 32768.0
                    self.on_chunk(t_play, float(np.sqrt(np.mean(x * x))) if len(x) else 0.0)
                except Exception:  # noqa: BLE001 -- the face must never stop the voice
                    log.exception("[voice] on_chunk hook failed")

    def _save_reply(self) -> None:
        """The reply just finished, as played: chunks at their play times, silence where audio was late."""
        rec, self.rec = self.rec, []
        try:
            import wave

            t0, out, at = rec[0][0], bytearray(), 0
            for t, pcm in rec:
                pos = int(round((t - t0) * RATE)) * 2
                if pos > at:
                    out += bytes(pos - at)
                    at = pos
                out += pcm
                at += len(pcm)
            os.makedirs(REPLY_WAV_DIR, exist_ok=True)
            name = time.strftime("reply_%Y%m%d_%H%M%S", time.localtime(t0)) + f"_{int(t0 * 1000) % 1000:03d}.wav"
            with wave.open(os.path.join(REPLY_WAV_DIR, name), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes(bytes(out))
            log.info("[voice] replywav %s %.2f s", name, len(out) / (2.0 * RATE))
            old = sorted(f for f in os.listdir(REPLY_WAV_DIR) if f.startswith("reply_") and f.endswith(".wav"))
            for f in old[:-KEEP_WAVS]:
                os.remove(os.path.join(REPLY_WAV_DIR, f))
        except Exception:  # noqa: BLE001 -- a debug copy, never a reason to stop talking
            log.exception("[voice] reply wav not saved")

    def _release(self) -> None:
        if not self.has_focus:
            return
        req = self.Abandon.Request()
        req.focus_requester.pkg_name = self.pkg
        req.focus_requester.priority = self.priority
        req.focus_requester.priority_weight = 0
        self.hal.call_nowait(self.Abandon, ABANDON_FOCUS, req)
        self.has_focus = False
