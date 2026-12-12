"""The audio front-end, ON THE VOICE BOARD (RK3588S): mics in, turns out -- so the Thor spends
nothing on audio but speech-to-text and the end-of-turn model.

    HAL capture (4 mics + 2 speaker reference, 16 kHz)
      -> Mvdr beam + RLS echo canceller            (linear: keeps the customer's words)
      -> DTLN-aec 128 on the beam output           (residual echo: the barge-in detector hears it)
      -> Silero VAD x3 (mic mix / beam / residual) -> segment.Segmenter
      -> agc.TurnGain on the turn audio only     (STT level; --agc off = as recorded)
      -> events to the Thor (front_link.BoardFront): barge / begin / audio / end + log lines

The Thor answers end-of-turn questions (Smart Turn on its GPU) and says when a reply is paused
on the customer (end the turn at the first pause). Measured on the board (one A76 core):
beam + echo 2.4%, DTLN 128 9.9%; Silero ~1% each.

Run (board, as root; ``front_board.sh`` wraps it):
    PYTHONPATH=/agibot/data/roplay/pylib_tfl:/agibot/data/roplay/src python3 -m \\
        roplay.runtime.g2.voice.front_board --host 10.42.0.101
Offline (no ROS, a 6-channel S16 recording, as fast as it goes):
    python -m roplay.runtime.g2.voice.front_board --replay overlap.s16 --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import os
import queue
import socket
import threading
import time
from typing import Optional

import numpy as np

from roplay.runtime.g2.voice.agc import add_agc_arg
from roplay.runtime.g2.voice.wire import EV_PORT, pack_event, read_event, recv_exact_fn

log = logging.getLogger("roplay.voice")
HERE = "/agibot/data/roplay"


class Link:
    """Client to the Thor. Never blocks the audio path: events queue (bounded) and are dropped
    while the Thor is away; reconnects forever."""

    def __init__(self, host: str, port: int = EV_PORT):
        self.addr = (host, port)
        self.q: "queue.Queue[bytes]" = queue.Queue(maxsize=500)
        self.up = False
        self.quick = False  # Thor: a reply is paused on this turn -> end it at the first pause
        self._ep: dict = {}
        self._ep_cv = threading.Condition()
        self.sock: Optional[socket.socket] = None
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="front-link")
        self._thread.start()

    def close(self, timeout: float = 3.0) -> None:
        """Stop reconnecting and end the threads (tests; the board process just exits)."""
        self._closed.set()
        s = self.sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self._thread.join(timeout)

    def send(self, msg: dict, pcm: bytes = b"") -> None:
        if not self.up:
            return
        msg["tw"] = time.time()
        try:
            self.q.put_nowait(pack_event(msg, pcm))
        except queue.Full:
            pass

    def _run(self) -> None:
        while not self._closed.is_set():
            try:
                s = socket.create_connection(self.addr, timeout=3.0)
            except OSError:
                self._closed.wait(1.0)
                continue
            s.settimeout(None)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock, self.up = s, True
            while not self.q.empty():
                self.q.get_nowait()
            print(f"[front] connected to {self.addr[0]}:{self.addr[1]}", flush=True)
            reader = threading.Thread(target=self._read, args=(s,), daemon=True)
            reader.start()
            if self._closed.is_set():  # closed while connecting: the shutdown missed this socket
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            try:
                while reader.is_alive():
                    try:
                        b = self.q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    s.sendall(b)
            except OSError:
                pass
            self.up = False
            self.quick = False
            try:
                s.close()
            except OSError:
                pass
            reader.join(1.0)
            if self._closed.is_set():
                return
            print("[front] disconnected; retrying", flush=True)
            self._closed.wait(0.5)

    def _read(self, s: socket.socket) -> None:
        rx = recv_exact_fn(s)
        try:
            while True:
                m, _ = read_event(rx)
                if m.get("k") == "quick":
                    self.quick = bool(m.get("on"))
                elif m.get("k") == "ep":
                    with self._ep_cv:
                        self._ep[m["n"]] = float(m.get("p", 0.0))
                        self._ep_cv.notify_all()
        except (EOFError, OSError, ValueError):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def ask_endpoint(self, sid: int, timeout: float) -> Optional[float]:
        if not self.up:
            return None
        n = f"{sid}:{time.monotonic():.6f}"
        self.send({"k": "ep", "sid": sid, "n": n})
        deadline = time.monotonic() + timeout
        with self._ep_cv:
            while n not in self._ep:
                left = deadline - time.monotonic()
                if left <= 0:
                    return None
                self._ep_cv.wait(left)
            return self._ep.pop(n)


class RemoteEndpoint:
    """``Segmenter.endpoint`` answered by the Thor (Smart Turn on its GPU, on the turn audio it
    already has). No answer in ``timeout_s`` -> 0 (keep waiting; the hard end still applies)."""

    def __init__(self, link: Link, timeout_s: float = 0.3):
        self.link, self.timeout_s, self.seg = link, timeout_s, None

    def __call__(self, audio: np.ndarray) -> float:
        if not self.link.up:  # nobody to transcribe it anyway
            return 0.0
        p = self.link.ask_endpoint(self.seg.sid, self.timeout_s)
        if p is None:
            log.warning("[voice] endturn no answer from the Thor in %.0f ms", 1e3 * self.timeout_s)
            return 0.0
        return p


class LinkLog(logging.Handler):
    """Our [voice] log lines go to the Thor's log too (it prints them as [board])."""

    def __init__(self, link: Link):
        super().__init__(logging.INFO)
        self.link = link

    def emit(self, record):
        try:
            self.link.send({"k": "log", "lvl": record.levelno, "msg": record.getMessage()})
        except Exception:  # noqa: BLE001
            pass


def make_sink(link: Link, seg_ref: list, beam, save_every_s: float = 60.0):
    last_save = [time.time()]

    def sink(kind, *a):
        sid = seg_ref[0].sid
        if kind == "barge":
            link.send({"k": "barge", "sid": a[0], "t": a[1], "how": a[2] if len(a) > 2 else "speech"})
        elif kind == "begin":
            link.send({"k": "begin", "sid": a[0], "t": a[1]})
        elif kind == "audio":
            link.send({"k": "audio", "sid": sid}, np.asarray(a[0].samples, "<f4").tobytes())
        elif kind == "end":
            u = a[0]
            link.send({"k": "end", "sid": u.stream_id, "t0": u.t_begin, "t1": u.t_end,
                       "sil": round(u.silence_ms), "why": u.end_reason},
                      np.asarray(u.audio.samples, "<f4").tobytes())
            if beam is not None and time.time() - last_save[0] > save_every_s:
                last_save[0] = time.time()
                try:
                    beam.save()
                except OSError as e:
                    log.warning("[voice] beam    state not saved: %s", e)
    return sink


def build(args, link: Link):
    from roplay.runtime.g2.voice.agc import maybe_agc
    from roplay.runtime.g2.voice.segment import Mvdr, Segmenter, silero_prob

    beam = Mvdr(state_path=args.state)
    residual, res_prob = None, None
    if args.dtln:
        from roplay.runtime.g2.voice.dtln_aec import DtlnAec

        residual, res_prob = DtlnAec(args.dtln), silero_prob(args.silero)
    endpoint = RemoteEndpoint(link)
    seg_ref: list = [None]
    # the gain goes on the turn audio only, after the segmenter's decisions (agc.py)
    sink = maybe_agc(make_sink(link, seg_ref, beam), getattr(args, "agc", "on"))
    seg = Segmenter(sink, prob=silero_prob(args.silero), beam=beam, endpoint=endpoint,
                    residual=residual, res_prob=res_prob)
    seg.learn_prob = silero_prob(args.silero)
    seg_ref[0] = endpoint.seg = seg
    seg.quick_end = lambda: link.quick
    return seg, beam


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.42.0.101", help="the Thor (voice VLAN)")
    ap.add_argument("--port", type=int, default=EV_PORT)
    ap.add_argument("--state", default=f"{HERE}/mvdr_state.npz", help="beam + echo model (kept warm across restarts)")
    ap.add_argument("--dtln", default=f"{HERE}/models/dtln_aec_128", help="DTLN-aec prefix; '' = off")
    ap.add_argument("--silero", default=f"{HERE}/models/silero_vad.onnx")
    ap.add_argument("--log", default=f"{HERE}/front.log")
    ap.add_argument("--replay", default=None, help="6-ch S16 file instead of the HAL (offline test)")
    ap.add_argument("--speed", type=float, default=0.0, help="replay pace (1 = real time, 0 = flat out)")
    add_agc_arg(ap)
    args = ap.parse_args(argv)

    handlers = [logging.StreamHandler()]
    if args.log:
        handlers.append(logging.handlers.RotatingFileHandler(args.log, maxBytes=5 << 20, backupCount=2))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=handlers)
    link = Link(args.host, args.port)
    logging.getLogger("roplay.voice").addHandler(LinkLog(link))
    seg, beam = build(args, link)
    cpu0, wall0 = os.times(), time.time()

    def heartbeat():
        nonlocal cpu0, wall0
        c, w = os.times(), time.time()
        if w - wall0 >= 30:
            used = (c.user + c.system) - (cpu0.user + cpu0.system)
            log.info("[voice] front   cpu %.1f%% of one core, link %s", 100 * used / (w - wall0),
                     "up" if link.up else "DOWN")
            cpu0, wall0 = c, w

    if args.replay:
        x = np.fromfile(args.replay, "<i2")
        for _ in range(50):  # wait for the Thor side
            if link.up:
                break
            time.sleep(0.1)
        step, t0 = 480 * 6, time.time()
        for i in range(0, len(x) - step + 1, step):
            t = t0 + i / 6 / 16000
            if args.speed > 0:
                time.sleep(max(0.0, t0 + (t - t0) / args.speed - time.time()))
            seg.feed(16000, 6, t, x[i:i + step].tobytes())
        time.sleep(1.0)
        return

    import rclpy
    from aimdk_msgs.msg import AudioCapture
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    rclpy.init()
    node = Node("roplay_front")
    qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

    def cb(m):
        seg.feed(int(m.info.sample_rate) or 16000, int(m.info.channels) or 6, time.time(), bytes(m.data.data))
        heartbeat()

    node.create_subscription(AudioCapture, "/aima/hal/audio/capture", cb, qos)
    log.info("[voice] front   on the voice board: beam + echo%s%s, Thor %s:%d", " + DTLN" if args.dtln else "",
             " + AGC" if args.agc == "on" else "", args.host, args.port)
    try:
        rclpy.spin(node)
    finally:
        beam.save()


if __name__ == "__main__":
    main()
