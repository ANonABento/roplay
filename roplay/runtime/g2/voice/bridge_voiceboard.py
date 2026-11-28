"""Runs ON THE VOICE BOARD (AISpeech RK3588S, Ubuntu 22.04, ROS 2 humble + aimdk_msgs).

Subscribes (BEST_EFFORT -- the publisher is best-effort; a RELIABLE reader gets nothing) to the vendor's noise-reduced, echo-cancelled mic stream /agent/process_audio_output
(published after a wake word, with voice-activity flags) and forwards every frame to the Thor
over TCP. Reconnects forever. The Thor side is ``audio_in.G2AudioIn``.

Deploy + start (from the Thor) -- or use bridge_voiceboard.sh start/stop/status:
    adb -s 10.42.0.111:5555 push wire.py bridge_voiceboard.py /agibot/data/roplay/
    adb -s 10.42.0.111:5555 shell 'cd /agibot/data/roplay && bash -c "
        source /opt/ros/humble/setup.bash
        source /agibot/software/hal_audio/share/aimdk_msgs/local_setup.bash
        ROS_DOMAIN_ID=4 ROS_DISCOVERY_SERVER=10.42.1.101:11811 ROS_SUPER_CLIENT=TRUE RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
        nohup python3 bridge_voiceboard.py > bridge.log 2>&1 &"'

The payload format is not documented; --rate/--channels stamp what we believe it is
(16 kHz mono PCM16). The first robot test checks this by playing a captured turn back.
"""

import argparse
import queue
import socket
import threading
import time

import rclpy
from aimdk_msgs.msg import AudioCapture, ProcessedAudioOutput
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from wire import PORT, pack

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="10.42.0.101")
ap.add_argument("--port", type=int, default=PORT)
ap.add_argument("--rate", type=int, default=16000)
ap.add_argument("--channels", type=int, default=1)
ap.add_argument("--source", choices=["processed", "raw"], default="processed",
                help="processed: the vendor's AEC/denoised, VAD-flagged stream -- published only "
                     "when the agent's run_mode is only_voice (agent_mode.py). raw (experimental): "
                     "/aima/hal/audio/capture, 16 kHz S16LE x6 (4 mics + 2 speaker reference)")
ap.add_argument("--topic", default=None)
args = ap.parse_args()

frames: "queue.Queue[bytes]" = queue.Queue(maxsize=2000)  # ~60 s; drop oldest if the Thor is away


class Tap(Node):
    def __init__(self):
        super().__init__("roplay_audio_bridge")
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
        if args.source == "raw":
            self.create_subscription(AudioCapture, args.topic or "/aima/hal/audio/capture", self.cb_raw, qos)
        else:
            self.create_subscription(ProcessedAudioOutput, args.topic or "/agent/process_audio_output", self.cb, qos)
        self.n = 0

    def _put(self, f):
        if frames.full():
            frames.get_nowait()
        frames.put_nowait(f)
        self.n += 1

    def cb_raw(self, m):  # VAD_NONE: turn-taking is decided on the Thor
        self._put(pack(0, int(m.info.sample_rate) or 16000, int(m.info.channels) or 6, 0, time.time(),
                       bytes(m.data.data)))

    def cb(self, m):
        self._put(pack(int(m.audio_vad_state.value), args.rate, args.channels, int(m.stream_id), time.time(),
                       bytes(m.audio_data)))


def sender():
    while True:
        try:
            with socket.create_connection((args.host, args.port), timeout=5) as s:
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print(f"connected to {args.host}:{args.port}", flush=True)
                while True:
                    s.sendall(frames.get())
        except OSError as ex:
            print(f"thor not reachable ({ex}); retry in 2 s", flush=True)
            time.sleep(2)


threading.Thread(target=sender, daemon=True).start()
rclpy.init()
node = Tap()
last = time.time()
while rclpy.ok():
    rclpy.spin_once(node, timeout_sec=0.5)
    if time.time() - last > 30:
        print(f"frames so far: {node.n}, queued: {frames.qsize()}", flush=True)
        last = time.time()
