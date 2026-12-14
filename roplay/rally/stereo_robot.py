"""The head stereo pair on the robot -> StereoTracker (runs on the Thor, beside the rally).

    src = GdkStereoSource(tracker, now=robot.now)        # robot.now: RealG2's clock (monotonic)
    src.start()                                          # a thread: each new left frame + its right twin
    ...                                                  # rally.tracker = tracker (poll as usual)
    src.stop()

Pairs: the newest left image, then the right image nearest its stamp (GDK get_nearest_image), kept only
within PAIR_TOL_S. Stamps: camera ns -> the robot clock (`to_robot`): if they read as wall-clock time
they're shifted by (robot clock - wall clock) now; otherwise by the smallest (read time - stamp) seen
(transport's floor). Robot day stage 1 checks which (docs/research/ping_pong_robot_day.md).

`record_dir`: also save every pair (JPEG bytes as received + stamps) -- stage 1's recordings, replayed
offline with `replay()` through the same tracker. Nothing here moves the robot or touches the motion gate.

Untested on the robot: written against the GDK calls the console feed uses (roplay/runtime/g2/console/
feed.py: Camera([...]), get_latest_image, get_nearest_image, get_camera_intrinsic) and tested with a fake
GDK serving twin-rendered frames (tests/test_rally_stereo.py).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, Optional, Tuple

from roplay.rally.stereo import StereoTracker

PAIR_TOL_S = 0.005  # left / right stamps this close (the pair is hardware-synced or it isn't usable)
POLL_S = 0.002


def read_intrinsics(g, cam) -> Dict[str, dict]:
    """Both stereo cameras' lens from the GDK, as StereoRig.from_robot wants it."""
    out = {}
    for side, t in (("left", g.CameraType.kHeadStereoLeft), ("right", g.CameraType.kHeadStereoRight)):
        k = cam.get_camera_intrinsic(t)
        im = cam.get_latest_image(t, 0.0)
        out[side] = {"intrinsic": [float(v) for v in k.intrinsic], "distortion": [float(v) for v in k.distortion][:5],
                     "size": [int(im.width), int(im.height)]}
    return out


class GdkStereoSource:
    def __init__(self, tracker: StereoTracker, now: Callable[[], float], gdk=None, cam=None,
                 record_dir: Optional[str] = None):
        if gdk is None:
            import agibot_gdk as gdk  # on the Thor (system python)
        self.g, self.tracker, self.now = gdk, tracker, now
        self.L, self.R = gdk.CameraType.kHeadStereoLeft, gdk.CameraType.kHeadStereoRight
        self.cam = cam if cam is not None else gdk.Camera([self.L, self.R])
        self.last_ns: Optional[int] = None
        from roplay.rally.robot_rig import StampClock

        self.clock = StampClock(now)  # camera ns -> the robot clock (wall-clock stamps, or the transport floor)
        self.pairs = self.unpaired = 0
        self.errors: list = []
        self.rec = Path(record_dir) if record_dir else None
        if self.rec:
            self.rec.mkdir(parents=True, exist_ok=True)
            self._index = open(self.rec / "index.jsonl", "a")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def to_robot(self, stamp_ns: int) -> float:
        return self.clock(stamp_ns)

    def step(self) -> bool:
        """One look: a new left frame -> its right twin -> the tracker. True if a pair went in."""
        try:
            left = self.cam.get_latest_image(self.L, 0.0)
        except RuntimeError:  # nothing received yet
            return False
        if left is None or left.timestamp_ns == self.last_ns:
            return False
        self.last_ns = left.timestamp_ns
        try:
            right = self.cam.get_nearest_image(self.R, left.timestamp_ns, 20)
        except RuntimeError:
            right = None
        if right is None or abs(right.timestamp_ns - left.timestamp_ns) * 1e-9 > PAIR_TOL_S:
            self.unpaired += 1
            return False
        stamp = self.to_robot(left.timestamp_ns)
        lb, rb = bytes(left.data), bytes(right.data)
        if self.rec:
            n = self.pairs
            (self.rec / f"{n:06d}_l.jpg").write_bytes(lb)
            (self.rec / f"{n:06d}_r.jpg").write_bytes(rb)
            self._index.write(json.dumps({"n": n, "stamp": stamp, "ns_l": left.timestamp_ns,
                                          "ns_r": right.timestamp_ns, "read": self.now()}) + "\n")
        self.tracker.submit(stamp, lb, rb)
        self.pairs += 1
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if not self.step():
                    time.sleep(POLL_S)
            except Exception as e:  # noqa: BLE001 -- a bad frame mustn't end the eyes; the errors are reported
                self.errors.append(f"{type(e).__name__}: {e}")
                if len(self.errors) > 1000:
                    del self.errors[:500]
                time.sleep(0.01)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="stereo", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        if self.rec:
            self._index.close()


def recorded_pairs(record_dir: str) -> Iterator[Tuple[float, bytes, bytes]]:
    d = Path(record_dir)
    for line in (d / "index.jsonl").read_text().splitlines():
        r = json.loads(line)
        yield r["stamp"], (d / f"{r['n']:06d}_l.jpg").read_bytes(), (d / f"{r['n']:06d}_r.jpg").read_bytes()


def replay(record_dir: str, tracker: StereoTracker):
    """A stage-1 recording through the tracker offline: [(stamp, observation or None)]."""
    return [(s, tracker.submit(s, lb, rb)) for s, lb, rb in recorded_pairs(record_dir)]
