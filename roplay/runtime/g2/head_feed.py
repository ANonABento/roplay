"""The sight lane's head-camera frames on the real G2 (design W5 in docs/research/brain_skills_design.md).

One camera owner: the voice process's own GDK Camera, `RealG2.head_camera()` -- the one the in-hand check reads its
head depth from -- never a second Camera in this process. Each read, at the lane's rate (glance_policy.yaml
near.rate_hz) and only while the lane looks (the head free and still, the arms still: roplay.social.head_owner and
SightLane.tick):

    colour  get_latest_image(kHeadColor, 0)               the newest frame now, or none (console/feed.py's poll)
    depth   get_nearest_image(kHeadDepth, colour stamp)   the depth frame of that moment (cam_snap.py's pairing;
                                                          registered to colour by the driver: the same pixel grid)
    joints  the GDK Robot's joint states, read right after (for the own-body mask; the head is still by then)

decoded as capture_view.py does (raw RGB or JPEG; Z16 or PNG) into the lane's (t, rgb) and near_gate.DepthFrame,
stamped on the lane's clock at the read (the camera's own stamps are another machine's clock: kept for the stats
only). A pair whose depth is more than `pair_skew_frames` from its colour frame is dropped. Nothing is written,
nothing leaves the process: the lane keeps its own small copies (roplay.orchestrator.sight).

Every number: configs/social/head.yaml `feed`. The robot-day measurements this logs ("[voice] sight   feed: ..."):
frames read per second, decode time, the frames' age (wall clock minus the camera stamp, if the clocks agree).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from roplay.runtime.g2.swallowed import swallowed

log = logging.getLogger("roplay.voice")
NS = 1e9


def _buf(data) -> np.ndarray:
    """The image's bytes as uint8, without a copy when the GDK hands a buffer (console/feed.py writes it as is)."""
    try:
        return np.frombuffer(data, np.uint8)
    except (TypeError, ValueError):
        return np.frombuffer(bytes(data), np.uint8)


def decode_color(im) -> Optional[np.ndarray]:
    """RGB uint8 h x w x 3 from a GDK colour image: raw RGB (h*w*3 bytes) or compressed (JPEG), as capture_view.py
    reads them."""
    import cv2

    b, h, w = _buf(im.data), int(im.height), int(im.width)
    if b.size == h * w * 3:
        return b.reshape(h, w, 3).copy()  # (a copy: the GDK may reuse its buffer while the lane keeps the frame)
    bgr = cv2.imdecode(b, cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def decode_depth(im) -> Optional[np.ndarray]:
    """uint16 h x w from a GDK depth image: raw Z16 or PNG (capture_view.py `_depth`)."""
    import cv2

    b, h, w = _buf(im.data), int(im.height), int(im.width)
    if b.size == h * w * 2:
        return b.view("<u2").reshape(h, w).copy()
    d = cv2.imdecode(b, cv2.IMREAD_UNCHANGED)
    return None if d is None or d.dtype != np.uint16 else d


@dataclass
class FeedConfig:
    color_wait_ms: float
    depth_wait_ms: float
    max_skew_s: float
    stats_every_s: float
    depth_scale_m: float

    @classmethod
    def from_config(cls, feed: Dict, depth_rate_hz: float, depth_scale_m: float) -> "FeedConfig":
        """head.yaml `feed`, with the head depth camera's rate and scale from the robot profile."""
        period = 1.0 / float(depth_rate_hz)
        return cls(float(feed["color_wait_ms"]), float(feed["depth_wait_frames"]) * period * 1e3,
                   float(feed["pair_skew_frames"]) * period, float(feed["stats_every_s"]), float(depth_scale_m))


@dataclass
class FeedStats:
    reads: int = 0
    frames: int = 0  # new pairs handed to the lane
    no_color: int = 0
    same: int = 0  # the colour frame had not changed since the last read
    no_depth: int = 0
    skewed: int = 0
    bad: int = 0  # could not decode
    decode_ms: List[float] = field(default_factory=list)
    age_ms: List[float] = field(default_factory=list)
    since: float = 0.0

    def line(self, now: float) -> str:
        span = max(1e-9, now - self.since)

        def q(xs: List[float], p: float) -> str:
            return f"{np.percentile(xs, p):.0f}" if xs else "-"
        return (f"feed: {self.frames / span:.1f} frames/s ({self.frames} in {span:.0f} s, {self.reads} reads: "
                f"{self.same} same, {self.no_color} no colour, {self.no_depth} no depth, {self.skewed} skewed, "
                f"{self.bad} undecodable); decode {q(self.decode_ms, 50)}/{q(self.decode_ms, 90)} ms p50/p90; "
                f"age {q(self.age_ms, 50)}/{q(self.age_ms, 90)} ms p50/p90 (wall - camera stamp)")


class HeadFeed:
    """(t, rgb) and the DepthFrame of the same read for SightLane (`frames` then `depth`, as the lane calls them).

    camera: get_latest_image(kind, wait_ms) / get_nearest_image(kind, stamp_ns, wait_ms) (a GDK Camera);
    kinds: (colour, depth) camera types; joints() -> {name: rad} (all joints: the own-body mask needs the arms)."""

    def __init__(self, camera, kinds: Tuple[Any, Any], joints: Callable[[], Dict[str, float]], cfg: FeedConfig,
                 clock: Callable[[], float] = time.monotonic, wall: Callable[[], float] = time.time):
        self.cam, (self.k_color, self.k_depth), self.joints, self.cfg = camera, kinds, joints, cfg
        self.clock, self.wall = clock, wall
        self.lock = threading.Lock()  # one read at a time on the shared Camera
        self._last_stamp: Optional[int] = None
        self._depth = None
        self.stats = FeedStats(since=clock())

    def _get(self, fn, *a):
        try:
            return fn(*a)
        except RuntimeError:  # the GDK's "Failed to get latest image": nothing received yet (console/feed.py)
            return None

    def frames(self) -> Optional[Tuple[float, np.ndarray]]:
        """The newest colour frame and, kept for `depth()`, its depth and joints; None: nothing new."""
        from roplay.social.near_gate import DepthFrame

        st = self.stats
        st.reads += 1
        self._depth = None
        with self.lock:
            col = self._get(self.cam.get_latest_image, self.k_color, self.cfg.color_wait_ms)
            if col is None:
                st.no_color += 1
                return self._maybe_log(None)
            stamp = int(col.timestamp_ns)
            if stamp == self._last_stamp:
                st.same += 1
                return self._maybe_log(None)
            dep = self._get(self.cam.get_nearest_image, self.k_depth, stamp, self.cfg.depth_wait_ms)
            joints = self.joints()
        t, wall = self.clock(), self.wall()
        self._last_stamp = stamp
        if dep is None:
            st.no_depth += 1
            return self._maybe_log(None)
        if abs(int(dep.timestamp_ns) - stamp) / NS > self.cfg.max_skew_s:
            st.skewed += 1
            return self._maybe_log(None)
        t0 = time.perf_counter()
        rgb, raw = decode_color(col), decode_depth(dep)
        if rgb is None or raw is None:
            st.bad += 1
            return self._maybe_log(None)
        st.decode_ms.append((time.perf_counter() - t0) * 1e3)
        st.age_ms.append((wall - stamp / NS) * 1e3)
        st.frames += 1
        self._depth = DepthFrame(t, raw.astype(np.float32) * self.cfg.depth_scale_m, raw, dict(joints))
        return self._maybe_log((t, rgb))

    def depth(self):
        """The depth frame read with the last `frames()` (None when that read gave no pair)."""
        return self._depth

    def _maybe_log(self, out):
        now = self.clock()
        if now - self.stats.since >= self.cfg.stats_every_s:
            self.log_stats(now)
        return out

    def log_stats(self, now: Optional[float] = None) -> str:
        """One "[voice] sight   feed: ..." line (plain text: the console's sight records are JSON lines) and a new
        window of counts."""
        now = self.clock() if now is None else now
        line = self.stats.line(now)
        log.info("[voice] sight   %s", line)
        self.stats = FeedStats(since=now)
        return line


class DepthFeed:
    """The head depth alone, for the base's watches (floor watch, follow's tracker): `()` -> perception.eyes.scene
    HeadFrames (colour None, one depth, the joints read with it) or None (nothing received yet).

    12-17 (nav check over its watch budget on the Thor): HeadFeed.frames decoded the colour frame (a JPEG) and made a
    float copy of the depth on every watch tick, for a watch that reads the depth only. This reads the newest depth
    frame, decodes it only when its camera stamp is new (the joints too), and otherwise hands back the same HeadFrames
    object: the floor watch keys its lift on that object and stamps it at the first read, so a camera that stops
    sending still ages out (floor_watch.FRAME_MAX_AGE) exactly as before."""

    def __init__(self, camera, k_depth, joints: Callable[[], Dict[str, float]], wait_ms: float = 0.0,
                 lock: Optional[Any] = None, clock: Callable[[], float] = time.monotonic,
                 lag_s: Optional[float] = None):
        from roplay.runtime.navigation.floor_watch import HEAD_LAG_S, JointLog

        self.cam, self.k_depth, self.joints, self.wait_ms = camera, k_depth, joints, float(wait_ms)
        self.lock = lock if lock is not None else threading.Lock()
        self.clock = clock
        self._stamp: Optional[int] = None
        self._out = None
        self.decoded = 0  # new frames decoded (tests, stats)
        # nav-floor-scorecard: the head's joints at each frame's exposure (floor_watch.JointLog / HEAD_LAG_S): every read
        # logs the head's joints; a new frame gets `exposure_joints` (the joints LAG_S before it arrived; its arrival
        # from its camera stamp + the least read-minus-stamp seen lately, the camera's clock being another machine's)
        # and `head_rate`. The floor watch lifts with those; the frame's own `joints` stay the ones read with it.
        self.lag_s = HEAD_LAG_S if lag_s is None else float(lag_s)
        self.jlog = JointLog()
        self._offs: List[float] = []  # read time - camera stamp (s), the last few frames

    def _exposure(self, f, stamp_ns: int, now: float, joints: Dict[str, float]) -> None:
        off = now - stamp_ns / NS
        if self._offs and abs(off - min(self._offs)) > 1.0:  # a clock jump: start over
            self._offs = []
        self._offs = (self._offs + [off])[-60:]
        arrived = stamp_ns / NS + min(self._offs)
        t = arrived - self.lag_s
        q = self.jlog.at(t)
        if q is None:
            return
        from roplay.runtime.navigation.floor_watch import HEAD_PITCH_J, HEAD_YAW_J

        f.exposure_joints = dict(joints, **{HEAD_PITCH_J: q[0], HEAD_YAW_J: q[1]})
        f.head_rate = self.jlog.rate(t)

    def __call__(self):
        from roplay.perception.eyes.scene import HeadFrames

        with self.lock:
            try:
                im = self.cam.get_latest_image(self.k_depth, self.wait_ms)
            except RuntimeError:  # nothing received yet (as HeadFeed._get)
                im = None
            now = self.clock()
            try:
                joints = dict(self.joints() or {})  # (every read: the joint log the exposure joints come from)
                self.jlog.add_joints(now, joints)
            except Exception:  # noqa: BLE001 -- no joints this read: the frame keeps the last ones, no exposure joints
                joints = None
            if im is None:
                return self._out
            stamp = int(im.timestamp_ns)
            if stamp == self._stamp:
                return self._out
            raw = decode_depth(im)
            if raw is None:
                return self._out
            if joints is None:
                joints = dict(self.joints() or {})
            f = HeadFrames(None, [raw], joints)
            try:
                self._exposure(f, stamp, now, joints)
            except Exception as swx:  # noqa: BLE001 -- the frame as read (the floor fit still takes the tilt out)
                swallowed("head feed: exposure check of a depth frame", swx)
            self._stamp, self._out = stamp, f
            self.decoded += 1
            return self._out

    def new_only(self) -> Callable[[], Any]:
        """A reader of this feed that gives each frame once and None until the next (HeadFeed.frames' own semantics:
        follow's tracker, which has no age check of its own, never re-reads an old frame)."""
        seen = {"f": None}

        def read():
            f = self()
            if f is None or f is seen["f"]:
                return None
            seen["f"] = f
            return f
        return read


def depth_feed(robot, cfg: Optional[Dict] = None) -> DepthFeed:
    """The DepthFeed on a RealG2-like robot (its head Camera, its cam_lock if any; head.yaml's get_latest wait)."""
    from roplay.social.head_owner import load_head_config

    cfg = cfg or load_head_config()
    g = robot.g2.g
    return DepthFeed(robot.head_camera(), g.CameraType.kHeadDepth, gdk_joints(robot),
                     float(cfg["feed"]["color_wait_ms"]), getattr(robot, "cam_lock", None))


def gdk_joints(robot) -> Callable[[], Dict[str, float]]:
    """All joint positions from RealG2's GDK Robot handle (as RealG2.sees_in_hand reads them)."""
    return lambda: {n: s["position"] for n, s in robot.g2.joints(robot.robot).items()}


def real_feed(robot, cfg: Optional[Dict] = None) -> HeadFeed:
    """The feed on a RealG2 (its one head Camera: RealG2.head_camera). Raises if the robot has none."""
    from roplay.social.head_owner import load_head_config

    cfg = cfg or load_head_config()
    g = robot.g2.g
    spec = robot.profile.cameras["head_depth"]
    fc = FeedConfig.from_config(cfg["feed"], spec.rate_hz, spec.depth_scale_m)
    feed = HeadFeed(robot.head_camera(), (g.CameraType.kHeadColor, g.CameraType.kHeadDepth), gdk_joints(robot), fc)
    lock = getattr(robot, "cam_lock", None)
    if lock is not None:  # one read at a time on the shared Camera, with the drop check's frames (head_depth_frame)
        feed.lock = lock
    return feed
