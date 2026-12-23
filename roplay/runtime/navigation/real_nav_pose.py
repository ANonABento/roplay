"""Where the base is and what we send it: the pose / speed estimators (PoseTrack, PoseWatch), the timing budgets and
the twist link with its watchdog (split out of real_nav.py, which re-exports them)."""

from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.base_limits import SMART_TIMEOUT_S
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.vendor_nav import LOC_OK, VendorNav
from roplay.runtime.navigation.real_nav_settings import (BUDGET_KEEP, CMD_KEEP, CRUISE_MIN, CRUISE_S, CRUISE_TOL,
                                                         LOC_CONF_MIN, POSE_HZ, POSE_STALE_S, SPEED_FIT_S, SPEED_GAP_S,
                                                         SPEED_GUARD_S, SPEED_HOLD_S, SPEED_WINDOW_S, STILL_SPEED,
                                                         WATCHDOG_STALL_S, tuned)


def fit_speed(h: Sequence[Tuple[float, Pose]], window: float) -> Optional[float]:
    """|v| of a least-squares line through the (t, pose) samples of the last `window` s (None: under 3 samples)."""
    if len(h) < 3:
        return None
    t1 = h[-1][0]
    w = [(t, p) for t, p in h if t1 - t <= window]
    if len(w) < 3:
        return None
    t = np.array([x[0] for x in w], float)
    if t[-1] - t[0] <= 1e-6:
        return None
    xy = np.array([x[1][:2] for x in w], float)
    tc = t - t.mean()
    den = float(tc @ tc)
    return float(math.hypot(*(tc @ (xy - xy.mean(axis=0)) / den)))


def fit_velocity(h: Sequence[Tuple[float, Pose]], window: float) -> Tuple[float, float]:
    """Map-frame (vx, vy) of a least-squares line through the newest sample and every sample back to the newest one at
    least `window` s before it (all of them when none is that old); (0, 0) with under 2 samples."""
    if len(h) < 2:
        return 0.0, 0.0
    t1 = h[-1][0]
    i = 0
    for k in range(len(h) - 1, -1, -1):
        if t1 - h[k][0] >= window:
            i = k
            break
    w = h[i:]
    t = np.array([x[0] for x in w], float)
    tc = t - t.mean()
    den = float(tc @ tc)
    if den <= 1e-12:
        return 0.0, 0.0
    xy = np.array([x[1][:2] for x in w], float)
    v = tc @ (xy - xy.mean(axis=0)) / den
    return float(v[0]), float(v[1])


class PoseTrack:
    """One pose series for speeds (the map pose, the odometry), each output of the source once.

    With the source's own stamps: a sample per new stamp (a repeated stamp = the same output read again). Without
    (the robot's map pose, 12-17): a pose exactly equal to the last read is the same output read again -- skipped, until
    it has repeated SPEED_HOLD_S (then the base is still, or the source froze: a sample, as before) --, and a new pose
    is placed midway between the previous read (which didn't have it yet) and this one: its time is known to half a
    poll instead of a whole output period. `t_read`: the middle of the read call (our clock)."""

    def __init__(self, maxlen: int):
        self.h: Deque[Tuple[float, Pose]] = collections.deque(maxlen=maxlen)
        self.stamped = False
        self.reads = 0
        self.repeats = 0
        self._last_raw: Optional[Pose] = None
        self._last_read: Optional[float] = None
        self._new_read: Optional[float] = None

    def add(self, t_read: float, pose: Pose, stamp: Optional[float] = None) -> bool:
        """One read; True when it made a sample."""
        self.reads += 1
        prev, self._last_read = self._last_read, t_read
        if (stamp is not None) != self.stamped:  # the source started / stopped giving stamps: a new series
            self.h.clear()
            self.stamped = stamp is not None
        if stamp is not None:
            if self.h and stamp <= self.h[-1][0]:
                self.repeats += 1
                return False
            self.h.append((stamp, pose))
            return True
        same = self._last_raw is not None and tuple(pose) == tuple(self._last_raw)
        self._last_raw = pose
        if same:
            self.repeats += 1
            if self._new_read is not None and t_read - self._new_read >= SPEED_HOLD_S:
                self._new_read = t_read
                self.h.append((t_read, pose))
                return True
            return False
        self._new_read = t_read
        t = 0.5 * (prev + t_read) if prev is not None and 0.0 < t_read - prev <= SPEED_GAP_S else t_read
        if self.h and t <= self.h[-1][0]:
            t = t_read
        self.h.append((t, pose))
        return True

    def velocity(self, window: float = SPEED_WINDOW_S) -> Tuple[float, float]:
        return fit_velocity(list(self.h), window)

    def fit(self, window: float = SPEED_FIT_S) -> Optional[float]:
        return fit_speed(list(self.h), window)


class Budget:
    """ms samples per name; `summary()` -> {name: {n, p50, p95, max}}."""

    def __init__(self):
        self.ms: Dict[str, Deque[float]] = collections.defaultdict(lambda: collections.deque(maxlen=BUDGET_KEEP))
        self.lock = threading.Lock()

    def add(self, name: str, ms: float) -> None:
        with self.lock:
            self.ms[name].append(float(ms))

    def summary(self) -> Dict[str, Dict[str, float]]:
        with self.lock:
            items = {k: sorted(v) for k, v in self.ms.items() if v}
        out = {}
        for k, v in items.items():
            q = lambda f: v[min(len(v) - 1, int(f * (len(v) - 1) + 0.5))]  # noqa: E731
            out[k] = {"n": len(v), "p50": round(q(0.5), 3), "p95": round(q(0.95), 3), "max": round(v[-1], 3)}
        return out


@dataclass
class PoseSample:
    pose: Optional[Pose]
    t: float  # clock() when read
    loc_state: Optional[int] = None
    confidence: Optional[float] = None
    error: Optional[str] = None


class PoseWatch:
    """The map pose on its own thread at `hz`; readers take the last sample (never block on the GDK)."""

    def __init__(self, vendor: VendorNav, clock: Callable[[], float] = time.monotonic, hz: float = POSE_HZ,
                 budget: Optional[Budget] = None, wait: Optional[Callable[[threading.Event, float], bool]] = None,
                 odom: Optional[Callable[[], Optional[Pose]]] = None):
        self.v, self.clock, self.period = vendor, clock, 1.0 / hz
        self.budget = budget or Budget()
        self._wait = wait or (lambda ev, s: ev.wait(s))
        self.last = PoseSample(None, -math.inf, error="not read yet")
        self.hist: Deque[Tuple[float, Pose]] = collections.deque(maxlen=int(hz * 2) + 2)  # every read (map_read)
        # nav4 / 12-17 speed truth: the map pose and the odometry (TF odom: the vendor's chassis odometry, `odom`; with
        # its stamp when `odom_stamped` is set) each output once (PoseTrack), the commands sent (`note_cmd`), and per
        # poll of a drive the speeds and the raw sample (`begin_drive` / `end_drive`, `drive_samples`)
        self.mtrack = PoseTrack(int(hz * 2) + 2)
        self.odom = odom
        self.odom_stamped: Optional[Callable[[], Tuple[Optional[Pose], Optional[float]]]] = None
        self.otrack = PoseTrack(int(hz * 2) + 2)
        self.cmds: Deque[Tuple[float, float, float]] = collections.deque(maxlen=CMD_KEEP)  # (t, |v| meant, wz)
        self._drive: Optional[List[Dict[str, Any]]] = None
        self.drive_samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.polls = 0

    def start(self) -> "PoseWatch":
        if self._thread is None:
            self.poll()
            self._thread = threading.Thread(target=self._run, name="nav-pose", daemon=True)
            self._thread.start()
        return self

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)

    def _run(self) -> None:
        while not self._wait(self._stop, self.period):
            self.poll()

    def poll(self) -> PoseSample:
        t0 = time.perf_counter()
        pose, err, st, conf, stamp = None, None, None, None, None
        ta = self.clock()
        try:
            pose, stamp = self.v.pose_stamped()
            if pose is None:
                err = "get_curr_pose gave nothing readable"
        except Exception as e:  # noqa: BLE001 -- "Slam odom is null" (unlocalised) is a state, not a crash
            err = f"{type(e).__name__}: {e}"[:160]
        t_map = 0.5 * (ta + self.clock())  # the read's middle: a busy Thor's call latency doesn't move the sample
        try:
            st, conf = self.v.loc()
        except Exception as e:  # noqa: BLE001
            err = err or f"get_odom_info: {type(e).__name__}: {e}"[:160]
        self.budget.add("pose_poll_ms", (time.perf_counter() - t0) * 1e3)
        now = self.clock()
        s = PoseSample(pose, now, st, conf, err)
        self.last = s
        self.polls += 1
        if pose is not None:
            self.hist.append((now, pose))
            self.mtrack.add(t_map, pose, stamp)
        o, ostamp, t_odom = None, None, None
        if self.odom is not None or self.odom_stamped is not None:
            t1 = time.perf_counter()
            ta = self.clock()
            try:
                o, ostamp = self.odom_stamped() if self.odom_stamped is not None else (self.odom(), None)
            except Exception:  # noqa: BLE001 -- odometry is a second opinion: a failed read is a missing sample
                o = None
            t_odom = 0.5 * (ta + self.clock())
            self.budget.add("odom_poll_ms", (time.perf_counter() - t1) * 1e3)
            if o is not None:
                self.otrack.add(t_odom, o, ostamp)
        if self._drive is not None and pose is not None:
            row: Dict[str, Any] = dict(self.speeds())
            cmd, cruise = self.command(now)
            row.update(t=now, cmd=cmd, cruise=cruise, raw={
                "t_map": t_map, "map": [round(x, 5) for x in pose], "map_stamp": stamp,
                "t_odom": t_odom, "odom": None if o is None else [round(x, 5) for x in o], "odom_stamp": ostamp,
                "sent": None if cmd is None else cmd / tuned().TWIST_GAIN})
            self._drive.append(row)
        return s

    def note_cmd(self, vx: float, vy: float, wz: float) -> None:
        """A twist we meant (before TWIST_GAIN), as TwistLink sent it."""
        self.cmds.append((self.clock(), math.hypot(vx, vy), wz))

    def command(self, now: float) -> Tuple[Optional[float], bool]:
        """(the speed meant now -- the last command sent --, whether it is steady cruise: every command of the last
        CRUISE_S within CRUISE_TOL of it and at least CRUISE_MIN). (None, False): no command yet."""
        c = list(self.cmds)
        if not c:
            return None, False
        v = c[-1][1]
        if v < CRUISE_MIN or now - c[0][0] < CRUISE_S:
            return v, False
        recent = [x[1] for x in c if now - x[0] <= CRUISE_S]
        return v, bool(recent) and all(abs(x - v) <= CRUISE_TOL * v for x in recent)

    def sample(self) -> PoseSample:
        return self.last

    def pose(self) -> Optional[Pose]:
        s = self.last
        return s.pose if s.pose is not None and self.clock() - s.t <= POSE_STALE_S else None

    def why_not_localised(self) -> Optional[str]:
        s = self.last
        if s.pose is None or self.clock() - s.t > POSE_STALE_S:
            return f"no map pose ({s.error or 'stale'})"
        if s.loc_state is not None and s.loc_state != LOC_OK:
            return f"SLAM says lost (loc_state {s.loc_state})"
        if s.confidence is not None and s.confidence < LOC_CONF_MIN:
            return f"localisation confidence {s.confidence:.0f} < {LOC_CONF_MIN:.0f}"
        return None

    @staticmethod
    def _window_velocity(h: Sequence[Tuple[float, Pose]]) -> Tuple[float, float]:
        """nav2/3's estimator: two points SPEED_WINDOW_S apart over read times (kept to compare in the drive logs)."""
        if len(h) < 2:
            return 0.0, 0.0
        t1, p1 = h[-1]
        old = [(t, p) for t, p in h if t1 - t >= SPEED_WINDOW_S]
        t0, p0 = old[-1] if old else h[0]
        dt = t1 - t0
        if dt <= 1e-6:
            return 0.0, 0.0
        return (p1[0] - p0[0]) / dt, (p1[1] - p0[1]) / dt

    def velocity(self) -> Tuple[float, float]:
        """Map-frame (vx, vy) m/s: a least-squares fit over the last SPEED_GUARD_S of the map pose's outputs, each
        once (PoseTrack: the vendor's stamps when it gives them, else the read times with repeats taken out). (0, 0)
        with too few. What the watch, the stand-still checks and the brake tests read."""
        return self.mtrack.velocity(SPEED_GUARD_S)

    def speed_fit(self) -> float:
        """|v| of the map pose's outputs over SPEED_FIT_S (0 with too few): the steadiest estimate (12-17 fake, the
        robot's shape: peaks <= 1.1 x the true speed), 0.5 s behind: the overspeed guards."""
        return self.mtrack.fit(SPEED_FIT_S) or 0.0

    def velocity_read(self) -> Tuple[float, float]:
        """nav2/3's estimator over every read (repeats included): kept to compare in the drive logs."""
        return self._window_velocity(list(self.hist))

    def odom_speed(self) -> Optional[float]:
        """Speed from the odometry (TF odom) over SPEED_FIT_S by a least-squares fit, or None (no odometry)."""
        return self.otrack.fit(SPEED_FIT_S) if (self.odom is not None or self.odom_stamped is not None) else None

    def speeds(self) -> Dict[str, Optional[float]]:
        """Every speed estimate now: map pose (PoseTrack, SPEED_GUARD_S fit), nav2/3's read-time estimator, the map
        pose by a 1 s fit; odometry (1 s fit)."""
        return {"map": math.hypot(*self.velocity()), "map_read": math.hypot(*self.velocity_read()),
                "map_fit": self.mtrack.fit(SPEED_FIT_S), "odom": self.odom_speed()}

    def begin_drive(self) -> None:
        """Start collecting the speeds of a drive (one sample per poll)."""
        self._drive = []

    def end_drive(self) -> Dict[str, Dict[str, float]]:
        """Stop collecting; per estimate: median and max while moving (faster than STILL_SPEED), samples counted, and
        over the steady-cruise polls (`command`) the median measured / commanded (`cruise_ratio`, `cruise_n`). The
        raw rows stay in `drive_samples`."""
        got, self._drive = self._drive or [], None
        self.drive_samples = got
        out: Dict[str, Dict[str, float]] = {}
        for k in ("map", "map_read", "map_fit", "odom"):
            v = sorted(x[k] for x in got if x.get(k) is not None and x[k] > STILL_SPEED)
            if v:
                out[k] = {"median": round(v[len(v) // 2], 3), "max": round(v[-1], 3), "n": len(v)}
                cr = sorted(x[k] / x["cmd"] for x in got if x.get("cruise") and x.get(k) is not None)
                if cr:
                    out[k].update(cruise_ratio=round(cr[len(cr) // 2], 3), cruise_n=len(cr))
        return out

    def speed(self) -> float:
        return math.hypot(*self.velocity())


class TwistLink:
    """The one sender of velocity commands, with a watchdog: if no twist went out for `stall_s` while the last one was
    not zero, it sends zero itself (our loop stalled: GC, a slow GDK read). The vendor drops a command after 200 ms
    on its own (SMART_TIMEOUT_S): the backstop if the whole process dies."""

    def __init__(self, vendor: VendorNav, clock: Callable[[], float] = time.monotonic, stall_s: float = WATCHDOG_STALL_S,
                 budget: Optional[Budget] = None, wait: Optional[Callable[[threading.Event, float], bool]] = None,
                 on_send: Optional[Callable[[float, float, float], None]] = None):
        assert stall_s < SMART_TIMEOUT_S, "the watchdog must fire before the vendor's own drop"
        self.v, self.clock, self.stall_s = vendor, clock, stall_s
        self.on_send = on_send  # (vx, vy, wz) meant, after each send (PoseWatch.note_cmd: the drive log's command)
        self.budget = budget or Budget()
        self._wait = wait or (lambda ev, s: ev.wait(s))
        self.lock = threading.Lock()
        self.last_t = clock()
        self.last_cmd = (0.0, 0.0, 0.0)
        self.stalls = 0
        self.errors = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="nav-twist-watchdog", daemon=True)
        self._thread.start()

    def send(self, vx: float, vy: float, wz: float) -> None:
        with self.lock:
            t0 = time.perf_counter()
            self.v.twist(vx / tuned().TWIST_GAIN, vy / tuned().TWIST_GAIN, wz)  # (the vendor's measured overshoot taken out)
            self.budget.add("twist_send_ms", (time.perf_counter() - t0) * 1e3)
            self.last_t, self.last_cmd = self.clock(), (vx, vy, wz)
            if self.on_send is not None:
                self.on_send(vx, vy, wz)

    def zero(self) -> None:
        try:
            self.send(0.0, 0.0, 0.0)
        except Exception:  # noqa: BLE001 -- the vendor's 200 ms drop still stops it
            self.errors += 1

    def _run(self) -> None:
        while not self._wait(self._stop, self.stall_s / 3):
            with self.lock:
                stalled = self.clock() - self.last_t > self.stall_s and any(self.last_cmd)
            if stalled:
                self.zero()
                self.stalls += 1  # counted after the zero went out (a reader seeing the count sees the zero too)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)
        self.zero()
