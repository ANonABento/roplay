"""The robot's base driver for the voice tools: go to a map pose and follow a person on the real G2
(docs/research/navigation_plan_1212.md §2-§7, milestones N3 / N7 / N8).

It is the same driver interface the twin gives `NavTools` (`pose()`, `go_to(goal, cancel)`, `follow(cancel)`,
`can_follow()`), so the social session's nav lane, the console's Places page and the brain need no special case.
Every vendor call goes through `vendor_nav.VendorNav` (the real GDK, or `fake_vendor` in tests and the twin lane).

**Where the base is.** `PoseWatch` reads the vendor SLAM's map pose and localisation (`get_curr_pose`,
`get_odom_info` loc_state / confidence) on its own thread at POSE_HZ; everything else reads its last sample (never
blocks on the GDK). A sample older than POSE_STALE_S is no pose. Not localised = go_to refused ("I'm not sure where I
am").

**go_to** (`navigate_to`) = the vendor's `Pnc.normal_navi` (it plans and avoids) under the same rules as
`g2base.Base.drive_to`:
- before: a fresh dead-man and the one-mover lock; robot healthy; base ready (task idle, rails on, chassis_error 0,
  **charger out**); **arms in the carry pose** (`arms_ok`); localised with confidence; our LiDAR watch running.
- every POLL_S: the gate. PAUSE -> `pause_task` (or `cancel_task` when the vendor doesn't confirm the pause within
  PAUSE_CONFIRM_S); RESUME -> `resume_task` (or the goal sent again: a map pose, so what is left is the goal itself).
  STOP / lost heartbeat -> `cancel_task` for good. A robot error -> cancel + gate STOP. A stop word (`cancel` event):
  the loop wakes at once and cancels.
- "collision wait time exceeded" / a failed task: blocked or failed, never retried. Lost localisation for LOC_LOST_S:
  cancelled.
- our `watch.ObstacleWatch` on live LiDAR every WATCH_EVERY ticks: a hit cancels; clear again within WATCH_HOLD_S the
  goal is sent again (at most WATCH_RESENDS times), else blocked (the vendor's own hold-then-abort rule).
- arrival judged on the map pose after the parking roll (SETTLE_S): within ARRIVE_POS / ARRIVE_YAW (5 cm / 3 deg),
  then the optional `docker` (dock.py) for the last cm at a table place.

**Speed.** `normal_navi` has no speed input: it drives at the vendor yaml's 0.7 m/s. Our ceiling is 0.3 m/s until the
N4 braking test (user 12-13). So under the `ceiling` speed setting go_to runs only **supervised**
(`$ROPLAY_NAV_SUPERVISED=1`: someone at the e-stop, the 12-11 plan's option (c)), and every drive logs the speed it
measured (pose deltas) so the runbook shows what the vendor really drove; the watch's stopping distance uses that
measured speed. The `vendor` setting (after N4) lifts the refusal. Options (a) a vendor speed call / (b) a yaml edit
stay with the user and AgiBot. Where we own the twist (follow), the ceiling is enforced: `Limits.vx`.

**follow** = our `FollowController` by velocity: the vendor's "smart" remote-control mode (`request_chassis_control(2)`,
its collision check on), a twist every TWIST_DT. A `TwistLink` watchdog thread sends a zero twist when our loop has
not sent one for WATCHDOG_STALL_S (under the vendor's own 200 ms drop, the backstop if our process dies). If the
mode can't be had, follow falls back to sending `normal_navi` goals PED_STOP short of the person every RESEND_S
(stop-go, needs the map; plan §5). The watch caps the twist by what still stops before the nearest thing ahead.

**Budgets** (`budget()`): ms per pose poll, per watch sweep, per twist loop tick, and stop -> cancel sent; the
runbook's `status` stage measures them on the Thor.
"""

from __future__ import annotations

import collections
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.g2 import g2base
from roplay.runtime.navigation import backing, drive_posture, goto2, goto3, smooth, vendor_pad
from roplay.runtime.navigation.base_limits import (ARRIVE_POS, ARRIVE_YAW, PED_ABORT_S, PED_RESUME, PED_STOP,
                                                   SMART_TIMEOUT_S, VENDOR_VX, Limits)
from roplay.runtime.navigation.follow import FOLLOWING, GIVING_WAY, HOLDING, LOST, LOST_LINE, STOPPED, FollowController
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.g2.g2base import compose as compose_pose
from roplay.runtime.navigation.vendor_nav import LOC_OK, PLAIN_MODE, SMART_MODE, VendorNav

# --- timing ------------------------------------------------------------------------------------------------------
POSE_HZ = 10.0  # Hz, map pose poll (plan §2 watches loc at 5 Hz; 10 Hz for the map dot and the arrival check)
POSE_STALE_S = 0.5  # s: a pose older than this (5 missed polls) is no pose
POLL_S = g2base.POLL_S  # s, the nav loop's tick: the gate is read every 50 ms (as g2base)
TWIST_DT = 0.05  # s, follow's twist period (20 Hz; plan §5: renewed every 50 ms)
WATCHDOG_STALL_S = 0.15  # s: our twist loop silent this long -> the watchdog sends zero (inside SMART_TIMEOUT_S 0.2)
WATCH_EVERY = 2  # nav ticks per LiDAR watch check: 10 Hz, the Mid-360's sweep rate (profile lidars.rate_hz)
SETTLE_S = g2base.SETTLE_S  # s: the parking roll after a task ends (11-28: ~3-4 cm) before the arrival is judged
NEW_TASK_S = g2base.NEW_TASK_POLLS * g2base.POLL_S  # s a just-sent task gets to show in the task state
START_S = 10.0  # s: a task's fixed allowance (set-up of the wheels, the planner; ours)
NAVI_MIN_SPEED = 0.1  # m/s: the slowest average a navigation may take before it times out (ours: a third of 0.3)
PAUSE_CONFIRM_S = 1.0  # s: pause_task / resume_task must show in the task state within this, else cancel / re-send
BRAKE_WAIT_S = 3.0  # s a cancel gets to bring the base to a standstill (0.7 m/s at 1.0 m/s^2: 0.7 s, plus the task)
STILL_SPEED = 0.05  # m/s: slower than this is standing still: ~3x the speed noise a 3 mm pose scatter gives over
#                     SPEED_WINDOW_S (sqrt(2) x 3 mm / 0.3 s = 0.014 m/s per axis; the SLAM's real scatter: N2)
WATCH_DIR_SPEED = 0.1  # m/s: slower than this the measured heading is noise: the watch looks toward the goal instead
SPEED_WINDOW_S = 0.3  # s of pose history a speed is measured over (3 polls)
SPEED_FIT_S = 1.0  # s of poses a drive log's speed is fitted over (10 polls: a least-squares slope, the read-time
#                    jitter averages out; nav4 speed truth)
# speed truth 12-17 (robot S1: the map pose repeated on consecutive reads, then jumped; no stamp came back, so `map`
# and `map_read` were one estimator and peaked at 2x their median): a pose read twice is one sample (PoseTrack), a new
# one is placed between the read that didn't have it and the read that did, and the speed is a least-squares fit over
# the window, not two points
SPEED_GUARD_S = 0.5  # s the live speed (`PoseWatch.speed`: the watch, the stand-still checks, the brake tests) is
#                     fitted over: on the fake with the robot's shape (output held 0.1-0.25 s, reads late) its peaks
#                     are 1.15-1.25 x the true speed, where SPEED_WINDOW_S's two points gave 1.3-2 x; 0.1 s more lag
SPEED_HOLD_S = 0.5  # s an unchanged pose may repeat before it counts as a sample (the base is still, or the SLAM froze);
#                     shorter, a normal output gap (12-17: up to ~0.3 s) read as a stop and pulled the speed down
SPEED_GAP_S = 0.5  # s: a read further than this after the previous one is placed at its own time (no midpoint)
CRUISE_S = SPEED_FIT_S + 0.3  # s the command must have held (within CRUISE_TOL) for a tick to count as steady cruise:
#                               the 1 s fit's window plus the base's response
CRUISE_TOL = 0.03  # relative: commands within 3 % are the same speed
CRUISE_MIN = 0.1  # m/s: slower commands are not a speed test (the 3 mm pose scatter is a large share of them)
CMD_KEEP = 64  # commands kept (TWIST_DT 50 ms: 3.2 s, over CRUISE_S)
# measured speed / commanded twist of the vendor's velocity mode (nav4 runbook row S1 measures it: odometry and the
# LiDAR scan match vs the command). 1.0 until then: the 12-15 reading of 0.36 at 0.30 came from the map-pose estimator
# (read-time jitter, max of short windows), not proven to be the base (speed_truth.py reproduces both on the fake).
# S1's verdict prints the value to set (ROPLAY_NAV_TWIST_GAIN for the session; then here, with the date)
TWIST_GAIN_ENV = "ROPLAY_NAV_TWIST_GAIN"
TWIST_GAIN = float(os.environ.get(TWIST_GAIN_ENV) or 1.0)
LOC_LOST_S = 1.0  # s of loc_state != 0 while driving before the drive is cancelled
LOC_CONF_MIN = 50.0  # loc_confidence below this = not localised (navigation_plan_1211 test 2: ">= 50, to calibrate")
WATCH_HOLD_S = PED_ABORT_S  # s an obstacle may stay in the way before the drive gives up (vendor hold-then-abort)
WATCH_RESENDS = 3  # goals sent again after the watch cleared, per go_to
OVERSPEED_STOP = 1.25  # x the vendor's own top speed: faster than this is something wrong -> cancel
RESEND_S = 1.0  # s between follow's fallback goals (plan §5: Nav2's follow_point pattern, ~1 Hz)
STOP_MARGIN = 0.05  # m kept to anything ahead on top of the braking distance (watch.STOP_MARGIN)
BUDGET_KEEP = 2000  # samples kept per budget
TICK_KEEP = 12000  # velocity ticks kept for the stage summaries (10 min at 20 Hz)
BARE_KTH = 2  # nav-smooth: bare_gap's order statistic (the 3rd nearest contact: one or two stray returns don't count)
HOLD_PROGRESS_M = 0.10  # m moved since a hold began before its wait starts over (nav-smooth: a stall retried and held
#                         again in place is the same hold: "blocked" comes after WATCH_HOLD_S, not never)
TURN_SWEEP_R = 0.53  # m: a turn on the spot sweeps the footprint's corners to hypot(0.40, 0.33) = 0.519 m (+1 cm; the
#                      planner keeps 0.58 where it turns: a wall there with the Mid-360's 2 cm range noise puts < 1 % of
#                      its points under 0.53 -- at 0.55 enough did to hold every turn by a wall, twin 12-15)
BACKOFF_SPEED = 0.10  # m/s reversing after a blocked drive (a third of the ceiling: the rear watch's strip is short)
MIN_BACKOFF = 0.02  # m/s: the slowest reverse command short of stopping
TURN_GUARD_MIN = math.radians(10)  # rad: a smaller turn left (a heading trim at a table spot) moves a corner < 9 cm: unguarded
STANDOFF_BAND = (0.05, 1.80)  # m over the floor: what a stand-off keeps clear of (explore.OBST_BAND: the base and the
#                               carried arms; the vendor's costmap holds table tops, robot 12-15: refused at a table edge)
AIM_BAND = (0.05, 1.00)  # m over the floor: the face fit before the final approach (_aim): the legs and the top's edge
AIM_SWEEPS = 3  # LiDAR sweeps merged for it (dock.SWEEPS)
AIM_EXPECT_TOL = 0.15  # m: the face within this of where the place says (dock.EXPECT_TOL 0.10 + the eyes' 5 cm)
AIM_MAX_SHIFT = 0.15  # m: a fit moving the goal more than this isn't the place's face (a wall behind, a box beside)
AIM_END_IN = 0.10  # m: the face's ends kept out of the fit (a corner, a leg)
AIM_HALF_MAX = 0.60  # m either side of the spot measured at most (a 3 m conveyor: the part in front)
AIM_MAX_TURN = math.radians(12)  # rad: same for the heading (the room-1 twin's far shelf: 8 deg off)
FOOTPRINT_FRONT = 0.40  # m base_link -> the bumper (watch.FOOTPRINT[0])
STANDOFF_RANGE = 3.0  # m: LiDAR points this near count for a stand-off (lidar.OBSTACLE_RANGE)
APPROACH_K_YAW = 1.0  # 1/s: the approach's heading trim gain (capped at arrive.APPROACH_WZ)
HALT_END, HALT_HOLD = "end", "hold"
_UNCHECKED = object()  # drive_path's turn guard before its first LiDAR check  # _halt: the velocity loop ends (its result filled) / holds (paused)

SUPERVISED_ENV = "ROPLAY_NAV_SUPERVISED"  # "1": someone at the e-stop; normal_navi (0.7 m/s) allowed under the ceiling
NAVI_SPEED_WHY = ("go_to drives through the vendor's normal_navi at its own 0.7 m/s (it has no speed input), and our "
                  f"ceiling is 0.3 m/s until the N4 braking test: run it supervised ({SUPERVISED_ENV}=1, someone at the "
                  "e-stop) or switch the speed setting to `vendor` after N4")
NOT_LOCALISED = "I'm not sure where I am; drive me to home and relocalise first"


# --- small pieces ---------------------------------------------------------------------------------------------------
def overspeed_stop(r) -> bool:
    """The drive (a NavResult) was ended by an overspeed guard (RealNavDriver._overspeed / go_to's)."""
    return r.status == "failed" and r.why.startswith("measured ") and " over " in r.why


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
                "sent": None if cmd is None else cmd / TWIST_GAIN})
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
            self.v.twist(vx / TWIST_GAIN, vy / TWIST_GAIN, wz)  # (the vendor's measured overshoot taken out)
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


@dataclass
class NavResult:
    status: str  # done / stopped / blocked / failed / refused
    why: str
    pose: Optional[Pose] = None
    off: Optional[Tuple[float, float]] = None  # m, rad from the goal (go_to)
    t: float = 0.0  # s from start
    max_speed: float = 0.0  # m/s measured from the map pose
    brake_m: float = 0.0  # m rolled after our cancel
    stop_ms: Optional[float] = None  # stop word / gate -> cancel_task (or zero twist) sent
    # how long the vendor's cancel_task call blocks: on the robot (12-15) ~0.9 s, though its log shows the drive
    # controller stopped 72 ms and the stop controller done 173 ms after the request (the rest is its post-cancel tidy-up)
    cancel_call_ms: Optional[float] = None
    fatal: bool = False
    events: List[str] = field(default_factory=list)
    # nav4 speed truth: per estimate (map by stamps / by read times / fitted, odometry): median and max while moving
    speeds: Dict[str, Dict[str, float]] = field(default_factory=dict)
    # 12-17: per poll of the drive (PoseWatch.drive_samples): t, the speed commanded and whether steady cruise, every
    # estimate, and the raw map / odometry reads with their stamps -- the runbook saves them to check offline
    samples: List[Dict[str, Any]] = field(default_factory=list)
    blocker: Optional[Tuple[float, float]] = None  # nav5: map xy of what held a blocked drive (go_around marks it)


def _off(pose: Pose, goal: Pose) -> Tuple[float, float]:
    return math.hypot(goal[0] - pose[0], goal[1] - pose[1]), abs(wrap(goal[2] - pose[2]))


NAVI_VX_ENV = "ROPLAY_NAV_NAVI_VX"


def navi_vx(env=None) -> float:
    """nav-goto3: normal_navi's top speed as the vendor is configured (ROPLAY_NAV_NAVI_VX, m/s: set it when the
    vendor's MPPI vx_max is changed; unset = VENDOR_VX 0.7): the speed our watch's stop band assumes while it drives."""
    v = (os.environ if env is None else env).get(NAVI_VX_ENV, "").strip()
    try:
        return min(VENDOR_VX, max(0.05, float(v))) if v else VENDOR_VX
    except ValueError:
        return VENDOR_VX


def supervised_env(env=None) -> bool:
    return (os.environ if env is None else env).get(SUPERVISED_ENV, "").strip().lower() in ("1", "true", "on", "yes")


class LidarGuard:
    """Our `watch.ObstacleWatch` on live LiDAR beside a base motion. `scans()` -> the newest sweeps (LidarScan list,
    sensor frame); `check(direction, speed, remaining)` -> Verdict (and its ms in the budget)."""

    def __init__(self, scans: Callable[[], Sequence], profile, base_z: float, budget: Budget):
        from roplay.runtime.navigation.watch import ObstacleWatch

        self.scans, self.budget = scans, budget
        self.watch = ObstacleWatch(profile, base_z)
        self.last_distance: Optional[float] = None
        self.last_low = False  # the last check's nearest obstacle was the floor watch's alone (a low one)
        self.empty = 0
        self.floor = None  # nav4: floor_watch.FloorWatch (the head depth's low obstacles), fused into every check
        self.last_floor: Optional[np.ndarray] = None  # nav5: the last check's floor points (base frame xy), for the costmap
        self.last_direction: Tuple[float, float] = (1.0, 0.0)
        self.last_extra_pts = None

    def ready(self) -> Optional[str]:
        got = self.scans()
        return None if got else "no LiDAR sweep: our obstacle watch can't run"

    def reset(self) -> None:
        self.watch.reset()

    def turn_blocked(self) -> Optional[float]:
        """Before a turn on the spot: the distance of the nearest obstacle point inside the footprint's turning circle
        (TURN_SWEEP_R, outside the footprint itself), or None (room to turn). MIN_POINTS needed, as the watch."""
        from roplay.runtime.navigation.watch import FOOTPRINT, MIN_POINTS

        t0 = time.perf_counter()
        pts = self.watch.obstacles(self.scans() or [])
        self.budget.add("turn_check_ms", (time.perf_counter() - t0) * 1e3)
        if not len(pts):
            return None
        r = np.hypot(pts[:, 0], pts[:, 1])
        f, b, sd = FOOTPRINT
        inside = (pts[:, 0] < f) & (pts[:, 0] > -b) & (np.abs(pts[:, 1]) < sd)
        near = r[(r < TURN_SWEEP_R) & ~inside]
        return float(np.quantile(near, 0.1)) if len(near) >= MIN_POINTS else None

    def turn_points(self) -> np.ndarray:
        """nav-follow2: the obstacle points a turn could sweep into, base frame xy: the LiDARs' (the watch's band) and
        the floor watch's last low ones."""
        t0 = time.perf_counter()
        pts = self.watch.obstacles(self.scans() or [])
        # the floor watch asked now (its newest frame + its memory, aged out), not `last_floor`: that is the last
        # *forward* check's snapshot, and with the base turning on the spot (no forward check) it stayed forever --
        # 12-18 clear_r1b: 12 s of 'turn' holds (47-59 s) on low points seen ahead at 46 s, the person at the robot's
        # left-rear out of the head's reach the whole time -> 'searching'
        fl = None
        if self.floor is not None:
            try:
                fl = self.floor.obstacles((1.0, 0.0), 0.0)
            except Exception:  # noqa: BLE001 -- no floor frame: the LiDAR's points alone
                fl = None
        if fl is not None and len(fl):
            f2 = np.asarray(fl, float).reshape(-1, 2)[:, :2]
            pts = np.vstack([pts, f2]) if len(pts) else f2
        self.budget.add("turn_check_ms", (time.perf_counter() - t0) * 1e3)
        return pts

    def check(self, direction: Tuple[float, float], speed: float, remaining: float):
        t0 = time.perf_counter()
        sc = self.scans()
        if not sc:
            self.empty += 1
        extra = None
        if self.floor is not None:
            t1 = time.perf_counter()
            extra = self.floor.obstacles(direction, speed)
            self.last_floor = extra
            self.budget.add("floor_watch_ms", (time.perf_counter() - t1) * 1e3)
        v = self.watch.update(sc or [], direction, speed, remaining, extra)
        self.budget.add("watch_ms", (time.perf_counter() - t0) * 1e3)
        self.last_distance, self.last_low = v.distance, v.low
        self.last_direction, self.last_extra_pts = direction, extra
        return v

    def bare_gap(self) -> Optional[float]:
        """nav-smooth: the last check's distance ahead for the bare footprint (no side margin) by a near order statistic
        (the BARE_KTH-th nearest of at least MIN_POINTS contacts, not the watch's 10 % quantile: along a wall met at an
        angle the quantile reads 10-20 cm long): what the vendor's smart-mode hold sees -- a door jamb inside our 5 cm side
        margin doesn't hold it, a wall's nearest corner does. None: nothing in the way."""
        from roplay.runtime.navigation.watch import MIN_POINTS, travel_to_contact

        obs = self.watch.last_obstacles
        if obs is None:
            return self.last_distance
        pts = [obs] if len(obs) else []
        ex = self.last_extra_pts
        best = None
        for p in pts + ([np.asarray(ex, float)[:, :2]] if ex is not None and len(ex) else []):
            t = travel_to_contact(p, self.last_direction, side_margin=0.0)
            t = t[np.isfinite(t)]
            if len(t) >= MIN_POINTS:
                d = float(np.partition(t, BARE_KTH)[BARE_KTH])
                best = d if best is None else min(best, d)
        return best

    def what(self) -> str:
        """What the last check saw, in words for the person (user 12-15: say what blocks the way)."""
        return "something low" if self.last_low else "something"

    def costmap_points(self) -> Tuple[np.ndarray, np.ndarray]:
        """nav5: the newest sweeps for the replanning core's costmap, base frame xy: (obstacle points: explore's
        OBST_BAND -- what the base or its carried arms could touch, the robot's own box removed --, the other returns:
        free-space evidence). Within costmap.COSTMAP_RANGE."""
        from roplay.perception.lidar import SELF_BOX, scan_to_base
        from roplay.runtime.navigation.costmap import COSTMAP_RANGE
        from roplay.runtime.navigation.explore import OBST_BAND
        from roplay.runtime.navigation.watch import drop_tether

        w = self.watch
        pts = [scan_to_base(sc, w.profile) for sc in (self.scans() or []) if len(sc.points)]
        if not pts:
            return np.zeros((0, 2)), np.zeros((0, 2))
        p = np.vstack(pts)
        if w.tether:
            p = drop_tether(p, w.base_z)
        p = p[~((np.abs(p[:, 0]) < SELF_BOX[0]) & (np.abs(p[:, 1]) < SELF_BOX[1]))]
        h = p[:, 2] + w.base_z
        r = np.hypot(p[:, 0], p[:, 1])
        obst = (h > OBST_BAND[0]) & (h < OBST_BAND[1]) & (r < COSTMAP_RANGE)
        return p[obst, :2], p[~obst, :2]

    def held_points(self, distance: Optional[float], direction: Tuple[float, float] = (1.0, 0.0)) -> np.ndarray:
        """nav5: the obstacle points (LiDAR and floor) in the strip near a hit: what held the drive (the ladder marks
        them)."""
        from roplay.runtime.navigation.replan import strip_points

        pts = self.watch.obstacles(self.scans() or [])
        if self.last_floor is not None and len(self.last_floor):
            pts = np.vstack([pts, np.asarray(self.last_floor, float)[:, :2]])
        return strip_points(pts, distance, direction)


class RealNavDriver:
    """NavTools' driver on the robot (or the fake vendor). See the module doc for the rules.

    vendor   VendorNav             gate   motion_gate module (state, active, require_deadman, own/release, stop)
    health   () -> [problems]       base   g2base.Base (readiness, odometry pose for follow) or None (no checks: tests only)
    arms_ok  () -> why or None      scans  () -> [LidarScan] (the watch; None: every motion refused)
    person   PersonSource or None  docker (place, pose) -> (ok, why) or None (no dock)
    lim      Limits (the speed setting)     supervised  normal_navi allowed under the ceiling
    clock / wait  the time base: wall monotonic on the robot; the fake vendor's sim clock in tests
    """

    takes_place = True  # NavTools passes the Place (its table anchor for the dock)
    kind = "robot"

    def __init__(self, vendor: VendorNav, gate, health: Callable[[], List[str]] = lambda: [], base=None,
                 arms_ok: Callable[[], Optional[str]] = lambda: None, scans: Optional[Callable[[], Sequence]] = None,
                 profile=None, base_z: Optional[float] = None, person=None, docker=None, lim: Limits = Limits.ceiling(),
                 supervised: bool = False, clock: Callable[[], float] = time.monotonic,
                 wait: Optional[Callable[[threading.Event, float], bool]] = None, log: Callable[[str], None] = print,
                 who: str = "real_nav", pose_hz: float = POSE_HZ, start: bool = True):
        self.v, self.gate, self.health, self.base, self.arms_ok = vendor, gate, health, base, arms_ok
        self.person, self.docker, self.lim, self.supervised = person, docker, lim, supervised
        self.clock, self.log, self.who = clock, log, who
        self._wait = wait or (lambda ev, s: ev.wait(s))
        self.budget = Budget()
        self.poses = PoseWatch(vendor, clock, pose_hz, self.budget, self._wait,
                               odom=base.pose if base is not None else None)
        if base is not None and callable(getattr(type(base), "pose_stamped", None)):  # (a stand-in base: pose only)
            self.poses.odom_stamped = base.pose_stamped
        self.guard = LidarGuard(scans, profile, base_z, self.budget) if scans is not None and profile is not None else None
        self.mode: Optional[str] = None  # "navi" / "smart" / "resend" while a job runs
        self.v_now = 0.0
        self.events: List[str] = []
        self.on_close: List[Callable[[], None]] = []  # (the fake vendor's world closes with its driver)
        # nav5 (the replanning core, $ROPLAY_NAV_REPLAN=1): a line to say while a job runs (NavTools wires its on_done),
        # and the map's occupied cells for the planner's static layer (map frame; None: the live layers alone)
        self.on_say: Callable[[str], None] = lambda line: None
        self.static_map: Optional[Callable[[], Any]] = None
        # nav-smooth: every velocity-mode tick of the last drive (t, wall time, the commanded twist, map + odom poses
        # with their stamps, held / slowed reasons, the watch's nearest thing ahead, follow's person): the stage
        # summaries keep it so a robot run can be replayed in the twin (wall = time.time(), watch_rec's clock)
        self.ticks: Deque[Dict[str, Any]] = collections.deque(maxlen=TICK_KEEP)
        self._turn_pts: Optional[np.ndarray] = None  # nav-follow2: the turn guard's last obstacle points (_turn_ok)
        from roplay.runtime.navigation.backing import Trail

        self.trail = Trail()  # nav-follow2: the follow frame's recent path (backing.py: floor evidence for reversing)
        from roplay.runtime.navigation.turn_guard import SelfMask

        self._self_mask = SelfMask()  # nav-follow2: the robot's own LiDAR returns, left out of the turn guard
        self._person_xy: Optional[Tuple[float, float]] = None  # the followed person (follow frame), for _turn_points
        # nav-gaze ($ROPLAY_NAV_GAZE=1, nav_gaze.attach): the floor's freshness caps the velocity loops' speed
        # (`speed_cap(vx)` -> vx at most); what the head scheduler reads: the job, its clock origin, the path
        self.speed_cap: Optional[Callable[[float], float]] = None
        self.job_kind: Optional[str] = None  # "follow" / "drive" while one runs
        self.job_t0 = 0.0  # the follow loop's t origin (the person track's clock) on self.clock
        self.path_now: Optional[Sequence[Tuple[float, float]]] = None  # drive_path's map-frame path while it drives
        self.gaze = None
        self.seen_sweep = None  # nav-lowbox ($ROPLAY_NAV_SEEN_SWEEP=1, seen_sweep.attach): no turn over unseen floor
        self._sweep_w: Optional[float] = None  # the slower turn _sweep_hold let through this tick (None: the whole one)
        # nav-giveway2 (backing.SEEN_ENV): the reverse's floor evidence when no seen_sweep is attached (driven only), and
        # the metres the base reversed (on our reverse command) over floor without evidence in the last follow
        self._rev_ev = None
        self.rev_beyond_m = 0.0
        # nav-goto2: the squeeze on for the drive running now (go_to's way round a block, the seek's exploration under
        # their flags: the rooms' doors are narrower than the smart mode's envelope), whatever ROPLAY_NAV_TIGHT says
        self.tight_now = False
        if start:
            self.poses.start()

    def _cap(self, vx: float) -> float:
        """nav-gaze: the speed the floor's freshness allows (no hook / not forward: vx as it is)."""
        if self.speed_cap is None or vx <= 0.0:
            return vx
        return min(vx, self.speed_cap(vx))

    def _in_flight(self, now: float) -> List[Tuple[float, float, float]]:
        """nav-lowbox: the twists sent in the last smooth.LAT_CMD + TWIST_DT (not at the wheels yet, or just): (v, w,
        dt) each, oldest first, dt until the next one (the last until now + one tick)."""
        from roplay.runtime.navigation.smooth import LAT_CMD

        c = [x for x in list(getattr(self.poses, "cmds", ())) if now - x[0] <= LAT_CMD + TWIST_DT]
        out = []
        for i, (t0, v, w) in enumerate(c):
            t1 = c[i + 1][0] if i + 1 < len(c) else now + TWIST_DT
            out.append((float(v), float(w), max(0.0, t1 - t0)))
        return out

    def _sweep_w_now(self, w: float) -> float:
        """The turn rate _sweep_hold let through (a slower part of `w`, or `w`)."""
        v, self._sweep_w = self._sweep_w, None
        return w if v is None else v

    def _sweep_hold(self, vx: float, w: float, tick: int = 0) -> Optional[str]:
        """nav-lowbox (seen_sweep.py, ROPLAY_NAV_SEEN_SWEEP=1): None when the turn in (vx, w) sweeps only floor with
        evidence (seen lately, seen clear, driven); else the hold's name ("sweep": the gaze glances there now --
        "sweep blind": no head pose can see it from here) and the caller sends no turn. Every tick: the footprint's
        cells are marked driven; while turning, the floor watch folds in the newest frame (a glance's frames must reach
        its memory, where the turn guard reads them)."""
        ss = self.seen_sweep
        if ss is None:
            return None
        pose = self._follow_pose()
        if pose is None:
            return None
        from roplay.runtime.navigation.seen_sweep import W_MIN

        now = self.clock()
        ss.mark_driven(now, pose)
        fl = getattr(self.guard, "floor", None) if self.guard is not None else None
        if fl is not None and (abs(w) >= W_MIN or tick % WATCH_EVERY == 0):
            # (the floor watch folds in the newest frame: a glance's frames reach its memory, and the floor the head
            # sees while the base stands or turns is seen clear for a later turn -- at the watch's own 10 Hz)
            try:
                fl.obstacles((1.0, 0.0), 0.0)
            except Exception:  # noqa: BLE001 -- no frame: the cells stay without evidence
                pass
        if abs(w) < W_MIN:
            return None
        flight = self._in_flight(now)

        def lead(w_new: float):  # the twists in flight count where they turn faster than the one checked (a turn slowed
            #                    down still turns at the old rate for the latency; turning on as fast, SWEEP_S covers it)
            return flight if any(abs(fw) > abs(w_new) + W_MIN or fw * w_new < 0 for _, fw, _ in flight) else ()
        r = ss.check(now, pose, vx, w, lead=lead(w))
        if r.ok:
            return None
        from roplay.runtime.navigation.seen_sweep import W_TRY

        for f in W_TRY:  # the fastest part of the turn that sweeps only floor with evidence goes (no glance: no wait)
            if abs(w * f) >= W_MIN and ss.check(now, pose, vx, w * f, count=False, lead=lead(w * f)).ok:
                self._sweep_w = w * f
                return None
        sched = getattr(self.gaze, "sched", None)
        if r.look is not None and sched is not None:  # none does: the turn waits, the head glances there
            sched.request_sweep(now, *r.look)
        return r.why

    def _rev_evidence(self):
        """nav-giveway2: the floor evidence a reverse is judged on -- the seen sweep's (gaze on: seen lately, seen
        clear, driven), else a driven-only one this driver keeps (its footprint's poses, the start circle)."""
        if self.seen_sweep is not None:
            return self.seen_sweep
        if self._rev_ev is None:
            from roplay.runtime.navigation import seen_sweep

            self._rev_ev = seen_sweep.driven_only()
        return self._rev_ev

    def _rev_beyond(self, now: float, p_prev: Optional[Pose], p: Pose, reversing: bool) -> float:
        """nav-giveway2's measure: how far the bare footprint went back since the last tick over floor that had no
        evidence (seen_sweep's rule), while a reverse of ours was on (or braking from one). Before this tick's marks."""
        if p_prev is None or not reversing:
            return 0.0
        back = -((p[0] - p_prev[0]) * math.cos(p_prev[2]) + (p[1] - p_prev[1]) * math.sin(p_prev[2]))
        if back <= 0.002:
            return 0.0
        room = self._rev_evidence().reverse_room(now, p_prev, max_m=back + 0.05, margin=0.0)
        return max(0.0, back - room)

    def _person_row(self, p: Optional[Pose], cmd=None) -> Dict[str, Any]:
        """Follow's person for a tick row: the track (follow's frame), its speed, the gap to it, the controller's say."""
        tr = getattr(getattr(self.person, "tracker", None), "track", None)
        if tr is None:
            return {}
        out: Dict[str, Any] = {"person": [round(tr.x, 3), round(tr.y, 3)]}
        if hasattr(tr, "vx"):
            out["person_v"] = [round(tr.vx, 3), round(tr.vy, 3)]
        if p is not None:
            out["gap"] = round(math.hypot(tr.x - p[0], tr.y - p[1]), 3)
        det = getattr(self.person.tracker, "last_det", None)
        if det is not None:
            out["det"] = [round(det[0], 3), round(det[1], 3)]
        if cmd is not None and getattr(cmd, "gap", None) is not None:
            out["ctl_gap"] = round(cmd.gap, 3)
        return out

    def _tick(self, t: float, p: Optional[Pose], cmd: Tuple[float, float, float], **kw) -> None:
        """One velocity tick into `ticks` (cheap: numbers already known, no GDK call). The 20 Hz companion of
        PoseWatch.drive_samples (10 Hz, per poll): the same command (meant, before TWIST_GAIN, as TwistLink's on_send
        gives note_cmd) and the same poses -- the last map / odometry outputs as PoseTrack kept them (`*_t`: their stamp
        when the source gives one (`*_stamped`), else the read's middle, our clock) -- plus why the drive was held /
        slowed, the watch's nearest thing ahead and follow's person. `t`: s since the drive began (the driver's clock);
        `wall`: time.time() (watch_rec's clock)."""
        row: Dict[str, Any] = {"t": round(t, 3), "clock": round(self.clock(), 3), "wall": round(time.time(), 3),
                               "cmd": [round(cmd[0], 4), round(cmd[1], 4), round(cmd[2], 4)],
                               "pose": None if p is None else [round(p[0], 4), round(p[1], 4), round(p[2], 4)]}
        for name, tr in (("map", self.poses.mtrack), ("odom", self.poses.otrack)):
            if tr.h:
                tt, q = tr.h[-1]
                row[name], row[name + "_t"] = [round(v, 4) for v in q], round(tt, 3)
                if tr.stamped:
                    row[name + "_stamped"] = True
        for k, v in kw.items():
            if v is None:
                continue
            row[k] = round(v, 4) if isinstance(v, float) and math.isfinite(v) else (None if isinstance(v, float) else v)
        self.ticks.append(row)

    # --- NavTools' interface -----------------------------------------------------------------------------------
    def pose(self) -> Pose:
        """Where the base stands on the map; ValueError when it doesn't know (remember_place says so)."""
        if why := self.poses.why_not_localised():
            self.log(f"[{self.who}] no pose for a place: {why}")
            raise ValueError(NOT_LOCALISED)  # (said aloud: the detail goes to the log)
        return self.poses.pose()  # type: ignore[return-value]

    def status_pose(self) -> Optional[Pose]:
        """For the console: the last pose read, localised or not (None: none)."""
        return self.poses.sample().pose

    def can_follow(self) -> bool:
        return self.person is not None

    def status(self) -> Dict[str, Any]:
        s = self.poses.sample()
        return {"loc_state": s.loc_state, "confidence": s.confidence, "localised": self.poses.why_not_localised() is None,
                "pose_error": s.error, "mode": self.mode, "speed": round(self.poses.speed(), 3),
                "supervised": self.supervised, "lim": {"vx": self.lim.vx, "wz": self.lim.wz}}

    def close(self) -> None:
        self.poses.close()
        for f in self.on_close:
            f()

    # --- shared checks -------------------------------------------------------------------------------------------
    def _note(self, s: str) -> None:
        self.events.append(s)
        self.log(f"[{self.who}] {s}")

    def _base_why(self, task_busy_ok: bool) -> Optional[str]:
        """g2base readiness (task idle, rails, chassis_error, charger out). `task_busy_ok`: our own paused task is not
        a reason (a RESUME of it)."""
        if self.base is None:
            return None
        if not task_busy_ok:
            return self.base.base_not_ready()
        r = self.base.readiness()
        why = [w for w in r["why"] if not w.startswith("the nav task is not idle")]
        return ("base not ready: " + "; ".join(why)) if why else None

    def preflight(self, nav: bool, task_busy_ok: bool = False) -> Optional[str]:
        """Why this motion may not start (None: it may). `nav`: a normal_navi drive (needs the map and the speed rule)."""
        if bad := self.health():
            return "robot not healthy: " + "; ".join(bad)
        if why := self._base_why(task_busy_ok):
            return why
        if self.guard is None:
            return "no obstacle watch (no LiDAR on this driver): the base never moves without it"
        if why := self.guard.ready():
            return why
        if nav:
            if why := self.poses.why_not_localised():
                return f"{NOT_LOCALISED} ({why})"
            if self.lim.vx < VENDOR_VX and not self.supervised:
                return NAVI_SPEED_WHY
        # the drive posture last of all the refusals (review nav4: before them, a drive refused for no LiDAR / not
        # localised / not supervised first stood the robot up for ~8 s), and before the carry check it satisfies
        if why := drive_posture.before_drive(self):  # ROPLAY_DRIVE_POSTURE=1: upright + chest carry first (nav4)
            return why
        if why := self.arms_ok():
            return f"arms not in the carry pose: {why}"
        return None

    def _own(self) -> Tuple[bool, Optional[str]]:
        took = not self.gate.owns_motion()
        try:
            self.gate.require_deadman()
            self.gate.own_motion(self.who)
        except self.gate.MotionStopped as e:
            return took, str(e)
        return took, None

    def _task(self) -> Tuple[int, int, str]:
        return g2base.task(self.v.task_state())

    def _cancel(self, tid: int) -> bool:
        try:
            self.v.cancel(tid)
            return True
        except Exception as e:  # noqa: BLE001
            self._note(f"cancel_task({tid}): {e}")
            return False

    def _overspeed(self, steady: float) -> Optional[str]:
        """Velocity mode: the map pose's steady speed (PoseWatch.speed_fit) over OVERSPEED_STOP x our ceiling -> why
        (the base drives more than we send: stop). The 1 s fit: read-time jitter doesn't trip it (12-17), a real
        overshoot of 1.5 x does within ~0.5 s."""
        top = OVERSPEED_STOP * self.lim.vx
        return f"measured {steady:.2f} m/s, over {OVERSPEED_STOP} x our {self.lim.vx:.2f} m/s ceiling" \
            if steady > top else None

    def _standstill(self, since: Pose, where: Optional[Callable[[], Optional[Pose]]] = None) -> float:
        """Wait until the base stands still (or BRAKE_WAIT_S); metres rolled since `since` (a pose from `where`: the
        map pose by default, the odometry for the final approach)."""
        t0 = self.clock()
        ev = threading.Event()
        while self.clock() - t0 < BRAKE_WAIT_S:
            self._wait(ev, POLL_S)
            if self.poses.speed() < STILL_SPEED and self.clock() - t0 >= SPEED_WINDOW_S:
                break
        p = (where or self.poses.pose)() or since
        return math.dist(p[:2], since[:2])

    def _gate_closed(self):
        return self.gate.state()

    # --- go_to ---------------------------------------------------------------------------------------------------
    def go_to(self, goal: Pose, cancel: threading.Event, place=None) -> NavResult:
        """NavTools' go_to: navigate_to, then the dock for a table place (if a docker is given). Under the `standoff`
        arrival (nav4, `arrive.py`, the default): normal_navi to the place's stand-off when it is near furniture, then
        our final approach and the LiDAR dock (`arrive_at`)."""
        from roplay.runtime.navigation.arrive import DIRECT, arrive_mode

        if arrive_mode() != DIRECT:
            return self.arrive_at(tuple(goal), cancel, place)  # type: ignore[arg-type]
        r = self.navigate_to(goal, cancel)
        if r.status == "done" and place is not None and getattr(place, "anchor", None) and self.docker is not None:
            ok, why = self.docker(place, r.pose)
            r.events.append(f"dock: {why}")
            if not ok:
                return NavResult("failed", f"arrived, but the dock at the {place.name} failed: {why}", r.pose, r.off, r.t,
                                 r.max_speed, events=r.events)
        return r

    def navigate_to(self, goal: Pose, cancel: threading.Event) -> NavResult:
        self.events = []
        if why := self.preflight(nav=True):
            self._note(f"refused: {why}")
            return NavResult("refused", why, self.poses.pose())
        took, why = self._own()
        if why:
            return NavResult("stopped", why, self.poses.pose())
        self.mode = "navi"
        self.poses.begin_drive()
        r = None
        try:
            r = self._navigate(tuple(goal), cancel)  # type: ignore[arg-type]
            r.events = list(self.events) + r.events
            return r
        finally:
            speeds = self.poses.end_drive()
            if r is not None:
                r.speeds = speeds
            self.mode = None
            if took:
                self.gate.release_motion()

    def _send(self, goal: Pose) -> int:
        """normal_navi(goal); returns the task id from before it (the new task shows a poll or so later)."""
        before = self._task()[0]
        self.v.normal_navi(goal)
        self._note(f"normal_navi -> ({goal[0]:.3f}, {goal[1]:.3f}, {math.degrees(goal[2]):.1f} deg)")
        return before

    def _find_new(self, before: int) -> Optional[int]:
        """The task id of the task just sent, once it shows (None: it never did within NEW_TASK_S)."""
        t0, ev = self.clock(), threading.Event()
        while self.clock() - t0 <= NEW_TASK_S:
            tid, st, _ = self._task()
            if tid != before or st == g2base.RUNNING:
                return tid
            self._wait(ev, POLL_S)
        return None

    def _navigate(self, goal: Pose, cancel: threading.Event) -> NavResult:
        t0 = self.clock()
        p0 = self.poses.pose()
        dist = math.dist(p0[:2], goal[:2]) if p0 else 0.0
        limit = START_S + dist / NAVI_MIN_SPEED
        res = NavResult("failed", "", p0)
        resends, lost_since, tick = 0, None, 0
        if self.guard is not None:
            self.guard.reset()

        def stop_now(why: str, status: str, t_seen: float, tid: Optional[int], **kw) -> NavResult:
            """Cancel our task and wait for the standstill; the result says how far it rolled."""
            here = self.poses.pose() or p0 or goal
            t_sent = time.perf_counter()
            res.stop_ms = (t_sent - t_seen) * 1e3  # our part: the stop seen -> the cancel request sent
            ok = self._cancel(tid) if tid is not None else True
            res.cancel_call_ms = (time.perf_counter() - t_sent) * 1e3
            self.budget.add("stop_to_cancel_ms", res.stop_ms)
            self.budget.add("vendor_cancel_call_ms", res.cancel_call_ms)
            res.brake_m = self._standstill(here)
            if ok and not self._wait_terminal():  # (12-08: a cancel can sit in 6 for ~1 min with dead wheels)
                why += " (the vendor's task is still cancelling: the next drive waits for it)"
            if not ok:
                why += " (the cancel call failed: check the base stopped)"
            res.status, res.why, res.pose = status, why, self.poses.pose()
            res.t = self.clock() - t0
            for k, v in kw.items():
                setattr(res, k, v)
            self._note(f"{status}: {why} (rolled {res.brake_m * 100:.1f} cm)")
            return res

        try:
            try:
                before = self._send(goal)
            except RuntimeError as e:  # the vendor refused at once ("No valid path", not localised...): nothing runs
                res.status, res.why = "refused", f"the base refused: {e}"[:200]
                self._note(res.why)
                return res
            tid = self._find_new(before)
            if tid is None:
                res.status, res.why = "failed", "the vendor took no navigation task (nothing showed in the task state)"
                return res
            seen_running = False
            while True:
                woke = self._wait(cancel, POLL_S)
                t_seen = time.perf_counter()
                tick += 1
                self.gate.active(self.who)
                if woke or cancel.is_set():
                    return stop_now("cancelled", "stopped", t_seen, tid)
                if bad := self.health():
                    r = stop_now("robot error while driving: " + "; ".join(bad), "failed", t_seen, tid, fatal=True)
                    self.gate.stop("base: " + "; ".join(bad))
                    return r
                if g := self._gate_closed():
                    if g[0] != "pause":
                        return stop_now(f"{g[0]}: {g[1]}", "stopped", t_seen, tid)
                    tid = self._hold_pause(tid, goal, cancel, res)
                    if tid is None:
                        return res
                    continue
                tid_now, st, msg = self._task()
                if tid_now == tid and st == g2base.RUNNING:
                    seen_running = True
                speed = self.poses.speed()
                self.v_now = speed
                steady = self.poses.speed_fit()
                res.max_speed = max(res.max_speed, speed)  # (the live estimate: the brake bar uses it)
                if steady > OVERSPEED_STOP * VENDOR_VX:
                    return stop_now(f"measured {steady:.2f} m/s, over {OVERSPEED_STOP} x the vendor's {VENDOR_VX} m/s",
                                    "failed", t_seen, tid)
                why_lost = self.poses.why_not_localised()
                if why_lost:
                    lost_since = lost_since if lost_since is not None else self.clock()
                    if self.clock() - lost_since >= LOC_LOST_S:
                        return stop_now(f"lost localisation while driving: {why_lost}", "failed", t_seen, tid)
                else:
                    lost_since = None
                if self.seen_sweep is not None and goto3.goto3_on() and (fp := self._follow_pose()) is not None:
                    # nav-goto3: the vendor's drive covers floor too (seen_sweep's driven cells): the drive that follows
                    # starts with no free start circle (the vendor stopped there seconds ago, not a placed base)
                    self.seen_sweep.mark_driven(self.clock(), fp)
                if self.guard is not None and tick % WATCH_EVERY == 0 and seen_running:
                    # normal_navi may speed up to the vendor's top speed between two sweeps, and the measured speed
                    # lags (SPEED_WINDOW_S): the watch's stopping distance assumes that top speed while moving
                    hit = self._watch(goal, navi_vx() if speed > WATCH_DIR_SPEED else speed)
                    if hit is not None:
                        stop_now(f"our LiDAR watch: something {hit:.2f} m ahead", "blocked", t_seen, tid)
                        if resends >= WATCH_RESENDS or not self._wait_clear(goal, cancel):
                            if cancel.is_set() or (g := self._gate_closed()):
                                # review nav4: a stop word / STOP / PAUSE while waiting for the way to clear is a stop,
                                # not "blocked" (a blocked end line asks the person "wait, or go around?")
                                res.status, res.why = "stopped", ("cancelled" if cancel.is_set() else f"{g[0]}: {g[1]}")
                                res.pose = self.poses.pose()
                                return res
                            res.status = "blocked"
                            res.why = f"{self.guard.what()} stayed in the way ({hit:.2f} m ahead, {WATCH_HOLD_S:.0f} s)"
                            res.blocker = self._ahead(hit)
                            return res
                        resends += 1
                        self._wait_terminal()
                        if why := self.preflight(nav=True):
                            res.status, res.why = "failed", f"not sent again: {why}"
                            return res
                        before = self._send(goal)
                        tid = self._find_new(before)
                        if tid is None:
                            res.status, res.why = "failed", "the vendor took no navigation task after the watch cleared"
                            return res
                        seen_running = False
                        continue
                if tid_now != tid:
                    continue  # (an older task's state: ours not shown yet)
                if g2base.BLOCKED in msg:
                    why = "base blocked: its own obstacle check refused (collision wait time exceeded)"
                    if st in g2base.TERMINAL:  # (it already failed: nothing of ours runs to cancel)
                        res.status, res.why, res.pose, res.t = "blocked", why, self.poses.pose(), self.clock() - t0
                        self._note(f"blocked: {why}")
                        return res
                    return stop_now(why, "blocked", t_seen, tid)
                if st == g2base.FAILED:
                    res.status, res.why, res.pose, res.t = "failed", f"the base refused: {msg or 'task failed'}", \
                        self.poses.pose(), self.clock() - t0
                    self._note(res.why)
                    return res
                if st == 7:  # cancelled, and not by us (we return on our own cancels)
                    res.status, res.why = "failed", "the vendor cancelled the task (the Pad or the remote?)"
                    return res
                if st == g2base.SUCCEEDED:
                    return self._arrived(goal, t0, res, cancel)
                if self.clock() - t0 > limit:
                    return stop_now(f"no arrival after {limit:.0f} s", "failed", t_seen, tid)
        except BaseException:
            # anything that ends this loop early (a GDK read that raises, Ctrl-C): the vendor would drive on with
            # nobody watching the gate. Cancel what runs, then let it out.
            try:
                tid_now, st, _ = self._task()
                if st not in g2base.TERMINAL:
                    self._cancel(tid_now)
            except Exception:  # noqa: BLE001
                pass
            raise

    def _ahead(self, dist: Optional[float]) -> Optional[Tuple[float, float]]:
        """nav5: map xy `dist` m past the base's front along its heading (where a blocked drive's watch saw it)."""
        from roplay.runtime.navigation.watch import FOOTPRINT

        p = self.poses.pose()
        if p is None or dist is None or not math.isfinite(dist):
            return None
        d = FOOTPRINT[0] + dist
        return (p[0] + d * math.cos(p[2]), p[1] + d * math.sin(p[2]))

    def _watch(self, goal: Pose, speed: float) -> Optional[float]:
        """Our LiDAR watch along the measured motion: the distance of a hit, or None."""
        p = self.poses.pose()
        if p is None:
            return None
        vx, vy = self.poses.velocity()
        c, s = math.cos(p[2]), math.sin(p[2])
        d = (c * vx + s * vy, -s * vx + c * vy)  # base frame
        remaining = math.dist(p[:2], goal[:2])
        if math.hypot(*d) < WATCH_DIR_SPEED:  # standing, starting or turning on the spot: look toward the goal
            gx, gy = goal[0] - p[0], goal[1] - p[1]
            d = (c * gx + s * gy, -s * gx + c * gy) if remaining > ARRIVE_POS else (1.0, 0.0)
        v = self.guard.check(d, speed, remaining)
        return v.distance if v.stop else None

    def _wait_clear(self, goal: Pose, cancel: threading.Event) -> bool:
        """After a watch hit: wait for the strip to clear (the watch's own confirm), at most WATCH_HOLD_S."""
        t0, ev = self.clock(), threading.Event()
        while self.clock() - t0 < WATCH_HOLD_S:
            if self._wait(cancel, 1.0 / (POSE_HZ)) or self._gate_closed():
                return False
            self.gate.active(self.who)
            if self._watch(goal, 0.0) is None and not self.guard.watch.stopped:
                self._note(f"the way cleared after {self.clock() - t0:.1f} s: sending the goal again")
                return True
        return False

    def _hold_pause(self, tid: int, goal: Pose, cancel: threading.Event, res: NavResult) -> Optional[int]:
        """PAUSE: pause_task (cancel if not confirmed); wait; RESUME: resume_task (or send the goal again). The task id
        to watch after, or None with `res` filled (stopped)."""
        g = self._gate_closed()
        paused = False
        t_seen = time.perf_counter()
        try:
            self.v.pause(tid)
            paused = self._wait_state(tid, (3, 4))
        except Exception as e:  # noqa: BLE001
            self._note(f"pause_task({tid}): {e}")
        if not paused:
            if not self._cancel(tid):
                self.gate.stop("base: couldn't pause or cancel its task on PAUSE")
                res.status, res.why, res.fatal = "failed", "couldn't pause or cancel the base's task on PAUSE", True
                return None
        self.budget.add("pause_to_call_ms", (time.perf_counter() - t_seen) * 1e3)
        self._note(f"PAUSE ({g[1] if g else ''}): task {'paused' if paused else 'cancelled'}, waiting")
        while (g := self._gate_closed()) and g[0] == "pause":
            self.gate.active(self.who)
            if self._wait(cancel, POLL_S) or cancel.is_set():
                if paused:
                    self._cancel(tid)
                res.status, res.why, res.pose = "stopped", "cancelled while paused", self.poses.pose()
                return None
        if g:
            if paused:
                self._cancel(tid)
            res.status, res.why, res.pose = "stopped", f"{g[0]} while paused: {g[1]}", self.poses.pose()
            return None
        if why := self.preflight(nav=True, task_busy_ok=paused):
            if paused:
                self._cancel(tid)
            res.status, res.why = "failed", f"not resumed: {why}"
            return None
        if paused:
            try:
                self.v.resume(tid)
                if self._wait_state(tid, (2, 5)):
                    self._note("RESUME: task resumed")
                    return tid
            except Exception as e:  # noqa: BLE001
                self._note(f"resume_task({tid}): {e}")
            self._cancel(tid)
            self._wait_terminal()
        before = self._send(goal)  # what is left of a map-frame drive is the goal itself
        self._note("RESUME: the goal sent again")
        tid = self._find_new(before)
        if tid is None:
            res.status, res.why, res.pose = "failed", "the vendor took no task when the goal was sent again", \
                self.poses.pose()
        return tid

    def _wait_state(self, tid: int, states: Sequence[int]) -> bool:
        t0, ev = self.clock(), threading.Event()
        while self.clock() - t0 <= PAUSE_CONFIRM_S:
            t, st, _ = self._task()
            if t == tid and st in states:
                return True
            self._wait(ev, POLL_S)
        return False

    def _wait_terminal(self, timeout: float = BRAKE_WAIT_S) -> bool:
        t0, ev = self.clock(), threading.Event()
        while self.clock() - t0 <= timeout:
            if self._task()[1] in g2base.TERMINAL:
                return True
            self._wait(ev, POLL_S)
        return False

    def _arrived(self, goal: Pose, t0: float, res: NavResult, cancel: threading.Event) -> NavResult:
        self._wait(cancel, SETTLE_S)  # the parking roll is part of where it stopped
        p = self.poses.pose()
        res.pose, res.t = p, self.clock() - t0
        if p is None:
            res.status, res.why = "failed", "arrived, but no map pose to check it against"
            return res
        res.off = _off(p, goal)
        ok = res.off[0] <= ARRIVE_POS and res.off[1] <= ARRIVE_YAW
        res.status = "done" if ok else "failed"
        res.why = (f"arrived {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off" if ok else
                   f"stopped {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off the goal "
                   f"(bar {ARRIVE_POS * 100:.0f} cm / {math.degrees(ARRIVE_YAW):.0f} deg)")
        self._note(f"{res.status}: {res.why}, top speed {res.max_speed:.2f} m/s, {res.t:.1f} s")
        return res

    # --- follow --------------------------------------------------------------------------------------------------
    def _follow_pose(self) -> Optional[Pose]:
        """Follow's frame: odometry (TF) when there is a g2base.Base (no map needed), else the map pose."""
        if self.base is not None:
            return self.base.pose()
        return self.poses.pose()

    def follow(self, cancel: threading.Event) -> NavResult:
        self.events = []
        if self.person is None:
            return NavResult("refused", "no person tracker on this driver")
        if why := self.preflight(nav=False):
            self._note(f"refused: {why}")
            return NavResult("refused", why)
        took, why = self._own()
        if why:
            return NavResult("stopped", why)
        self.poses.begin_drive()
        r = None
        try:
            try:
                self.v.chassis_control(self._vel_mode())
                self.mode = "smart"
            except Exception as e:  # noqa: BLE001 -- no velocity mode: goals re-sent instead (plan §5)
                self._note(f"smart velocity mode refused ({e}): following by re-sent goals")
                if why := self.preflight(nav=True):
                    return NavResult("refused", f"no velocity mode, and the goal fallback can't run: {why}")
                self.mode = "resend"
                r = self._follow_resend(cancel)
            else:
                from roplay.runtime.navigation import replan

                self.job_kind = "follow"
                r = self._follow_planned(cancel) if replan.enabled() else self._follow_smart(cancel)
                if r.status == HANDOVER:  # (blocked on the straight line: the planner's follow, same person, same clock)
                    ev = list(r.events)
                    r = self._follow_planned(cancel, handover=self.job_t0)
                    r.events = ev + r.events
            r.events = list(self.events) + r.events
            return r
        finally:
            self.job_kind = None
            speeds = self.poses.end_drive()
            if r is not None:
                r.speeds = speeds
            self.mode = None
            self.v_now = 0.0
            if took:
                self.gate.release_motion()

    def _turn_ok(self, tick: int, vx: float, w: float, pose: Optional[Pose] = None) -> bool:
        """nav-follow2, every follower's turn guard (turn_guard.py): False when the footprint's swept area over the
        next moment of (vx, w) meets an obstacle point -- the caller sends no turn then (on the spot: a hold). The
        points are re-read at the LiDAR's rate (every WATCH_EVERY ticks), kept between; the robot's own returns
        (turn_guard.SelfMask, learned from the forward watch's points while the base moves) are left out."""
        from roplay.runtime.navigation import turn_guard

        if self.guard is None or not turn_guard.enabled():
            return True
        moving = abs(w) > 1e-6 or abs(vx) > 1e-3
        if moving and (tick % WATCH_EVERY == 0 or self._turn_pts is None):
            self._turn_pts = self._turn_points(pose)
        if abs(w) < 1e-6:
            return True
        hits = turn_guard.sweep_hit_points(self._turn_pts, vx, w)
        if len(hits) < turn_guard.MIN_HITS:
            return True
        # blocked only by returns that sit on the robot's skin (maybe its own): a short probe turn tells
        return pose is not None and self._self_mask.probe(self.clock(), pose, hits)

    def _turn_points(self, pose: Optional[Pose] = None) -> np.ndarray:
        """The turn guard's obstacle points without the robot's own (turn_guard.SelfMask, fed with each read) and
        without the followed person's own body when they stand clear of the sweep (PERSON_CLEAR_M: turning to face
        them must not be refused on their legs, or the floor watch's memory of their feet)."""
        raw = self.guard.turn_points()
        if pose is not None:
            self._self_mask.update(self.clock(), pose, raw)
        pts = self._self_mask.filter(raw)
        per = self._person_xy
        if pose is not None and per is not None and pts is not None and len(pts):
            c, s_ = math.cos(pose[2]), math.sin(pose[2])
            dx, dy = per[0] - pose[0], per[1] - pose[1]
            bx, by = c * dx + s_ * dy, -s_ * dx + c * dy
            if math.hypot(bx, by) >= PERSON_CLEAR_M:
                pts = pts[np.hypot(pts[:, 0] - bx, pts[:, 1] - by) > PERSON_BODY_R]
        return pts

    def _enrolled_at(self) -> float:
        """When the person was enrolled on the follow's clock (TrackerSource stamps the look that found them; a
        source without a stamp: 0)."""
        ls = getattr(self.person, "last_seen", None)
        t = ls() if callable(ls) else 0.0
        return t if math.isfinite(t) else 0.0

    def _vel_mode(self) -> int:
        """nav-goto3: the vendor mode our velocity loops run in: smart (2, its collision check on), or under
        ROPLAY_NAV_PLAIN=1 plain (0, no vendor check) -- then our watch looks at the whole body's height
        (smooth.BODY_BAND) until the loop ends (_end_remote), as the vendor's 3-D check did."""
        if vendor_pad.plain_on():
            if self.guard is not None:
                self.guard.watch.band = smooth.BODY_BAND
            return PLAIN_MODE
        return SMART_MODE

    def _end_remote(self) -> None:
        """After velocity mode: end the vendor's remote-control task so the next navigation is accepted (GUESS: the
        mode runs as task type 3 until cancelled)."""
        if self.guard is not None:
            self.guard.watch.band = None  # (nav-goto3: the plain mode's whole-body band ends with the loop)
        try:
            tid, st, _ = self._task()
            if st not in g2base.TERMINAL:
                self._cancel(tid)
                self._wait_terminal()
        except Exception as e:  # noqa: BLE001
            self._note(f"ending the remote-control task: {e}")

    def _follow_smart(self, cancel: threading.Event) -> NavResult:
        ctl = FollowController(self.lim)
        t0 = self.job_t0 = self.clock()
        p = self._follow_pose()
        if p is None or not self.person.start(0.0, p):
            self._end_remote()
            return NavResult("failed", "I can't see you to follow", p)
        first = self.person.where()
        ctl.start(self._enrolled_at(), first)
        link = TwistLink(self.v, self.clock, budget=self.budget, wait=self._wait, on_send=self.poses.note_cmd)
        res = NavResult("failed", "", p)
        last_tick = self.clock()
        sm, stall, wzf = smooth.enabled(), smooth.StallWatch(), smooth.WzFilter()
        # nav-doorway in follow (nav-overnight): the squeeze through a narrow passage on the way to the person, behind
        # ROPLAY_NAV_TIGHT=1 (off -> exactly as before); the full-height check is the squeeze's own (_squeeze_points: the
        # LiDAR body band 0.05-1.8 m + the floor watch, the carry-pose width)
        sq = smooth.Squeeze(smooth.tight_on() and sm and self.guard is not None and not vendor_pad.plain_on())
        vy, stall_pending = 0.0, False
        self.ticks.clear()
        tick, self._turn_pts = 0, None
        blocked_since: Optional[float] = None
        go_around = go_around_on() and self.guard is not None
        detour: Optional[Tuple[float, float, Pose]] = None  # (odom heading, since, from where): stepping round
        backout: Optional[Tuple[float, Pose]] = None  # (since, from where): backing out along the trail (boxed in)
        turn_held_since: Optional[float] = None
        rear: Optional[LidarGuard] = None  # the rear watch, made at the first reverse
        # nav-giveway2: the evidence a reverse goes over (seen sweep's), the last pose and reverse command (the measure),
        # when the rear-blind line was said
        seen_rev = backing.seen_on()
        rev_ev = self._rev_evidence()
        self.rev_beyond_m, p_last, rev_last_t, said_rear = 0.0, None, -math.inf, -math.inf
        try:
            while True:
                woke = self._wait(cancel, TWIST_DT)
                t_seen = time.perf_counter()
                now = self.clock()
                tick += 1
                self.budget.add("twist_period_ms", (now - last_tick) * 1e3)
                # nav-overnight: the controller's ramp over the tick's real length (the robot's loop ran at ~12 Hz on
                # 12-18, so TWIST_DT's 0.05 s per tick ramped at 0.31 m/s^2, not ACCEL's 0.5: 8.7 % of the open-space
                # speed the person asked for went to the ramp in the scorecard's replay). Capped: a stalled tick
                # doesn't jump the speed
                dt_tick = min(TICK_DT_MAX, max(TWIST_DT, now - last_tick))
                last_tick = now
                self.gate.active(self.who)
                halt = self._halt(cancel, woke, t_seen, link, res, now - t0, self._follow_pose, p, "following")
                if halt == HALT_END:
                    ctl.stop(res.why)
                    return res
                if halt == HALT_HOLD:
                    continue  # paused: zero twist each tick until RESUME (the follow carries on after)
                t = now - t0
                p = self._follow_pose()
                if p is None:
                    link.zero()
                    res.status, res.why, res.fatal = "failed", "lost odometry while following", True
                    return res
                # nav-giveway2: the reverse over floor without evidence since the last tick (before this tick marks it)
                self.rev_beyond_m += self._rev_beyond(now, p_last, p, now - rev_last_t <= REV_BRAKE_S)
                p_last = p
                if rev_ev is not self.seen_sweep:  # (the driven-only evidence: marked here; the seen sweep's in _sweep_hold)
                    rev_ev.mark_driven(now, p)
                seen = self.person.update(t, p)
                cmd = ctl.step(t, dt_tick, p, seen)
                vx, w = cmd.v, cmd.w
                if self.v_now > 1e-3 or not self.trail.pts:  # (nav-overnight: only floor driven forward is evidence -- a reverse added its
                    # own poses -- and so did each held tick after one -- and so stretched the trail behind it,
                    # OFF_TRAIL_M at a time, without end: simbench procthor 0, a give-way backed 1.5 m blind onto a box)
                    self.trail.add(now, p)
                tr_ = getattr(self.person, "tracker", None)
                self._person_xy = (tr_.track.x, tr_.track.y) if tr_ is not None and tr_.track is not None else None
                if backout is not None:  # nav-follow2: boxed in -> back out along the trail until a heading clears
                    from roplay.runtime.navigation import follow_avoid

                    vx, w = -backing.REV_MAX, 0.0
                    if tick % WATCH_EVERY == 0:
                        self._turn_pts = self._turn_points()
                        h = follow_avoid.detour(self._turn_pts, cmd.head_yaw)
                        backed = math.dist(p[:2], backout[1][:2])
                        if h is not None and backed >= BACKOUT_MIN_M:
                            self._note(f"follow: backed out {backed:.2f} m; stepping round ({math.degrees(h):+.0f} deg)")
                            detour, backout = (wrap(p[2] + h), now, p), None
                        elif backed >= BACKOUT_M or now - backout[0] > BACKOUT_S or (
                                rev_ev.reverse_room(now, p) <= REV_END_M if seen_rev else
                                self.trail.room(now, p) <= backing.OFF_TRAIL_M + 1e-6):
                            link.zero()
                            self._note(f"follow: backed out {backed:.2f} m, still boxed in: the planner's follow")
                            res.status, res.why, res.pose, res.t = HANDOVER, "boxed in: going round", p, t
                            return res
                if detour is not None:  # nav-follow2: stepping round what was in the way (follow_avoid)
                    from roplay.runtime.navigation import follow_avoid

                    if tick % WATCH_EVERY == 0:
                        self._turn_pts = self._turn_points()
                        need = (ctl.gap or 0.0) - PED_STOP
                        if (cmd.state != FOLLOWING or follow_avoid.line_clear(self._turn_pts, cmd.head_yaw, need)
                                or now - detour[1] > DETOUR_MAX_S or math.dist(p[:2], detour[2][:2]) > DETOUR_MAX_M):
                            self._note(f"follow: detour over after {now - detour[1]:.1f} s, "
                                       f"{math.dist(p[:2], detour[2][:2]):.2f} m")
                            detour = None
                    if detour is not None:
                        err = wrap(detour[0] - p[2])
                        w = max(-self.lim.wz, min(self.lim.wz, K_TURN_DETOUR * err))
                        vx = 0.0 if abs(err) > follow_avoid.TURN_FIRST else \
                            min(self.lim.vx * math.cos(err), self.v_now + self.lim.accel * dt_tick)
                thr: List[str] = []  # what lowered vx this tick, in order (logged)
                if detour is not None or backout is not None:
                    thr.append("detour" if detour is not None else "backout")
                sq_cap, vy = math.inf, 0.0
                if sq.on:  # (nav-doorway: only straight at the person, never while stepping round / backing out)
                    plain_go = detour is None and backout is None and cmd.state == FOLLOWING
                    sq_cap, vy, sq_fatal = self._squeeze_tick(sq, link, now, max(0.0, (ctl.gap or 0.0) - PED_STOP), vx,
                                                              p, allow=plain_go, stalled=stall.holding(now))
                    if sq_fatal is not None:
                        link.zero()
                        res.status, res.why, res.pose, res.t, res.fatal = "failed", sq_fatal, p, t, True
                        return res
                    if stall_pending:
                        stall_pending = False
                        if not (sq.want_plain or sq.plain):
                            ctl.vendor_held()
                hit = self.guard.check((1.0, vy / max(vx, smooth.SQUEEZE_V)) if vx > 0 else (1.0, 0.0),
                                       min(max(vx, 0.0), smooth.SQUEEZE_V) if sq.plain else max(vx, 0.0),
                                       math.inf) if vx > 0 else None
                why_held = None
                if hit is not None:
                    if hit.stop:
                        vx, why_held = 0.0, "watch"
                    elif sm and sq.held(self.guard.bare_gap()):
                        vx, why_held = 0.0, "hold gap"
                    elif sm and stall.holding(now):
                        vx, why_held = 0.0, "stall"
                    elif hit.distance is not None:
                        v0 = vx
                        vx = min(vx, self.lim.v_for_room(hit.distance - STOP_MARGIN))
                        if vx < v0 - 1e-6:
                            thr.append("room")
                        if sm:
                            v0 = vx
                            vx = min(vx, sq.cap(self.guard.bare_gap()))
                            if vx < v0 - 1e-6:
                                thr.append("taper")
                if vx > sq_cap:
                    vx = sq_cap
                    thr.append("squeeze")
                if vx < 0.0:  # nav-follow2: reversing (giving way / backing out) -- backing.py, docs/research/nav_backing.md
                    if rear is None:
                        rear = LidarGuard(self.guard.scans, self.guard.watch.profile, self.guard.watch.base_z, self.budget)
                    # (nav-giveway2, ROPLAY_GIVEWAY_SEEN=1: the room is the floor behind with seen_sweep's evidence --
                    # seen lately, seen clear, driven, the start circle -- and nothing beyond it; else the driven trail
                    # + its one off-trail step)
                    if seen_rev:
                        # (less what the reverse in flight still covers before a lower command reaches the wheels:
                        # reverse_speed assumes the base answers at once -- the bench, latency 0.15 s, overran its
                        # evidence by ~1 cm at 0.15 m/s without this)
                        from roplay.runtime.navigation.smooth import LAT_CMD

                        room_b = max(0.0, rev_ev.reverse_room(now, p) - max(0.0, -self.v_now) * (LAT_CMD + TWIST_DT))
                    else:
                        room_b = self.trail.room(now, p)
                    rh = rear.check((-1.0, 0.0), -vx, room_b)
                    if rh.stop:
                        vx, why_held = 0.0, "rear"
                    else:
                        vx = -min(-vx, backing.reverse_speed(room_b, rh.distance), self.lim.vx)
                        if seen_rev:  # (the base answers LAT_CMD + a tick late: stop inside the evidence even so)
                            from roplay.runtime.navigation.smooth import LAT_CMD

                            vx = -min(-vx, backing.reverse_speed_lat(room_b, rh.distance, LAT_CMD + TWIST_DT))
                        if vx > -1e-3:
                            vx, why_held = 0.0, "trail"
                            if seen_rev and cmd.state == GIVING_WAY:
                                # no evidence behind and they keep coming: a glance back where a head pose sees that
                                # floor (the floor watch keeps only what lies ahead of base_link: in practice none),
                                # else hold and say so
                                look, _, n_blind = rev_ev.rear_look(now, p)
                                sched = getattr(self.gaze, "sched", None)
                                if look is not None and sched is not None:
                                    sched.request_sweep(now, *look)
                                    why_held = "rear look"
                                else:
                                    why_held = "rear blind"
                                    if now - said_rear >= backing.REAR_SAY_GAP_S:
                                        said_rear = now
                                        self._note(f"follow: giving way, no floor evidence behind ({n_blind} cells no "
                                                   f"head pose sees): holding. said: {backing.REAR_BLIND_LINE}")
                                        try:
                                            self.on_say(backing.REAR_BLIND_LINE)
                                        except Exception as e:  # noqa: BLE001 -- the follow goes on
                                            self._note(f"say hook: {e}")
                # nav-follow2 (12-17 run c): something in the way of the straight line to the person, who is out past
                # the gap -- held, or crawling at the taper's floor -- for GO_AROUND_S: step round it (follow_avoid: the
                # heading nearest theirs that clears it), or, when no heading does, the planner's follow takes over
                stuck = hit is not None and (why_held in ("watch", "hold gap", "stall") or (
                    sm and smooth.cap(self.guard.bare_gap()) <= smooth.MIN_V + 1e-6))
                if not (stuck and detour is None and ctl.gap is not None and ctl.gap > PED_RESUME
                        and cmd.state == FOLLOWING):
                    blocked_since = None
                elif blocked_since is None:
                    blocked_since = now
                elif go_around and now - blocked_since >= GO_AROUND_S:
                    from roplay.runtime.navigation import follow_avoid

                    ahead = hit.distance if hit.distance is not None else -1.0
                    self._turn_pts = self._turn_points()
                    h = follow_avoid.detour(self._turn_pts, cmd.head_yaw)
                    if h is None and self.trail.room(now, p) >= BACKOUT_MIN_M:  # boxed in: back out first
                        self._note(f"follow: blocked ({why_held or 'taper'}, {ahead:.2f} m ahead), no heading clears "
                                   "it: backing out along the trail")
                        backout, blocked_since, vx, why_held = (now, p), None, 0.0, "backout"
                    elif h is None:
                        link.zero()
                        self._note(f"follow: blocked {now - blocked_since:.1f} s ({why_held or 'taper'}, {ahead:.2f} m "
                                   "ahead), no heading clears it: the planner's follow")
                        res.status, res.why, res.pose, res.t = HANDOVER, "blocked: going round", p, t
                        return res
                    if h is not None:
                        detour, blocked_since = (wrap(p[2] + h), now, p), None
                        self._note(f"follow: stepping round ({math.degrees(h):+.0f} deg, {ahead:.2f} m ahead)")
                        vx, why_held = 0.0, "detour"
                if cmd.state == GIVING_WAY and vx < 0.0 and abs(w) > 0.0:
                    # nav-overnight (simbench procthor 3): backing away from the person within ~1 m, a reversing arc
                    # swings the front corners at them -- back straight (a turn on the spot to face them is still the
                    # turn guard's to allow: their body within PERSON_CLEAR_M counts)
                    w = 0.0
                v0 = min(vx, self.lim.vx)
                vx = self._cap(v0)
                if vx < v0 - 1e-6:
                    thr.append("gaze")  # (nav-gaze's floor freshness: the start look / the stale-floor creep)
                self.v_want = ctl.desire  # (nav-gaze reads the controller's wanted speed)
                arced = False
                if blend_on() and detour is None and backout is None and why_held is None and \
                        cmd.state == FOLLOWING and ctl.desire > BLEND_DESIRE and abs(cmd.head_yaw) <= BLEND_BEARING:
                    # nav-overnight (the steerable wheels' swivel): with the person within BLEND_BEARING it drives an
                    # arc no tighter than 1/ARC_K -- the wheels keep one steering angle while the speed builds -- and a
                    # start held for the gaze's floor look (or the ramp's first tick) waits with the wheels straight,
                    # instead of a turn on the spot and then a re-steer into the drive (12-18 replay: 44 spin -> drive
                    # switches, 81 of the spin ticks in a gaze start hold)
                    w_arc = ARC_K * vx if vx >= ARC_V_MIN else 0.0
                    if abs(w) > w_arc + 1e-9:
                        w, arced = math.copysign(w_arc, w), True
                sw = self._sweep_hold(vx, w, tick)  # (nav-lowbox: a turn only over floor seen / driven)
                w = self._sweep_w_now(w)
                if sw is not None:
                    w, why_held = 0.0, why_held or sw
                # (a turn held for floor no head pose can see from here is boxed in as the turn guard's: the same way
                # out -- back out along the trail, from where the floor that was beside the base lies ahead)
                if sw == "sweep blind" or not self._turn_ok(tick, vx, w, p):  # (nav-follow2: no turn into what's beside the base -- a hold)
                    w, why_held = 0.0, why_held or "turn"
                    # boxed in: it must turn to face them (bearing past TURN_FIRST) and can't, for TURN_STUCK_S ->
                    # back out along the trail (12-17 run d: 234 ticks held 'turn' between the wall and the box)
                    if go_around and backout is None and detour is None and abs(cmd.head_yaw) > 0.35 and \
                            cmd.state in (FOLLOWING, HOLDING):
                        turn_held_since = now if turn_held_since is None else turn_held_since
                        if now - turn_held_since >= TURN_STUCK_S and self.trail.room(now, p) >= BACKOUT_MIN_M:
                            self._note("follow: can't turn to face them here: backing out along the trail")
                            backout, turn_held_since = (now, p), None
                    else:
                        turn_held_since = None
                else:
                    turn_held_since = None
                    if why_held is not None and detour is None and abs(cmd.head_yaw) <= TURN_GUARD_MIN:
                        # held short of something: no heading trims on the spot (drive_path's rule; 12-17 run c: held at
                        # a box 0.3-0.5 m ahead with trims of 0.15-0.19 rad/s, the smart mode slid the base 0.8 m aside)
                        w = 0.0
                ctl.v = vx  # (the controller ramps from what was really sent)
                if sm:
                    w = wzf(vx, w)
                vy = vy if vx > 0 or (sq.plain and why_held == "hold gap") else 0.0
                if (aw := sq.align_wz()) is not None:  # nav-doorway: square up to the passage first, on the spot
                    vx, vy, w = 0.0, 0.0, aw
                    ctl.v = 0.0
                elif sq.plain:
                    w = 0.0  # (squeezing: the heading line_up squared stays; the person is beyond the door)
                link.send(vx, vy, w)
                if vx < 0.0:  # (nav-giveway2's measure: a reverse of ours is on)
                    rev_last_t = now
                spd = self.poses.speed()
                if sm and stall.update(now, vx, spd):
                    self._note(f"smooth: stalled (commanded {vx:.2f} m/s, moving {spd:.3f}): holding")
                    if sq.on:  # (nav-doorway: a smart-mode stall with a way through for us starts a squeeze -- the
                        stall_pending = True  # next tick's _squeeze_tick says; only then is it the person's hold)
                    else:
                        ctl.vendor_held()  # (follow: the vendor holds for the person -- wait for them to move off)
                if why_held is None and ctl.desire > vx + THROTTLE_TOL:  # (every throttle named: nav-follow2 12-18)
                    why_held = thr[0] if thr else ("ramp" if cmd.v > vx - 1e-6 else "cap")
                self._tick(t, p, (vx, vy, w), held=why_held, ahead=None if hit is None else hit.distance,
                           throttle=thr or None, squeeze=("plain" if sq.plain else "wants" if sq.want_plain else None), arc=arced or None,
                           backout=backout is not None or None, detour=detour is not None or None,
                           state=str(cmd.state), want=round(cmd.v, 4), desire=round(ctl.desire, 4),
                           **self._person_row(p, cmd))
                if self.person.head is not None:
                    self.person.head(cmd.head_yaw)
                self.v_now = vx
                res.max_speed = max(res.max_speed, vx)
                if cmd.state == LOST and abs(vx) < 1e-6:
                    res.status, res.why, res.pose, res.t = "failed", LOST_LINE, p, t
                    return res
        finally:
            link.close()
            res.events += [f"watchdog stalls {link.stalls}"] + ([f"squeezes {sq.count}"] if sq.on else [])
            res.events.append(f"reversed beyond evidence {self.rev_beyond_m:.3f} m")  # (nav-giveway2's measure)
            if res.status != HANDOVER:  # (handing over: the same remote-control session goes on)
                self._end_remote()
            if sq.plain:
                self._squeeze_mode(sq, False)

    def _halt(self, cancel: threading.Event, woke: bool, t_seen: float, link: "TwistLink", res: NavResult, t: float,
              where: Callable[[], Optional[Pose]], p_last: Optional[Pose], doing: str) -> Optional[str]:
        """A velocity-mode tick's stops, shared by follow and drive_path: the stop word / cancel (zero twist, the
        standstill measured), a robot error (gate STOP, fatal), the gate (STOP ends; PAUSE holds with a zero twist).
        HALT_END: `res` is filled, return it; HALT_HOLD: paused, next tick; None: go on."""
        if woke or cancel.is_set():
            link.zero()
            res.stop_ms = (time.perf_counter() - t_seen) * 1e3
            self.budget.add("stop_to_cancel_ms", res.stop_ms)
            res.brake_m = self._standstill(where() or p_last or (0.0, 0.0, 0.0), where)
            res.status, res.why, res.pose, res.t = "stopped", "cancelled", where(), t
            return HALT_END
        if bad := self.health():
            link.zero()
            self.gate.stop("base: " + "; ".join(bad))
            res.status, res.why, res.fatal = "failed", f"robot error while {doing}: " + "; ".join(bad), True
            return HALT_END
        if g := self._gate_closed():
            link.zero()
            if g[0] != "pause":
                res.status, res.why = "stopped", f"{g[0]}: {g[1]}"
                return HALT_END
            return HALT_HOLD
        return None

    # --- drive a path by velocity (exploration: we own the speed) ------------------------------------------------
    def drive_path(self, path: Sequence[Tuple[float, float]], cancel: threading.Event, goal_yaw: Optional[float] = None,
                   abort: Callable[[Pose], Optional[str]] = lambda p: None) -> NavResult:
        """Drive along a map-frame path (explore.py's plan) in the vendor's smart velocity mode, at our ceiling
        (`lim.vx`): the same preflight as follow plus a localised map pose, the dead-man and the one-mover lock, the
        gate / stop word / health every TWIST_DT, the TwistLink watchdog, and our LiDAR watch capping the speed (a hit
        holds the base; still in the way after WATCH_HOLD_S: blocked). `abort(pose)` -> a reason ends the drive early
        with status "replan" (the explorer's frontier was seen on the way). A path of one point only turns to
        `goal_yaw`. No velocity mode: refused (the explorer then uses normal_navi legs when supervised)."""
        from roplay.runtime.navigation.path_follow import PathFollower

        self.events = []
        if why := self.preflight(nav=False):
            self._note(f"refused: {why}")
            return NavResult("refused", why, self.poses.pose())
        if why := self.poses.why_not_localised():
            return NavResult("refused", f"{NOT_LOCALISED} ({why})", None)
        took, why = self._own()
        if why:
            return NavResult("stopped", why, self.poses.pose())
        self.poses.begin_drive()
        r = None
        try:
            try:
                self.v.chassis_control(self._vel_mode())
            except Exception as e:  # noqa: BLE001
                self._note(f"smart velocity mode refused ({e})")
                return NavResult("refused", f"no velocity mode: {e}", self.poses.pose())
            self.mode = "smart"
            self.job_kind, self.path_now = "drive", list(path)
            r = self._drive_smart(PathFollower(path, self.lim, goal_yaw), cancel, abort)
            r.events = list(self.events) + r.events
            self._note(f"drive_path {r.status}: {r.why}, top speed {r.max_speed:.2f} m/s, {r.t:.1f} s")
            return r
        finally:
            speeds = self.poses.end_drive()
            if r is not None:
                r.speeds, r.samples = speeds, self.poses.drive_samples
                if speeds:
                    self._note(f"drive_path speeds (median while moving): " + ", ".join(
                        f"{k} {v['median']:.3f}" for k, v in speeds.items()))
            self.job_kind, self.path_now = None, None
            self.mode = None
            self.v_now = 0.0
            if took:
                self.gate.release_motion()

    def back_off(self, dist: float, cancel: threading.Event) -> NavResult:
        """Reverse `dist` m straight back at BACKOFF_SPEED in velocity mode (after a drive ended blocked with something
        just ahead: forward is the one way it can't go). Our watch looks backwards; the gate, dead-man and the stop
        word as drive_path."""
        self.events = []
        if why := self.preflight(nav=False):
            return NavResult("refused", why, self.poses.pose())
        p0 = self.poses.pose()
        if p0 is None:
            return NavResult("refused", NOT_LOCALISED, None)
        took, why = self._own()
        if why:
            return NavResult("stopped", why, p0)
        res = NavResult("failed", "", p0)
        self.poses.begin_drive()
        try:
            try:
                self.v.chassis_control(self._vel_mode())
            except Exception as e:  # noqa: BLE001
                return NavResult("refused", f"no velocity mode: {e}", p0)
            self.mode = "smart"
            link = TwistLink(self.v, self.clock, budget=self.budget, wait=self._wait, on_send=self.poses.note_cmd)
            t0 = self.clock()
            self.guard.reset()
            try:
                while True:
                    woke = self._wait(cancel, TWIST_DT)
                    t_seen, now = time.perf_counter(), self.clock()
                    self.gate.active(self.who)
                    halt = self._halt(cancel, woke, t_seen, link, res, now - t0, self.poses.pose, p0, "backing off")
                    if halt == HALT_END:
                        return res
                    if halt == HALT_HOLD:
                        continue
                    p = self.poses.pose()
                    if p is None or now - t0 > START_S + dist / BACKOFF_SPEED:
                        link.zero()
                        res.status, res.why = "failed", "no pose" if p is None else "too slow backing off"
                        return res
                    left = dist - math.dist(p[:2], p0[:2])
                    if left <= 0.0:
                        link.zero()
                        self._standstill(p)
                        res.status, res.why, res.pose, res.t = "done", f"backed off {dist:.2f} m", self.poses.pose(), now - t0
                        return res
                    hit = self.guard.check((-1.0, 0.0), BACKOFF_SPEED, left)
                    if hit.stop:
                        link.zero()
                        res.status, res.why, res.pose = "blocked", "something behind", p
                        return res
                    link.send(-min(BACKOFF_SPEED, self.lim.v_for_room(left) + MIN_BACKOFF), 0.0, 0.0)
            finally:
                link.close()
                self._end_remote()
        finally:
            res.speeds = self.poses.end_drive()
            self.mode = None
            self.v_now = 0.0
            if took:
                self.gate.release_motion()

    # --- nav-doorway: a squeeze through a narrow passage in the vendor's plain mode (ROPLAY_NAV_TIGHT=1) ----------------
    def _squeeze_points(self, pose: Optional[Pose] = None) -> np.ndarray:
        """The last watch check's base-frame obstacle points (LiDAR band) and the floor watch's low ones (stale by at most
        one tick: the policy's input, not the stop -- the stop is the watch's own check), less the robot's own returns
        (nav-follow2's turn_guard.SelfMask: a hanging cable at the side would read as a narrowing forever)."""
        if self.guard is None:
            return np.zeros((0, 2))
        # the whole body band (smooth.BODY_BAND = explore.OBST_BAND 0.05-1.8 m, the robot's own box removed): the
        # vendor's 3-D check sees table tops / shelf edges at arm and torso height; a squeeze must too (coordinator 12-17)
        t0 = time.perf_counter()
        obs, _ = self.guard.costmap_points()
        self.budget.add("squeeze_points_ms", (time.perf_counter() - t0) * 1e3)
        parts = [obs] if obs is not None and len(obs) else []
        ex = self.guard.last_extra_pts
        if ex is not None and len(ex):
            parts.append(np.asarray(ex, float).reshape(-1, 2)[:, :2])
        pts = np.vstack(parts) if parts else np.zeros((0, 2))
        mask = getattr(self, "_self_mask", None)
        if mask is not None and len(pts):
            if pose is not None:
                mask.update(self.clock(), pose, pts)
            pts = mask.filter(pts)
        return pts

    def _squeeze_mode(self, sq: "smooth.Squeeze", plain: bool) -> None:
        """The watch's margins for the vendor mode now (plain: SQUEEZE_SIDE and the tight stop band; smart: the
        module's)."""
        from roplay.runtime.navigation import watch as wmod

        sq.switched(plain)
        if self.guard is not None:
            w = self.guard.watch
            w.side_margin = smooth.SQUEEZE_SIDE if plain else wmod.SIDE_MARGIN
            w.stop_band = smooth.tight_stopping_distance if plain else wmod.stopping_distance

    def _squeeze_switch(self, sq: "smooth.Squeeze", link: "TwistLink") -> Optional[str]:
        """Change the vendor's velocity mode to what `sq` wants, the base already crawling (<= SQUEEZE_V): zero, end the
        remote-control task (the vendor takes a new mode only from idle: the base brakes, ~2 cm from 0.1 m/s), request
        the other mode. None: switched; else why not (the drive goes on in the mode it has: a refused plain mode means
        the smart one's hold, as before)."""
        plain = sq.want_plain
        mode = PLAIN_MODE if plain else SMART_MODE
        t0 = time.perf_counter()
        link.zero()
        self._end_remote()
        try:
            self.v.chassis_control(mode)
        except Exception as e:  # noqa: BLE001
            try:
                self.v.chassis_control(SMART_MODE if plain else PLAIN_MODE)  # (back to the one it had)
            except Exception as e2:  # noqa: BLE001
                return f"no velocity mode after the switch: {e}; {e2}"
            sq.on = sq.on and not plain  # (plain refused: no more squeezes this drive)
            self._note(f"squeeze: {'plain' if plain else 'smart'} mode refused ({e})")
            return f"{'plain' if plain else 'smart'} mode refused: {e}"
        self._squeeze_mode(sq, plain)
        self.mode = "squeeze" if plain else "smart"
        ms = (time.perf_counter() - t0) * 1e3
        self.budget.add("squeeze_switch_ms", ms)
        self._note(f"squeeze: {'plain mode, crawling through' if plain else 'clear, smart mode again'} "
                   f"({sq.why}; switch {ms:.0f} ms)")
        return None

    def _squeeze_tick(self, sq: "smooth.Squeeze", link: "TwistLink", now: float, remaining: float, vx: float,
                      pose: Optional[Pose] = None, allow: bool = True, stalled: bool = False) -> \
            Tuple[float, float, Optional[str]]:
        """One tick of the tight mode in a velocity loop: (forward cap, sideways vy, a fatal reason or None). The cap is
        0 while a switch waits for the base to slow to SQUEEZE_V. `allow` False: no new squeeze starts (one running
        goes on)."""
        if not sq.on or self.guard is None or (not allow and not sq.plain and not sq.want_plain):
            return math.inf, 0.0, None
        pts = self._squeeze_points(pose)
        sq.update(now, pts, remaining, stalled=stalled, xy=None if pose is None else (pose[0], pose[1]))
        if sq.plain:  # (the robot day's numbers: the body strip's side room while squeezing)
            self.squeeze_side_min = min(getattr(self, "squeeze_side_min", math.inf),
                                        smooth.lateral_room(pts, 1), smooth.lateral_room(pts, -1))
        if sq.want_plain != sq.plain:
            if max(self.poses.speed(), self.v_now) > smooth.SQUEEZE_V + 0.02:
                return smooth.SQUEEZE_V, 0.0, None  # (slow first: the switch brakes)
            why = self._squeeze_switch(sq, link)
            if why is not None and why.startswith("no velocity mode"):
                return 0.0, 0.0, why
            self.v_now = 0.0
        return math.inf, sq.vy(pts) if vx > 0 else 0.0, None  # (vx: the path's wish, before any hold)

    def _drive_smart(self, fol, cancel: threading.Event, abort: Callable[[Pose], Optional[str]]) -> NavResult:
        t0 = self.clock()
        p = self.poses.pose()
        res = NavResult("failed", "", p)
        link = TwistLink(self.v, self.clock, budget=self.budget, wait=self._wait, on_send=self.poses.note_cmd)
        lost_since: Optional[float] = None
        held_since: Optional[float] = None
        held_at: Pose = p or (0.0, 0.0, 0.0)
        sm, stall, wzf = smooth.enabled(), smooth.StallWatch(), smooth.WzFilter()
        sq = smooth.Squeeze((smooth.tight_on() or self.tight_now) and sm and not vendor_pad.plain_on())  # nav-doorway
        #   (ROPLAY_NAV_TIGHT=1) / goto2; nav-goto3: none in the plain mode (no vendor envelope to squeeze past)
        vy = 0.0
        self.ticks.clear()
        tick = 0
        room = math.inf
        # a path's fixed allowance: driving it at NAVI_MIN_SPEED, and half a turn on the spot at every corner
        limit = START_S + fol.length() / NAVI_MIN_SPEED + len(fol.path) * math.pi / self.lim.wz
        turn_near: Any = _UNCHECKED
        if self.guard is not None:
            self.guard.reset()
        try:
            while True:
                woke = self._wait(cancel, TWIST_DT)
                t_seen = time.perf_counter()
                now = self.clock()
                tick += 1
                self.gate.active(self.who)
                if sq.plain or sq.want_plain:  # (nav-doorway: a squeeze crawls under NAVI_MIN_SPEED: its time is extra)
                    limit += TWIST_DT
                if now - t0 > limit:
                    link.zero()
                    res.brake_m = self._standstill(p or (0.0, 0.0, 0.0))
                    res.status, res.why, res.pose, res.t = "failed", f"not at the path's end after {limit:.0f} s", \
                        self.poses.pose(), now - t0
                    return res
                halt = self._halt(cancel, woke, t_seen, link, res, now - t0, self.poses.pose, p, "driving")
                if halt == HALT_END:
                    return res
                if halt == HALT_HOLD:
                    continue
                if why_lost := self.poses.why_not_localised():
                    link.zero()
                    lost_since = lost_since if lost_since is not None else now
                    if now - lost_since >= LOC_LOST_S:
                        res.brake_m = self._standstill(p or (0.0, 0.0, 0.0))
                        res.status, res.why, res.t = "failed", f"lost localisation while driving: {why_lost}", now - t0
                        return res
                    continue
                lost_since = None
                p = self.poses.pose()
                if (why := abort(p)) is not None:
                    link.zero()
                    res.brake_m = self._standstill(p)
                    res.status, res.why, res.pose, res.t = "replan", why, self.poses.pose(), now - t0
                    return res
                cmd = fol.step(p, room)
                if cmd.done:
                    link.zero()
                    self._standstill(p)
                    res.pose, res.t = self.poses.pose(), self.clock() - t0
                    res.status, res.why = "done", "at the path's end"
                    return res
                vx, wz = cmd.vx, cmd.wz
                why_held = None
                sq_cap, vy, sq_fatal = self._squeeze_tick(sq, link, now, fol.straight_left(p[0], p[1]), vx, p,
                                                          stalled=stall.holding(now))
                if sq_fatal is not None:
                    link.zero()
                    res.status, res.why, res.pose, res.t = "failed", sq_fatal, self.poses.pose(), now - t0
                    return res
                if tick % WATCH_EVERY == 0 or vx > 0:
                    hit = self.guard.check((1.0, vy / max(vx, smooth.SQUEEZE_V)),
                                           min(max(vx, self.v_now), smooth.SQUEEZE_V) if sq.plain else max(vx, self.v_now),
                                           fol.straight_left(p[0], p[1])) if vx > 0 else None
                    room = hit.distance if hit is not None and hit.distance is not None else math.inf
                    if hit is not None and hit.stop:
                        why_held = "watch"
                    elif sm and hit is not None and sq.held(self.guard.bare_gap()):
                        why_held = "hold gap"  # (nav-smooth: short of the vendor's hold, never pushed into it)
                    elif sm and vx > 0 and stall.holding(now):
                        why_held = "stall"
                    if why_held is not None:
                        vx = 0.0
                        if cmd.phase == "drive" and not (sq.on and why_held == "hold gap" and abs(wz) >= smooth.WZ_TRIM_ON
                                                         and self.guard.turn_blocked() is None):
                            wz = 0.0  # (held: no heading trims on the spot -- the wheels re-steer for each)
                        # (nav-doorway: held by the hold gap at an angle -- a door's jamb in the strip -- the heading
                        # the path wants is turned to on the spot where the corners clear: lined up, the strip clears)
                        if held_since is None:
                            held_since, held_at = now, p
                            self._note(f"smooth: held ({why_held}, {room:.2f} m ahead)" if sm else "held")
                        if now - held_since >= WATCH_HOLD_S:
                            link.zero()
                            res.brake_m = self._standstill(p)
                            what = (f"{self.guard.what()} stayed in the way ({room:.2f} m ahead, {WATCH_HOLD_S:.0f} s)"
                                    if why_held != "stall" else
                                    f"something stopped the base ({WATCH_HOLD_S:.0f} s; the vendor's check held it)")
                            res.status, res.why, res.pose, res.t = "blocked", what, self.poses.pose(), now - t0
                            res.blocker = self._ahead(room)
                            return res
                    elif vx > 0 and held_since is not None and (not sm or math.dist(p[:2], held_at[:2]) > HOLD_PROGRESS_M):
                        held_since = None
                    if sm and vx > 0 and hit is not None:
                        vx = min(vx, sq.cap(self.guard.bare_gap()))
                vx = min(vx, sq_cap)
                if vx == 0.0 and abs(cmd.turn) > TURN_GUARD_MIN:  # turning on the spot: room for the corners?
                    if tick % WATCH_EVERY == 0 or turn_near is _UNCHECKED:  # (the LiDAR's rate; kept between checks)
                        turn_near = self.guard.turn_blocked()
                    near = turn_near
                    if near is not None:
                        held_since = held_since if held_since is not None else now
                        link.zero()
                        if now - held_since >= WATCH_HOLD_S:
                            res.status, res.why, res.pose, res.t = \
                                "blocked", f"no room to turn: something {near:.2f} m from the base's centre", \
                                self.poses.pose(), now - t0
                            return res
                        continue
                    held_since = None
                vx = self._cap(min(vx, self.lim.vx, self.v_now + self.lim.accel * TWIST_DT))
                if sm and cmd.phase == "drive":
                    wz = wzf(vx, wz)
                sw = self._sweep_hold(vx, wz, tick)  # (nav-lowbox: a turn only over floor seen / driven)
                wz = self._sweep_w_now(wz)
                if sw is not None:
                    wz, why_held = 0.0, why_held or sw
                vy = vy if vx > 0 or (sq.plain and why_held == "hold gap") else 0.0  # (nav-doorway: held short of a
                #   jamb, the centring may still step sideways -- Squeeze.vy checked the room that way)
                if (aw := sq.align_wz()) is not None:  # nav-doorway: square up to the passage first, on the spot
                    vx, vy, wz = 0.0, 0.0, aw
                elif sq.plain and cmd.phase == "drive":
                    wz = 0.0  # (squeezing: the heading line_up squared stays -- the path's trims fought it, twin 30 deg)
                link.send(vx, vy, wz)
                self.v_now = vx
                spd = self.poses.speed()
                if sm and stall.update(now, vx, spd):
                    self._note(f"smooth: stalled (commanded {vx:.2f} m/s, moving {spd:.3f}): holding")
                self._tick(now - t0, p, (vx, vy, wz), held=why_held, ahead=room,
                           squeeze=("plain" if sq.plain else "wants" if sq.want_plain else None))
                steady = self.poses.speed_fit()
                res.max_speed = max(res.max_speed, spd)
                if (why := self._overspeed(steady)) is not None:
                    link.zero()
                    res.brake_m = self._standstill(p)
                    res.status, res.why, res.pose, res.t = "failed", why, self.poses.pose(), now - t0
                    return res
        finally:
            link.close()
            res.events += [f"watchdog stalls {link.stalls}"] + ([f"squeezes {sq.count}"] if sq.on else [])
            self._end_remote()
            if sq.plain:
                self._squeeze_mode(sq, False)

    # --- nav5: the replanning core's velocity loop (follow by the planner; go around) ---------------------------------
    def _costmap(self, centre: Tuple[float, float], map_frame: bool):
        from roplay.runtime.navigation.costmap import LiveCostmap

        cm = LiveCostmap(centre=centre)
        if map_frame and self.static_map is not None:
            try:
                cm.static = self.static_map()
            except Exception as e:  # noqa: BLE001 -- the live layers alone
                self._note(f"no static layer for the planner: {e}")
        return cm

    def _replan_loop(self, cm, step, cancel: threading.Event, where: Callable[[], Optional[Pose]], doing: str,
                     limit: float = math.inf, t0: Optional[float] = None) -> NavResult:
        """The velocity loop around a replanning step (`step(t, pose, watch) -> cmd`, cmd as replan.DriveCmd /
        PlannedFollow's FollowCmd): every TWIST_DT the stop word / gate / health (`_halt`), the costmap fed from the
        LiDARs and the floor watch every WATCH_EVERY ticks, our forward watch capping or holding the twist (its
        `remaining` = how far the core means to go), the rear watch for a back-up, the turn guard for any turn over
        replan.ARC_GUARD_W, the ceiling, the TwistLink watchdog. The core gets each tick's verdicts back (its ladder)."""
        from roplay.runtime.navigation.replan import ARC_GUARD_W, BACKUP_M, Watch

        handover = t0 is not None  # (follow's go-around: the clock and the tick log of the follow go on)
        t0 = self.clock() if t0 is None else t0
        p = where()
        res = NavResult("failed", "", p)
        link = TwistLink(self.v, self.clock, budget=self.budget, wait=self._wait, on_send=self.poses.note_cmd)
        rear = LidarGuard(self.guard.scans, self.guard.watch.profile, self.guard.watch.base_z, self.budget)
        self.guard.reset()
        watch, tick, tb_now = Watch(), 0, False
        env_pts = None  # nav-goto2: the body band's obstacle points (the costmap's), for the smart mode's envelope cap
        env_on = bool(getattr(step, "env_cap", False)) and not vendor_pad.plain_on()  # (nav-goto3: plain: no envelope)
        self._turn_pts = None
        sm, stall, wzf = smooth.enabled(), smooth.StallWatch(), smooth.WzFilter()
        sq = smooth.Squeeze((smooth.tight_on() or self.tight_now) and sm and not vendor_pad.plain_on())  # nav-doorway
        #   (ROPLAY_NAV_TIGHT=1) / goto2; nav-goto3: none in the plain mode (no vendor envelope to squeeze past)
        if not handover:
            self.ticks.clear()
        try:
            while True:
                woke = self._wait(cancel, TWIST_DT)
                t_seen = time.perf_counter()
                now = self.clock()
                tick += 1
                self.gate.active(self.who)
                halt = self._halt(cancel, woke, t_seen, link, res, now - t0, where, p, doing)
                if halt == HALT_END:
                    return res
                if halt == HALT_HOLD:
                    continue
                t = now - t0
                p = where()
                if p is None:
                    link.zero()
                    res.status, res.why, res.fatal = "failed", f"lost the pose while {doing}", True
                    return res
                if t > limit:
                    link.zero()
                    res.brake_m = self._standstill(p, where)
                    res.status, res.why, res.pose, res.t = "failed", f"not there after {limit:.0f} s", where(), t
                    return res
                if tick % WATCH_EVERY == 1:  # (the first tick too)
                    t1 = time.perf_counter()
                    obst, free = self.guard.costmap_points()
                    env_pts = obst
                    cm.add_lidar(t, p, obst, free)
                    fl = self.guard.last_floor
                    if self.guard.floor is not None and fl is not None:
                        from roplay.runtime.navigation.floor_watch import FLOOR_REACH, FLOOR_SIDE
                        from roplay.runtime.navigation.watch import FOOTPRINT

                        near = self.guard.floor.stats.near_x
                        cm.add_floor(t, p, np.asarray(fl, float).reshape(-1, 2),
                                     (near if math.isfinite(near) else FOOTPRINT[0], FLOOR_REACH, FLOOR_SIDE))
                    tb_now = self.guard.turn_blocked() is not None
                    self.budget.add("costmap_ms", (time.perf_counter() - t1) * 1e3)
                t2 = time.perf_counter()
                cmd = step(t, p, watch)
                self.budget.add("replan_step_ms", (time.perf_counter() - t2) * 1e3)
                if cmd.say:
                    self._note(f"said: {cmd.say}")
                    try:
                        self.on_say(cmd.say)
                    except Exception as e:  # noqa: BLE001 -- the drive goes on
                        self._note(f"say hook: {e}")
                if getattr(cmd, "done", False):
                    link.zero()
                    res.brake_m = self._standstill(p, where)
                    res.status, res.why, res.pose, res.t = cmd.status or "done", cmd.why, where(), t
                    if res.status == "blocked":
                        pts = self.guard.held_points(watch.distance) if watch.stop else np.zeros((0, 2))
                        if len(pts):
                            c, s_ = math.cos(p[2]), math.sin(p[2])
                            mx, my = pts.mean(0)
                            res.blocker = (p[0] + c * mx - s_ * my, p[1] + s_ * mx + c * my)
                    return res
                vx, w = cmd.v, cmd.w
                room = self._replan_room(step, p, cmd)
                gxy = getattr(step, "goal_xy", None)  # (go_around: no squeeze starts near the goal -- arriving next to a
                #   wall is the arrival's business; the twin's around_box crept at a wall it can't reach for 90 s)
                sq_cap, vy, sq_fatal = self._squeeze_tick(
                    sq, link, now, room, vx, p, gxy is None or math.dist(p[:2], gxy) > smooth.SQUEEZE_GOAL_KEEP,
                    stalled=stall.holding(now))
                if sq_fatal is not None:
                    link.zero()
                    res.status, res.why, res.pose, res.t, res.fatal = "failed", sq_fatal, where(), t, True
                    return res
                hit = self.guard.check((1.0, vy / max(vx, smooth.SQUEEZE_V)) if vx > 0 else (1.0, 0.0),
                                       max(vx, self.v_now, self.lim.vx if not sq.plain else smooth.SQUEEZE_V), room)
                stop, why_held = hit.stop, ("watch" if hit.stop else None)
                env_gap = math.inf
                if env_on and vx > 0 and not sq.plain and not sq.want_plain and env_pts is not None:
                    env_gap = goto2.envelope_gap(env_pts)  # (nav-goto2: the smart mode's envelope, VENDOR_SIDE a side)
                if sm and vx > 0 and not stop:  # nav-smooth: never into the vendor's hold; a stall holds too
                    if sq.held(self.guard.bare_gap()):
                        stop, why_held = True, "hold gap"
                    elif env_gap <= goto2.ENV_HOLD:
                        stop, why_held = True, "envelope"
                    elif stall.holding(now):
                        stop, why_held = True, "stall"
                if vx > 0:
                    if stop:
                        vx = 0.0
                        w = 0.0 if sm and abs(getattr(cmd, "turn", 0.0)) <= TURN_GUARD_MIN else w
                    elif hit.distance is not None:
                        vx = min(vx, goto2.room_speed(self.lim, hit.distance - STOP_MARGIN))  # (nav-goto2: the law)
                        if sm:
                            vx = min(vx, sq.cap(self.guard.bare_gap()))
                    if not stop:
                        vx = min(vx, goto2.envelope_cap(env_gap))  # (nav-goto2: never more than the smart mode lets by)
                    vx = min(vx, sq_cap)
                rear_stop = False
                if vx < 0:
                    rh = rear.check((-1.0, 0.0), max(-vx, BACKOFF_SPEED), BACKUP_M)
                    rear_stop = rh.stop
                    if rear_stop:
                        vx = 0.0
                if getattr(cmd, "mode", "") != "direct" and tb_now and (
                        abs(w) > ARC_GUARD_W or (abs(vx) < 1e-3 and abs(getattr(cmd, "turn", 0.0)) > TURN_GUARD_MIN)):
                    w = 0.0
                # nav-follow2: the follow's swept turn, every mode ("direct" had no turn guard); go_around keeps the
                # core's own guard (with it the twin's around_box / doorway passed closer and one doorway seed gave up)
                sw = self._sweep_hold(vx, w, tick)  # (nav-lowbox: a turn only over floor seen / driven)
                w = self._sweep_w_now(w)
                if sw is not None:
                    w = 0.0
                    if why_held is None:
                        why_held = sw
                swept = doing == "following" and not self._turn_ok(tick, vx, w, p)
                if swept:
                    w = 0.0
                    if why_held is None:
                        why_held = "turn"
                # nav-doorway: a squeeze creeping inside the old 0.45 m hold gap is "held" to the core (its ladder runs as
                # before: a creep toward a wall it can't reach isn't progress -- twin around_box ran to its time limit)
                core_stop = stop or (sq.plain and vx > 0 and smooth.held(self.guard.bare_gap()))
                watch = Watch(core_stop, hit.distance, rear_stop, tb_now or swept,
                              self.guard.held_points(hit.distance) if core_stop else None)
                vx = max(-self.lim.vx, min(vx, self.lim.vx))
                if vx > 0:
                    vx = min(vx, self.v_now + self.lim.accel * TWIST_DT)
                vx = self._cap(vx)
                if sm:
                    w = wzf(vx, w)
                if hasattr(step, "set_v"):
                    step.set_v(vx)
                vy = vy if vx > 0 else 0.0
                link.send(vx, vy, w)
                spd = self.poses.speed()
                if sm and stall.update(now, vx, spd):
                    self._note(f"smooth: stalled (commanded {vx:.2f} m/s, moving {spd:.3f}): holding")
                self._tick(t, p, (vx, vy, w), held=why_held, ahead=hit.distance, state=str(cmd.state),
                           squeeze=("plain" if sq.plain else "wants" if sq.want_plain else None),
                           **self._person_row(p, cmd))
                if self.person is not None and getattr(self.person, "head", None) is not None and \
                        getattr(cmd, "head_yaw", None) is not None:
                    self.person.head(cmd.head_yaw)
                self.v_now = vx
                res.max_speed = max(res.max_speed, abs(vx))
                if (why := self._overspeed(self.poses.speed_fit())) is not None:
                    link.zero()
                    res.brake_m = self._standstill(p, where)
                    res.status, res.why, res.pose, res.t = "failed", why, where(), t
                    return res
                if cmd.state == LOST and abs(vx) < 1e-6:
                    res.status, res.why, res.pose, res.t = "failed", LOST_LINE, p, t
                    return res
        finally:
            link.close()
            res.events += [f"watchdog stalls {link.stalls}"] + list(getattr(step, "events", []))[-20:] + \
                ([f"squeezes {sq.count}"] if sq.on else [])
            self._end_remote()
            if sq.plain:
                self._squeeze_mode(sq, False)

    @staticmethod
    def _replan_room(step, p: Pose, cmd) -> float:
        """How far the core means to go before it stops (the watch's `remaining`)."""
        if getattr(cmd, "mode", "") == "direct" and getattr(cmd, "gap", None) is not None:
            return max(0.0, cmd.gap - PED_STOP)
        core = getattr(step, "core", None)
        fol = getattr(core, "fol", None)
        return fol.straight_left(p[0], p[1]) if fol is not None else math.inf

    def _follow_planned(self, cancel: threading.Event, handover: Optional[float] = None) -> NavResult:
        """Follow by the replanning core (replan.PlannedFollow, $ROPLAY_NAV_REPLAN=1): in follow's frame (odometry
        with a base, else the map pose: then the static layer too). `handover`: the direct follow's clock origin when it
        hands over, blocked (go-around: the person already enrolled, the same clock and tick log)."""
        from roplay.runtime.navigation.replan import PlannedFollow

        self.job_t0 = self.clock() if handover is None else handover
        p = self._follow_pose()
        if handover is None and (p is None or not self.person.start(0.0, p)):
            self._end_remote()
            return NavResult("failed", "I can't see you to follow", p)
        if p is None:
            self._end_remote()
            return NavResult("failed", "lost odometry while following", p)
        cm = self._costmap(p[:2], map_frame=self.base is None)
        ctl = PlannedFollow(cm, self.lim)
        ctl.start(self._enrolled_at(), self.person.where())
        if handover is not None:  # (from _follow_smart: the person's track goes on, and the speed really sent)
            ctl.v = self.v_now

        class _Step:
            core, events = ctl.core, ctl.events

            def __call__(s, t, pose, watch):
                return ctl.step(t, TWIST_DT, pose, self.person.update(t, pose), watch)

            def set_v(s, v):
                ctl.v = v
        r = self._replan_loop(cm, _Step(), cancel, self._follow_pose, "following", t0=handover)
        if r.status == "stopped":
            ctl.stop(r.why)
        r.events.append(f"plan ms p90 {np.quantile(ctl.ms, 0.9):.1f} over {len(ctl.ms)} plans" if ctl.ms else "no plans")
        return r

    def go_around(self, goal: Pose, cancel: threading.Event, blocker: Optional[Tuple[float, float]] = None,
                  place=None, prefer: Optional[Tuple[float, float]] = None) -> NavResult:
        """nav5, the blocked drive's "go around" answer: the replanning core to the goal in our velocity mode (so it
        works where the vendor's normal_navi refuses), the blocker marked in its costmap, at our ceiling, under every
        rule drive_path has (preflight, a localised map pose, the dead-man and one-mover lock, the gate / stop word /
        health, the watchdog, our watches). Ends done at the goal (5 cm / 3 deg), blocked after the core asked and
        waited, or stopped."""
        from roplay.runtime.navigation.costmap import MARK_R, MARK_S
        from roplay.runtime.navigation.replan import ASK_GOAL, ASK_HOLD_S, Goal, ReplanCore

        self.events = []
        if why := self.preflight(nav=False):
            self._note(f"refused: {why}")
            return NavResult("refused", why, self.poses.pose())
        if why := self.poses.why_not_localised():
            return NavResult("refused", f"{NOT_LOCALISED} ({why})", None)
        took, why = self._own()
        if why:
            return NavResult("stopped", why, self.poses.pose())
        self.poses.begin_drive()
        r = None
        try:
            try:
                self.v.chassis_control(self._vel_mode())
            except Exception as e:  # noqa: BLE001
                self._note(f"smart velocity mode refused ({e})")
                return NavResult("refused", f"no velocity mode: {e}", self.poses.pose())
            self.mode = "smart"
            p = self.poses.pose()
            cm = self._costmap(p[:2], map_frame=True)
            if blocker is not None:
                cm.mark(blocker, MARK_R, MARK_S)
            core = ReplanCore(cm, self.lim)
            core.planner.prefer = prefer  # (nav-goto2: go_to's planned drive keeps the smart mode's envelope clear)
            g = Goal((goal[0], goal[1]), yaw=goal[2], tag="goal", ask=ASK_GOAL)

            class _Step:
                events = core.events

                def __call__(s, t, pose, watch):
                    return core.step(t, TWIST_DT, pose, g, watch)
            _Step.core = core
            _Step.goal_xy = (goal[0], goal[1])  # (nav-doorway: no squeeze starts within SQUEEZE_GOAL_KEEP of it)
            _Step.env_cap = prefer is not None  # (nav-goto2: go_to's planned drive caps by the smart mode's envelope)
            limit = START_S + 3.0 * math.dist(p[:2], goal[:2]) / NAVI_MIN_SPEED + ASK_HOLD_S
            r = self._replan_loop(cm, _Step(), cancel, self.poses.pose, "going around", limit)
            if r.status == "done":
                q = self.poses.pose()
                r.off = _off(q, goal) if q is not None else None
                r.why = "arrived"
            r.events = list(self.events) + r.events
            self._note(f"go_around {r.status}: {r.why}")
            return r
        finally:
            speeds = self.poses.end_drive()
            if r is not None:
                r.speeds = speeds
            self.mode = None
            self.v_now = 0.0
            if took:
                self.gate.release_motion()

    def _follow_resend(self, cancel: threading.Event) -> NavResult:
        """Follow by normal_navi goals PED_STOP short of the person, sent again every RESEND_S (map frame)."""
        t0 = self.clock()
        p = self.poses.pose()
        if p is None or not self.person.start(0.0, p):
            return NavResult("failed", "I can't see you to follow", p)
        res = NavResult("failed", "", p)
        last_sent, tid = -math.inf, None
        try:
            while True:
                woke = self._wait(cancel, POLL_S)
                self.gate.active(self.who)
                t, p = self.clock() - t0, self.poses.pose()
                g = self._gate_closed()
                if woke or cancel.is_set() or g or self.health() or p is None:
                    why = ("cancelled" if woke or cancel.is_set() else f"{g[0]}: {g[1]}" if g else
                           "robot error" if p is not None else "lost the map pose")
                    if tid is not None:
                        self._cancel(tid)
                    res.status, res.why, res.pose, res.t = ("stopped" if woke or cancel.is_set() or g else "failed"), why, p, t
                    return res
                seen = self.person.update(t, p)
                if seen is None and t - self.person.last_seen() > PED_ABORT_S:
                    if tid is not None:
                        self._cancel(tid)
                    res.status, res.why = "failed", LOST_LINE
                    return res
                if seen is None or t - last_sent < RESEND_S:
                    continue
                gap = math.dist(p[:2], seen)
                if gap <= PED_STOP + ARRIVE_POS and tid is not None:
                    self._cancel(tid)
                    tid = None
                elif gap > PED_RESUME:
                    hd = math.atan2(seen[1] - p[1], seen[0] - p[0])
                    goal = (seen[0] - PED_STOP * math.cos(hd), seen[1] - PED_STOP * math.sin(hd), hd)
                    if tid is not None:
                        self._cancel(tid)
                        self._wait_terminal()
                    before = self._send(goal)
                    tid, last_sent = self._find_new(before), t
        finally:
            self.v_now = 0.0


    # --- arriving near furniture (nav4: arrive.py) ---------------------------------------------------------------
    def arrive_at(self, goal: Pose, cancel: threading.Event, place=None) -> NavResult:
        """go_to under the `standoff` arrival: normal_navi to where the vendor will plan to (the place's stand-off:
        stored, or worked out from its table anchor), then our final approach to the place, then the LiDAR dock at a
        table face. A goal the vendor refuses with "No valid path" (12-15) gets a stand-off from what our LiDAR sees
        on the spot and is tried once more that way; the stand-off is kept on the place for next time."""
        from roplay.runtime.navigation import arrive as ar

        t0 = self.clock()
        events: List[str] = []
        dep = self._depart(cancel)  # nav-find-rehearse: out of a stand spot first (the last arrival left it there)
        if dep is not None:
            events += dep.events
            if dep.status != "done":
                dep.why = f"couldn't back out of the stand spot first: {dep.why}"
                return self._arrive_end(dep, events, t0)
        so = getattr(place, "standoff", None) if place is not None else None
        if so is None and place is not None and getattr(place, "anchor", None):
            so = ar.standoff_pose(goal, ar.box_outline(place.table()))
        target = tuple(so) if so is not None else goal
        g2 = goto2.goto2_mode()
        if g2 == "planned":  # nav-goto2: our planned drive ends at the lead-in (the smart mode can't reach the stand-off)
            target = goto2.lead_in(goal, place, target)
        if goto3.goto3_on():  # nav-goto3: the vendor drives the open middle, we drive the ends (goto3.py)
            g2 = ""
            r, target, goal = self._goto3_leg(goal, target, place, cancel)
        else:
            r = self._goto_leg(target, cancel)
        events += r.events
        q0 = self.poses.pose()
        if g2 == "1" and r.status == "blocked" and q0 is not None and goto2.held_by_the_place(q0, goal, place, r.blocker):
            # nav-goto2: held at the place itself (its own face in our strip near the stand-off): the final approach from
            # here; going round the place to reach it was the 12-18 bench's most common "blocked"
            self._note(f"goto2: held by the {getattr(place, 'name', 'place')} itself {math.dist(q0[:2], goal[:2]):.2f} m "
                       f"from its spot: the final approach from here")
            events.append(self.events[-1])
            r, target = NavResult("done", "at the place", q0, events=[]), q0
        if g2 == "1" and r.status == "blocked" and not cancel.is_set() and not self._gate_closed():
            # nav-goto2: blocked on the way (our watch, a low box in the floor watch, the vendor's collision wait): round
            # it by our planner in the velocity mode, the blocker marked, to the lead-in (the smart mode can't reach the
            # stand-off), then the final approach as before
            q = self.poses.pose()
            near = r.blocker if r.blocker is not None else (self._ahead(goto2.VENDOR_WAIT_AHEAD) if q else None)
            goal, lead = goto2.spot_away_from(goal, place, target, near)  # (a spot along the face away from it)
            self._note(f"goto2: blocked ({r.why[:80]}): going round to ({lead[0]:.2f}, {lead[1]:.2f})")
            events.append(self.events[-1])
            q = self.poses.pose()
            if q is not None and r.blocker is not None and \
                    math.dist(q[:2], r.blocker) - FOOTPRINT_FRONT < goto2.ROUND_BACK_NEAR:
                # held just short of it (the cancel's roll): back out first -- room to turn, and the thing back in the head
                # camera's view (its near edge is ~0.5 m ahead) so the floor watch puts it in the planner's costmap
                b = self.back_off(goto2.ROUND_BACK_M, cancel)
                events.append(f"goto2: backed off first: {b.status} ({b.why})")
            self.tight_now = True
            try:
                r = self.go_around(lead, cancel, blocker=r.blocker, prefer=goto2.PREFER)
            finally:
                self.tight_now = False
            events += r.events
            target = lead
        if g2 and r.status == "blocked" and (q := self.poses.pose()) is not None and \
                math.dist(q[:2], target[:2]) <= goto2.LEAD_REACH and abs(wrap(q[2] - target[2])) <= goto2.LEAD_YAW:
            # held just short of the lead-in, facing the place: the final approach from here (its straight leg under
            # our watch); anywhere else the drive ends blocked as before
            self._note(f"goto2: held {math.dist(q[:2], target[:2]):.2f} m short of the lead-in: the final approach")
            events.append(self.events[-1])
            r = NavResult("done", "near enough for the final approach", q, events=[])
            target = q
        if r.status in ("failed", "refused") and ar.NO_PATH in r.why:
            so = self.standoff_for(goal, place)
            if so is None:
                return self._arrive_end(NavResult("failed", f"the base can't plan to it and nothing within "
                                                  f"{ar.STANDOFF_MAX_BACK:.1f} m of it is clear of furniture: "
                                                  f"teach a spot with more room", self.poses.pose()), events, t0)
            self._note(f"no path to the place: its stand-off from our LiDAR is ({so[0]:.2f}, {so[1]:.2f}), "
                       f"{math.dist(so[:2], goal[:2]):.2f} m out")
            events.append(self.events[-1])
            if place is not None:
                place.standoff = tuple(so)  # (kept in its PlaceMap: the next save writes it)
            target = tuple(so)
            r = self.navigate_to(target, cancel)
            events += r.events
        if r.status != "done":
            return self._arrive_end(r, events, t0)
        speeds = r.speeds
        approached = aimed = False
        if math.dist(target[:2], goal[:2]) > ar.SAME_POSE or abs(wrap(target[2] - goal[2])) > ar.APPROACH_YAW:
            got = self._aim(goal, place)  # nav-find-rehearse: the face measured from the stand-off, the goal on it
            if got is not None:
                goal, why = got
                aimed = True
            if self.events and self.events[-1].startswith("aim:"):
                events.append(self.events[-1])
            a = self.approach(goal, cancel)
            events += a.events
            if a.status != "done":
                a.why = f"at the stand-off, but the final approach {a.status}: {a.why}"
                return self._arrive_end(a, events, t0)
            r, approached = a, True
        docked = None
        if place is not None and getattr(place, "anchor", None) and self.guard is not None and not aimed:
            # (aimed: the goal is on the face measured from the stand-off already; the dock's low band then fitted a
            # wire shelf's bottom deck 6 cm off it and stepped the base 2 cm in, 8.6 cm sideways: room-1 twin 12-17)
            ok, why = self._dock_at(place, cancel)
            events.append(f"dock: {why}")
            docked = why if ok else None
        elif not approached:
            # a place in the open (no stand-off, no table): navigate_to already judged it by the go_to bar
            # (ARRIVE_POS 5 cm / 3 deg). Review nav4: re-judging it by the stand-off bar (3 cm / 2 deg) failed the
            # vendor's own 12-15 arrivals (1.4-3.6 cm) at places that need no final approach.
            return self._arrive_end(r, events, t0)
        p = self.poses.pose()
        res = NavResult("failed", "", p, None, 0.0, r.max_speed, events=[], speeds=speeds)
        if p is None:
            res.why = "arrived, but no map pose to check it against"
            return self._arrive_end(res, events, t0)
        res.off = _off(p, goal)
        if docked is not None:  # the table face measured it: the place's anchor (the eyes', the map's) is what's off
            res.status, res.why = "done", f"{docked}; {res.off[0] * 100:.1f} cm from the place on the map"
            return self._arrive_end(res, events, t0)
        ok = res.off[0] <= ar.ARRIVE_FINE_POS and res.off[1] <= ar.ARRIVE_FINE_YAW
        res.status = "done" if ok else "failed"
        res.why = (f"arrived {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off" if ok else
                   f"stopped {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off the place (bar "
                   f"{ar.ARRIVE_FINE_POS * 100:.0f} cm / {math.degrees(ar.ARRIVE_FINE_YAW):.0f} deg)")
        return self._arrive_end(res, events, t0)

    def _goto3_obstacles(self, p: Pose, place=None) -> np.ndarray:
        """nav-goto3: what a handover pose keeps clear of (map xy): the LiDARs (every height the base and arms could
        touch), the floor watch's low points, the place's box."""
        from roplay.runtime.navigation import arrive as ar

        sets = [self._standoff_obstacles(p)]
        fl = getattr(self.guard, "floor", None)
        if fl is not None:
            try:
                low = fl.obstacles((1.0, 0.0), 0.0)
                if low is not None and len(low):
                    sets.append(ar.base_to_map(np.asarray(low, float).reshape(-1, 2)[:, :2], p))
            except Exception:  # noqa: BLE001 -- no floor frame: the LiDAR's alone
                pass
        if place is not None and getattr(place, "anchor", None):
            sets.append(ar.box_outline(place.table()))
        return ar.obstacles_near(sets)

    def _route_heading(self, p: Pose, to: Pose) -> Optional[float]:
        """nav-goto3: the first heading of our own route from `p` to `to` (the replanning core's planner on the LiDARs'
        and the floor watch's points now). None: no route (then the straight line's heading)."""
        from roplay.runtime.navigation.replan import RoutePlanner, rdp

        t0 = time.perf_counter()
        try:
            cm = self._costmap(p[:2], map_frame=True)
            ev = threading.Event()
            for k in range(goto3.ROUTE_SWEEPS):
                if k:
                    self._wait(ev, 0.1)
                obst, free = self.guard.costmap_points()
                cm.add_lidar(0.1 * k, p, obst, free)
                fl = self.guard.last_floor
                if self.guard.floor is not None and fl is not None and len(fl):
                    from roplay.runtime.navigation.floor_watch import FLOOR_REACH, FLOOR_SIDE
                    from roplay.runtime.navigation.watch import FOOTPRINT

                    cm.add_floor(0.1 * k, p, np.asarray(fl, float).reshape(-1, 2), (FOOTPRINT[0], FLOOR_REACH, FLOOR_SIDE))
            gxy = cm.fit(p[:2], to[:2])
            pl = RoutePlanner(cm)
            f = pl.field(cm.occupied(0.1 * goto3.ROUTE_SWEEPS), p, gxy)
            cells = pl.cells_from(f, p) if f is not None else None
            if not cells:
                return None
            return goto3.first_heading(rdp([tuple(p[:2])] + list(cells[1:])), p)
        except Exception as e:  # noqa: BLE001 -- no route: the straight line's heading
            self._note(f"goto3: no route for the pre-turn ({e})")
            return None
        finally:
            self.budget.add("goto3_route_ms", (time.perf_counter() - t0) * 1e3)

    def _goto3_leg(self, goal: Pose, target: Pose, place, cancel: threading.Event) -> Tuple[NavResult, Pose, Pose]:
        """nav-goto3 (goto3.py): our pre-turn, normal_navi to a handover pose ~1.5 m out, then our own drive (go_around)
        for the last metres to the lead-in (smart mode) or the stand-off (plain mode). (the result, the pose it drove
        to: arrive_at's final approach goes on from there, and the goal: the place's spot, or one moved along its
        face when only that one has a clear straight way in)."""
        from roplay.runtime.navigation import arrive as ar

        events: List[str] = []
        p = self.poses.pose()
        if p is None or self.guard is None:
            return self._goto_leg(target, cancel), target, goal
        plain = vendor_pad.plain_on()
        end = target if plain else goto2.lead_in(goal, place, target)
        ho = None
        if math.dist(p[:2], target[:2]) > goto3.HANDOVER_SKIP:
            obs = self._goto3_obstacles(p, place)
            spots = [(0.0, goal, end, target)]
            if place is not None and getattr(place, "anchor", None):
                box = ar.box_outline(place.table())
                for sh in goto3.SPOT_SHIFTS[1:]:
                    tx, ty = -math.sin(goal[2]), math.cos(goal[2])
                    g = (goal[0] + sh * tx, goal[1] + sh * ty, goal[2])
                    if not self._on_face(g, place):
                        continue
                    so = ar.standoff_pose(g, ar.obstacles_near([box]))
                    if so is None:
                        continue
                    spots.append((sh, g, so if plain else goto2.lead_in(g, place, so), so))
            got = goto3.way_in(spots, obs, ar.STANDOFF_CLEAR,
                               goto3.CORRIDOR_SIDE + (0.0 if plain else smooth.VENDOR_SIDE))  # (smart: its envelope too)
            if got is not None:
                g_new, end, ho = got
                if g_new != goal:
                    self._note(f"goto3: the spot moved {math.dist(g_new[:2], goal[:2]):.2f} m along the face: a clear "
                               f"straight way in there")
                    events.append(self.events[-1])
                    goal = g_new
        r: Optional[NavResult] = None
        if ho is not None:
            hd = self._route_heading(p, ho)
            if hd is None:
                hd = math.atan2(ho[1] - p[1], ho[0] - p[0])
            if goto3.needs_preturn(hd, p):
                t = self.drive_path([tuple(p[:2])], cancel, goal_yaw=hd)  # (one point: a turn on the spot, checked)
                self._note(f"goto3: pre-turn {math.degrees(wrap(hd - p[2])):.0f} deg: {t.status} ({t.why[:60]})")
                events.append(self.events[-1])
                if t.status == "stopped" or cancel.is_set() or self._gate_closed():
                    t.events = events + t.events
                    return t, target, goal
                if t.status != "done":
                    ho = None  # (our checked turn was held: the vendor would turn there unchecked -- our planner instead)
                    r = NavResult("blocked", f"pre-turn {t.status}: {t.why}", self.poses.pose(), events=[])
        elif math.dist(p[:2], target[:2]) <= goto3.HANDOVER_SKIP or ho is None and r is None:
            # (near already, or no clear straight way in seen from here: today's drive -- normal_navi to the stand-off)
            r = self._goto_leg(target, cancel)
            r.events = events + r.events
            return r, target, goal
        if ho is not None:
            self._note(f"goto3: normal_navi to the handover ({ho[0]:.2f}, {ho[1]:.2f}), "
                       f"{math.dist(ho[:2], target[:2]):.2f} m out")
            events.append(self.events[-1])
            r = self.navigate_to(ho, cancel)
            events += r.events
            if r.status == "stopped" or cancel.is_set() or self._gate_closed():
                r.events = events
                return r, target, goal
        q = self.poses.pose()
        if q is not None and math.dist(q[:2], end[:2]) <= ar.SAME_POSE and abs(wrap(q[2] - end[2])) <= goto3.PRETURN_MIN:
            return NavResult("done", "at the lead-in", q, events=events), end, goal
        blocker = r.blocker if r is not None else None
        if q is not None and blocker is not None and \
                math.dist(q[:2], blocker) - FOOTPRINT_FRONT < goto2.ROUND_BACK_NEAR:
            b = self.back_off(goto2.ROUND_BACK_M, cancel)  # (held just short of it: room to turn, back in view)
            events.append(f"goto3: backed off first: {b.status} ({b.why})")
        why = "no vendor leg" if r is None else f"normal_navi {r.status}"
        try:
            r2 = None
            q = self.poses.pose()
            if r is not None and r.status == "done" and q is not None and math.dist(q[:2], end[:2]) <= goto3.STRAIGHT_MAX:
                # the way in is straight (the handover faces it): our own straight leg first, the watch and the taper
                # on it, the squeeze for a narrow spot; held / blocked -> round it below
                self._note(f"goto3: our straight leg to ({end[0]:.2f}, {end[1]:.2f}) ({why})")
                events.append(self.events[-1])
                r2 = self.drive_path([tuple(q[:2]), tuple(end[:2])], cancel, goal_yaw=end[2])
                events += [e for e in r2.events if not e.startswith("drive_path speeds")][-4:]
                blocker = r2.blocker if r2.status == "blocked" else None
                if r2.status == "stopped" or cancel.is_set() or self._gate_closed():
                    r2.events = events
                    return r2, end, goal
            if r2 is None:  # (no straight way in from here: the vendor's leg didn't reach a handover -- a door, no path)
                # our planner round to it; a straight leg held near the place ends there (below): going round in the
                # last metre meant turns on the spot beside low boxes no LiDAR sees (12-18 bench, proc 2: 2-4 run-overs)
                self._note(f"goto3: round to ({end[0]:.2f}, {end[1]:.2f}) by our planner ({why})")
                events.append(self.events[-1])
                self.tight_now = not plain  # (the squeeze for a narrow spot on the way round; the straight leg has none)
                r2 = self.go_around(end, cancel, blocker=blocker, place=place, prefer=None if plain else goto2.PREFER)
                events += r2.events
        finally:
            self.tight_now = False
        if r2.status == "blocked" and (q := self.poses.pose()) is not None and (
                math.dist(q[:2], end[:2]) <= goto2.LEAD_REACH and abs(wrap(q[2] - end[2])) <= goto2.LEAD_YAW
                or goto2.held_by_the_place(q, goal, place, r2.blocker)):  # (held by the place's own face: approach on)
            self._note(f"goto3: held {math.dist(q[:2], end[:2]):.2f} m short: the final approach from here")
            events.append(self.events[-1])
            return NavResult("done", "near enough for the final approach", q, events=events), q, goal
        r2.events = events
        return r2, end, goal

    @staticmethod
    def _on_face(g: Pose, place) -> bool:
        """A spot moved along a seen table's face stays goto2.SPOT_END_KEEP inside its ends."""
        from roplay.runtime.navigation.places import EDGE, FAR_SIDE

        t = place.table()
        spot = place.anchor.get("spot", EDGE)
        length = t.length if spot in (EDGE, FAR_SIDE) else t.depth
        c, s_ = math.cos(t.yaw), math.sin(t.yaw)
        dx, dy = g[0] - t.x, g[1] - t.y
        along = abs(-s_ * dx + c * dy) if spot in (EDGE, FAR_SIDE) else abs(c * dx + s_ * dy)
        return along <= max(0.0, length / 2 - goto2.SPOT_END_KEEP) + 1e-9

    def _goto_leg(self, target: Pose, cancel: threading.Event) -> NavResult:
        """go_to's drive to the stand-off: the vendor's normal_navi (default), or with $ROPLAY_NAV_GOTO2=1 our own planned
        drive in the smart velocity mode (goto2.py: the replanning core, the speed limited by clearance, round blockers)."""
        mode = goto2.goto2_mode()
        if mode == "planned":
            self.tight_now = True
            try:
                return self.go_around(target, cancel, prefer=goto2.PREFER)
            finally:
                self.tight_now = False
        if mode == "1" and self.guard is not None and goto2.arc_on():  # (the arc watch while normal_navi drives)
            w = self.guard.watch
            w.distance_fn = goto2.arc_fn(self._curvature)
            try:
                return self.navigate_to(target, cancel)
            finally:
                w.distance_fn = None
        return self.navigate_to(target, cancel)

    def _curvature(self) -> float:
        """nav-goto2: the curvature (1/m, + left) the base drives now, from the map poses of the last ARC_WINDOW_S
        (yaw change / distance); 0 while it barely moves."""
        h = list(self.poses.mtrack.h)
        if len(h) < 2:
            return 0.0
        t1, p1 = h[-1]
        p0 = None
        for t, p in reversed(h):
            if t1 - t >= goto2.ARC_WINDOW_S:
                p0 = p
                break
        p0 = p0 or h[0][1]
        ds = math.dist(p0[:2], p1[:2])
        if ds < goto2.ARC_MIN_DS:
            return 0.0
        return wrap(p1[2] - p0[2]) / ds

    def _arrive_end(self, r: NavResult, events: List[str], t0: float) -> NavResult:
        r.events = events + [e for e in r.events if e not in events]
        r.t = self.clock() - t0
        self._note(f"arrive {r.status}: {r.why}")
        return r

    def _depart(self, cancel: threading.Event) -> Optional[NavResult]:
        """Back out of a stand spot before a drive (nav-find-rehearse, room-1 twin): an arrival leaves the base at a
        pick's stance, 0.46 m from a table face, inside the vendor planner's margin (arrive.VENDOR_GOAL_CLEAR 0.62 m)
        and inside the footprint's own turning circle (TURN_SWEEP_R 0.53 m): normal_navi's first move from there is a
        turn on the spot whose corners swept into the table in the twin (a contact on every go_to that left a table).
        So when the LiDAR has something nearer than arrive.STANDOFF_CLEAR, the base first rolls straight out to where
        it is clear (arrive.standoff_pose from the pose here: back along its heading first), by our final approach
        (plain mode, our watch along the motion, crawl speed). None: clear already (nothing done)."""
        from roplay.runtime.navigation import arrive as ar

        p = self.poses.pose()
        if p is None or self.guard is None or not hasattr(self.guard, "scans"):
            return None
        obs = self._standoff_obstacles(p)
        if ar.clearance(p[:2], obs) >= ar.STANDOFF_CLEAR:
            return None
        out = ar.standoff_pose(p, obs)
        if out is None or math.dist(out[:2], p[:2]) <= ar.SAME_POSE:
            return None  # boxed in: the drive itself says so (the vendor's check, our watch)
        self._note(f"depart: {ar.clearance(p[:2], obs):.2f} m from the nearest thing: backing "
                   f"{math.dist(out[:2], p[:2]):.2f} m out before the drive")
        note = self.events[-1]
        r = self.approach(out, cancel)
        r.events = [note] + r.events
        return r

    def _aim(self, goal: Pose, place) -> Optional[Tuple[Pose, str]]:
        """At the stand-off, before the final approach to a seen table's spot (nav-find-rehearse): its near face
        measured in the LiDAR over AIM_BAND -- the base's band and the top's edge (a table top at 0.75 m, a conveyor's
        frame, a shelf's decks: the dock's 0.05-0.60 m band sees only legs there and found no face on any of the
        room-1 twin's three) -- by arrive.near_face, and the approach's goal put STANDOFF from it, square to it, at the
        place's own spot along it. The place's box comes from the head looks (a far shelf's yaw 8 deg off, stances
        3-8 cm out in the room-1 twin); the face measured from ~0.7 m is the better one. Only a face within
        AIM_MAX_SHIFT / AIM_MAX_TURN of the place counts (else a wall, a box beside: the place stands). None: no table
        anchor, no face, or too far off."""
        from roplay.perception.lidar import scan_to_base
        from roplay.runtime.navigation.arrive import leg, near_face
        from roplay.runtime.navigation.places import EDGE, FAR_SIDE, STANDOFF

        if place is None or not getattr(place, "anchor", None) or self.guard is None:
            return None
        p = self.poses.pose()
        if p is None:
            return None
        t = place.table()
        spot = place.anchor.get("spot", EDGE)
        length = t.length if spot in (EDGE, FAR_SIDE) else t.depth
        dx, dy, dyaw = leg(p, goal)
        expect = STANDOFF + math.hypot(dx, dy)  # the face this far ahead (the stand-off backs straight out)
        half = max(0.15, min(length / 2 - AIM_END_IN, AIM_HALF_MAX))  # across the face round the spot, ends kept out
        pts = []
        ev = threading.Event()
        for k in range(AIM_SWEEPS):
            if k:
                self._wait(ev, 0.1)
            for sc in self.guard.scans() or []:
                if not len(sc.points):
                    continue
                b = scan_to_base(sc, self.guard.watch.profile)
                h = b[:, 2] + self.guard.watch.base_z
                pts.append(b[(h > AIM_BAND[0]) & (h < AIM_BAND[1]), :2])
        got = near_face(np.vstack(pts), expect, AIM_EXPECT_TOL, dy - half, dy + half) if pts else None
        if got is None:
            self._note(f"aim: no face in the LiDAR {expect:.2f} m ahead: the place's own goal")
            return None
        dist, th, bins = got
        n = np.array([math.cos(th), math.sin(th)])
        tv = np.array([-n[1], n[0]])
        side = float(np.array([dx, dy]) @ tv)  # the place's spot along the face (kept)
        g = (dist - STANDOFF) * n + side * tv
        new = compose_pose(p, (float(g[0]), float(g[1]), th))
        shift = math.dist(new[:2], goal[:2])
        turn = abs(wrap(new[2] - goal[2]))
        if shift > AIM_MAX_SHIFT or turn > AIM_MAX_TURN:
            self._note(f"aim: a face {dist:.2f} m ahead would move the goal {shift * 100:.0f} cm / "
                       f"{math.degrees(turn):.1f} deg: not this place's, its own goal kept")
            return None
        why = (f"aim: face {dist:.3f} m ahead, {math.degrees(th):.1f} deg ({bins} bins); the goal moved "
               f"{shift * 100:.1f} cm / {math.degrees(turn):.1f} deg onto it")
        self._note(why)
        return new, why

    def _standoff_obstacles(self, p: Pose):
        """The LiDAR's obstacle points (map xy) at pose p, every height the base and arms could touch (standoff_for)."""
        from roplay.perception.lidar import blocks_base, scan_to_base
        from roplay.runtime.navigation import arrive as ar
        from roplay.runtime.navigation.watch import drop_tether

        sets = []
        for sc in self.guard.scans() or []:
            if not len(sc.points):
                continue
            b = scan_to_base(sc, self.guard.watch.profile)
            if self.guard.watch.tether:
                b = drop_tether(b, self.guard.watch.base_z)
            keep = blocks_base(b, self.guard.watch.base_z, STANDOFF_BAND, STANDOFF_RANGE)
            sets.append(ar.base_to_map(b[keep], p))
        return ar.obstacles_near(sets)

    def standoff_for(self, goal: Pose, place=None) -> Optional[Pose]:
        """A stand-off for `goal` from what the LiDAR sees now (every height the base and its arms could touch: the
        vendor's costmap holds table tops too) plus the place's table anchor: arrive.standoff_pose. None: none clear
        within reach, or no pose / no LiDAR."""
        from roplay.perception.lidar import blocks_base, scan_to_base
        from roplay.runtime.navigation import arrive as ar
        from roplay.runtime.navigation.watch import drop_tether

        p = self.poses.pose()
        if p is None or self.guard is None:
            return None
        sets = []
        for sc in self.guard.scans() or []:
            if not len(sc.points):
                continue
            b = scan_to_base(sc, self.guard.watch.profile)
            if self.guard.watch.tether:
                b = drop_tether(b, self.guard.watch.base_z)
            keep = blocks_base(b, self.guard.watch.base_z, STANDOFF_BAND, STANDOFF_RANGE)
            sets.append(ar.base_to_map(b[keep], p))
        if place is not None and getattr(place, "anchor", None):
            sets.append(ar.box_outline(place.table()))
        return ar.standoff_pose(goal, ar.obstacles_near(sets))

    def approach(self, goal: Pose, cancel: threading.Event, mode: Optional[int] = None) -> NavResult:
        """The final approach: a short straight leg to a map pose (sideways too: the wheels steer) with a heading
        trim, by our own velocity loop at arrive.APPROACH_SPEED in the vendor's plain mode (no vendor check: its smart
        mode stops ~0.40 m short of furniture, 12-15), closed on the map pose, under our watch along the motion
        (obstacles past the leg's end don't count: the table being approached), the gate, the dead-man and the stop
        word. Refused over arrive.APPROACH_MAX (that's navigation). No plain mode: the smart one, said in the events
        (it stops short of furniture: the result then says blocked)."""
        from roplay.runtime.navigation import arrive as ar

        self.events = []
        if why := self.preflight(nav=False):
            return NavResult("refused", why, self.poses.pose())
        p0 = self.poses.pose()
        if p0 is None:
            return NavResult("refused", f"{NOT_LOCALISED} ({self.poses.why_not_localised()})", None)
        if self.guard is None:
            return NavResult("refused", "no LiDAR watch: the final approach drives without the vendor's check", p0)
        dx, dy, dyaw = ar.leg(p0, goal)
        if math.hypot(dx, dy) > ar.APPROACH_MAX:
            return NavResult("refused", f"the approach would be {math.hypot(dx, dy):.2f} m (over "
                             f"{ar.APPROACH_MAX:.2f} m: that's navigation)", p0)
        if abs(dyaw) > TURN_GUARD_MIN and (near := self.guard.turn_blocked()) is not None:
            return NavResult("blocked", f"no room to trim the heading: something {near:.2f} m from the base's centre", p0)
        took, why = self._own()
        if why:
            return NavResult("stopped", why, p0)
        res = NavResult("failed", "", p0)
        where: Callable[[], Optional[Pose]] = self.poses.pose
        start = p0
        if self.base is not None and (o0 := self.base.pose()) is not None:  # the leg on the odometry (smooth)
            goal, where, start = compose_pose(o0, (dx, dy, dyaw)), self.base.pose, o0
        mode = ar.PLAIN_MODE if mode is None else mode
        self.poses.begin_drive()
        try:
            try:
                self.v.chassis_control(mode)
            except Exception as e:  # noqa: BLE001
                if mode == SMART_MODE:
                    return NavResult("refused", f"no velocity mode: {e}", p0)
                self._note(f"plain velocity mode refused ({e}): approaching in the smart mode (it may stop short)")
                try:
                    self.v.chassis_control(SMART_MODE)
                except Exception as e2:  # noqa: BLE001
                    return NavResult("refused", f"no velocity mode: {e2}", p0)
            self.mode = "approach"
            res = self._approach(goal, cancel, start, where)
            res.events = list(self.events) + res.events
            return res
        finally:
            res.speeds = self.poses.end_drive()
            self.mode = None
            self.v_now = 0.0
            if took:
                self.gate.release_motion()

    def _approach(self, goal: Pose, cancel: threading.Event, p0: Pose,
                  where: Callable[[], Optional[Pose]]) -> NavResult:
        from roplay.runtime.navigation import arrive as ar

        link = TwistLink(self.v, self.clock, budget=self.budget, wait=self._wait, on_send=self.poses.note_cmd)
        res = NavResult("failed", "", p0)
        t0 = self.clock()
        limit = START_S + 2 * (ar.APPROACH_MAX / ar.APPROACH_SPEED + math.pi / ar.APPROACH_WZ)
        held_since: Optional[float] = None
        still_since: Optional[float] = None
        p = p0
        self.guard.reset()
        try:
            while True:
                woke = self._wait(cancel, TWIST_DT)
                t_seen, now = time.perf_counter(), self.clock()
                self.gate.active(self.who)
                halt = self._halt(cancel, woke, t_seen, link, res, now - t0, where, p, "approaching")
                if halt == HALT_END:
                    return res
                if halt == HALT_HOLD:
                    continue
                p = where()
                if p is None or now - t0 > limit:
                    link.zero()
                    res.status, res.why = "failed", "lost the map pose" if p is None else f"not there after {limit:.0f} s"
                    return res
                dx, dy, dyaw = ar.leg(p, goal)
                left = math.hypot(dx, dy)
                if left <= ar.APPROACH_POS and abs(dyaw) <= ar.APPROACH_YAW:
                    link.zero()
                    self._standstill(p, where)
                    res.off = _off(where() or p, goal)
                    res.status, res.pose, res.t = "done", self.poses.pose(), self.clock() - t0
                    res.why = f"approached to {res.off[0] * 1e3:.0f} mm / {math.degrees(res.off[1]):.2f} deg"
                    return res
                v = 0.0
                if left > ar.APPROACH_POS:
                    v = min(ar.APPROACH_SPEED, self.lim.vx, max(ar.APPROACH_MIN_SPEED, ar.APPROACH_GAIN * left),
                            self.v_now + self.lim.accel * TWIST_DT)
                    hit = self.guard.check((dx / left, dy / left), max(v, self.v_now), left)
                    if hit.stop:
                        v = 0.0
                        held_since = held_since if held_since is not None else now
                        if now - held_since >= WATCH_HOLD_S:
                            link.zero()
                            res.brake_m = self._standstill(p, where)
                            res.status, res.why, res.pose = "blocked", \
                                f"{self.guard.what()} stayed in the way ({hit.distance:.2f} m ahead)", self.poses.pose()
                            return res
                    else:
                        held_since = None
                # commanded but not moving (the vendor's own check holding it, the smart-mode fallback): blocked
                if v > 0 and self.v_now >= ar.APPROACH_MIN_SPEED and self.poses.speed() < ar.APPROACH_MIN_SPEED / 2:
                    still_since = still_since if still_since is not None else now
                    if now - still_since >= WATCH_HOLD_S:
                        link.zero()
                        res.status, res.why = "blocked", "the base didn't move (the vendor's own check?)"
                        res.pose = self.poses.pose()
                        return res
                else:
                    still_since = None
                wz = math.copysign(min(ar.APPROACH_WZ, max(ar.APPROACH_MIN_WZ, APPROACH_K_YAW * abs(dyaw))), dyaw)
                if abs(dyaw) <= ar.APPROACH_YAW:
                    wz = 0.0
                link.send(v * dx / left if left > 0 else 0.0, v * dy / left if left > 0 else 0.0, wz)
                self.v_now = v
                res.max_speed = max(res.max_speed, self.poses.speed())
        finally:
            link.close()
            self._end_remote()

    def _dock_at(self, place, cancel: threading.Event) -> Tuple[bool, str]:
        """The LiDAR dock (dock.scan_dock) on the place's table face, its shifts by our approach. (ok, what it did):
        no face seen leaves the base where the approach put it (on the map)."""
        from roplay.runtime.navigation import dock
        from roplay.runtime.navigation.places import EDGE, FAR_SIDE, STANDOFF

        t = place.table()
        spot = place.anchor.get("spot", EDGE)
        length = t.length if spot in (EDGE, FAR_SIDE) else t.depth
        rb = _DockBase(self, cancel)
        try:
            got = dock.scan_dock(rb, self.guard.watch.base_z, STANDOFF, length, fallback=(0.0, 0.0, 0.0))
        except _ShiftFailed as e:
            return False, f"a dock step failed: {e}"
        last = got.fits[-1] if got.fits else None
        what = (f"{'docked' if got.ok else 'not docked'} in {got.steps} steps"
                + (f", face {last.distance:.3f} m, {math.degrees(last.angle):.1f} deg" if last else "")
                + (f" ({'; '.join(got.notes)})" if got.notes else ""))
        return got.ok, what


class _ShiftFailed(RuntimeError):
    pass


class _DockBase:
    """dock.scan_dock's robot (lidar_scan, profile, wait, shift_base) on the driver: the newest GDK sweeps, the
    driver's clock, and every shift a final approach (our watch, the gate)."""

    def __init__(self, d: RealNavDriver, cancel: threading.Event):
        self.d, self.cancel = d, cancel
        self.profile = d.guard.watch.profile

    def lidar_scan(self, name: str):
        from roplay.robot.interface import LidarScan

        for sc in self.d.guard.scans() or []:
            if sc.name == name:
                return sc
        return LidarScan(name, 0.0, np.zeros((0, 3), np.float32))

    def wait(self, s: float) -> None:
        self.d._wait(threading.Event(), s)

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        p = self.d.poses.pose()
        if p is None:
            raise _ShiftFailed("no map pose")
        r = self.d.approach(compose_pose(p, (dx, dy, dyaw)), self.cancel)  # (driven on the odometry: approach)
        if r.status != "done":
            raise _ShiftFailed(f"{r.status}: {r.why}")


# follow's tracker keeps the person on a LiDAR torso clump alone (in the gate of the track) this long after the head
# last saw them: person_tracker.LIDAR_ALONE_S, the one setting (nav_gaze's floor looks use the same). 12-17 robot 1
# follow (follow_replay): 31 % of the ticks were 'searching' and in 95 % of those the head saw nobody while a torso clump
# sat within 0.6 m of the track -- the drive pitch's view cuts a person off at 1.2-2 m (head people in 56 % of frames at
# 1.2-1.6 m, 33 % at 1.6-2 m); the longest such stretch was 4.3 s, standing 1.9 m out
from roplay.runtime.navigation.person_tracker import LIDAR_ALONE_S as FOLLOW_LIDAR_ALONE_S  # noqa: E402
GO_AROUND_ENV = "ROPLAY_FOLLOW_GO_AROUND"  # =0: the direct follow holds at what's in the way (before nav-follow2)
BLEND_ENV = "ROPLAY_FOLLOW_BLEND"  # "0": turn on the spot as before (A/B)
BLEND_BEARING = 0.6  # rad: the person this far off the heading at most for the blended arc (cos 0.83 of the speed)
BLEND_DESIRE = 0.05  # m/s: the controller wants to drive
ARC_K = 2.0  # 1/m: the tightest arc while blending (0.5 m radius: the front wheels steer ~42 deg at any speed)
ARC_V_MIN = 0.02  # m/s: slower than this the arc is no turn (a held start waits with the wheels straight)
TICK_DT_MAX = 0.12  # s: the longest tick the follow's ramp counts (12-18 robot ticks: p50 ~0.08 s)
THROTTLE_TOL = 0.02  # m/s: sent this much under the controller's desire = throttled (the tick's `held` names why)
PERSON_CLEAR_M = 0.80  # m: the followed person's middle at least this far from base_link is clear of the turning
#                       footprint (corners sweep 0.52 m + the 0.05 margin; their front is ~0.15 m nearer than their middle)
PERSON_BODY_R = 0.30  # m round their middle: their own body / legs / feet, left out of the turn guard's points then
BACKOUT_M = 1.0  # m a boxed-in follow backs out along its trail at most before the planner's follow takes over
BACKOUT_MIN_M = 0.30  # m of trail needed behind to start backing out (and backed before a detour may start)
BACKOUT_S = 12.0  # s a back-out may take
REV_END_M = 0.03  # m of evidence room left behind that ends a back-out (nav-giveway2, ROPLAY_GIVEWAY_SEEN=1: the trail's
#                   end was OFF_TRAIL_M; the reverse there is held anyway, so the planner's follow takes over)
REV_BRAKE_S = 0.6  # s after our last reverse command the base's backward drift still counts as ours (nav-giveway2's
#                    measure: LAT_CMD + the 0.15 m/s reverse braked at 0.5 m/s^2; follow_replay's 0.6 s window)
TURN_STUCK_S = 1.5  # s the turn guard may hold a needed turn (bearing past 0.35 rad) before backing out
DETOUR_MAX_S = 8.0  # s a step round may take before follow goes back to straight at the person
DETOUR_MAX_M = 1.5  # m it may cover
K_TURN_DETOUR = 2.0  # 1/s, turn rate per radian toward the detour heading (the turn ceiling caps it)
GO_AROUND_S = 0.6  # s the direct follow may be held / crawl short of something on the line to the person before the
#                    planner's follow takes over (12-17 run c: a box 0.4 m ahead, 10 s at 0-0.04 m/s, person lost)
HANDOVER = "handover"  # _follow_smart's result status for that (follow() goes on with _follow_planned)


def blend_on(env=None) -> bool:
    return (os.environ if env is None else env).get(BLEND_ENV, "1") != "0"


def go_around_on(env=None) -> bool:
    return (os.environ if env is None else env).get(GO_AROUND_ENV, "1") != "0"


LIDAR_ALONE_ENV = "ROPLAY_FOLLOW_LIDAR_ALONE_S"  # another value (0: the head alone, as before nav-follow2: A/B benches)


# --- the person for follow --------------------------------------------------------------------------------------------
class TrackerSource:
    """Follow's person on the robot: `detect(pose)` -> (people seen by the head, map/odom xy; LiDAR torso clumps
    (x, y, n)) fed to `person_tracker.PersonTracker` (enrol the nearest to the robot's front, keep them through
    crossings). `head(yaw)`: turns the head (None: the head stays; the base turns toward them)."""

    ENROL_AHEAD = 1.5  # m ahead of the robot: who "follow me" means when nobody is pointed out (the nearest to it)
    ENROL_EVERY_S = 0.1  # s between looks while enrolling (the tracker's feed gives each frame once: 10 Hz)

    def __init__(self, detect: Callable[[Pose], Tuple[Sequence[Tuple[float, float]], Sequence]],
                 head: Optional[Callable[[float], None]] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic):
        from roplay.runtime.navigation.person_tracker import PersonTracker

        self.detect, self.head, self.sleep, self.clock = detect, head, sleep, clock
        self.tracker = PersonTracker(lidar_alone_s=float(os.environ.get(LIDAR_ALONE_ENV, FOLLOW_LIDAR_ALONE_S)))
        self._t = 0.0
        self.last = None  # the tracker's last TrackOut
        self.before_enrol: Optional[Callable[[], object]] = None  # nav_gaze: the head looks up at who's ahead first
        self.enrol_tries = 0

    ENROL_WAIT_S = 8.0  # s "follow me" keeps looking for the person before it says it can't see them (12-17 robot:
    #                     a single look at start failed twice -- the first frame had nobody in it yet)

    def start(self, t: float, pose: Pose) -> bool:
        if self.before_enrol is not None:  # nav-gaze: the head looks up at who's ahead first (base still)
            try:
                self.before_enrol()
            except Exception:  # noqa: BLE001 -- enrol at the head's pose as it is
                pass
        ahead = (pose[0] + self.ENROL_AHEAD * math.cos(pose[2]), pose[1] + self.ENROL_AHEAD * math.sin(pose[2]))
        self._t = t
        t_begin = self.clock()
        t_end = t_begin + self.ENROL_WAIT_S
        self.enrol_tries = 0
        while True:
            self.enrol_tries += 1
            look = self.clock()
            people, _ = self.detect(pose)
            # stamped when they were really seen (nav-follow2: the 8 s wait stamped a look 2 s in as t = 0, so the
            # first tick found them "unseen for 2 s": a grown gate and a search before the first frame was read).
            # The first look keeps `t` itself (a caller on another clock -- the twin's -- is not shifted by our ms)
            if self.tracker.start(t + (look - t_begin), list(people), ahead):
                return True
            if self.clock() >= t_end:
                return False
            self.sleep(self.ENROL_EVERY_S)  # the base is still: nothing moves while it looks

    def where(self) -> Tuple[float, float]:
        tr = self.tracker.track
        return (tr.x, tr.y)

    def last_seen(self) -> float:
        return self.tracker.track.last_seen if self.tracker.track else -math.inf

    def update(self, t: float, pose: Pose) -> Optional[Tuple[float, float]]:
        people, clumps = self.detect(pose)
        out = self.last = self.tracker.update(t, pose, list(people), list(clumps))
        return self.tracker.last_det if out.seen else None


def head_lidar_detect(frames: Callable[[], Any], scans: Callable[[], Sequence], profile, base_z: float):
    """The robot's detect for TrackerSource: head depth people (table_eyes.people_seen on `frames()` -> HeadFrames)
    + LiDAR torso clumps (person_tracker.lidar_people), both in the frame of the pose given."""
    from roplay.perception.lidar import scan_to_base

    def detect(pose: Pose):
        lid = [scan_to_base(s, profile) for s in scans() or [] if len(s.points)]
        return detect_people(frames(), lid, pose, base_z)
    return detect


def detect_people(f, lidar_base: Sequence[np.ndarray], pose: Pose, base_z: float):
    """head_lidar_detect's work on one tick's inputs: `f` a HeadFrames or None (no new frame), `lidar_base` each
    LiDAR's sweep in base_link -> (people seen by the head, LiDAR torso clumps), both in the frame of `pose`. The
    replay bench (follow_replay) runs the same function on a recording."""
    from roplay.runtime.navigation.person_tracker import lidar_people
    from roplay.runtime.navigation.table_eyes import camera_floor_xy, head_points, people_seen

    clumps, lid = [], []
    for b in lidar_base:
        if len(b):
            clumps += lidar_people(b, base_z, pose)
            lid.append(b)
    people = []
    if f is not None:
        # the LiDAR (z over the floor) judges a person the head's view cuts off at its top (people_seen doc)
        lidar = np.concatenate(lid) + [0.0, 0.0, base_z] if lid else None
        pts, uv = head_points(f)
        people = people_seen(pts, (), pose, camera_floor_xy(f), uv=uv, lidar=lidar)
    return people, clumps


# --- the robot's pieces -----------------------------------------------------------------------------------------------
def gdk_scans(vendor: VendorNav, names: Sequence[str] = ("lidar_front", "lidar_rear")) -> Callable[[], list]:
    """The watch's sweeps from the GDK (both Mid-360s, newest each)."""
    from roplay.robot.interface import LidarScan

    def scans():
        out = []
        for n in names:
            got = vendor.lidar_points(n)
            if got is not None:
                out.append(LidarScan(n, got[0], got[1]))
        return out
    return scans


def arms_in_carry(robot) -> Callable[[], Optional[str]]:
    """RealG2's arms within the base's turning circle (+ trip.OVERHANG_OK), read from its mirror: the vendor's
    live-arm collision spheres stay over the chassis (11-28: arms out = refusals near tables)."""
    from roplay.runtime.navigation.posture import arm_reach, footprint_radius
    from roplay.runtime.navigation.trip import OVERHANG_OK

    def check() -> Optional[str]:
        try:
            robot.sync()
            reach = arm_reach(robot.m, robot.profile, robot.d.qpos.copy())
        except Exception as e:  # noqa: BLE001 -- can't tell where the arms are: refuse
            return f"can't read the arms ({type(e).__name__}: {e})"
        limit = footprint_radius(robot.profile) + OVERHANG_OK
        return None if reach <= limit else f"the arms reach {reach:.2f} m from the base centre (> {limit:.2f} m)"
    return check


def arms_in_carry_joints(read: Callable[[], Dict[str, float]], profile) -> Callable[[], Optional[str]]:
    """The same check from measured arm joints alone (no RealG2 mirror: the runbook), on the twin's robot model."""
    from roplay.runtime.navigation.posture import arm_reach, footprint_radius
    from roplay.runtime.navigation.trip import OVERHANG_OK
    from roplay.sim.g2_model import load_model

    m = load_model().compile()
    import mujoco

    qpos = mujoco.MjData(m).qpos.copy()
    limit = footprint_radius(profile) + OVERHANG_OK

    def check() -> Optional[str]:
        try:
            reach = arm_reach(m, profile, qpos, read())
        except Exception as e:  # noqa: BLE001
            return f"can't read the arms ({type(e).__name__}: {e})"
        return None if reach <= limit else f"the arms reach {reach:.2f} m from the base centre (> {limit:.2f} m)"
    return check


def base_link_z(profile) -> float:
    """base_link over the floor from the robot model (watch.ObstacleWatch's band)."""
    from roplay.perception.lidar import base_link_height
    from roplay.sim.g2_model import load_model

    return base_link_height(load_model().compile(), profile)


def robot_driver(g, robot, gate, health, lim: Limits, log: Callable[[str], None] = print, person=None,
                 supervised: Optional[bool] = None, arms_ok=None) -> RealNavDriver:
    """The driver on the Thor: `g` the agibot_gdk module, `robot` the RealG2 (its GDK handle is `robot.robot`),
    `gate` the motion_gate module, `health` g2common.health."""
    vendor = VendorNav.from_gdk(g, robot.robot)
    base = g2base.Base(g, robot.robot, vendor.tf, vendor.pnc, gate, health, log=log, who="real_nav")
    carry = arms_ok or arms_in_carry(robot)

    def arms() -> Optional[str]:
        moving = gate.activity()  # the MOVING record of any motion loop (a gesture, a pick): wheels wait for it
        if moving and not moving.startswith("real_nav"):
            return f"something else is moving ({moving}): arms and wheels take turns"
        return carry()
    return RealNavDriver(vendor, gate, health=lambda: health(robot.robot), base=base,
                         arms_ok=arms, scans=gdk_scans(vendor), profile=robot.profile,
                         base_z=base_link_z(robot.profile), person=person, lim=lim,
                         supervised=supervised_env() if supervised is None else supervised, log=log)


# --- places on the robot's map ---------------------------------------------------------------------------------------
DATA_ENV, DATA_DEFAULT = "ROPLAY_DATA", "/data/roplay"  # (scripts/play_rally_robot.py's default)
MAPS_DIR = ("robot", "maps")  # $ROPLAY_DATA/robot/maps/<vendor map id>/places.json (plan §0)
HOME = "home"  # the taped mark where mapping started: the map's origin, where the robot relocalises at boot
HOME_POSE: Pose = (0.0, 0.0, 0.0)  # map frame origin = the mapping start pose (agibot_self_answers C4)


def maps_root(env=None):
    from pathlib import Path

    e = os.environ if env is None else env
    return Path(e.get(DATA_ENV) or DATA_DEFAULT).joinpath(*MAPS_DIR)


def robot_places(map_id: str, root=None):
    """The places of the vendor map `map_id`, persisted under maps_root() (taught by voice or the console)."""
    from roplay.runtime.navigation.places import PlaceMap

    return PlaceMap(str(map_id), maps_root() if root is None else root)


def home_pose(places) -> Pose:
    """Where the robot relocalises: the taught 'home' place, else the map's origin (the taped start mark)."""
    p = places.places.get(HOME)
    return tuple(p.pose) if p is not None else HOME_POSE  # type: ignore[return-value]
