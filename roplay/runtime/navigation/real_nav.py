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
from dataclasses import dataclass, field  # noqa: F401
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.g2 import g2base
from roplay.runtime.navigation import backing, drive_posture, goto2, goto3, smooth, vendor_pad  # noqa: F401
from roplay.runtime.navigation.base_limits import (ARRIVE_POS, ARRIVE_YAW, PED_ABORT_S, PED_RESUME, PED_STOP,  # noqa: F401
                                                   SMART_TIMEOUT_S, VENDOR_VX, Limits)
from roplay.runtime.navigation.follow import FOLLOWING, GIVING_WAY, HOLDING, LOST, LOST_LINE, FollowController  # noqa: F401
from roplay.runtime.navigation.places import Pose, wrap  # noqa: F401
from roplay.runtime.g2.g2base import compose as compose_pose  # noqa: F401
from roplay.runtime.navigation.vendor_nav import LOC_OK, PLAIN_MODE, SMART_MODE, VendorNav  # noqa: F401

# The driver's parts live in the real_nav_* modules next to this file (split 12-21, no behaviour change): the settings,
# NavResult, the pose / twist pieces, the LiDAR guard, the person source, and RealNavDriver's go_to / follow / drive /
# replan / arrive methods as mixins. Every name this module had is still here (the imports above and below), so
# `real_nav.X` and `from ...real_nav import X` work as before. New code goes in a module next door, not back in here.
from roplay.runtime.navigation.watch_accum import SweepAccum, accum_on
from roplay.runtime.navigation.real_nav_settings import (AIM_BAND, AIM_END_IN, AIM_EXPECT_TOL,  # noqa: F401
                                                         AIM_HALF_MAX, AIM_MAX_SHIFT, AIM_MAX_TURN, AIM_SWEEPS,
                                                         APPROACH_K_YAW, ARC_K, ARC_V_MIN, BACKOFF_SPEED, BACKOUT_M,
                                                         BACKOUT_MIN_M, BACKOUT_S, BARE_KTH, BLEND_BEARING,
                                                         BLEND_DESIRE, BLEND_ENV, BRAKE_WAIT_S, BUDGET_KEEP, CMD_KEEP,
                                                         CRUISE_MIN, CRUISE_S, CRUISE_TOL, DETOUR_MAX_M, DETOUR_MAX_S,
                                                         FOLLOW_LIDAR_ALONE_S, FOOTPRINT_FRONT, GO_AROUND_ENV,
                                                         GO_AROUND_S, HALT_END, HALT_HOLD, HANDOVER, HOLD_PROGRESS_M,
                                                         K_TURN_DETOUR, LIDAR_ALONE_ENV, LOC_CONF_MIN, LOC_LOST_S,
                                                         MIN_BACKOFF, NAVI_MIN_SPEED, NAVI_SPEED_WHY, NAVI_VX_ENV,
                                                         NEW_TASK_S, NOT_LOCALISED, OVERSPEED_STOP, PAUSE_CONFIRM_S,
                                                         PERSON_BODY_R, PERSON_CLEAR_M, POLL_S, POSE_HZ, POSE_STALE_S,
                                                         RESEND_S, REV_BRAKE_S, REV_END_M, SETTLE_S, SPEED_FIT_S,
                                                         SPEED_GAP_S, SPEED_GUARD_S, SPEED_HOLD_S, SPEED_WINDOW_S,
                                                         STANDOFF_BAND, STANDOFF_RANGE, START_S, STILL_SPEED,
                                                         SUPERVISED_ENV, THROTTLE_TOL, TICK_DT_MAX, TICK_KEEP,
                                                         TURN_GUARD_MIN, TURN_STUCK_S, TURN_SWEEP_R, TWIST_DT,
                                                         WATCHDOG_STALL_S, WATCH_DIR_SPEED, WATCH_EVERY, WATCH_HOLD_S,
                                                         WATCH_RESENDS, _UNCHECKED, blend_on, go_around_on, navi_vx,
                                                         supervised_env)
from roplay.runtime.navigation.real_nav_result import NavResult, _off, overspeed_stop  # noqa: F401
from roplay.runtime.navigation.real_nav_pose import (Budget, PoseSample, PoseTrack, PoseWatch, TwistLink,  # noqa: F401
                                                     fit_speed, fit_velocity)
from roplay.runtime.navigation.real_nav_guard import LidarGuard  # noqa: F401
from roplay.runtime.navigation.real_nav_person import TrackerSource, detect_people, head_lidar_detect  # noqa: F401
from roplay.runtime.navigation.real_nav_goto import GoToMixin  # noqa: F401
from roplay.runtime.navigation.real_nav_follow import FollowMixin  # noqa: F401
from roplay.runtime.navigation.real_nav_drive import DriveMixin  # noqa: F401
from roplay.runtime.navigation.real_nav_replan import ReplanMixin  # noqa: F401
from roplay.runtime.navigation.real_nav_arrive import ArriveMixin, _DockBase, _ShiftFailed  # noqa: F401
from roplay.runtime.g2.swallowed import swallowed

# measured speed / commanded twist of the vendor's velocity mode (nav4 runbook row S1 measures it: odometry and the
# LiDAR scan match vs the command). 1.0 until then: the 12-15 reading of 0.36 at 0.30 came from the map-pose estimator
# (read-time jitter, max of short windows), not proven to be the base (speed_truth.py reproduces both on the fake).
# S1's verdict prints the value to set (ROPLAY_NAV_TWIST_GAIN for the session; then here, with the date)
TWIST_GAIN_ENV = "ROPLAY_NAV_TWIST_GAIN"
TWIST_GAIN = float(os.environ.get(TWIST_GAIN_ENV) or 1.0)
STOP_MARGIN = 0.05  # m kept to anything ahead on top of the braking distance (watch.STOP_MARGIN)


# --- the driver -------------------------------------------------------------------------------------------------------
class RealNavDriver(GoToMixin, FollowMixin, DriveMixin, ReplanMixin, ArriveMixin):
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
        if self.guard is not None and accum_on():  # nav-fix1 (ROPLAY_NAV_WATCH_ACCUM=1): thin legs over 0.4 s of sweeps
            self.guard.accum = SweepAccum(self._follow_pose)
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
        self._aim_now: Optional[Tuple[float, float]] = None  # nav-fix1: follow's point on the person's trail (follow_trail)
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
            except Exception as swx:  # noqa: BLE001 -- no frame: the cells stay without evidence
                swallowed("nav: floor watch update", swx, logger="roplay.nav")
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
