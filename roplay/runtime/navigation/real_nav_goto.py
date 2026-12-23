"""RealNavDriver's go_to (split out of real_nav.py; see its module doc for the rules)."""

from __future__ import annotations

import math
import threading
import time
from typing import Optional, Sequence, Tuple

from roplay.runtime.g2 import g2base
from roplay.runtime.navigation import goto3
from roplay.runtime.navigation.base_limits import ARRIVE_POS, ARRIVE_YAW, VENDOR_VX
from roplay.runtime.navigation.navi_turn import NaviTurnWatch, navi_turn_on
from roplay.runtime.navigation.navi_turn import finish as navi_turn_finish
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.real_nav_settings import (BRAKE_WAIT_S, LOC_LOST_S, NAVI_MIN_SPEED, NEW_TASK_S,
                                                         OVERSPEED_STOP, PAUSE_CONFIRM_S, POLL_S, POSE_HZ, SETTLE_S,
                                                         START_S, WATCH_DIR_SPEED, WATCH_EVERY, WATCH_HOLD_S,
                                                         WATCH_RESENDS, navi_vx)
from roplay.runtime.navigation.real_nav_result import NavResult, _off
from roplay.runtime.g2.swallowed import swallowed


class GoToMixin:
    """RealNavDriver's part (a mixin: its state is set in RealNavDriver.__init__).
    go_to through the vendor's normal_navi: send, watch, pause / resume, judge the arrival."""

    # --- go_to ---------------------------------------------------------------------------------------------------
    def go_to(self, goal: Pose, cancel: threading.Event, place=None) -> NavResult:
        """NavTools' go_to: navigate_to, then the dock for a table place (if a docker is given). Under the `standoff`
        arrival (nav4, `arrive.py`, the default): normal_navi to the place's stand-off when it is near furniture, then
        our final approach and the LiDAR dock (`arrive_at`)."""
        from roplay.runtime.navigation import own_goto
        from roplay.runtime.navigation.arrive import DIRECT, arrive_mode

        if own_goto.own_on():  # sim2-ownnav (ROPLAY_NAV_OWN=1, off): our planner + 3-D map, no normal_navi
            return own_goto.go_to(self, tuple(goal), cancel, place)  # type: ignore[arg-type]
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
            if navi_turn_on():  # nav-fix1: the vendor's end turn stopped -> ours, checked (navi_turn.py)
                r = navi_turn_finish(self, tuple(goal), cancel, r)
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
            tw = NaviTurnWatch(self, goal) if navi_turn_on() else None  # nav-fix1 (ROPLAY_NAV_NAVI_TURN=1)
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
                if tw is not None and seen_running and (why_t := tw.tick(self.clock())) is not None:
                    return stop_now(why_t, "blocked", t_seen, tid)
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
            except Exception as swx:  # noqa: BLE001
                swallowed("nav goto: cancel the vendor task after an abort", swx, logger="roplay.nav", every_s=0, error=True)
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
