"""RealNavDriver's own velocity drives (split out of real_nav.py; see its module doc for the rules)."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation import smooth, vendor_pad
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.vendor_nav import PLAIN_MODE, SMART_MODE
from roplay.runtime.navigation.real_nav_settings import (BACKOFF_SPEED, HALT_END, HALT_HOLD, HOLD_PROGRESS_M,
                                                         LOC_LOST_S, MIN_BACKOFF, NAVI_MIN_SPEED, NOT_LOCALISED,
                                                         START_S, TURN_GUARD_MIN, TWIST_DT, WATCH_EVERY, WATCH_HOLD_S,
                                                         _UNCHECKED)
from roplay.runtime.navigation.real_nav_result import NavResult
from roplay.runtime.navigation.real_nav_pose import TwistLink


class DriveMixin:
    """RealNavDriver's part (a mixin: its state is set in RealNavDriver.__init__).
    Our own velocity drives: a path (drive_path), straight back (back_off), the tight squeeze."""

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
                    self._note("drive_path speeds (median while moving): " + ", ".join(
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
