"""RealNavDriver's follow (split out of real_nav.py; see its module doc for the rules)."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np

from roplay.runtime.g2 import g2base
from roplay.runtime.navigation import backing, smooth, vendor_pad
from roplay.runtime.navigation.base_limits import ARRIVE_POS, PED_ABORT_S, PED_RESUME, PED_STOP
from roplay.runtime.navigation.follow import FOLLOWING, GIVING_WAY, HOLDING, LOST, LOST_LINE, FollowController
from roplay.runtime.navigation.follow_trail import PersonTrail, trail_on
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.vendor_nav import PLAIN_MODE, SMART_MODE
from roplay.runtime.navigation.real_nav_settings import (ARC_K, ARC_V_MIN, BACKOUT_M, BACKOUT_MIN_M, BACKOUT_S,
                                                         BLEND_BEARING, BLEND_DESIRE, DETOUR_MAX_M, DETOUR_MAX_S,
                                                         GO_AROUND_S, HALT_END, HALT_HOLD, HANDOVER, K_TURN_DETOUR,
                                                         PERSON_BODY_R, PERSON_CLEAR_M, POLL_S, RESEND_S, REV_BRAKE_S,
                                                         REV_END_M, THROTTLE_TOL, TICK_DT_MAX, TURN_GUARD_MIN,
                                                         TURN_STUCK_S, TWIST_DT, WATCH_EVERY, blend_on, go_around_on,
                                                         tuned)
from roplay.runtime.navigation.real_nav_result import NavResult
from roplay.runtime.navigation.real_nav_pose import TwistLink
from roplay.runtime.navigation.real_nav_guard import LidarGuard


class FollowMixin:
    """RealNavDriver's part (a mixin: its state is set in RealNavDriver.__init__).
    follow: our velocity loop behind a person (smart mode), the planner's follow, the resend fallback."""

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

    def _trail_aim(self, trail: Optional[PersonTrail], p: Pose, seen) -> Optional[Tuple[float, float]]:
        """nav-fix1: the point on the person's trail to steer for (follow_trail; None: straight at them / flag off)."""
        if trail is None:
            return None
        trail.add(seen)
        self._aim_now = trail.aim(p, seen if seen is not None else self._person_xy)
        return self._aim_now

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
        # nav-fix1 (ROPLAY_FOLLOW_TRAIL=1): steer along the person's own trail (follow_trail), the squeeze on with it
        trail = PersonTrail() if trail_on() else None
        sq = smooth.Squeeze((smooth.tight_on() or trail is not None) and sm and self.guard is not None
                            and not vendor_pad.plain_on())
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
                cmd = ctl.step(t, dt_tick, p, seen, aim=self._trail_aim(trail, p, seen))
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
                        vx = min(vx, self.lim.v_for_room(hit.distance - tuned().STOP_MARGIN))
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
                        and cmd.state == FOLLOWING) or sq.plain or sq.want_plain:  # (nav-fix1: no go-round mid-squeeze)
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
                           aim=None if trail is None or self._aim_now is None else [round(v, 3) for v in self._aim_now],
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
