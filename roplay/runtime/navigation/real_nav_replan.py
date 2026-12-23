"""RealNavDriver's replanning drive (split out of real_nav.py; see its module doc for the rules)."""

from __future__ import annotations

import math
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np

from roplay.runtime.navigation import goto2, smooth, vendor_pad
from roplay.runtime.navigation.base_limits import PED_STOP
from roplay.runtime.navigation.follow import LOST, LOST_LINE
from roplay.runtime.navigation.places import Pose
from roplay.runtime.navigation.real_nav_settings import (BACKOFF_SPEED, HALT_END, HALT_HOLD, NAVI_MIN_SPEED,
                                                         NOT_LOCALISED, START_S, TURN_GUARD_MIN, TWIST_DT, WATCH_EVERY,
                                                         tuned)
from roplay.runtime.navigation.real_nav_result import NavResult, _off
from roplay.runtime.navigation.real_nav_pose import TwistLink
from roplay.runtime.navigation.real_nav_guard import LidarGuard


class ReplanMixin:
    """RealNavDriver's part (a mixin: its state is set in RealNavDriver.__init__).
    The replanning velocity loop over the live costmap, and go_around on top of it."""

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
        own = bool(getattr(step, "own_checks", False))  # sim2-ownnav2: our planner's leg checks its own swept arc
        #   (own_watch): no hold gap, no turn guard here (both straight / whole-circle checks the arc disagreed with)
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
                    if not own and sq.held(self.guard.bare_gap()):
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
                        vx = min(vx, goto2.room_speed(self.lim, hit.distance - tuned().STOP_MARGIN))  # (nav-goto2: the law)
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
                if getattr(cmd, "mode", "") != "direct" and tb_now and not own and (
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
