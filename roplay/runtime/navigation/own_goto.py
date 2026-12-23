"""go_to by our own planner (sim2-ownnav, 12-22), behind ROPLAY_NAV_OWN=1 (default off: today's go_to, bit for bit).

User 12-22: "investigate the maker's planner, but rip it out and make our own if we can't adjust it"; "combine both
stereo camera and LiDAR to form a 3D map for the decision maker and path planner, constantly during movement". The
vendor keeps localisation, SLAM and the map; planning and control are ours:

1. **depart** as today (out of a stand spot first: RealNavDriver._depart);
2. **our leg to a lead-in LEAD_BACK straight back from the place** (not to a stand-off: the stand-off only exists because
   normal_navi keeps 0.62 m from furniture; the lead-in is where the base can still turn), in our velocity loop
   (`_replan_loop`: the gate, the stop word, the dead-man, the watchdog, our forward and
   rear watches, the turn guard, the seen-sweep rule, the overspeed check -- the last line is unchanged), each tick:
   - local_map3d fed with both LiDARs and the head depth (the floor watch's lifted frame), every new frame;
   - every REPLAN_S a cost-to-go field (own_planner.plan) on the replanning core's live costmap (LiDAR 0.05-1.8 m,
     the floor watch's low points, the static layer when there is one) + the 3-D map's base and arm bands;
   - the MPPI (own_planner.Controller) for (v, w), the speed limited by clearance;
3. **the final approach** (RealNavDriver.approach: plain mode, crawl, our watch) for the last centimetres, and the LiDAR
   dock at a table face, judged as arrive_at judges (ARRIVE_FINE_POS / YAW, or the dock's own verdict).

The vendor mode is whatever `_vel_mode` gives: smart (its check on, its hold ~0.40 m short of things) unless
ROPLAY_NAV_PLAIN=1. Our planner gets nearer furniture than the smart mode allows, so ROPLAY_NAV_OWN=1 is meant with
ROPLAY_NAV_PLAIN=1 (the bench runs both); with the smart mode the vendor's hold still applies on top.
"""

from __future__ import annotations

import math
import os
import threading
from typing import TYPE_CHECKING, List, Optional

import numpy as np

from roplay.runtime.navigation import local_map3d as L
from roplay.runtime.navigation import own_planner as P
from roplay.runtime.navigation import own_watch as OW
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.real_nav_result import NavResult, _off

if TYPE_CHECKING:
    from roplay.runtime.navigation.real_nav import RealNavDriver

OWN_ENV = "ROPLAY_NAV_OWN"
REPLAN_S = 0.5  # s between fields (the costmap's LiDAR layer moves at 10 Hz; the field is ~20-60 ms on a Mac core)
STUCK_S = 8.0  # s with no free rollout / no way on before the leg ends blocked
HELD_S = 10.0  # s held by our watch before the leg ends blocked (the person-in-the-way wait: real_nav.WATCH_HOLD_S)
NEAR_DONE = 1.0  # m: a leg blocked this near the place goes on with the final approach (arrive.APPROACH_MAX 1.05)
LEAD_BACK = 0.25  # m: our leg ends this far straight back from the place: 0.71 m from its face, where the corners'
#                  turning circle (0.56 m) still clears it and the LiDAR face fit (_aim) sees the face as from today's
#                  stand-off (sim2-ownnav2: from 0.45 m back, 0.91 m off, the aim found no face in 4 of 9 arrivals and the
#                  place's own goal put the base into a table; sim2-ownnav had 0.45 m)
NARROW_CLEAR = 0.08  # m from the footprint to anything: a passage (the squeeze's watch and crawl)
MARK_R_HELD = 0.08  # m: each held point's mark (the watch's points are the thing's near face)
LEG_SPEED_S = 3.0  # s per metre of straight line, + START_S: sim2-ownnav's fixed leg limit (kept for reference)
# sim2-ownnav2: the leg's time from the speed the clearance allows along the field's way (own_planner.speed_cap), not a
# fixed 3 s/m: our crawl near things made 3 s/m too short and a fast open leg's limit too long
TIME_K = 3.0  # x the estimate at the leg's start ...
TIME_SLACK_S = 30.0  # ... + this (the turns, the waits for a person, the replans round what the map didn't hold)
TURN_W = 0.4  # rad/s: the estimate's turning (to the way on, to the goal's heading)
LEG_MAX_S = 240.0  # s: the loop's own backstop past START_S
PROGRESS_M = 0.25  # m the cost-to-go must fall by ...
PROGRESS_S = 25.0  # ... within this, or the leg ends failed (no progress: a dither the time limit would let run on)
PRE_BACK = 0.50  # m: the run-in's start behind the lead-in (along the place's heading)
PRE_TOL = 0.15  # m: the run-in's start counts as reached this near ...
PRE_YAW = 0.35  # rad: ... and facing within this
PRE_MIN = 0.80  # m: a leg starting nearer the lead-in than this has no run-in stage
MEM_CHECK = False  # the swept check on the planner's own cells too (own_watch.limit's mem): off -- with it the bench's
#                   success fell 34 -> 16 of ~100 paired gotos (it holds moves the planner chose near things)
HANDOFF_R = 0.60  # m from the lead-in a failed leg still hands over to the final approach ...
HANDOFF_YAW = math.radians(8.0)  # ... facing within this (the approach's unguarded trim: arrive.TURN_GUARD_MIN 10 deg)
REV_W = 0.3  # rad/s: a reverse turning faster leaves the trail's swath
GLANCE_EVERY_S = 1.0  # s between the gaze's glances asked for a refused turn (each glance takes the head off the strip
#                       ahead: the forward speed is capped while it looks away)
TURN_REFUSED_S = 2.0  # s at the lead-in with its heading's turn refused -> the leg is done there (the approach turns)
STICKY_S = 3.0  # s a planner cell stays occupied after it was last seen so (the field's hysteresis) -- GUESS
SWEPT_MARK_N = 12  # points a swept-check hold marks for the planner (the nearest)


def own_on(env=None) -> bool:
    return (os.environ if env is None else env).get(OWN_ENV, "") == "1"


class OwnStep:
    """The step `_replan_loop` calls every TWIST_DT: feed the 3-D map, re-plan, the MPPI's command (a replan.DriveCmd)."""

    def __init__(self, d: "RealNavDriver", cm, goal: Pose, pre: Optional[Pose] = None):
        from roplay.runtime.navigation.floor_watch import CAM_PIVOT

        self.d, self.cm, self.goal = d, cm, goal
        # sim2-ownnav2: the stage before the goal (`pre`: PRE_BACK further back along the goal's heading): the base comes
        # in straight, its turn to the heading made out there, not at the lead-in beside the furniture
        self.final, self.stage = goal, "goal"
        if pre is not None:
            self.goal, self.stage = pre, "pre"
        self.refused_t = -math.inf
        tr = getattr(d, "own_trail", None)  # (kept on the driver across legs: the way in is the way back out)
        if tr is None:
            from roplay.runtime.navigation.backing import Trail

            tr = d.own_trail = Trail()
        self.trail = tr
        m = getattr(d, "own_map3d", None)  # (kept on the driver across legs: what the way in saw, the way out knows)
        if m is None:
            from roplay.runtime.navigation.own_selfmask import SelfMask

            p0 = d.poses.pose()
            m = L.LocalMap3D(centre=goal[:2] if p0 is None else p0[:2], self_mask=SelfMask().inside)
            d.own_map3d = m
        self.map3d = m
        self.ctl = P.Controller()
        self.field: Optional[P.Field] = None
        self.t_plan = -math.inf
        self.events: List[str] = []
        self.seen: dict = {}
        self.cam = np.asarray(CAM_PIVOT, float)
        self.stuck_since: Optional[float] = None
        self.held_since: Optional[float] = None
        self.w_cmd = 0.0
        self.v_set = 0.0
        self.goal_xy = (goal[0], goal[1])  # (the loop: no squeeze starts near it)
        self.env_cap = False
        self.core, self.fol = self, self  # (the loop's _replan_room asks core.fol.straight_left)
        self.plan_ms: List[float] = []
        self.npts: dict = {}
        self.narrow = False
        self.map_ms: List[float] = []
        # sim2-ownnav2: the loop's hold gap and turn guard off for this leg (own_watch: our swept check instead), its
        # forward watch along our arc at our speed's band; the far goal's route on the static map
        self.own_checks = True
        self.hooks = OW.Hooks(d.guard.watch) if d.guard is not None else None
        if self.hooks is not None:
            self.hooks.install()
        self.route = None
        self.route_goal: Optional[tuple] = None
        self.t_est: Optional[float] = None
        self.best_D, self.t_best = math.inf, 0.0
        self._prog_field = None
        self.swept_n = 0
        self.refused_n = 0
        self.check_ms: List[float] = []
        self.step_ms: List[float] = []  # the whole tick (feed + plan + MPPI + check), wall ms

    # --- the loop's hooks ------------------------------------------------------------------------------------------
    def straight_left(self, x: float, y: float) -> float:
        return math.dist((x, y), self.goal[:2])

    def set_v(self, v: float) -> None:
        self.v_set = v

    # --- the map ---------------------------------------------------------------------------------------------------
    def _feed(self, t: float, pose: Pose) -> None:
        import time

        from roplay.perception.lidar import mount_transform, scan_to_base

        g = self.d.guard
        if g is None:
            return
        t0 = time.perf_counter()
        bz = g.watch.base_z
        for sc in g.scans() or []:
            key = (sc.name, float(getattr(sc, "stamp", 0.0)))
            if self.seen.get(sc.name) == key or not len(sc.points):
                continue
            self.seen[sc.name] = key
            p = scan_to_base(sc, g.watch.profile)
            p[:, 2] += bz
            o = mount_transform(g.watch.profile, sc.name)[:3, 3] + [0.0, 0.0, bz]
            self.map3d.add(self.d.clock(), pose, p, o, kind="lidar")
            self.npts[sc.name] = len(p)
        fw = g.floor
        if fw is not None:
            try:
                got = fw.source()
            except Exception as e:  # noqa: BLE001 -- a missing head frame: the LiDARs alone this tick
                self._note(f"own: no head frame ({e})")
                got = None
            if got is not None and self.seen.get("head") != got[0]:
                self.seen["head"] = got[0]
                t1 = time.perf_counter()
                self.map3d.add_depth(self.d.clock(), pose, np.asarray(got[1], float), self.cam)
                self.npts["head"] = len(got[1])
                self.npts["head_ms"] = round((time.perf_counter() - t1) * 1e3, 1)
        self.map_ms.append((time.perf_counter() - t0) * 1e3)

    def _note(self, s: str) -> None:
        if not self.events or self.events[-1] != s:
            self.events.append(s)

    def _plan(self, t: float, pose: Pose) -> Optional[P.Field]:
        gxy = self.cm.fit(pose[:2], self.goal[:2])  # (moves the window so both fit, or pulls the goal in)
        cm = self.cm
        if math.dist(gxy, self.goal[:2]) > 1e-6:
            gxy = self._route_goal(pose, gxy)
        now = self.d.clock()  # (the 3-D map lives on the driver's clock across legs; the costmap on the leg's)
        low = cm.occupied(t) | self.map3d.mask_on(now, L.BASE_BAND, cm.x0, cm.y0, cm.shape, cm.res)
        high = self.map3d.mask_on(now, L.ARM_BAND, cm.x0, cm.y0, cm.shape, cm.res)
        low, high = self._sticky(t, low, high)
        unseen = ~self.map3d.seen_on(now, cm.x0, cm.y0, cm.shape, cm.res)
        f = P.plan(P.Grid(low, high, cm.x0, cm.y0, cm.res, unseen), pose[:2], gxy)
        if f is not None:
            self.plan_ms.append(f.ms)
        return f

    def _sticky(self, t: float, low: np.ndarray, high: np.ndarray):
        """The planner's bands with every cell seen occupied within STICKY_S kept occupied: a gap's edge cell flickering
        (the LiDAR's reset-on-carve, a grazing ray lowering a voxel's count) flipped the field between the gap and a
        detour every replan (office 20001: D 3.6 -> 10.2 -> 4.3 m in 1.5 s, the MPPI dithering in the gap). Reset when
        the window moves (cell for cell only)."""
        cm = self.cm
        key = (round(cm.x0, 6), round(cm.y0, 6), cm.shape)
        if getattr(self, "_st_key", None) != key:
            self._st_key = key
            self._st_low = np.full(cm.shape, -np.inf)
            self._st_high = np.full(cm.shape, -np.inf)
        self._st_low[low] = t
        self._st_high[high] = t
        return self._st_low > t - STICKY_S, self._st_high > t - STICKY_S

    def _route_goal(self, pose: Pose, pulled):
        """The window's goal for a place past the window: the farthest point of the static map's route still inside
        the window (own_static.Route), else costmap.fit's straight pull."""
        from roplay.runtime.navigation import own_static as S
        from roplay.runtime.navigation.costmap import FIT_MARGIN

        st = self.cm.static
        if st is None:
            return pulled
        if self.route is None:
            self.route = S.Route(st, self.goal[:2])
        cm = self.cm
        m = FIT_MARGIN + S.ROUTE_AHEAD
        x1, y1 = cm.x0 + cm.shape[0] * cm.res, cm.y0 + cm.shape[1] * cm.res
        rp = self.route.point(pose[:2], lambda xy: cm.x0 + m <= xy[0] <= x1 - m and cm.y0 + m <= xy[1] <= y1 - m)
        if rp is None:
            return pulled
        if self.route_goal is None:
            self._note("own: the place is past the window: on the map's route")
        self.route_goal = rp
        return rp

    def _estimate(self, f: P.Field, pose: Pose) -> float:
        """s to drive the field's way from pose at the speed its clearance allows (own_planner.speed_cap), + the rest
        of the way to the goal at the top speed."""
        v_max = max(self.d.lim.vx, 0.05)
        xy, t, n = (pose[0], pose[1]), 0.0, 0
        while n < 300:
            nxt = P.descent(f, xy, 0.10)
            if nxt is None or math.dist(nxt, xy) < 1e-6:
                break
            c = float(f.at(np.array(nxt), f.clear_low, 0.0)) - P.FOOTPRINT[2]
            t += math.dist(nxt, xy) / max(float(P.speed_cap(np.array([c]), v_max)[0]), P.STOP_V)
            xy, n = nxt, n + 1
        t += math.dist(xy, self.goal[:2]) / v_max
        way = math.atan2(self.goal[1] - pose[1], self.goal[0] - pose[0])
        turns = abs(wrap(way - pose[2])) + abs(wrap(self.goal[2] - way))
        return t + turns / TURN_W

    def _progress(self, t: float, f: P.Field, pose: Pose, dg: float):
        """The leg's time limit (TIME_K x the estimate + TIME_SLACK_S) and the progress rule (PROGRESS_M within
        PROGRESS_S); a DriveCmd ending the leg, or None."""
        from roplay.runtime.navigation.replan import DriveCmd

        if self.t_est is None:
            self.t_est = self._estimate(f, pose)
            self._note(f"own: {self.t_est:.0f} s at the speed the clearance allows")
        allow = TIME_K * self.t_est + TIME_SLACK_S
        if t > allow:
            return DriveCmd(0.0, 0.0, "late", done=True, status="failed",
                            why=f"not there after {t:.0f} s (allowed {allow:.0f} s)", left=dg)
        here = dg if self.route_goal is not None else float(f.at(np.array(pose[:2]), f.D, np.inf))
        if f is not self._prog_field:  # (a new field: the way may be longer now -- round a thing just seen -- and
            #                              progress counts on it, from its own cost-to-go here)
            self._prog_field = f
            if here > self.best_D + PROGRESS_M:
                self.best_D = here
        if here < self.best_D - PROGRESS_M:
            self.best_D, self.t_best = here, t
        elif t - self.t_best > PROGRESS_S:
            return DriveCmd(0.0, 0.0, "no progress", done=True, status="failed",
                            why=f"no progress for {PROGRESS_S:.0f} s ({dg:.2f} m from the goal)", left=dg)
        return None

    def _cmd_ok(self, v: float, w: float) -> bool:
        """A reverse only along the trail (backing.py's rule: the rear LiDAR misses a 10 cm box inside ~0.9 m behind;
        the bench's low-box contacts at the rear corners came from the planner's reverses), nearly straight; a turn as
        the seen-floor rule allows (_turn_ok)."""
        if v < -0.005:
            from roplay.runtime.navigation.backing import REV_MAX

            if abs(w) > REV_W or v < -REV_MAX:
                return False
            p = self.d.poses.pose()
            need = abs(v) * OW.stop_time(v, 0.0) + 0.02
            if p is None or self.trail.room(self.d.clock(), p) < need:
                return False
        return self._turn_ok(v, w)

    def _turn_ok(self, v: float, w: float) -> bool:
        """The driver's seen-floor turn rule (seen_sweep, nav-lowbox) asked before the planner commits to a command:
        a turn the loop would hold (w = 0 every tick while the planner asked for it again: proc 20006, 18 s turning on
        the spot without turning) is not chosen. A slower part of the turn the rule lets through counts as allowed."""
        ss = getattr(self.d, "seen_sweep", None)
        if ss is None:
            return True
        from roplay.runtime.navigation.seen_sweep import W_MIN, W_TRY

        if abs(w) < W_MIN:
            return True
        p = self.d._follow_pose()
        if p is None:
            return True
        now = self.d.clock()
        return any(ss.check(now, p, v, w * f, count=False).ok for f in (1.0,) + tuple(W_TRY) if abs(w * f) >= W_MIN)

    def _pre_done(self, f: Optional[P.Field], pose: Pose) -> bool:
        """The pre stage ends near it (PRE_TOL, its heading within PRE_YAW) or when it can't be stood at (the field's
        root PRE_TOL off it: a wall, a box there) -- the goal next."""
        if f is None:
            return False
        if f.root_off > PRE_TOL and math.dist(f.goal, self.goal[:2]) < 1e-6:
            self._note("own: no room for the straight run-in: to the lead-in from here")
            return True
        return math.dist(pose[:2], self.goal[:2]) <= PRE_TOL and abs(wrap(pose[2] - self.goal[2])) <= PRE_YAW

    def _glance(self, v: float, w: float) -> None:
        """The planner's best command was a turn over floor nobody saw: the driver's own rule asked with it (its gaze
        glances at the cells the turn would sweep, when a head pose can see them -- the loop never sees that turn, the
        planner took another), its partial-turn note cleared (the loop asks again with what is sent)."""
        try:
            self.d._sweep_hold(v, w, 0)
        finally:
            self.d._sweep_w_now(0.0)

    def _memory(self, pose: Pose) -> np.ndarray:
        """The planner's own occupied cells (both bands, the sticky ones) within MEM_R, base frame xy."""
        f = self.field
        if f is None:
            return np.zeros((0, 2))
        g = f.grid
        occ = g.low | g.high
        i0, j0 = g.cell(np.array(pose[:2]))
        r = int(math.ceil(OW.MEM_R / g.res))
        a0, a1, b0, b1 = max(0, i0 - r), min(occ.shape[0], i0 + r + 1), max(0, j0 - r), min(occ.shape[1], j0 + r + 1)
        ii, jj = np.nonzero(occ[a0:a1, b0:b1])
        if not len(ii):
            return np.zeros((0, 2))
        wx, wy = g.x0 + (ii + a0 + 0.5) * g.res - pose[0], g.y0 + (jj + b0 + 0.5) * g.res - pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.c_[c * wx + s * wy, -s * wx + c * wy]

    def _swept(self, t: float, pose: Pose, v: float, w: float):
        """own_watch.limit on the raw points; a hold marks the nearest points for the planner."""
        import time

        g = self.d.guard
        if g is None:
            return v, w, None
        t0 = time.perf_counter()
        pts = OW.points(g, self.map3d.self_mask)
        hits: list = []
        v2, w2, why = OW.limit(pts, v, w, hits, self._memory(pose) if MEM_CHECK else None)
        self.check_ms.append((time.perf_counter() - t0) * 1e3)
        if why is not None:
            self.swept_n += 1
            self._note(f"own: swept check: {why}")
            if self.swept_n % 5 == 1 and hits:  # (every 0.5 s held: the planner learns what held it -- the points
                #                                   the command's sweep met, nothing else)
                from roplay.runtime.navigation.costmap import MARK_S

                p = np.asarray(hits[0], float)[:, :2]
                p = p[np.linspace(0, len(p) - 1, min(len(p), SWEPT_MARK_N)).astype(int)]
                for xy in L.to_world(np.c_[p, np.zeros(len(p))], pose)[:, :2]:
                    self.cm.mark((float(xy[0]), float(xy[1])), MARK_R_HELD, t + MARK_S)
                self.t_plan = -math.inf
        return v2, w2, why

    # --- one tick --------------------------------------------------------------------------------------------------
    def __call__(self, t: float, pose: Pose, watch):
        import time

        t0 = time.perf_counter()
        try:
            return self._tick(t, pose, watch)
        finally:
            self.step_ms.append((time.perf_counter() - t0) * 1e3)

    def _sense_and_plan(self, t: float, pose: Pose, watch) -> Optional[P.Field]:
        """The tick's map and field: the sensors into the 3-D map, the driven cells and the trail, what held our watch
        marked, the field every REPLAN_S (at once after a hold, or when the run-in stage ends)."""
        self._feed(t, pose)
        self.map3d.mark_driven(self.d.clock(), pose)
        if self.d.v_now > 1e-3:  # (only floor driven forward is evidence: backing.py)
            self.trail.add(self.d.clock(), pose)
        if watch.stop and self._mark_held(t, pose, watch):
            self.t_plan = -math.inf  # (re-plan round what held it now)
        if self.field is None or t - self.t_plan >= REPLAN_S:
            self.field, self.t_plan = self._plan(t, pose), t
        if self.stage == "pre" and self._pre_done(self.field, pose):
            self.goal, self.stage = self.final, "goal"
            self.route, self.route_goal, self.ctl.nominal = None, None, None
            self.field, self.t_plan = self._plan(t, pose), t
        return self.field

    def _tick(self, t: float, pose: Pose, watch):
        from roplay.runtime.navigation.replan import DriveCmd

        f = self._sense_and_plan(t, pose, watch)
        dg = math.dist(pose[:2], self.goal[:2])
        here = None if f is None else f.at(np.array(pose[:2]), f.D, np.inf)
        if f is None or not np.isfinite(here):
            return self._stuck(t, dg, "no way to the place on the map")
        real_goal = math.dist(f.goal, self.goal[:2]) < 1e-6
        if (end := self._progress(t, f, pose, dg)) is not None:
            return end
        # held by our watch: only turns and reverses are asked for (the loop zeroes a forward twist and, with no turn
        # asked, the turn too: the MPPI wanting on forever would deadlock against the watch)
        v_cap = 0.0 if watch.stop else self.d.lim.vx
        v, w, why = self.ctl.step(f, pose, self.d.v_now, self.w_cmd, v_cap, self.goal[2] if real_goal else None,
                                  veto=self._cmd_ok)
        if self.ctl.refused is not None and t - self.refused_t >= GLANCE_EVERY_S:
            self.refused_t = t
            self._glance(*self.ctl.refused)
        if (end := self._ends(t, f, dg, why, real_goal, watch)) is not None:
            return end
        v = self._narrow(f, pose, v)
        v, w, held = self._swept(t, pose, v, w)
        if held is not None:
            why = f"{why}, {held}"
        self.w_cmd = w
        if self.hooks is not None:
            self.hooks.set(v, w)
        turn = w * 1.0 if abs(v) < 1e-3 or watch.stop else 0.0  # (on the spot: the driver's turn guard looks at it)
        return DriveCmd(v, w, why, turn=turn, left=dg)

    def _ends(self, t: float, f: P.Field, dg: float, why: str, real_goal: bool, watch):
        """The leg's ends after the controller's step: there, the lead-in's turn refused there, no free move, held by
        our watch for HELD_S; None: drive on."""
        from roplay.runtime.navigation.replan import DriveCmd

        if self.stage == "pre" and why in ("at goal", P.TURN_REFUSED):
            if why == P.TURN_REFUSED and dg <= PRE_TOL:  # (at the run-in's start, its turn refused: on to the goal)
                self.goal, self.stage, self.field = self.final, "goal", None
            return None
        if why == "at goal" and real_goal:
            if f.root_off > NEAR_DONE:  # (the goal not standable: the field's root is the nearest it gets)
                return DriveCmd(0.0, 0.0, "short", done=True, status="blocked",
                                why=f"no way nearer than {f.root_off:.2f} m to the place", left=dg)
            return DriveCmd(0.0, 0.0, "arrived", done=True, status="done", why="at the place", left=dg)
        if why == P.TURN_REFUSED and real_goal and dg <= P.GOAL_TOL + f.root_off + 0.02:
            # (at the lead-in, its heading's turn over floor nobody saw: the final approach turns as it can -- the
            # lead-in is LEAD_BACK from the place, its heading a wish)
            self.refused_n += 1
            if self.refused_n * 0.1 >= TURN_REFUSED_S:
                return DriveCmd(0.0, 0.0, "arrived", done=True, status="done", why="at the lead-in (turn refused)",
                                left=dg)
        else:
            self.refused_n = 0
        if why == "stuck":
            return self._stuck(t, dg, "no free move (our planner)")
        self.stuck_since = None
        if not watch.stop:
            self.held_since = None
            return None
        self.held_since = self.held_since if self.held_since is not None else t
        if t - self.held_since >= HELD_S:
            return DriveCmd(0.0, 0.0, "held", done=True, status="blocked",
                            why=f"held by our watch {HELD_S:.0f} s ({watch.distance} m ahead)", left=dg)
        return None

    def _narrow(self, f: P.Field, pose: Pose, v: float) -> float:
        """In a passage (the footprint within NARROW_CLEAR of something, a door): the squeeze's watch -- side margin
        smooth.SQUEEZE_SIDE, the tight stop band -- and its crawl (SQUEEZE_V), as nav-doorway argued them safe; the
        default watch everywhere else. The 5 cm side margin alone holds a 0.80 m door at the jamb (the first door run)."""
        from roplay.runtime.navigation import smooth
        from roplay.runtime.navigation import watch as wmod

        g = self.d.guard
        if g is None:
            return v
        narrow = self.ctl.clear_here(f, pose) < NARROW_CLEAR
        w = g.watch
        if narrow != self.narrow:
            self.narrow = narrow
            w.side_margin = smooth.SQUEEZE_SIDE if narrow else wmod.SIDE_MARGIN  # (the stop band: own_watch.Hooks)
            self._note(f"own: {'narrow passage: the squeeze watch, crawling' if narrow else 'out of the passage'}")
        return min(v, smooth.SQUEEZE_V) if narrow else v

    def restore(self) -> None:
        """The default watch back (the leg ended)."""
        from roplay.runtime.navigation import watch as wmod

        if self.narrow and self.d.guard is not None:
            self.d.guard.watch.side_margin = wmod.SIDE_MARGIN
        self.narrow = False
        if self.hooks is not None:
            self.hooks.restore()

    def _mark_held(self, t: float, pose: Pose, watch) -> bool:
        """Our watch held the base on something: put what held it (its points, base frame) into the costmap as marks
        for MARK_S, so the field goes round it -- the watch and the planner see the world the same way (a low thing
        only the floor watch's memory holds, a thing in the watch's strip the map hasn't confirmed). True: marked."""
        from roplay.runtime.navigation.costmap import MARK_S

        pts = getattr(watch, "points", None)
        if pts is None or not len(pts):
            return False
        pts = np.asarray(pts, float).reshape(-1, 2)
        key = tuple(np.round(pts.mean(0), 1))
        if key == getattr(self, "_last_mark", None):
            return False
        self._last_mark = key
        w = L.to_world(np.c_[pts, np.zeros(len(pts))], pose)[:, :2]
        for xy in w[:: max(1, len(w) // 12)]:
            self.cm.mark((float(xy[0]), float(xy[1])), MARK_R_HELD, t + MARK_S)
        self._note(f"own: held by our watch {watch.distance} m ahead: marked for the planner")
        return True

    def _stuck(self, t: float, dg: float, why: str):
        from roplay.runtime.navigation.replan import DriveCmd

        self.stuck_since = self.stuck_since if self.stuck_since is not None else t
        self._note(f"own: {why}")
        self.w_cmd = 0.0
        if t - self.stuck_since >= STUCK_S:
            return DriveCmd(0.0, 0.0, "stuck", done=True, status="blocked", why=why, left=dg)
        return DriveCmd(0.0, 0.0, "stuck", left=dg)


def own_leg(d: "RealNavDriver", goal: Pose, cancel: threading.Event, pre: Optional[Pose] = None) -> NavResult:
    """Our planned drive to `goal` (map frame) under every rule go_around has (preflight, a localised map pose, the
    dead-man and one-mover lock, the vendor's velocity mode by _vel_mode, the loop's watches)."""
    from roplay.runtime.navigation.real_nav_settings import NOT_LOCALISED, START_S

    d.events = []
    if why := d.preflight(nav=False):
        d._note(f"refused: {why}")
        return NavResult("refused", why, d.poses.pose())
    if why := d.poses.why_not_localised():
        return NavResult("refused", f"{NOT_LOCALISED} ({why})", None)
    took, why = d._own()
    if why:
        return NavResult("stopped", why, d.poses.pose())
    d.poses.begin_drive()
    r = None
    step = None
    try:
        try:
            d.v.chassis_control(d._vel_mode())
        except Exception as e:  # noqa: BLE001
            d._note(f"velocity mode refused ({e})")
            return NavResult("refused", f"no velocity mode: {e}", d.poses.pose())
        d.mode = "smart"
        p = d.poses.pose()
        cm = d._costmap(p[:2], map_frame=True)
        _static(d, cm)
        if pre is not None and math.dist(p[:2], goal[:2]) < PRE_MIN:
            pre = None
        step = OwnStep(d, cm, goal, pre)
        r = d._replan_loop(cm, step, cancel, d.poses.pose, "going (own planner)", START_S + LEG_MAX_S)
        if r.status == "done":
            q = d.poses.pose()
            r.off = _off(q, goal) if q is not None else None
        pm, mm, cms = step.plan_ms, step.map_ms, step.check_ms
        r.events = list(d.events) + r.events + step.events[-10:] + [
            f"own: plans {len(pm)}, plan ms p50 {np.percentile(pm, 50):.0f}" if pm else "own: no plan",
            f"own: map ms p50 {np.percentile(mm, 50):.1f} p95 {np.percentile(mm, 95):.1f}" if mm else "own: no map",
            f"own: check ms p50 {np.percentile(cms, 50):.1f}" if cms else "own: no check",
            _tick_line(step.step_ms)]
        d._note(f"own leg {r.status}: {r.why}")
        return r
    finally:
        if step is not None:
            step.restore()
        speeds = d.poses.end_drive()
        if r is not None:
            r.speeds = speeds
        d.mode = None
        d.v_now = 0.0
        if took:
            d.gate.release_motion()


def _tick_line(ms: List[float]) -> str:
    """The tick's wall ms (p50 / p95 / max) and its share of the TWIST_DT budget."""
    if not ms:
        return "own: no tick"
    a = np.asarray(ms)
    return (f"own: tick ms p50 {np.percentile(a, 50):.1f} p95 {np.percentile(a, 95):.1f} max {a.max():.0f} "
            f"({np.mean(a) / 100.0:.2f} core at 10 Hz)")


def _static(d: "RealNavDriver", cm) -> None:
    """The vendor map as the costmap's static layer (own_static): the driver's `own_static` source (the bench sets it:
    the fake vendor's map), else the robot's map files ($ROPLAY_NAV_OWN_MAP); none: the live layers alone."""
    from roplay.runtime.navigation import own_static

    src = getattr(d, "own_static", None) or own_static.robot_source()
    if src is None or cm.static is not None:
        return
    try:
        cm.static = src()
    except (OSError, ValueError, KeyError) as e:
        d._note(f"own: no static layer ({e})")


def lead_in(goal: Pose, back: Optional[float] = None) -> Pose:
    """The pose LEAD_BACK straight back from the place along its heading, facing it: our leg ends there square, and the
    final approach drives straight in (a turn on the spot at the place itself, 0.46 m from a face, sweeps the corners
    0.52 m out: into the furniture -- the first bench runs timed out there)."""
    b = LEAD_BACK if back is None else back
    return (goal[0] - b * math.cos(goal[2]), goal[1] - b * math.sin(goal[2]), goal[2])


def go_to(d: "RealNavDriver", goal: Pose, cancel: threading.Event, place=None) -> NavResult:
    """go_to under ROPLAY_NAV_OWN=1 (module doc)."""
    t0 = d.clock()
    events: List[str] = []
    dep = d._depart(cancel)
    if dep is not None:
        events += dep.events
        if dep.status != "done":
            dep.why = f"couldn't back out of the stand spot first: {dep.why}"
            return d._arrive_end(dep, events, t0)
    goal = tuple(goal)  # type: ignore[assignment]
    lead = lead_in(goal)
    r = own_leg(d, lead, cancel, pre=lead_in(goal, LEAD_BACK + PRE_BACK))
    events += r.events
    q = d.poses.pose()
    if _near_enough(r, q, goal, lead) and not cancel.is_set() and not d._gate_closed():
        d._note(f"own: held {math.dist(q[:2], goal[:2]):.2f} m from the place: the final approach from here")
        events.append(d.events[-1])
        r = NavResult("done", "near enough for the final approach", q, events=[])
    if r.status != "done":
        return d._arrive_end(r, events, t0)
    return _finish(d, goal, cancel, place, r, events, t0)


def _near_enough(r: NavResult, q: Optional[Pose], goal: Pose, lead: Pose) -> bool:
    """A leg that ended short goes on with the final approach: held (blocked) within NEAR_DONE of the place (the
    original rule), or failed (no progress, late) at the lead-in -- within HANDOFF_R of it, square within HANDOFF_YAW
    (sim2-ownnav2: handing over from up to 1 m and 10+ deg off let the approach's unguarded heading trims put a front
    corner into the furniture in 11 of 97 bench gotos)."""
    if q is None or r.fatal:
        return False
    if r.status == "blocked":
        return math.dist(q[:2], goal[:2]) <= NEAR_DONE
    return r.status == "failed" and math.dist(q[:2], lead[:2]) <= HANDOFF_R and abs(wrap(q[2] - lead[2])) <= HANDOFF_YAW


def _finish(d: "RealNavDriver", goal: Pose, cancel: threading.Event, place, r: NavResult, events: List[str],
            t0: float) -> NavResult:
    """At the place by our leg: aim at the face, the final approach, the dock, judged as arrive_at judges."""
    from roplay.runtime.navigation import arrive as ar

    q = d.poses.pose()
    aimed = False
    got = d._aim(goal, place)  # (arrive_at's: the face measured from here, the goal put on it)
    if got is not None:
        goal, aimed = got[0], True
    if d.events and d.events[-1].startswith("aim:"):
        events.append(d.events[-1])
    if q is not None and (math.dist(q[:2], goal[:2]) > ar.ARRIVE_FINE_POS or abs(wrap(q[2] - goal[2])) >
                          ar.ARRIVE_FINE_YAW):
        a = d.approach(goal, cancel)
        events += a.events
        if a.status != "done":
            a.why = f"at the place, but the final approach {a.status}: {a.why}"
            return d._arrive_end(a, events, t0)
        r = a
    docked = None
    if place is not None and getattr(place, "anchor", None) and d.guard is not None and not aimed:
        ok, why = d._dock_at(place, cancel)
        events.append(f"dock: {why}")
        docked = why if ok else None
    p = d.poses.pose()
    res = NavResult("failed", "", p, None, 0.0, r.max_speed, events=[], speeds=r.speeds)
    if p is None:
        res.why = "arrived, but no map pose to check it against"
        return d._arrive_end(res, events, t0)
    res.off = _off(p, goal)
    if docked is not None:
        res.status, res.why = "done", f"{docked}; {res.off[0] * 100:.1f} cm from the place on the map"
        return d._arrive_end(res, events, t0)
    ok = res.off[0] <= ar.ARRIVE_FINE_POS and res.off[1] <= ar.ARRIVE_FINE_YAW
    res.status = "done" if ok else "failed"
    res.why = (f"arrived {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off" if ok else
               f"stopped {res.off[0] * 100:.1f} cm / {math.degrees(res.off[1]):.1f} deg off the place")
    return d._arrive_end(res, events, t0)


__all__ = ["OWN_ENV", "OwnStep", "go_to", "own_leg", "own_on"]
