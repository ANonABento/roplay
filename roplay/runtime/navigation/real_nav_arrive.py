"""RealNavDriver's arrival at a place (split out of real_nav.py; see its module doc for the rules)."""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation import goto2, goto3, smooth, vendor_pad
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.g2.g2base import compose as compose_pose
from roplay.runtime.navigation.vendor_nav import SMART_MODE
from roplay.runtime.navigation.real_nav_settings import (AIM_BAND, AIM_END_IN, AIM_EXPECT_TOL, AIM_HALF_MAX,
                                                         AIM_MAX_SHIFT, AIM_MAX_TURN, AIM_SWEEPS, APPROACH_K_YAW,
                                                         FOOTPRINT_FRONT, HALT_END, HALT_HOLD, NOT_LOCALISED,
                                                         STANDOFF_BAND, STANDOFF_RANGE, START_S, TURN_GUARD_MIN,
                                                         TWIST_DT, WATCH_HOLD_S)
from roplay.runtime.navigation.real_nav_result import NavResult, _off
from roplay.runtime.navigation.real_nav_pose import TwistLink
from roplay.runtime.g2.swallowed import swallowed

if TYPE_CHECKING:
    from roplay.runtime.navigation.real_nav import RealNavDriver


class ArriveMixin:
    """RealNavDriver's part (a mixin: its state is set in RealNavDriver.__init__).
    arrive_at: the go-to legs (goto3), the stand-off, the aim, the final approach, the dock."""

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
            except Exception as swx:  # noqa: BLE001 -- no floor frame: the LiDAR's alone
                swallowed("nav arrive: floor obstacles", swx, logger="roplay.nav")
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
