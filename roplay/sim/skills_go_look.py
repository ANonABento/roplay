"""The twin skills' go_to and look: getting a held item ready to drive (the carry), the drive, and what's on a
table (perceive: the twin's truth).

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.robot.interface import Interrupted, PathBlocked
from roplay.storage.schemas import PerceivedObject, Receipt
from roplay.sim.skills_common import (
    CARRY_DIP, CARRY_MIN_Z, CARRY_SPEED, CARRY_SPOTS, CARRY_TILT, CARRY_TURNS, CARRY_XY, RIDE_LEAN_MIN, RIDE_SLACK,
    RIDE_STEPS, SHAPES, SQUARE_TOL, _ease,
)


class GoLookSkills:
    """SimSkills' go_to / look and the carry before a drive (a mixin: state and helpers are SimSkills')."""
    # --- go_to / look ---------------------------------------------------------------
    def _carry(self, place: Optional[str] = None) -> float:
        """Get the held item ready to drive, without moving the base yet: straighten the torso
        with both hands kept still in the room, raise the holding hand straight up until the
        item clears anything on the table, then bring it in close (same rotation it gripped
        with) so hand + item stay inside the footprint. Returns the worst TCP error."""
        from roplay.motion.cartesian import move_tcp
        from roplay.motion.grab import lean_holding_hands

        r, h = self.r, self.held
        upright = r._upright_torso()
        if not self._straighten_riding(upright):
            t_l = r.now()
            lean_holding_hands(r, self.gp.iks, upright, sync_qpos=r.d.qpos)
            r._record("straightened", how="hands_still", move_s=round(r.now() - t_l, 2))
        ik = self.gp.iks[h.arm]
        ik.sync(r.d.qpos)
        ik.set_joints(dict(zip(ik.joints, r.commanded_positions(ik.joints), strict=True)))
        p_now = ik.fk(frame="world")[0]
        q = np.asarray(self._tcp_now(h.arm)[1])  # keep the hand's rotation as it is
        up = np.array([p_now[0], p_now[1], max(p_now[2], CARRY_MIN_Z)])
        goal = None
        if place in r.venue.stations:
            st = r.venue.stations[place]
            goal = (st.stand.x, st.stand.y)
        found = self._carry_path(ik, h.arm, p_now, q, up[2], (h.item,), goal_xy=goal)
        if found is not None:
            from roplay.motion.cartesian import servo_path

            path, dist, ang = found
            servo_path(r, ik, path, dist, ang, speed=CARRY_SPEED, classes="reach")  # (the item in hand, in the clear)
            return 0.0
        # no rehearsed way in: the old two straight lines, rotation held (reports how far off it ended)
        e1 = move_tcp(r, ik, up, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,))  # (the lift-off: approach)
        x, y, yaw = r.base_pose()
        side = 1.0 if h.arm.startswith("l") else -1.0
        bx, by = CARRY_XY[0], side * CARRY_XY[1]
        c, s_ = math.cos(yaw), math.sin(yaw)
        target = np.array([x + c * bx - s_ * by, y + s_ * bx + c * by, up[2]])
        e2 = move_tcp(r, ik, target, q, frame="world", sync_qpos=r.d.qpos, ignore=(h.item,), classes="transit")
        return max(e1, e2)

    def _straighten_riding(self, upright: Dict[str, float]) -> bool:
        """Straighten a leaned torso with the arms riding along (their joints held: the hands come back and up with
        the chest, as a person straightens up holding something), when that sweep keeps every arm part clear: never
        closer to anything than it starts (less RIDE_SLACK) nor nearer than ARM_GAP where it starts further. True if
        it did (or there was no lean); False: nothing moved (the caller straightens with the hands kept still).

        Why not hands still first: a pick that needed a lean (a stance planned short of the base's obstacle stop,
        12-16) ends with the arm reaching far; straightening under a hand held still in the room stretches that arm
        to its joint limits (demo-2 soda: joint 3 at its limit, the elbow straight, the hand 0.70 m out), from where
        no carry path brings it in -- and a free hand the lean had brought down onto the table stays on it, so the
        trip finds no room to fold it."""
        from roplay.runtime.navigation.posture import joint_path_gap
        from roplay.runtime.navigation.trip import ARM_GAP

        r = self.r
        names = [j for j in upright if j in self.P.joints]
        now = dict(zip(names, r.commanded_positions(names), strict=True))
        if max((abs(upright[j] - now[j]) for j in names), default=0.0) <= RIDE_LEAN_MIN:
            return True
        if not hasattr(r, "planning_state"):
            return False
        import time as _time

        t_chk = _time.perf_counter()
        m, qpos = r.planning_state(r.base_pose())
        held = (self.held.item,) if self.held else ()
        g0 = joint_path_gap(m, qpos, now, now, steps=1, skip=held)[0]
        need = min(ARM_GAP, g0) - RIDE_SLACK
        for f in np.linspace(0.0, 1.0, RIDE_STEPS + 1)[1:]:
            q = {j: now[j] + f * (upright[j] - now[j]) for j in names}
            if joint_path_gap(m, qpos, q, q, steps=1, skip=held)[0] < need:
                r._record("straighten", how="hands_still", check_ms=round((_time.perf_counter() - t_chk) * 1e3, 1))
                return False
        check_ms = round((_time.perf_counter() - t_chk) * 1e3, 1)
        if hasattr(r, "end_servo"):
            r.end_servo()
        from roplay.motion.grab import LEAN_VEL
        from roplay.robot.speed_cap import current_cap

        t0 = r.now()
        r.move_joints(names, [upright[j] for j in names], min(LEAN_VEL, current_cap(r)))
        r._record("straighten", how="riding", from_gap=round(g0, 4), check_ms=check_ms, move_s=round(r.now() - t0, 2))
        return True

    def _carry_path(self, ik, arm: str, p_now: np.ndarray, q_now: np.ndarray, z_up: float, ignore=(),
                    spots=None, inside: bool = True, goal_xy=None):
        """A rehearsed way to bring the held item in for driving: one smooth move that rises first
        and then swings in (the item stays upright: the hand may only turn about the vertical, which
        a far pick often needs -- the grasp's rotation held fixed is out of reach near the body).
        Candidates: a few carry spots inside the footprint x wrist turns, nearest-to-as-is first; the
        first whose whole path solves and whose arm ends inside the base (as navigation measures
        it) wins. Returns (joint path, TCP distance, turn) or None. Nothing moves.
        `spots`: other (base x, y on the arm's side, extra height) to try instead of CARRY_SPOTS;
        `inside` False: the arm needn't end inside the footprint (not for driving)."""
        import mink

        from roplay.motion.cartesian import rehearse_poses
        from roplay.runtime.navigation.posture import arm_points_base, footprint_radius
        from roplay.runtime.navigation.trip import ITEM_HEADROOM, OVERHANG_OK, furniture_top

        r = self.r
        x, y, yaw = r.base_pose()
        c, s_ = math.cos(yaw), math.sin(yaw)
        side = 1.0 if arm.startswith("l") else -1.0
        start = ik.arm_q()
        R0 = mink.SO3(q_now)
        # (navigation's measure of the arm, on the planning copy: only needed when it must end inside the
        # footprint -- a robot that doesn't drive has no planning copy of its base)
        m, qpos = r.planning_state((x, y, yaw)) if inside else (None, None)
        base_z = float(r.d.body(self.P.base_frame).xpos[2])
        # what the trip will count: parts below the furniture near the way to where it's going (+ what stands on it)
        top = furniture_top(r.venue, (x, y), goal_xy or (x, y)) + ITEM_HEADROOM - base_z
        limit = footprint_radius(self.P) + OVERHANG_OK if inside else float("inf")

        def reach(q) -> float:  # how far this arm's low parts stick out (the trip folds the other one)
            if m is None:
                return 0.0
            pts = arm_points_base(m, self.P, qpos, q, arms=[arm])
            pts = pts[pts[:, 2] < top]
            return float(np.hypot(pts[:, 0], pts[:, 1]).max()) if len(pts) else 0.0

        for bx, by, dz in (spots or CARRY_SPOTS):
            for turn in CARRY_TURNS:
                goal = np.array([x + c * bx - s_ * side * by, y + s_ * bx + c * side * by, z_up + dz])
                Rz = mink.SO3.from_rpy_radians(0.0, 0.0, side * turn)
                end = ik.solve(goal, (Rz @ R0).wxyz, frame="world", seed=start, ignore=tuple(ignore))
                ik.set_joints(start)
                if not end.ok or reach(end.q) > limit:
                    continue  # the spot itself doesn't work: don't rehearse the way there
                delta = (R0.inverse() @ (Rz @ R0)).log()
                dist = float(np.linalg.norm(goal[:2] - p_now[:2])) + float(goal[2] - p_now[2])
                n = max(2, math.ceil(max(dist / 0.01, abs(turn) / 0.05)))
                poses = []
                for k in range(n + 1):
                    sk = k / n
                    zu = _ease(min(1.0, sk / 0.6))  # rise over the first 60 %
                    xy = _ease(max(0.0, (sk - 0.3) / 0.7))  # swing in from 30 %: a rounded corner
                    p = np.array([p_now[0] + xy * (goal[0] - p_now[0]), p_now[1] + xy * (goal[1] - p_now[1]),
                                  p_now[2] + zu * (goal[2] - p_now[2])])
                    poses.append((p, (R0 @ mink.SO3.exp(xy * delta)).wxyz))
                path = rehearse_poses(ik, start, poses, ignore=tuple(ignore))
                ik.set_joints(start)
                if path is None:
                    continue
                if reach(path[-1]) > limit:
                    continue
                return path, dist, abs(turn)
        if not inside:
            return None
        # no line in: straight up to the carry height first (rehearsed), then a fresh arm shape at a carry
        # spot (the IK from the drive's carry pose, elbow low) and a planned joint path there that keeps the
        # item upright (within CARRY_TILT), no lower than the carry height (CARRY_DIP), and the arm clear --
        # a hand that ended a pick on an awkward shape still comes in. (The plan's clearance is the arm's
        # alone: from a hand still by the table -- a pick stopped at the lift -- a joint path swept the held
        # item over the table; 12-06, the burger box pulled out of the fingers.)
        from roplay.motion.jointplan import plan_joint_path
        from roplay.runtime.navigation.posture import carry_pose

        seed = {j: v for j, v in carry_pose(self.P).q.items() if j in ik.joints}
        up_in_hand = R0.as_matrix().T @ np.array([0.0, 0.0, 1.0])
        rise_h = max(0.0, float(z_up - p_now[2]))
        n_up = max(2, math.ceil(rise_h / 0.01))
        rise = rehearse_poses(ik, start, [(np.array([p_now[0], p_now[1], p_now[2] + rise_h * k / n_up]), q_now)
                                          for k in range(n_up + 1)], ignore=tuple(ignore))
        ik.set_joints(start)
        if rise is None:
            return None
        top_q = rise[-1]
        z_floor = float(z_up) - CARRY_DIP

        def upright(q) -> bool:
            ik.set_joints({j: q[j] for j in ik.joints})
            pq, wq = ik.fk(frame="world")
            Rq = mink.SO3(np.asarray(wq)).as_matrix()
            return float((Rq @ up_in_hand)[2]) >= math.cos(CARRY_TILT) and float(pq[2]) >= z_floor

        # the end poses: from the arm as it is at the top of the rise first (it keeps its shape), else from the
        # drive's carry pose; then the one nearest the arm's shape now is planned first (ik.shape_change: a
        # flipped shoulder swung joint 1 ~2.7 rad on the way in, twin 12-06 -- not how a person carries a tray)
        from roplay.motion.ik import shape_change

        ends = []
        for bx, by, dz in (spots or CARRY_SPOTS):
            for turn in CARRY_TURNS:
                goal = np.array([x + c * bx - s_ * side * by, y + s_ * bx + c * side * by, z_up + dz])
                Rz = mink.SO3.from_rpy_radians(0.0, 0.0, side * turn)
                for sd in (top_q, seed):
                    if not sd:
                        continue
                    end = ik.solve(goal, (Rz @ R0).wxyz, frame="world", seed=sd, ignore=tuple(ignore))
                    ik.set_joints(start)
                    if end.ok and reach(end.q) <= limit:
                        ends.append((shape_change(ik.joints, top_q, end.q), len(ends), goal, turn, end.q))
                        break
        for _, _, goal, turn, q_end in sorted(ends, key=lambda e: e[:2]):
            path = plan_joint_path({arm: ik}, top_q, q_end, sync_qpos=r.d.qpos, profile=self.P, valid=upright)
            ik.set_joints(start)
            if path is not None:
                self.r._record("carry_plan", how="planned", shape_change=round(shape_change(ik.joints, top_q, q_end), 3),
                               j1_swing=round(abs(q_end[ik.joints[0]] - top_q[ik.joints[0]]), 3))
                return rise + path[1:], rise_h + float(np.linalg.norm(goal - p_now)), abs(turn)
        return None

    def _square_up(self) -> None:
        """Turn the base back to the station's heading (a pick's stance may have turned it), so
        backing away from the table goes straight out and doesn't sweep the furniture beside it."""
        if self.at is None or self.r.venue.stations[self.at].table is None:
            return
        d = (self.r.venue.stations[self.at].stand.yaw - self.r.base_pose()[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > SQUARE_TOL:
            self.r.shift_base(0.0, 0.0, d)

    def go_to(self, place: str) -> Receipt:
        t0 = self.r.now()
        data = {}
        try:
            if self.held:
                data["carry_err_m"] = round(self._carry(place), 4)
            self._square_up()
            self._doing(f"go_to:{place}")
            self.r.go_to_station(place, keep=self.held.arm if self.held else None)
        except PathBlocked as e:
            self.at = None
            return self._rc("go_to", "stopped", f"Stopped on the way to {place}: {e}", t0, stage="drive", data=data)
        except Interrupted as e:
            self.at = None
            return self._stopped("go_to", e, t0, f"on the way to {place}", data)
        self.activity = ""
        self.at = place
        dock = self.r.entries("dock")[-1].data if self.r.entries("dock") and self.r.venue.stations[place].table else {}
        note = "" if dock.get("ok", True) else " (couldn't see the table edge, parked by navigation)"
        data["dock"] = dock
        return self._rc("go_to", "done", f"Docked at {place}{note}.", t0, data=data)

    def _yaw(self, body: str) -> float:
        R = self.r.d.body(body).xmat.reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def perceive(self, place: str) -> List[PerceivedObject]:
        """The twin's truth for what's on `place`'s table (not what's in the hand)."""
        from roplay.sim.scene import item_extents

        out = []
        st = self.r.venue.stations[place]
        table = self.r.venue.tables[st.table] if st.table else None
        for it in self.r.scene.items:
            if self.held and it.name == self.held.item:
                continue
            if not self._on_table(it.name, table):  # where it is now, not where it started
                continue
            if not (it.graspable or it.kind == "tray"):
                continue
            p = self.r.d.body(it.name).xpos.copy()
            if it.shape == "tray":  # body origin is the base plate's centre; report the box's centre
                p[2] += -it.dims[2] / 2 + item_extents(it)[2] / 2
            out.append(PerceivedObject(object_id=it.name, label=it.kind.replace("_", " "), station=place,
                                       pose=(float(p[0]), float(p[1]), float(p[2]), self._yaw(it.name)),
                                       extents=tuple(item_extents(it)), shape=SHAPES.get(it.shape, "unknown"),
                                       roundness=tuple(it.roundness) if it.shape == "superquadric" else None,
                                       stamp=self.r.now(), source="sim_truth"))
        return out

    def _on_table(self, body: str, table) -> bool:
        """Is the body resting on this table (inside its top, a little above it)?"""
        if table is None:
            return False
        p = self.r.d.body(body).xpos
        if getattr(table, "levels", None) and hasattr(table, "holds"):  # a shelf: any of its decks
            return bool(table.holds(p))
        c, s_ = math.cos(table.pose.yaw), math.sin(table.pose.yaw)
        dx, dy = p[0] - table.pose.x, p[1] - table.pose.y
        u, v = c * dx + s_ * dy, -s_ * dx + c * dy
        top = float(table.top_at(p[0], p[1])) if hasattr(table, "top_at") else table.height  # (a tilted top too)
        return abs(u) <= table.size[0] / 2 + 0.02 and abs(v) <= table.size[1] / 2 + 0.02 and \
            top - 0.01 < p[2] < top + 0.4

    def look(self, place: str) -> Tuple[Receipt, List[PerceivedObject]]:
        t0 = self.r.now()
        if self.at != place:
            return self._rc("look", "failed", f"Can't see {place} from here: go_to {place} first.", t0), []
        objs = [o for o in self.perceive(place) if o.label != "tray"]
        from roplay.orchestrator.world import named

        say = f"Seen at {place}: {', '.join(named(o.object_id, o.label) for o in objs)}." if objs else \
            f"Nothing to pick at {place}."
        return self._rc("look", "done", say, t0), objs
