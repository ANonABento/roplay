"""GrabPlanner's finger fit and lift (split out of stance.py, moved as they were): the ghost gripper, the lift
that clears the neighbours, and fit_fingers with its per-grip pieces. A mixin: stance.GrabPlanner inherits it. `_fit_at`
stays in stance.py (it reads PART_PINCH, one of the interim grasp heuristics kept there). This module never imports
stance.py."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.motion.shared import FALLBACK_OPEN_MARGIN_M, spec_max_opening
from roplay.motion.stance_common import (FIT_CHUNKS, FIT_PAR_MIN, FLOOR_MARGIN, LIFT_CLEAR, LIFT_NEAR, PICK_LIFT,
                                         PICK_LIFT_MAX, ROBOT_BODY, GripOption, Waypoint, floor_gap)


def _tilted_points(pts: np.ndarray, center_base, tilt: Optional[np.ndarray]):
    """The item's surface points and its frame for the finger fit: standing on a tilted top (tilt: its rotation,
    base_link, stance_common.item_tilt_base) the surface leans with it about its centre, frame = (centre, tilt);
    level (None): the points as they are, no frame."""
    if tilt is None:
        return pts, None
    c0 = np.asarray(center_base, float)
    return (pts - c0) @ tilt.T + c0, (c0, tilt)


class FitMixin:
    """GrabPlanner's methods for the gripper ghost, the pick's lift and the finger fit."""

    def _tip_back_max(self) -> float:
        """How far (m) a grip may back out to keep its fingertips off the item end-on (clear_options tip_back). A grip's
        grasp point is where its pads' root is to touch (the TCP: the pads reach pad_len ahead of it); backed out, the
        contact points it was built on move along the pads toward the tips, and stay on them up to pad_len - pad_tol
        (the finger calibration's)."""
        from roplay.motion.fingers import _calib_id, calibration

        cal = calibration(_calib_id(self.profile))
        return max(0.0, float(cal["pad_len_m"]) - float(cal["pad_tol_m"]))

    def ghost(self, arm: str, width: float, pads_only: bool = True):
        """The ghost gripper open `width`. pads_only: only the distal pads may touch the item (a grip
        the finger fit placed); False: the whole finger may (a grip pinching a part of something --
        a tray's rim -- or a held item's release, which the fit doesn't model)."""
        from roplay.motion.clearance import ghost_gripper

        key = (arm, round(width, 3), pads_only)
        if key not in self._ghosts:
            self._ghosts[key] = ghost_gripper(self.profile, self.chooser.m, arm, width,
                                              pad_len=None if pads_only else float("inf"))
        return self._ghosts[key]

    def lift_clear(self, d: mujoco.MjData, item: str, center_world, height: Optional[float]) -> float:
        """How far a pick lifts the item straight up before anything else: PICK_LIFT, or more, so its
        bottom clears by LIFT_CLEAR the top of whatever stands within LIFT_NEAR of it (a bin's wall, a
        tall neighbour) -- as a person lifts a thing out from beside a wall before moving it. Robot
        day 12-05: a cube 2 mm from the bin's 11.6 cm wall, lifted 12 cm, carried its bottom 5 mm over the
        rim and touched it on the way in (the rehearsal gate refused every grip)."""
        m = self.m
        if height is None or not height:
            return PICK_LIFT
        try:
            bid = m.body(item).id
        except KeyError:
            return PICK_LIFT
        mine = [g for g in range(m.ngeom) if m.geom_bodyid[g] == bid and (m.geom_contype[g] or m.geom_conaffinity[g])]
        if not mine:
            return PICK_LIFT
        bottom = float(center_world[2]) - float(height) / 2
        top = -np.inf
        ft = np.zeros(6)
        robot = ("arm_", "gripper_") + ROBOT_BODY
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b == bid or not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue
            name = m.body(b).name
            if name.startswith(robot) or name.startswith("table"):  # (the name: a mesh table's rbound top would
                continue  # count it; tops from geom_aabb (MOT-14) change rehearsed lifts -- deferred to a golden review)
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                t = float(d.geom_xpos[g][2] + np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g])
            else:
                t = float(d.geom_xpos[g][2] + m.geom_rbound[g])
            if t <= bottom + 1e-3:
                continue  # what the item stands on (the table, by geometry not by name: MOT-15) or lower
            if t <= bottom + PICK_LIFT - LIFT_CLEAR:
                continue  # lower than the usual lift clears anyway
            if min(mujoco.mj_geomDistance(m, d, gi, g, LIFT_NEAR, ft) for gi in mine) < LIFT_NEAR:
                top = max(top, t)
        return float(min(PICK_LIFT_MAX, max(PICK_LIFT, top + LIFT_CLEAR - bottom)))

    def _shoulder_base(self, d: mujoco.MjData, arm: str, base_pose) -> Optional[np.ndarray]:
        """The arm's shoulder (its first joint's body), base_link xy, in the scene `d` (kinematics done)."""
        ik = self.iks.get(arm)
        if ik is None:
            return None
        p = d.body(ik.shoulder_body).xpos
        x, y, yaw = base_pose
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * (p[0] - x) + s * (p[1] - y), -s * (p[0] - x) + c * (p[1] - y)])

    def fit_fingers(self, options: Sequence[GripOption], center_base, extents: Sequence[float],
                    yaw: Optional[float], pose_std: Optional[float] = None,
                    roundness: Optional[Sequence[float]] = None) -> Tuple[List[GripOption], List[str]]:
        """Fit each grip's fingers around the item (`fingers.fit_grip`, from the gripper model's finger
        faces): the opening the approach uses (each finger clears the item by the side margin at
        every depth it reaches into the hand: max(side_min, 2 sigma)), the grasp point moved back
        along the approach as little as needed for the pads (not the finger roots of a V-open
        gripper) to meet the item first, and the reading the fingers should stall at. Sets
        open_m / stall_m / back_m and shifts the waypoints; a grip that can't fit is dropped (why).
        center_base / yaw: the item in base_link (yaw None = round); extents: full x / y / z; roundness: an
        upright superquadric's (e1, e2) (its surface, turned by yaw), None: a box / cylinder."""
        from roplay.motion.fingers import item_points, side_clearance, width_spread

        pts = item_points(center_base, extents, yaw, roundness=roundness)
        tilt = getattr(self, "_tilt_b", None)
        pts, frame = _tilted_points(pts, center_base, tilt)  # (on a tilted top: the item's surface leans with it)
        side = side_clearance(self.profile, pose_std)
        wstd = width_spread(pose_std, "superquadric" if roundness is not None else ("cylinder" if yaw is None else "box"))
        side0 = side_clearance(self.profile, None)
        kept: List[GripOption] = []
        why: List[str] = []
        # an optional memo (a split rehearsal's step-4 planner keeps one per look: its tries fit the same item to
        # the same grips): the fit is a function of exactly these numbers, so a hit is the same answer
        memo = getattr(self, "fit_memo", None)
        item_key = (bool(self._near), self._skill_grips, np.asarray(center_base, float).tobytes(), tuple(float(e) for e in extents),
                    None if yaw is None else float(yaw), None if pose_std is None else float(pose_std),
                    None if roundness is None else tuple(float(e) for e in roundness),
                    None if tilt is None else tilt.tobytes())
        # each grip's fit: from the memo, else worked out (`_fit_one`, a pure function of the option and the
        # item: the misses may be worked out ahead in worker processes, roplay.sim.rehearse_par.ordered)
        res: List = [None] * len(options)
        keys: List = [None] * len(options)
        todo: List[int] = []
        for i, o in enumerate(options):
            Rb = o.rotation()
            if Rb is None or o.arm is None:
                res[i] = ("pinch",)  # (kept as it is)
                continue
            if memo is not None:
                keys[i] = (item_key, o.arm, o.name, o.width, Rb.tobytes(),
                           tuple((np.asarray(wp.pos, float).tobytes(), None if wp.approach is None else
                                  np.asarray(wp.approach, float).tobytes(), wp.cone_deg) for wp in o.waypoints))
                res[i] = memo.get(keys[i])
            if res[i] is None:
                todo.append(i)
        if todo:
            from roplay.sim.rehearse_par import ordered

            n = FIT_CHUNKS if len(todo) >= FIT_PAR_MIN else 1
            chunks = [todo[j::n] for j in range(n)]

            def fit_chunk(idx):
                return [self._fit_one(options[i], pts, extents, side, side0, pose_std, frame) for i in idx]

            for idx, got in zip(chunks, ordered(fit_chunk, chunks, kind="fit"), strict=True):
                for i, r in zip(idx, got, strict=True):
                    res[i] = r
                    if memo is not None:
                        memo[keys[i]] = r
        for o, r in zip(options, res, strict=True):
            if r[0] == "fail":
                why.append(r[1])
            elif r[0] == "pinch":
                kept.append(o)
            else:
                o.waypoints = [Waypoint(p.copy(), None if a is None else a.copy(), c) for p, a, c in r[1]]
                o.open_m, o.stall_m, o.back_m = r[2][:3]
                o.side_m = r[2][3] if len(r[2]) > 3 else None
                o.out_front_m = r[2][4] if len(r[2]) > 4 else 0.0  # (> 0: short of the hold line, the floor's doing)
                o.width_std = wstd
                kept.append(o)
        return kept, why

    def _fit_one(self, o: GripOption, pts, extents, side: float, side0: float, pose_std, frame=None) -> Tuple:
        """One grip's finger fit (fit_fingers), as the memo keeps it: ("pinch",) / ("fail", why) / ("fit", waypoints
        as (pos, approach, cone) arrays, (open_m, stall_m, back_m)). Changes nothing (o included). frame: (centre,
        tilt) of an item standing on a tilted top: what it stands on is its foot's plane, not a level floor."""
        from roplay.motion.fingers import centre_offset, finger_profile

        Rb = o.rotation()
        fp = finger_profile(self.m, self.profile, o.arm)
        # calibration hook (unmeasured 12-08: 0, fingers.CALIB_DEFAULTS): the closing centre sits off the TCP along
        # the finger axis -> aim the TCP so that centre, not the TCP, is on the item. Read at the opening the fit
        # chooses (MOT-22): a first guess, then once more at the fit's own open_m if that moves it (> 0.5 mm)
        widest = spec_max_opening(fp.spec)
        guess = min(widest, (o.width or min(extents[:2])) + FALLBACK_OPEN_MARGIN_M)
        off = centre_offset(self.profile, guess)
        # what the item stands on: its lowest point (on a tilted top: its foot's plane, in its own frame)
        floor = None if self._near else float(np.min(pts[:, 2] if frame is None else ((pts - frame[0]) @ frame[1])[:, 2]))
        out = self._fit_at(o, Rb, fp, pts, side, side0, pose_std, off, self._floor_back(o, Rb, off, floor, guess, frame))
        if out[0] == "fit":
            off2 = centre_offset(self.profile, out[2][0])
            b2 = self._floor_back(o, Rb, off2, floor, out[2][0], frame)
            if abs(off2 - off) > 5e-4 or b2 > out[2][2] + 1e-9:
                # (the gripper at the fit's own opening reaches lower than at the first guess: from there)
                out = self._fit_at(o, Rb, fp, pts, side, side0, pose_std, off2, b2)
        return out

    def _floor_back(self, o: GripOption, Rb, off: float, floor: Optional[float], width: float, frame=None) -> float:
        """How far (m) the grasp must back out along the approach so the open gripper's lowest point (the ghost
        gripper at `width`, turned by Rb) keeps the planner's gap (floor_gap: the ghost's and the arm IK's) from
        `floor`, the item's lowest point (what it stands on: the table, a shelf, a bin's floor). 0 when it already
        does; inf for an approach that backing out doesn't raise (level). The finger fit starts there: deeper, the
        ghost check and the arm IK refuse the grip anyway (12-11 mat: every top grip on a 36-47 mm ball / sock was
        fitted with the fingertips 6 mm over the table and refused; backed out ~20 mm they fit and pass).
        No floor (the plan may come close to something besides the item, `near`): 0, as before. frame: (centre, tilt)
        of an item on a tilted top: the same in its own frame (`floor` there, from its centre), the plane it stands on."""
        if floor is None:
            return 0.0
        from roplay.motion import clearance

        g = np.asarray(o.waypoints[1].pos, float) - off * Rb[:, 1]
        if frame is not None:
            g, Rb = (g - frame[0]) @ frame[1], frame[1].T @ Rb
        low = clearance.ghost_lowest(self.ghost(o.arm, float(width), pads_only=True), Rb)
        need = floor + floor_gap() + FLOOR_MARGIN - (float(g[2]) + low)
        if need <= 0.0:
            return 0.0
        rise = -float(Rb[2, 2])  # m the grasp rises per m backed out
        return need / rise if rise > 1e-3 else math.inf
