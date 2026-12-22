"""The twin skills' place and discard: where the held item may go (free spots on a table or the tray, spots over
and low in the bin), handed to the release (skills_release).

Part of SimSkills (roplay.sim.skills), moved here unchanged in the 12-21 split of roplay/sim/skills.py.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

from roplay.storage.schemas import Receipt
from roplay.sim.skills_common import (
    BIN_ITEM_GAP, BIN_LOW_ABOVE_FLOOR_M, BIN_LOW_FINGER_M, BIN_LOW_SLACK_M, BIN_REACH, FINGER_BELOW_TCP,
    RELEASE_OPEN_MARGIN_M, RELEASE_OPEN_MAX_M, _receipt_on_error, bin_absent_line, bin_low_on,
)


class DropSkills:
    """SimSkills' place / discard and their spots (a mixin: state and helpers are SimSkills')."""
    def _binned_now(self) -> List[Tuple[np.ndarray, float, float]]:
        """What's in the bin besides the held item: (xy, half width, top z) each. A session's own drops
        (binned_*) where they were let go, standing (RehearsedSkills._with_binned); anything else where it is."""
        from roplay.sim.scene import item_extents

        out = []
        for i in self.r.scene.items:
            if i.name == (self.held.item if self.held else None) or not self.in_bin(i.name):
                continue
            ex = item_extents(i)
            p = np.asarray(i.pos, float) if i.name.startswith("binned_") else self.r.d.body(i.name).xpos.copy()
            top = float(p[2]) + 0.5 * ex[2]
            if i.name.startswith("binned_"):  # (standing on the floor however its spawn height was set)
                top = max(top, float(self.r.d.body("bin").xpos[2]) + float(getattr(self.r.venue.bin, "wall", 0.0) or 0.0)
                          + ex[2])
            # (its half width, not its half diagonal: the held item's side already counts its own half diagonal and
            # BIN_ITEM_GAP + 15 mm on top, more than a corner sticks out past the side)
            out.append((p[:2].copy(), 0.5 * float(min(ex[0], ex[1])), top))
        return out

    def _bin_deep_spots(self, bin_, fx: float, fy: float, z: float, margin: float, robot_xy) -> List[np.ndarray]:
        """Drop spots at height `z` (the held item's bottom, before the skill's low_z) over the bin's floor, within
        +-fx / +-fy of its middle (bin frame: where the open hand keeps the gate's gap from the walls), clear of
        what's already in the bin: the held item's footprint (`margin`) + a binned item's half width + BIN_ITEM_GAP apart,
        unless that item's top is below the held item and fingers there by the gate's gap and slack (it comes down
        over it). Nearest the robot first, at most BIN_DEEP_SPOTS."""
        from roplay.sim.gate import REHEARSE_GAP
        from roplay.sim.skills import BIN_DEEP_SPOTS  # (read there at call time: tests set it on skills)

        ons = [c for st in self.lib["drop_in_bin"].stages for c in st.constraints if c.kind == "on"]
        low_z = ons[1].offset_m[2] if len(ons) >= 2 else 0.005
        # the lowest point of the held item and the hand when it lets go: the item's bottom, or the fingertips if
        # they reach below it
        off = self._bottom_from_tcp()
        lowest = z + low_z + min(0.0, -float(off[2]) - FINGER_BELOW_TCP)
        there = self._binned_now()
        cb, sb = math.cos(bin_.pose.yaw), math.sin(bin_.pose.yaw)
        out = []
        for u in np.linspace(-fx, fx, 5):
            for v in np.linspace(-fy, fy, 3):
                sp = np.array([bin_.pose.x + cb * u - sb * v, bin_.pose.y + sb * u + cb * v, z])
                if any(np.allclose(sp, o) for o in out):  # (a band too narrow for 3 rows: one)
                    continue
                if all(np.hypot(*(sp[:2] - q)) > margin + rq + BIN_ITEM_GAP or tq + REHEARSE_GAP + BIN_LOW_SLACK_M
                       <= lowest for q, rq, tq in there):
                    out.append(sp)
        out.sort(key=lambda sp: np.hypot(sp[0] - robot_xy[0], sp[1] - robot_xy[1]))
        return out[:BIN_DEEP_SPOTS]

    def in_bin(self, item: str) -> bool:
        """Inside the bin's footprint with its lowest point below the rim: resting on the bottom or on
        other things in the bin (a sock on a can lying in an 11 cm bin has its centre above the rim)."""
        b = self.r.venue.bin
        p = self.r.d.body(item).xpos
        it = next((i for i in self.r.scene.items if i.name == item), None)
        low = 0.0 if it is None else 0.5 * min([2 * it.dims[0], it.dims[1]] if it.shape == "cylinder" else it.dims[:3])
        c, s_ = math.cos(b.pose.yaw), math.sin(b.pose.yaw)
        u = c * (p[0] - b.pose.x) + s_ * (p[1] - b.pose.y)
        v = -s_ * (p[0] - b.pose.x) + c * (p[1] - b.pose.y)
        return abs(u) < b.size[0] / 2 and abs(v) < b.size[1] / 2 and p[2] - low < b.z + b.size[2]

    def _surface_spots(self, where: str) -> Tuple[List[np.ndarray], Tuple[str, ...], str]:
        """Free spots (world points on the surface) for the held item at `where`, best first."""
        h = self.held
        foot = 0.5 * float(np.hypot(*h.extents[:2]))  # the held item's footprint radius
        others = [o for o in self.perceive(self.at) if o.object_id != h.item]
        if where == "tray":
            tray = next(o for o in self.perceive(self.at) if o.label == "tray")
            it = next(i for i in self.r.scene.items if i.name == tray.object_id)
            cx, cy, cz = self.r.d.body(it.name).xpos
            yaw = self._yaw(it.name)
            top = cz + it.dims[2] / 2
            # packing lives in roplay/sim/placement.py (demo-2 twin session): exact footprints, a
            # free strip for the hand-over's rim pinch, corners first
            from roplay.sim.placement import Footprint, hand_shape, held_shape, tray_spots
            from roplay.sim.scene import TRAY_RIM

            held_it = next((i for i in self.r.scene.items if i.name == h.item), None)
            shape = held_it.shape if held_it else "box"
            fps = [Footprint(xy=(o.pose[0], o.pose[1]), yaw=o.pose[3],
                             radius=o.extents[0] / 2 if o.shape == "cylinder" else None,
                             size=None if o.shape == "cylinder" else tuple(o.extents[:2]))
                   for o in others if o.label != "tray"]
            x, y, byaw = self.r.base_pose()
            side = 0.2 if h.arm.startswith("l") else -0.2  # the holding arm's shoulder, roughly
            shoulder = (x - math.sin(byaw) * side, y + math.cos(byaw) * side)
            inner = (it.dims[0] - 2 * TRAY_RIM[0], it.dims[1] - 2 * TRAY_RIM[0])
            appr, fing = self._held_axes()  # approach and finger axes in base_link
            c_, s_ = math.cos(byaw), math.sin(byaw)
            f_world = (c_ * fing[0] - s_ * fing[1], s_ * fing[0] + c_ * fing[1])
            a_world = (c_ * appr[0] - s_ * appr[1], s_ * appr[0] + c_ * appr[1], appr[2])
            held = held_shape(h.extents, shape, min(RELEASE_OPEN_MAX_M, h.width + RELEASE_OPEN_MARGIN_M), f_world)  # opened to let go
            spots = tray_spots((cx, cy), yaw, inner, top, held, fps, (x, y), reach_from=shoulder,
                               hand=hand_shape(a_world), n=10)
            return spots, (it.name,), "the tray"
        else:
            tbl = self.r.venue.tables[self.r.venue.stations[where].table]
            x, y, yaw = self.r.base_pose()
            c, s_ = math.cos(yaw), math.sin(yaw)
            # the surface it goes on: the one it was picked from when that was here (a shelf deck),
            # else the top
            z = tbl.height
            if h.picked_from is not None and hasattr(tbl, "surface_under") and tbl.holds(
                    np.asarray(h.picked_from) + np.array([0.0, 0.0, 0.02])):
                z = tbl.surface_under(float(h.picked_from[2]) + 0.01) or tbl.height
            cands = []
            for fwd in (0.62, 0.70):
                for side in (-0.20, -0.10, 0.0, 0.10, 0.20):
                    cands.append(np.array([x + c * fwd - s_ * side, y + s_ * fwd + c * side, z]))
            touch = (f"table_{tbl.name}",)
            what = where
        def gap(p):
            return min([np.hypot(*(np.array(o.pose[:2]) - p[:2])) - 0.5 * max(o.extents[:2]) for o in others] + [9.0])
        free = [p for p in cands if gap(p) > foot + 0.02]
        x, y, _ = self.r.base_pose()
        if where == "tray":  # far side first: the robot's edge stays free for the push
            free.sort(key=lambda p: -np.hypot(p[0] - x, p[1] - y))
        else:
            free.sort(key=lambda p: -gap(p))
            back = h.picked_from
            if back is not None and abs(back[2] - cands[0][2]) < 0.02 and gap(back) > foot:
                free = [back.copy()] + free[:3]  # where it was picked from: reached just now, and was free
                if self.put_back_only:  # the grip trials' self-reset: exactly there, so the table stays as it was
                    free = [back.copy()]
        return free[:4], touch, what

    def _on(self, tray: str) -> List[str]:
        """Items resting on the tray (inside its footprint, just above its top)."""
        it = next(i for i in self.r.scene.items if i.name == tray)
        c = self.r.d.body(tray).xpos
        yaw = self._yaw(tray)
        out = []
        for o in self.r.scene.items:
            p = self.r.d.body(o.name).xpos - c
            u = math.cos(yaw) * p[0] + math.sin(yaw) * p[1]
            v = -math.sin(yaw) * p[0] + math.cos(yaw) * p[1]
            if o.name != tray and abs(u) < it.dims[0] / 2 and abs(v) < it.dims[1] / 2 and 0.0 < p[2] < 0.3:
                out.append(o.name)
        return out

    @_receipt_on_error
    def place(self, obj, where, skill_id) -> Receipt:
        t0 = self.r.now()
        if self.held is None or self.held.item != obj.object_id:
            return self._rc("place", "refused", f"Not holding {obj.object_id}.", t0)
        lost = self._dropped_on_the_way()
        if lost:
            return lost
        spots, touch, what = self._surface_spots(where)
        if not spots:
            return self._rc("place", "failed", f"No free spot on {where} for {obj.object_id}. Still holding it.", t0,
                            stage="plan")
        return self._release_at("place", spots, skill_id, touch, what, where)

    @_receipt_on_error
    def discard(self, obj) -> Receipt:
        t0 = self.r.now()
        if self.held is None or self.held.item != obj.object_id:
            return self._rc("discard", "refused", f"Not holding {obj.object_id}.", t0)
        absent = getattr(self.r.venue.bin, "absent", None)
        if absent:  # (EYE-39 / audit B2) no bin seen: its placeholder is never a drop target. Nothing moves, the hand
            # keeps the item, the arm stays in service; the brain says why
            return self._rc("discard", "refused", f"{bin_absent_line(obj.object_id)} I'm still holding it.", t0,
                            stage="plan", data={"bin_absent": absent, "holding": obj.object_id})
        lost = self._dropped_on_the_way("discard")
        if lost:
            return lost
        bx, by, _ = self.r.base_pose()
        near = math.hypot(self.r.venue.bin.pose.x - bx, self.r.venue.bin.pose.y - by) < BIN_REACH
        if self.at != "trash" and not near and self.gp.allow_base:  # stationary: try from here
            g = self.go_to("trash")
            if not g.ok:
                return self._rc("discard", g.status, g.say + f" Still holding {obj.object_id}.", t0, stage="drive")
        bin_ = self.r.venue.bin
        top = float(self.r.d.site("bin_opening").xpos[2])
        # over the side of the opening toward the holding arm's shoulder first (it's 35 cm wide; the
        # far side is a long reach)
        x, y, _ = self.r.base_pose()
        ik = self.gp.iks[self.held.arm]
        ik.sync(self.r.d.qpos)
        sx, sy = ik.cfg.get_transform_frame_to_world(ik.shoulder_body, "body").translation()[:2]
        to_robot = np.array([sx - bin_.pose.x, sy - bin_.pose.y])
        to_robot /= np.linalg.norm(to_robot)
        # how far toward the robot the item's centre can go and still drop inside the opening, in the
        # bin's own frame (a long bin pointing away lets the drop come much closer than its short side)
        margin = 0.5 * float(np.hypot(*self.held.extents[:2])) + 0.015
        # a tub: over its bottom (inside the walls), so the item lands on the floor, not on a sloping wall
        foot = bin_.size[:2] if getattr(bin_, "bottom", None) is None else \
            [v - 2 * bin_.wall for v in bin_.bottom]
        hx, hy = foot[0] / 2 - margin, foot[1] / 2 - margin
        cb, sb = math.cos(bin_.pose.yaw), math.sin(bin_.pose.yaw)
        du, dv = cb * to_robot[0] + sb * to_robot[1], -sb * to_robot[0] + cb * to_robot[1]
        lims = [h / abs(c) for h, c in ((hx, du), (hy, dv)) if abs(c) > 1e-6]
        inner = max(0.0, min(lims)) if lims and hx > 0 and hy > 0 else 0.0
        spots = [np.array([bin_.pose.x + k * to_robot[0], bin_.pose.y + k * to_robot[1], top])
                 for k in (inner, inner / 2, 0.0)]
        # (what a session dropped earlier -- RehearsedSkills._with_binned, "binned_*" -- counts where it was let go,
        # as the real arm's mirror has it: settled by the rehearsal's physics it ranked the spots differently and
        # the real drop's pinned spot wasn't the rehearsed one, twin 12-06)
        inside = [np.asarray(i.pos[:2], float) if i.name.startswith("binned_") else self.r.d.body(i.name).xpos[:2].copy()
                  for i in self.r.scene.items if i.name != self.held.item and self.in_bin(i.name)]
        if inside:  # something's in there already: drop where it isn't, so the item lands on the bottom.
            # Spots across the whole opening (a 3 x 3 grid in the bin's frame), clear of what's in
            # there, nearest the robot first (the planner ranks them its own way, so filter, not sort)
            grid = [np.array([bin_.pose.x + cb * u - sb * v, bin_.pose.y + sb * u + cb * v, top])
                    for u in np.linspace(-hx, hx, 3) for v in np.linspace(-hy, hy, 3)] if hx > 0 and hy > 0 else []
            clear = [sp for sp in spots + grid if min(np.hypot(*(sp[:2] - q)) for q in inside) > margin + BIN_ITEM_GAP]
            clear.sort(key=lambda sp: np.hypot(sp[0] - x, sp[1] - y))
            spots = clear[:5] or spots
        # low first: the same spots just above the bin's floor (the release puts the item's bottom the skill's low_z
        # higher still: ~15 mm), so it is set down, not dropped the bin's depth (12-12: let go at the rim, items fell
        # ~12 cm into a 113 mm bin); the planner and the rehearsal gate keep the hand its usual gap from the walls,
        # and where it can't get down there the spots at the opening follow, as before
        deep = []
        if bin_low_on() and self.bin_low:
            floor = float(self.r.d.body("bin").xpos[2]) + float(getattr(bin_, "wall", 0.0) or 0.0)
            low = floor + BIN_LOW_ABOVE_FLOOR_M
            # inside the bin the open hand, not just the item, must keep the gate's gap from the walls: only spots
            # (or else the bin's middle) that far in from the floor's edges on both axes (the fingers may open either
            # way), whatever the item's own margin allowed
            from roplay.sim.gate import REHEARSE_GAP

            hand = 0.5 * min(RELEASE_OPEN_MAX_M, self.held.width + RELEASE_OPEN_MARGIN_M) + BIN_LOW_FINGER_M
            need = max(margin, hand) + REHEARSE_GAP + BIN_LOW_SLACK_M
            fx, fy = foot[0] / 2 - need, foot[1] / 2 - need

            def inside_by(sp) -> bool:
                du_, dv_ = sp[0] - bin_.pose.x, sp[1] - bin_.pose.y
                return abs(cb * du_ + sb * dv_) <= fx and abs(-sb * du_ + cb * dv_) <= fy

            xy = [sp for sp in spots if inside_by(sp)] if fx >= 0 and fy >= 0 else []
            mid = np.array([bin_.pose.x, bin_.pose.y, top])
            if not xy and fx >= 0 and fy >= 0 and not inside:
                xy = [mid]
            if inside and fx >= 0 and fy >= 0 and top - low > 0.02:
                # something's in there already (12-15 session: the clear spots at the opening -- a grid at the
                # item's own margin from the walls -- all lay outside the band the hand fits low, and the one spot
                # in it, the middle, was next to the first item: every later item fell the bin's depth). Spots
                # across that band instead, each level clear of what stands there: on the floor every binned item
                # counts with its own footprint; half way up only one standing up to that height (the hand comes
                # down over a lower one). The planner and the rehearsal gate still check the hand and the item
                # against all of it
                deep = [(tag, self._bin_deep_spots(bin_, fx, fy, z, margin, (x, y))) for tag, z in
                        (("low", low), ("mid", 0.5 * (low + top)))]
                deep = [(tag, sps) for tag, sps in deep if sps]
                xy = []
            if top - low > 0.02 and xy:  # just above the floor, then half way up (where the hand can't get that deep)
                deep = [("low", [np.array([sp[0], sp[1], low]) for sp in xy]),
                        ("mid", [np.array([sp[0], sp[1], 0.5 * (low + top)]) for sp in xy])]
        return self._release_at("discard", spots, "drop_in_bin", ("bin",), "the bin", "bin", deep=deep)
