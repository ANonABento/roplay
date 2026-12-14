"""Did the item land in the bin? Asked of the head depth camera after a drop, before anyone says so.

Until now the robot said "I think the white cube is in the bin!" after every drop: nothing looked.
The head doesn't move in demo 1, so the camera's pixels see the same places before the pick and
after the drop; what changed between two depth frames is what the robot did:

1. both frames are read as the profile says (registered to the colour camera: `camera.depth_reading`),
   without the flying pixels at depth jumps;
2. the robot's own body is cut out of both: the points the 3-D self filter at each frame's joints says
   are the robot (perception.eyes.self_filter, as the eyes and the in-hand check use it; no render), their
   pixels grown by ROBOT_PAD_PX, so a pixel the arm covers in either frame (it moved from the start pose
   to the ready pose, say) never counts;
3. a pixel that now reads NEARER by NEW_M than before, whose point lies inside the bin's walls above
   its floor, is something new in the bin; one whose point now lies over the table top (not the bin)
   is something new on the table; the pixels that saw the item before (its point in a cylinder at the
   spot it was picked from) and still read the same depth say it is still there.

`judge` turns the counts into where the item is: "bin" (enough new pixels in the bin: seen there),
"spot" (most of the item still at its spot: the pick never took it), "table" (new on the table: it
fell there), "gone" (it left its spot, nothing new on the table or under the hand, and it was let go
over the bin -- but the bin shows nothing new: the head camera looks into the bin at ~45 degrees, so
its near wall hides the near half of the floor, where the drop puts things; a 5.5 cm cube there is
invisible, twin 12-06), or "unseen" (its spot wasn't visible either: nothing to go on). Not in the bin and
something NEW under the hand (perception.in_hand's column, its pixels nearer than before: what was there
before the pick -- the bin's corner below the ready pose, say -- is not the item): "hand". Something new
over the bin's footprint but higher than BIN_ABOVE_RIM over the rim, whose bottom (its top less the item's
height) is above the rim too (it landed on what is already in there, twin 12-06: a sock roll standing on
a can): "perched", not in the bin. (A can standing on a cube in there, bottom below the rim, is in.)

The counts are pixels, so a small far item gives fewer: BIN_MIN_PX is a few square centimetres at the
bin's distance (the 5.6 x 7.9 cm sock roll's top is ~200 px there). Checked in the twin (tests/
test_drop_check.py: in the bin, still at its spot, fallen on the table, gone); the thresholds want
the robot's real frames (depth noise ~5 mm at 1 m: NEW_M is 4x that).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

NEW_M = 0.02  # m: a pixel this much nearer than before saw something new
BIN_FLOOR_UP = 0.015  # m above the bin's floor (its z): lower points are the floor itself
BIN_WALL_IN = 0.02  # m: the bin's footprint shrunk by this (the walls and their noise)
BIN_ABOVE_RIM = 0.03  # m: new points up to this far above the rim count (a can standing in it pokes out); higher
#                      is something perched on top of what is in there, not in the bin (twin 12-06: a sock on a can)
PERCH_UP = 0.30  # m over the rim: new points up to this high over the bin's footprint are a perched item
TABLE_UP = 0.015  # m above the table top
ROBOT_PAD_PX = 4  # px: the robot's own pixels grown by this each way (its outline's mixed readings)
BIN_MIN_PX = 60  # new pixels in the bin that say the item is there
TABLE_MIN_PX = 60  # new pixels on the table that say it fell there
SPOT_STILL = 0.5  # share of the item's pixels at its spot that still read the same: still there
FLY_JUMP = 0.03  # m: depth pixels on a jump this big are mixed edge readings (eyes' flying_pixels)
ON_TABLE_UP = 0.40  # m over the table top: new points higher than this aren't something lying on the table
MAX_RANGE = 2.5  # m: readings further than this are left out (EYE-28: the eyes' scene stops at 2.0 m for planning;
#                  the drop check only compares pixels near the bin and the table, so a little further is harmless)
# EYE-71: the frames line up only if the camera didn't move. Beyond the joints (a base nudged, a vibration), the
# table away from the item, the bin and the hand must read the same in both: its median |change| over
# ALIGN_MIN_PX pixels above ALIGN_M -> "unchecked"
ALIGN_M = 0.01
ALIGN_MIN_PX = 500


@dataclass
class Frame:
    """One head depth frame and the joints it was taken at."""
    depth_mm: np.ndarray  # HxW uint16
    joints: Dict[str, float]
    t: float = 0.0


@dataclass
class DropVerdict:
    where: str  # bin / perched / gone / spot / table / hand / unseen / unchecked
    counts: Dict[str, int] = field(default_factory=dict)
    why: str = ""

    @property
    def in_bin(self) -> bool:
        return self.where == "bin"

    def to_dict(self) -> Dict:
        return {"where": self.where, "why": self.why, **self.counts}


class DropCheck:
    """`check(before, after, meas, spot_xy, radius)` -> DropVerdict. One per session (it loads the
    robot-only model for the self filter)."""

    def __init__(self, profile, camera: str = "head_depth"):
        from roplay.perception.in_hand import InHand

        self.ih = InHand(profile, camera)  # the robot-only model, its camera geometry and its self filter
        self.P, self.camera = profile, camera

    def _robot(self, P: np.ndarray, sel: np.ndarray, joints: Mapping[str, float]) -> np.ndarray:
        """Which of the pixels `sel` see the robot itself (its points, floor frame `P`, inside the 3-D self
        filter at these joints: perception.eyes.self_filter, as the eyes and the in-hand check cut the robot
        out; no render, no OpenGL)."""
        out = np.zeros(sel.shape, bool)
        idx = np.flatnonzero(sel & ~np.isnan(P[..., 0]))
        if len(idx):
            pts = P.reshape(-1, 3)[idx]
            out.reshape(-1)[idx] = self.ih.sf.mask(pts, self.ih._joints(joints))
        return out

    def _points(self, f: Frame):
        """(H, W, 3) floor-frame points (nan where no reading) of a frame."""
        from roplay.perception.camera import depth_reading
        from roplay.perception.eyes.scene import flying_pixels

        rd = depth_reading(self.P, self.ih.geo, self.camera, f.joints)
        d = np.asarray(f.depth_mm)
        ok = (d > 0) & ~flying_pixels(d.astype(float) * rd.scale, FLY_JUMP)
        pts, uv = rd.points(d, ok, max_range=MAX_RANGE)
        out = np.full(d.shape + (3,), np.nan)
        out[uv[:, 1], uv[:, 0]] = pts + [0.0, 0.0, self.ih.hb]  # base_link -> the floor frame (z up from the floor)
        return out

    def _scale(self, joints) -> float:
        from roplay.perception.camera import depth_reading

        return float(depth_reading(self.P, self.ih.geo, self.camera, joints).scale)

    def _under_hand(self, A: np.ndarray, joints: Mapping[str, float], arm: str, extents: Sequence[float],
                    table_height: float) -> np.ndarray:
        """The pixels whose points (floor frame `A`) lie in perception.in_hand's column under the arm's TCP."""
        from roplay.perception.in_hand import MARGIN_M

        self.ih._set(joints)
        t = self.ih.tcp_base(arm) + [0.0, 0.0, self.ih.hb]
        r = max(extents[0], extents[1]) / 2 + MARGIN_M
        z_lo = max(t[2] - extents[2] - MARGIN_M, table_height + 0.01)
        with np.errstate(invalid="ignore"):
            return (np.hypot(A[..., 0] - t[0], A[..., 1] - t[1]) < r) & (A[..., 2] > z_lo) & (A[..., 2] < t[2] + MARGIN_M)

    def compare(self, before: Frame, after: Frame, meas, spot_xy: Optional[Sequence[float]] = None,
                radius: float = 0.04, hand: Optional[Tuple[str, Sequence[float]]] = None) -> Dict[str, int]:
        """Pixel counts: new_bin, new_table, new_perched (new over the bin's footprint, above the rim's band),
        spot_px (the item's pixels before), spot_still (of those, still at the same depth), robot_px (pixels
        left out: the robot in either frame); with `hand` (arm, the item's extents) also under_hand: new pixels
        in the in-hand column under that arm's TCP in the after frame. When the bin has enough new pixels,
        bin_x_mm and bin_y_mm give their median position in the floor frame."""
        if before.depth_mm.shape != after.depth_mm.shape:
            raise ValueError("the two frames differ in size")
        from scipy import ndimage

        A, B = self._points(after), self._points(before)
        # metres per depth unit as the 3-D points read them (EYE-66: was a hardcoded / 1000 beside rd.scale)
        scale = self._scale(after.joints)
        za = np.asarray(after.depth_mm, float) * scale
        zb = np.asarray(before.depth_mm, float) * scale
        b = meas.bin
        c, s = math.cos(b.yaw), math.sin(b.yaw)
        bot = getattr(b, "bottom", None)
        fx, fy = (min(b.size[0], bot[0]), min(b.size[1], bot[1])) if bot else (b.size[0], b.size[1])
        u = c * (A[..., 0] - b.x) + s * (A[..., 1] - b.y)
        v = -s * (A[..., 0] - b.x) + c * (A[..., 1] - b.y)
        with np.errstate(invalid="ignore"):
            in_bin = (np.abs(u) < fx / 2 - BIN_WALL_IN) & (np.abs(v) < fy / 2 - BIN_WALL_IN) & \
                (A[..., 2] > b.z + BIN_FLOOR_UP) & (A[..., 2] < b.z + b.size[2] + BIN_ABOVE_RIM)
            over_bin = (np.abs(u) < b.size[0] / 2 + 0.03) & (np.abs(v) < b.size[1] / 2 + 0.03)
            rim = b.z + b.size[2]
            perched = (np.abs(u) < fx / 2 - BIN_WALL_IN) & (np.abs(v) < fy / 2 - BIN_WALL_IN) & \
                (A[..., 2] >= rim + BIN_ABOVE_RIM) & (A[..., 2] < rim + PERCH_UP)
            t = meas.table
            from roplay.perception.eyes.obstacles import in_table_meas  # (its yaw too, once TableMeas has one)

            over_table = in_table_meas(t, np.nan_to_num(A.reshape(-1, 3), nan=1e6)).reshape(A.shape[:2])
            on_table = over_table & (A[..., 2] > t.height + TABLE_UP) & (A[..., 2] < t.height + ON_TABLE_UP) & ~over_bin
            spot = np.zeros(za.shape, bool) if spot_xy is None else \
                (np.hypot(B[..., 0] - spot_xy[0], B[..., 1] - spot_xy[1]) < radius) & (B[..., 2] > t.height + TABLE_UP)
        col = self._under_hand(A, after.joints, hand[0], hand[1], t.height) if hand is not None else \
            np.zeros(za.shape, bool)
        perched &= ~col  # (a hand waiting over the bin: what hangs in it is not perched)
        sel = in_bin | on_table | spot | perched | col
        # the robot in either frame (the arm moved from the start pose to the ready pose, say), grown a little
        robot = self._robot(A, sel, after.joints) | self._robot(B, sel, before.joints)
        robot = ndimage.binary_dilation(robot, iterations=ROBOT_PAD_PX)
        valid = ~robot & ~np.isnan(A[..., 0])
        nearer = valid & ((zb == 0) | (za < zb - NEW_M))  # no reading before (an empty bin's dark floor): new too
        new_bin = nearer & in_bin
        out = {"new_bin": int(new_bin.sum()), "new_table": int((nearer & on_table).sum()),
               "new_perched": int((nearer & perched).sum()), "robot_px": int(robot.sum())}
        if out["new_bin"] >= BIN_MIN_PX:
            x, y = np.median(A[new_bin, :2], axis=0)
            out.update(bin_x_mm=int(round(float(x) * 1000)), bin_y_mm=int(round(float(y) * 1000)))
        # (EYE-71) do the frames line up? the bare table top away from the bin, the spot and the hand
        with np.errstate(invalid="ignore"):
            bare = over_table & (np.abs(A[..., 2] - t.height) < TABLE_UP) & ~over_bin & ~spot & ~col & ~robot & \
                (za > 0) & (zb > 0) & ~ndimage.binary_dilation(nearer, iterations=ROBOT_PAD_PX)
        if bare.sum() >= ALIGN_MIN_PX:
            out.update(align_px=int(bare.sum()), align_mm=int(round(float(np.median(np.abs(za - zb)[bare])) * 1e3)))
        if hand is not None:
            out["under_hand"] = int((nearer & col).sum())
            if out["new_perched"]:
                # its bottom: the top it shows less its height. Below the rim it stands in the bin and sticks out
                # (a can on a cube in there, twin 12-06), above it it sits on top of what is in there
                top = float(np.percentile(A[..., 2][nearer & perched], 95))
                out["perched_low_mm"] = int(round((top - float(hand[1][2]) - rim) * 1e3))
        if spot_xy is not None:
            was = spot & ~robot
            same = was & (za > 0) & (np.abs(za - zb) < NEW_M / 2)
            out.update(spot_px=int(was.sum()), spot_still=int(same.sum()))
        return out

    def judge(self, counts: Mapping[str, int], held: Optional[bool] = None) -> DropVerdict:
        """Where the item is from `compare`'s counts (and the fingers: `held` True = still in the hand; None:
        the counts' under_hand, if there, says -- new pixels under the hand, not whatever was there before)."""
        from roplay.perception.in_hand import MIN_POINTS

        c = dict(counts)
        if c.get("new_bin", 0) >= BIN_MIN_PX:
            return DropVerdict("bin", c, f"{c['new_bin']} new pixels in the bin")
        if c.get("new_perched", 0) >= BIN_MIN_PX and c.get("perched_low_mm", 1) > 0:
            return DropVerdict("perched", c, f"{c['new_perched']} new pixels over the bin but above its rim: on top of "
                                             f"what is in there, sticking out")
        if held is None and "under_hand" in c:
            held = c["under_hand"] >= MIN_POINTS
        if held:  # (after the bin: the hand waits over the table's corner, where an item may stand under it)
            return DropVerdict("hand", c, "something still hangs under the hand")
        if c.get("spot_px", 0) >= BIN_MIN_PX and c.get("spot_still", 0) >= SPOT_STILL * c["spot_px"]:
            return DropVerdict("spot", c, f"{c['spot_still']} of its {c['spot_px']} pixels still at its spot")
        if c.get("new_table", 0) >= TABLE_MIN_PX:
            return DropVerdict("table", c, f"{c['new_table']} new pixels on the table")
        if c.get("spot_px", 0) >= BIN_MIN_PX:
            # it left its spot, isn't anywhere else on the table nor under the hand, and it was let go over the bin:
            # in the bin, most likely -- behind the bin's near wall, which hides a small item from the head camera
            return DropVerdict("gone", c, f"gone from its spot ({c['spot_still']} of {c['spot_px']} px still there), "
                                          f"nothing new on the table; the bin shows {c.get('new_bin', 0)} new px")
        return DropVerdict("unseen", c, f"nothing new in the bin ({c.get('new_bin', 0)} px) or on the table "
                                        f"({c.get('new_table', 0)} px)")

    def check(self, before: Frame, after: Frame, meas, spot_xy=None, radius: float = 0.04,
              held: Optional[bool] = None, hand: Optional[Tuple[str, Sequence[float]]] = None) -> DropVerdict:
        moved = max((abs(after.joints.get(j, 0.0) - before.joints.get(j, 0.0)) for j in before.joints
                     if "_head_" in j or "_body_" in j), default=0.0)
        if moved > 0.01:  # the camera itself moved: pixels don't line up
            return DropVerdict("unchecked", {}, f"the head or torso moved {moved:.2f} rad between the frames")
        fit = getattr(meas.bin, "fit", None) or {}
        if fit.get("absent"):  # (EYE-39) the scene's bin is a placeholder: nothing to check the drop against
            return DropVerdict("unchecked", {}, "no bin was seen in the look: nothing to check the drop against")
        c = self.compare(before, after, meas, spot_xy, radius, hand)
        if c.get("align_mm", 0) > ALIGN_M * 1e3:  # the frames don't line up (a base nudged, the camera shook)
            return DropVerdict("unchecked", c, f"the bare table moved {c['align_mm']} mm between the frames "
                                               f"({c['align_px']} px): the camera moved")
        return self.judge(c, held)
