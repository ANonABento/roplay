"""Where on a tray to set the next item down: pack it, don't just find a free spot.

The old search tried 6 fixed spots (3 x 2 grid) and kept a circle around each item's corners clear
of a circle around the others. On a 32 x 24 cm tray a burger set in the middle (the far spots were
out of reach) then left no spot for the cup, though 11 cm stayed free along the tray (twin sweep
2026-12-01, seeds 4/5/7/8: 7 of 24 failed runs).

Here (the cuTAMP / SPaSM idea, cheap version: many candidates, exact geometry, rank, let the
reach check pick among the best):
- candidates on a 1 cm grid over the tray's inside;
- each item is its real footprint: a box is a rectangle at its yaw, a cup a circle; the held item
  is a circle around its own footprint (its yaw at the release isn't known here);
- a strip along the rim nearest the robot stays free: the hand-over pinches that rim;
- ranked corner first (the first item goes into a corner and leaves the most room for the next),
  far side before near (the near side stays clear for the push), spread out so the planner gets
  real alternatives when the best one is out of reach.

Pure geometry: no MuJoCo, no robot. `SimSkills._surface_spots` calls `tray_spots`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

STEP = 0.01  # m: candidate grid
ITEM_GAP = 0.012  # m: free space between the held item and anything already on the tray
RIM_GAP = 0.004  # m: from the item to the rim's inside face
PUSH_STRIP = 0.035  # m inside the near rim kept free for the hand-over pinch (inner finger + pad)
MIN_APART = 0.04  # m: returned spots are at least this far apart


@dataclass
class Footprint:
    """Something on the tray, seen from above: centre (world xy), yaw, and either a box's full x / y
    size or a circle's radius."""
    xy: Tuple[float, float]
    yaw: float = 0.0
    size: Tuple[float, float] | None = None  # box
    radius: float | None = None  # circle

    def distance(self, p: np.ndarray) -> np.ndarray:
        """Distance from points (N x 2, world) to this footprint's outline (0 inside)."""
        d = p - np.asarray(self.xy)
        if self.radius is not None:
            return np.maximum(np.linalg.norm(d, axis=1) - self.radius, 0.0)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        ex = np.maximum(np.abs(lx) - self.size[0] / 2, 0.0)
        ey = np.maximum(np.abs(ly) - self.size[1] / 2, 0.0)
        return np.hypot(ex, ey)


FINGER_T = 0.012  # m: an open finger's pad + link thickness outside the opening
FINGER_R = 0.014  # m: an open finger seen from above, as a circle (pads ~25 mm wide)

Circle = Tuple[np.ndarray, float]  # offset from the item's centre (world xy), radius
# The gripper body behind the item along the approach (OmniPicker: ~9 cm across, ~16 cm from the
# pads back to the wrist), at the held item's height: spots where it would sit over what's already
# on the tray rank last (it may hang out over the rim). As circles this far behind the item's centre.
HAND_BACK = (0.07, 0.115, 0.16)
HAND_R = 0.045


def held_radius(extents: Sequence[float], shape: str) -> float:
    """The held item's own footprint as a circle: a cup's radius, a box's half diagonal."""
    if shape == "cylinder":
        return 0.5 * float(max(extents[0], extents[1]))
    return 0.5 * float(math.hypot(extents[0], extents[1]))


def held_shape(extents: Sequence[float], shape: str, open_width: float = 0.0,
               finger_dir=None, approach_dir=None) -> List[Circle]:
    """The held item at the release, seen from above, as circles: the item, plus the two open
    fingers either side of it along the finger axis (world xy direction `finger_dir`). A 9 cm cup
    is let go with the fingers 12 cm apart: the gripper's approach check needs room for them,
    but only along that axis."""
    out: List[Circle] = [(np.zeros(2), held_radius(extents, shape))]
    if open_width > 0 and finger_dir is not None:
        f = np.asarray(finger_dir[:2], float)
        f = f / (np.linalg.norm(f) + 1e-12)
        k = open_width / 2 + FINGER_T - FINGER_R
        out += [(sgn * k * f, FINGER_R) for sgn in (-1.0, 1.0)]
    return out


def hand_shape(approach_dir) -> List[Circle]:
    """The gripper body behind the held item (world xy approach direction), as circles. None or a
    vertical approach (a top grip: the hand is above the item): nothing extra."""
    if approach_dir is None:
        return []
    a = np.asarray(approach_dir[:2], float)
    n = float(np.linalg.norm(a))
    if n < 0.5:  # mostly vertical
        return []
    a = a / n
    return [(-d * a, HAND_R) for d in HAND_BACK]


def tray_spots(centre, yaw: float, inner: Tuple[float, float], top_z: float, held,
               others: Sequence[Footprint], robot_xy, n: int = 6, reach_from=None,
               hand: Sequence[Circle] = ()) -> List[np.ndarray]:
    """Up to `n` world points (on the tray's top) where the held item's centre can go, best first.

    centre / yaw: the tray (world); inner: its inside size (x, y) between the rims; held: the held
    item's footprint radius (`held_radius`) or its circles (`held_shape`); others: what's on the
    tray already; robot_xy: where the robot stands (which rim is the near one); reach_from: the
    holding arm's shoulder (world xy): among equally good spots, the ones nearer it come first;
    hand: circles (`hand_shape`) for the gripper body; a spot where they'd overlap an item is
    ranked last, not dropped (the planner's own gripper check decides)."""
    circles: List[Circle] = [(np.zeros(2), float(held))] if np.isscalar(held) else list(held)
    cx, cy = float(centre[0]), float(centre[1])
    c, s = math.cos(yaw), math.sin(yaw)
    to_loc = np.array([[c, s], [-s, c]])  # world -> tray frame (rotation only)
    # the near rim: the tray's +-x or +-y side facing the robot
    lr = to_loc @ np.array([robot_xy[0] - cx, robot_xy[1] - cy])
    axis = 0 if abs(lr[0]) >= abs(lr[1]) else 1
    sign = 1.0 if lr[axis] > 0 else -1.0
    # candidates over the whole inside; each circle must stay inside the rims (and off the strip)
    hx, hy = inner[0] / 2, inner[1] / 2
    us = np.arange(-hx, hx + 1e-9, STEP)
    vs = np.arange(-hy, hy + 1e-9, STEP)
    gu, gv = np.meshgrid(us, vs, indexing="ij")
    loc = np.stack([gu.ravel(), gv.ravel()], axis=1)
    lo_all, hi_all = np.array([-hx, -hy]) + RIM_GAP, np.array([hx, hy]) - RIM_GAP
    if sign > 0:
        hi_all[axis] -= PUSH_STRIP
    else:
        lo_all[axis] += PUSH_STRIP
    ok = np.ones(len(loc), bool)
    for off, r in circles:
        p = loc + to_loc @ off
        ok &= np.all(p - r >= lo_all, axis=1) & np.all(p + r <= hi_all, axis=1)
    world = np.stack([cx + c * loc[:, 0] - s * loc[:, 1], cy + s * loc[:, 0] + c * loc[:, 1]], axis=1)
    hand_hits = np.zeros(len(loc))
    for o in others:
        for off, r in circles:
            ok &= o.distance(world + off) >= r + ITEM_GAP
        for off, r in hand:  # soft: the planner's gripper check has the final word
            hand_hits += o.distance(world + off) < r + ITEM_GAP
    if not ok.any():
        return []
    loc, world, hand_hits = loc[ok], world[ok], hand_hits[ok]
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    # corner first: distance to the nearest corner of the allowed box (small = snug in a corner,
    # leaving one big free area); then far from the robot (the near side stays clear for the push)
    corners = np.array([[a, b] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])])
    corner_d = np.min(np.linalg.norm(loc[:, None, :] - corners[None], axis=2), axis=1)
    near = -sign * loc[:, axis]  # bigger = further from the robot
    span = max(hi[axis] - lo[axis], 1e-6)
    score = corner_d - 0.3 * (near - near.min()) / span * STEP * 3
    if reach_from is not None:  # the holding arm's side of the tray first (half as much as a corner)
        score = score + 0.5 * np.linalg.norm(world - np.asarray(reach_from[:2]), axis=1)
    score = score + 0.1 * hand_hits  # the hand over something already there: only if nothing else
    picked: List[int] = []
    for i in np.argsort(score):
        if all(np.linalg.norm(world[i] - world[j]) >= MIN_APART for j in picked):
            picked.append(int(i))
        if len(picked) == n:
            break
    return [np.array([world[i, 0], world[i, 1], top_z]) for i in picked]
