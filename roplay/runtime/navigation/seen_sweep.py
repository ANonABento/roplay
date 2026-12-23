"""Never sweep the base over floor nobody has seen (nav-lowbox, 12-18; the user: "I don't want to run over a box").

    ROPLAY_NAV_SEEN_SWEEP=1     # needs ROPLAY_NAV_GAZE=1 (the head that glances, the floor's freshness it keeps)

A box under 10 cm is seen only by the head camera's floor watch (both Mid-360s miss it). The forward strip has been
covered since nav-gaze (the speed never outruns the checked strip ahead: nav_gaze.speed_cap); a **turn** has not. A turn
on the spot or an arc swings the footprint's corners beside the base, where the floor watch's view of the strip ahead
never was, and with the head on the person the floor there may never have been in a frame at all. The nav-follow3
bench found exactly that: 0-4 low-box run-overs per 11 follow runs, each as the base turned toward the person or
stepped round something (docs/research/nav_simbench.md §9.3 2, §4 failure mode 3).

**The rule.** Before a twist with a turn in it (|w| > W_MIN) is sent, the area the footprint (+ MARGIN) sweeps over
the turn guard's roll-out (turn_guard.SWEEP_S; the twists still in flight first, where they turn faster than this one),
less the footprint now and the straight strip ahead (that one is the gaze's forward corridor, as before), must lie on
floor with evidence (nav_gaze.CELL cells, odometry frame):

- **seen lately** -- in two frames the floor watch itself folded into its memory, the later within nav_gaze.FRESH_S
  (`FloorFresh.fw_seen`): anything low there is in the memory, confirmed (seen twice), and the turn guard, which reads
  that memory, refuses the turn if a corner would meet it. (Not the gaze thread's own marks: a frame the floor watch
  never folded in -- it reads only the newest one, when the drive asks -- is in nobody's memory. So under the flag the
  driver asks the floor watch at 10 Hz, every tick while turning: a glance's frames reach the memory); or
- **seen clear** -- the floor watch's own levelled frame showed floor there and nothing in the band in or next to the
  cell, within SEEN_CLEAR_S, and nothing in the band seen there since (`FloorFresh.mark_clear`, fed by
  `FloorWatch.on_view`, once per trusted frame); or
- **driven** -- the point lay under the footprint at one of the poses kept for DRIVEN_S (backing.TRAIL_AGE_S: the
  trail's own age for driven floor as evidence; an exact test, so a second turn on the same spot isn't held by the
  cells on the edge of the first), or the cell lay wholly under it; the motion loop's start circle counts too (START_R,
  the GUESS below).

A cell without evidence only matters as part of a 2 x 2 block of such cells (10 cm): a thing at least 10 cm across
that touches a cell with evidence has points in it, so the floor watch has it (stride-4 depth leaves single-cell gaps
at range; a box isn't hidden in one).

**When it doesn't hold.** (1) The fastest part of the turn (W_TRY: 1/2, 1/4) whose sweep has evidence goes -- the
base turns as far as the floor is known, slower, and the head doesn't move. (2) Else the turn waits (w = 0: a turn on
the spot holds, an arc goes straight -- the forward strip is the corridor's), and if every cell without evidence is
one a head pose can see, the gaze glances there (`GazeScheduler.request_sweep`: the head straight to the cells' middle,
down to SWEEP_PITCH_MAX if the nearest needs it) -- the intent gaze's "glance where it will move" for a turn. The turn
goes the tick the frames show the cells, and the glance ends then: it waits as long as the glance takes. (3) Cells no
head pose can see from here (beside or behind the base: the view's near edge is ~0.37 m out at the lowest pitch, and
the floor watch keeps only what lies ahead of base_link) can't be glanced at: no glance (it would be a look down for
nothing), the turn held by name (`sweep blind`) as the turn guard holds one -- follow's way out after TURN_STUCK_S is
the same (back out along its trail). A glance that hasn't given its cells evidence after LOOK_GIVEUP_S from about the
same pose stops (they count as blind until the base moves).

The bench (12-18, nav-lowbox; docs/research/nav_simbench.md §10) found the run-overs at the corners turning on the spot,
the rear ones as often as the front (`--one follow proc 4`: fp(-0.37, -0.33) and fp(-0.39, +0.31) at w 0.5): the rear
ones over floor no head pose can see from there. So evidence for it can only come from earlier frames (when it lay
ahead) or the base's own footprint -- hence seen clear and driven.

Not covered here: the forward strip's blind zone (nav_gaze's BLIND, excused as before), reversing (the trail and the
rear watch: backing.py), sideways (not driven under gaze).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from roplay.runtime.navigation.backing import TRAIL_AGE_S
from roplay.runtime.navigation.watch import FOOTPRINT

ENV = "ROPLAY_NAV_SEEN_SWEEP"
W_MIN = 0.05  # rad/s: a twist turning slower than this is straight for this check (heading trims: the corridor's)
SEEN_CLEAR_S = 20.0  # s a cell seen clear stays evidence (GUESS: a box doesn't move by itself; within 20 s of seeing the
#                      floor there, someone putting a box down beside a following robot is the case not covered)
DRIVEN_S = TRAIL_AGE_S  # s a cell the footprint covered stays evidence (backing.TRAIL_AGE_S, 60 s)
GRID = 0.025  # m: the swept area's sample spacing (half a cell)
MARGIN = 0.02  # m round the bare footprint the sweep is checked over (the odometry's error over a turn; the turn guard's
#                0.05 is a tolerance for LiDAR points, not the floor the base covers)
POSE_STEP = (0.02, 0.03)  # m, rad between kept poses (the driven test: a swept point under the footprint at one of them)
DRIVEN_SHRINK = 0.005  # m the footprint is shrunk by for the driven test (its edge: the cell rule's quantisation)
DRIVEN_NEAR = 1.3  # m: only kept poses this near the base now can have covered a point it sweeps
SWEEP_N = 12  # instants over the roll-out (turn_guard's 8: the corners' chord between instants stays under a cell)
REQ_KEEP_S = 0.3  # s a glance request stays live (the driver renews it every tick it still needs the look)
OCC_KEEP_S = TRAIL_AGE_S  # s a cell seen with something in the band stays "not clear" (FloorFresh.occ)
# The start (GUESS, said as one): a motion loop begins where the base can turn on the spot -- it got there by driving
# (its turn circle was in view or under it then) or a person placed it (bench: simbench_rooms.HOME_CLEAR keeps every box
# 0.95 m+ off home). Its turn circle there counts as driven at the loop's start (DRIVEN_S, as the footprint's own
# cells) -- except a cell a frame saw something in the band in (OCC_KEEP_S). Without it a robot that stood more than
# SEEN_CLEAR_S could never turn: the floor beside and behind it is in no head pose's view.
START_R = math.hypot(max(FOOTPRINT[0], FOOTPRINT[1]), FOOTPRINT[2]) + 0.10  # m: the corners' circle + the margin + a cell
NEW_LOOP_S = 1.0  # s without a tick: the next tick begins a new motion loop (its start pose)
LOOK_GIVEUP_S = 3.0  # s a glance may be asked for the same cells from the same pose; then they count as blind (a frame
#                      edge the camera model puts in view by a hair, a person standing on them) until the base moves
LOOK_MOVED = (0.05, 0.10)  # m, rad: the base moved / turned this much since the glance began: try again
SWEEP_PITCH_MAX = 0.4712  # rad: the lowest a sweep glance looks (head_pitch.yaml's limit, 0.9 x 0.5236; configs/robots
#                           agibot_g2_omnipicker.yaml) -- the view's near edge ~0.37 m ahead, not the 0.49 m of the gaze's own
#                           lowest (PITCH_FLOOR + 0.05): the floor beside the front corners comes into view
W_TRY = (0.5, 0.25)  # fractions of a turn tried when the whole one would sweep floor without evidence (the fastest that
#                      sweeps only seen / driven floor goes: the base turns as far as the floor is known, slower)
VIEW_MARGIN = (0.08, 0.06)  # rad off the view's side / bottom edge a cell must be to count as seeable (the camera model's
#                             error: house_twin's camera sits 2.8 cm left, the head lags its command)
REV_SIDE = 0.0  # m beyond the footprint's sides a straight reverse is checked over (nav-giveway2: a straight line sweeps
#                exactly the footprint's width -- MARGIN is the odometry's error over a *turn*; the reverse is sent with
#                w = 0, and a heading off the driven poses' shows in the exact test as floor outside them. With MARGIN
#                at the sides the base's own trail had no evidence 2 cm outside its width, and it could never back up)
REV_LOOK_M = 0.6  # m behind the rear edge the reverse check looks (nav-giveway2: the room is recomputed every tick and the
#                   0.15 m/s reverse stops in 0.07 m; DRIVEN_NEAR's kept poses cover a point this far behind)


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(ENV, "1") != "0"  # 12-18 user: on by default; =0 for the old behaviour


@dataclass
class SweepCheck:
    ok: bool
    unseen: int = 0  # cells in an unseen 2 x 2 block, in the sweep
    blind: int = 0  # ... of them no head pose can see from here
    look: Optional[Tuple[float, float]] = None  # (head yaw, pitch) to see the seeable ones
    why: str = ""


def seeable_mask(bxy: np.ndarray, z: float, cell: float) -> np.ndarray:
    """Which base-frame floor points some head pose sees (any yaw within the limit, at the sweep glance's lowest pitch,
    VIEW_MARGIN off the view's edges) and the floor watch keeps (ahead of base_link, FLOOR_SIDE a side)."""
    from roplay.runtime.navigation.floor_watch import FLOOR_SIDE
    from roplay.runtime.navigation.follow import HEAD_YAW_MAX
    from roplay.runtime.navigation.nav_gaze import CAM_FWD, CAM_HALF_H, CAM_HALF_V, cam_down

    seeable = np.zeros(len(bxy), bool)
    for yaw in np.linspace(-HEAD_YAW_MAX, HEAD_YAW_MAX, 13):  # (view_floor_mask with VIEW_MARGIN off the edges)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        dx, dy = bxy[:, 0] - CAM_FWD * cy_, bxy[:, 1] - CAM_FWD * sy_
        fw, sd = dx * cy_ + dy * sy_, -dx * sy_ + dy * cy_
        el = np.arctan2(z, np.hypot(fw, sd))
        seeable |= (fw > 0.05) & (np.abs(np.arctan2(sd, fw)) <= CAM_HALF_H - VIEW_MARGIN[0]) & \
            (el <= cam_down(SWEEP_PITCH_MAX) + CAM_HALF_V - VIEW_MARGIN[1])
    # (and in the floor watch's region: it keeps only what lies ahead of base_link, FLOOR_SIDE a side)
    return seeable & (bxy[:, 0] > cell / 2) & (np.abs(bxy[:, 1]) < FLOOR_SIDE - cell)


def _rev_lat(half: float) -> np.ndarray:
    """The reverse strip's lateral samples, GRID apart or less, 2 x DRIVEN_SHRINK inside its edges (the driven test
    shrinks the footprint by DRIVEN_SHRINK: the bare width's own edge is never "under" it; 1 cm is far below the 2 x 2
    block a thing must fill)."""
    h = half - 2 * DRIVEN_SHRINK
    return np.linspace(-h, h, int(math.ceil(2 * h / GRID)) + 1)


def _footprint_cells_inside(pose, cell: float, fp=FOOTPRINT) -> np.ndarray:
    """Odom cell indices (i, j) whose whole square lies under the footprint at `pose`."""
    f, b, s = fp
    xs = np.arange(-b, f + 1e-9, cell / 2)
    ys = np.arange(-s, s + 1e-9, cell / 2)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    c, sn = math.cos(pose[2]), math.sin(pose[2])
    wx = pose[0] + c * X.ravel() - sn * Y.ravel()
    wy = pose[1] + sn * X.ravel() + c * Y.ravel()
    ij = np.unique(np.floor(np.c_[wx, wy] / cell).astype(np.int64), axis=0)
    # the cell's four corners in the base frame, all inside the bare footprint
    corners = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    ok = np.ones(len(ij), bool)
    for dx, dy in corners:
        px, py = (ij[:, 0] + dx) * cell - pose[0], (ij[:, 1] + dy) * cell - pose[1]
        bx, by = c * px + sn * py, -sn * px + c * py
        ok &= (bx <= f) & (bx >= -b) & (np.abs(by) <= s)
    return ij[ok]


def _roll(x: float, y: float, th: float, v: float, w: float, t: float) -> Tuple[float, float, float]:
    """The unicycle from (x, y, th) after t s of (v, w)."""
    if abs(w) < 1e-9:
        return x + v * t * math.cos(th), y + v * t * math.sin(th), th
    th1 = th + w * t
    return x + (v / w) * (math.sin(th1) - math.sin(th)), y - (v / w) * (math.cos(th1) - math.cos(th)), th1


def swept_points(v: float, w: float, fp=FOOTPRINT, margin: Optional[float] = None, horizon: Optional[float] = None,
                 grid: float = GRID, min_angle: Optional[float] = None,
                 lead: Sequence[Tuple[float, float, float]] = ()) -> np.ndarray:
    """Base-frame sample points (GRID apart) of the area the footprint grown by `margin` sweeps over the turn guard's
    roll-out of (v, w), less the bare footprint now and the straight strip ahead of it (the forward corridor's)."""
    from roplay.runtime.navigation import turn_guard as tg

    margin = tg.SWEEP_MARGIN if margin is None else margin
    horizon = tg.SWEEP_S if horizon is None else horizon
    if abs(w) < 1e-6:
        return np.zeros((0, 2))
    f, b, s = fp
    T = max(horizon, (tg.SWEEP_MIN_ANGLE if min_angle is None else min_angle) / abs(w))
    # the twists already sent and not yet at the wheels (`lead`: (v, w, dt) each, oldest first) move the base first
    # (bench 12-18, proc 7: a turn slowed from 0.5 to 0.12 rad/s was checked for 0.1 rad, but the 0.5 still in flight
    # turned it on: a front corner met a box the slow turn's check never reached)
    poses = []
    x0 = y0 = th0 = 0.0
    for lv, lw, ldt in lead:
        for k in range(1, 4):
            poses.append(_roll(x0, y0, th0, lv, lw, ldt * k / 3))
        x0, y0, th0 = poses[-1]
    for k in range(1, SWEEP_N + 1):
        poses.append(_roll(x0, y0, th0, v, w, T * k / SWEEP_N))
    R = math.hypot(max(f, b) + margin, s + margin) + max(math.hypot(px, py) for px, py, _ in poses) + grid
    xs = np.arange(-R, R + 1e-9, grid)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    p = np.c_[X.ravel(), Y.ravel()]
    p = p[np.hypot(p[:, 0], p[:, 1]) <= R]
    now_in = (p[:, 0] < f) & (p[:, 0] > -b) & (np.abs(p[:, 1]) < s)
    strip = (p[:, 0] >= f) & (np.abs(p[:, 1]) < s + margin)
    p = p[~now_in & ~strip]
    hit = np.zeros(len(p), bool)
    for x, y, th in poses:
        c, sn = math.cos(th), math.sin(th)
        dx, dy = p[:, 0] - x, p[:, 1] - y
        bx, by = c * dx + sn * dy, -sn * dx + c * dy
        hit |= (bx < f + margin) & (bx > -b - margin) & (np.abs(by) < s + margin)
    return p[hit]


class SeenSweep:
    """The check (module doc) on a FloorFresh (nav_gaze: when each cell was in a frame, and seen clear), with the
    footprint's driven cells kept here. `check(t, pose, v, w)` -> SweepCheck; `mark_driven(t, pose)` every tick."""

    def __init__(self, fresh, gaze=None):
        self.fresh = fresh
        self.gaze = gaze  # (its camera model: the crouch / upright head, nav_gaze.GazeHead.cam)
        self.cell = fresh.cell
        self.driven: Dict[Tuple[int, int], float] = {}
        self._pruned = -math.inf
        self.stats = {"checks": 0, "held": 0, "blind": 0, "looks": 0}
        self.start: Optional[Tuple[float, float]] = None  # the motion loop's start position (odom)
        self._last_tick = -math.inf
        self._look: Optional[Tuple[float, Tuple[float, float, float]]] = None  # (since, pose) of the glance asked for
        self.poses = np.zeros((0, 4))  # (t, x, y, heading) the base stood at, POSE_STEP apart, DRIVEN_S back

    @property
    def cam(self):
        return getattr(self.gaze, "cam", None)

    def mark_driven(self, t: float, pose) -> None:
        if t - self._last_tick > NEW_LOOP_S:  # a new motion loop: its start circle (module doc, the GUESS)
            self.start = (float(pose[0]), float(pose[1]))
            c = self.cell
            n = int(math.ceil(START_R / c)) + 1
            i0, j0 = int(math.floor(pose[0] / c)), int(math.floor(pose[1] / c))
            occ = self.fresh.occ
            for i in range(i0 - n, i0 + n + 1):
                for j in range(j0 - n, j0 + n + 1):
                    if math.hypot((i + 0.5) * c - pose[0], (j + 0.5) * c - pose[1]) > START_R:
                        continue
                    to = occ.get((i, j))
                    if to is None or t - to > OCC_KEEP_S:
                        self.driven[(i, j)] = max(self.driven.get((i, j), -math.inf), t)
        self._last_tick = t
        if not len(self.poses) or math.dist(self.poses[-1, 1:3], pose[:2]) >= POSE_STEP[0] or \
                abs(math.remainder(pose[2] - self.poses[-1, 3], 2 * math.pi)) >= POSE_STEP[1]:
            self.poses = np.vstack([self.poses[self.poses[:, 0] >= t - DRIVEN_S] if len(self.poses) else self.poses,
                                    [[t, pose[0], pose[1], pose[2]]]])[-4000:]
        for i, j in _footprint_cells_inside(pose, self.cell).tolist():
            self.driven[(i, j)] = t
        if t - self._pruned > 5.0:
            self.driven = {k: v for k, v in self.driven.items() if t - v <= DRIVEN_S}
            self._pruned = t

    def _under_kept(self, wxy: np.ndarray, pose, t: Optional[float] = None) -> np.ndarray:
        """Which odom points lay under the footprint (shrunk DRIVEN_SHRINK) at one of the kept poses near the base, at
        most DRIVEN_S before `t` (nav-giveway2: the poses are pruned only when a new one is kept, so a base that stood
        still kept older ones as evidence)."""
        P = self.poses[np.hypot(self.poses[:, 1] - pose[0], self.poses[:, 2] - pose[1]) <= DRIVEN_NEAR]
        if t is not None:
            P = P[P[:, 0] >= t - DRIVEN_S]
        out = np.zeros(len(wxy), bool)
        if not len(P) or not len(wxy):
            return out
        f, b, s = (x - DRIVEN_SHRINK for x in FOOTPRINT)
        for k in range(0, len(P), 256):  # (chunks: points x poses)
            Q = P[k:k + 256]
            dx = wxy[:, 0:1] - Q[None, :, 1]
            dy = wxy[:, 1:2] - Q[None, :, 2]
            cq, sq = np.cos(Q[None, :, 3]), np.sin(Q[None, :, 3])
            bx, by = cq * dx + sq * dy, -sq * dx + cq * dy
            out |= ((bx < f) & (bx > -b) & (np.abs(by) < s)).any(axis=1)
        return out

    def evidence(self, t: float, key: Tuple[int, int], lately: bool = True) -> bool:
        """(lately False: seen clear and driven only -- nav-giveway2's reverse: seen lately is evidence because the
        floor watch's memory has what was there and the turn guard reads it, but that memory keeps only what lies ahead
        of base_link and a straight reverse isn't the turn guard's, so behind the base it is no evidence)"""
        fr = self.fresh
        ts = fr.fw_seen.get(key) if lately else None
        if ts is not None and t - ts[1] <= fr.fresh_s:  # (in two frames the floor watch folded in: confirmed there)
            return True
        tc = fr.clear.get(key)
        if tc is not None and t - tc <= SEEN_CLEAR_S:
            to = fr.occ.get(key)
            if to is None or to < tc:
                return True
        td = self.driven.get(key)
        return td is not None and t - td <= DRIVEN_S

    def _unseen(self, t: float, pose, wx: np.ndarray, wy: np.ndarray, lately: bool = True):
        """(keys, bad): each odom point's cell, and the cells without evidence that are part of a 2 x 2 block without
        evidence (module doc) among them."""
        keys = np.floor(np.c_[wx, wy] / self.cell).astype(np.int64)
        memo: Dict[Tuple[int, int], bool] = {}

        def ev(k):
            if k not in memo:
                memo[k] = self.evidence(t, k, lately)
            return memo[k]
        # a swept point has evidence when its cell has, or it lay under the footprint at a kept pose (exact: the cells
        # on the edge of an earlier sweep are never wholly under the footprint, so a cell test alone would hold every
        # second turn on the same spot)
        need = np.array([not ev((int(i), int(j))) for i, j in keys.tolist()], bool)
        if need.any() and len(self.poses):
            idx = np.nonzero(need)[0]
            # (the reverse only: kept poses at most DRIVEN_S old -- the turn's check as before, a finding: docs §11)
            need[idx[self._under_kept(np.c_[wx[idx], wy[idx]], pose, None if lately else t)]] = False
        cells = {tuple(k) for k in keys[need].tolist()}
        bad = set()
        for (i, j) in cells:
            for di, dj in ((0, 0), (-1, 0), (0, -1), (-1, -1)):  # every 2 x 2 block this cell is in
                blk = ((i + di, j + dj), (i + di + 1, j + dj), (i + di, j + dj + 1), (i + di + 1, j + dj + 1))
                if all(k in cells or not ev(k) for k in blk):
                    bad.add((i, j))
                    break
        return keys, bad

    def reverse_room(self, t: float, pose, max_m: float = REV_LOOK_M, margin: float = MARGIN,
                     side: float = REV_SIDE) -> float:
        """nav-giveway2: how far (m) the base can reverse straight back with everything its footprint sweeps (`margin`
        behind the rear edge, `side` beyond each side) on floor with evidence -- the turn's rule (module doc: seen
        lately, seen clear, driven, the start circle; the 2 x 2 block rule), on the strip behind the rear edge. `max_m`
        when all of it has."""
        _, b, s = FOOTPRINT
        xs = np.arange(-(b + margin + GRID / 2), -(b + margin + max_m) - 1e-9, -GRID)
        ys = _rev_lat(s + side)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        bx, by = X.ravel(), Y.ravel()
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        wx, wy = pose[0] + c * bx - sn * by, pose[1] + sn * bx + c * by
        _, bad = self._unseen(t, pose, wx, wy, lately=False)
        if not bad:
            return max_m
        # the rear edge (+ margin) reaches base-frame x at depth -x - b - margin: the room is up to the nearest part of
        # a cell without evidence inside the strip (each such cell's square, sampled every cell / 5 with its edges)
        u = np.linspace(0.0, 1.0, 6)
        U, V = np.meshgrid(u, u, indexing="ij")
        k = np.array(sorted(bad), float)
        qx = ((k[:, 0:1] + U.ravel()[None, :]) * self.cell).ravel() - pose[0]
        qy = ((k[:, 1:2] + V.ravel()[None, :]) * self.cell).ravel() - pose[1]
        qbx, qby = c * qx + sn * qy, -sn * qx + c * qy
        inside = (np.abs(qby) <= float(ys[-1]) + GRID / 2) & (qbx <= -b)
        if not inside.any():
            return max_m
        return max(0.0, min(max_m, float(np.min(-qbx[inside] - b - margin)) - self.cell / 5))

    def rear_look(self, t: float, pose, depth: float = REV_LOOK_M) -> Tuple[Optional[Tuple[float, float]], int, int]:
        """nav-giveway2: the strip `depth` m behind the rear edge without evidence -- (the head pose that sees all of
        it, or None), cells without evidence, of them no head pose can see (seeable_mask: the head's yaw limit, its
        lowest pitch, and the floor watch's region, which keeps only what lies ahead of base_link)."""
        from roplay.runtime.navigation.nav_gaze import CAM_Z, PITCH_UP, pitch_for_near

        _, b, s = FOOTPRINT
        xs = np.arange(-(b + MARGIN + GRID / 2), -(b + MARGIN + depth) - 1e-9, -GRID)
        ys = _rev_lat(s + REV_SIDE)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        wx = pose[0] + c * X.ravel() - sn * Y.ravel()
        wy = pose[1] + sn * X.ravel() + c * Y.ravel()
        _, bad = self._unseen(t, pose, wx, wy, lately=False)
        if not bad:
            return None, 0, 0
        k = np.array(sorted(bad), float)
        cx, cy = (k[:, 0] + 0.5) * self.cell - pose[0], (k[:, 1] + 0.5) * self.cell - pose[1]
        bxy = np.c_[c * cx + sn * cy, -sn * cx + c * cy]
        z = self.cam.z if self.cam is not None else CAM_Z
        see = seeable_mask(bxy, z, self.cell)
        n_blind = int(np.count_nonzero(~see))
        if n_blind:
            return None, len(bad), n_blind
        from roplay.runtime.navigation.follow import HEAD_YAW_MAX

        a = np.arctan2(bxy[:, 1], bxy[:, 0])
        yaw = max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, math.atan2(float(np.mean(np.sin(a))), float(np.mean(np.cos(a))))))
        kw = {} if self.cam is None else {"cam": self.cam}
        near = float(np.min(np.hypot(bxy[:, 0], bxy[:, 1])))
        return (yaw, max(PITCH_UP, min(SWEEP_PITCH_MAX, pitch_for_near(near - 0.05, z, **kw)))), len(bad), 0

    def check(self, t: float, pose, v: float, w: float, count: bool = True,
              lead: Sequence[Tuple[float, float, float]] = ()) -> SweepCheck:
        """(count False: a trial of a slower turn -- no stats, no glance bookkeeping; `lead`: the twists in flight)"""
        if abs(w) < W_MIN:
            return SweepCheck(True)
        if count:
            self.stats["checks"] += 1
        # (the turn guard's roll-out without its least angle: that one makes a slow trim look seconds ahead for LiDAR
        # points; the floor only needs what the base covers before the next ticks can stop it, SWEEP_S)
        pts = swept_points(v, w, margin=MARGIN, min_angle=0.0, lead=lead)
        if not len(pts):
            return SweepCheck(True)
        c, sn = math.cos(pose[2]), math.sin(pose[2])
        wx = pose[0] + c * pts[:, 0] - sn * pts[:, 1]
        wy = pose[1] + sn * pts[:, 0] + c * pts[:, 1]
        _, bad = self._unseen(t, pose, wx, wy)
        if not bad:
            if count:
                self._look = None
            return SweepCheck(True)
        if not count:
            return SweepCheck(False, len(bad))
        self.stats["held"] += 1
        # which of them a head pose could see from here (any yaw within the limit, at the lowest pitch)
        from roplay.runtime.navigation.follow import HEAD_YAW_MAX
        from roplay.runtime.navigation.nav_gaze import CAM_Z, PITCH_UP, pitch_for_near

        k = np.array(sorted(bad), float)
        cx, cy = (k[:, 0] + 0.5) * self.cell - pose[0], (k[:, 1] + 0.5) * self.cell - pose[1]
        bxy = np.c_[c * cx + sn * cy, -sn * cx + c * cy]
        lo = SWEEP_PITCH_MAX  # (the head's lowest for a sweep glance)
        z = self.cam.z if self.cam is not None else CAM_Z
        seeable = seeable_mask(bxy, z, self.cell)
        # a glance asked for LOOK_GIVEUP_S from (about) this pose that hasn't given these cells evidence: blind too
        if self._look is None or math.dist(self._look[1][:2], pose[:2]) > LOOK_MOVED[0] or \
                abs(math.remainder(pose[2] - self._look[1][2], 2 * math.pi)) > LOOK_MOVED[1]:
            self._look = (t, tuple(pose))
        if t - self._look[0] > LOOK_GIVEUP_S:
            seeable[:] = False
        n_blind = int(np.count_nonzero(~seeable))
        look = None
        if seeable.any() and not n_blind:  # (a glance only when it can free the turn: with floor no head pose sees in
            #                                  the way too, it would be a look down for nothing -- 12-17's complaint)
            s_ = bxy[seeable]
            yaw = math.atan2(float(np.mean(np.sin(np.arctan2(s_[:, 1], s_[:, 0])))),
                             float(np.mean(np.cos(np.arctan2(s_[:, 1], s_[:, 0])))))
            yaw = max(-HEAD_YAW_MAX, min(HEAD_YAW_MAX, yaw))
            near = float(np.min(np.hypot(s_[:, 0], s_[:, 1])))
            kw = {} if self.cam is None else {"cam": self.cam}
            pitch = max(PITCH_UP, min(lo, pitch_for_near(near - 0.05, z, **kw)))
            look = (yaw, pitch)
            self.stats["looks"] += 1
        if n_blind:
            self.stats["blind"] += 1
        return SweepCheck(False, len(bad), n_blind, look, "sweep" if look is not None else "sweep blind")


def driven_only() -> SeenSweep:
    """The check with no floor watch behind it (a driver without a gaze head: the twins): only the driven evidence --
    the footprint's kept poses and the motion loop's start circle -- ever counts."""
    from roplay.runtime.navigation.nav_gaze import FloorFresh

    return SeenSweep(FloorFresh())


def attach(driver, gaze) -> Optional[SeenSweep]:
    """ROPLAY_NAV_SEEN_SWEEP=1 on a driver with a gaze head (nav_gaze.attach): the check on its floor freshness, the
    floor watch's frames feeding the seen-clear cells. None when off or without a gaze / floor watch."""
    if not enabled() or gaze is None:
        return None
    fl = getattr(getattr(driver, "guard", None), "floor", None)
    if fl is None:
        return None
    ss = SeenSweep(gaze.fresh, gaze)
    fl.on_view = gaze.fresh.mark_clear
    driver.seen_sweep = ss
    return ss


__all__ = ["ENV", "SeenSweep", "SweepCheck", "attach", "enabled", "swept_points"]
