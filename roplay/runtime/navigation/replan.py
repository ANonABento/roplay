"""One replanning drive core for the base (nav5), with a goal that may move: follow-me is its first client, the blocked
drive's "go around" its second.

    core = ReplanCore(LiveCostmap(), Limits.ceiling())
    cmd = core.step(t, dt, pose, Goal((x, y), gap=PED_STOP, resume=PED_RESUME, keep_out=[(x, y, r)]), watch)
    follow = PlannedFollow(costmap, lim)        # FollowController's interface: start / step / stop / v / state

The pattern is Nav2's "follow a dynamic point" (docs.nav2.org, navigation2_dynamic_point_following): plan to the
moving target again and again, cut the path short by the follow gap, pursue the path. Pure and stepped like
`follow.FollowController` (no clock, no I/O): the same object runs in the twin bench (`replan_twin`) and on the robot
inside `real_nav`'s velocity loop (the dead-man, PAUSE / STOP, smart mode 2, our watches and the ceiling stay there).

**Planning** (`RoutePlanner`, on `costmap.LiveCostmap`): explore's Dijkstra (`explore.grid_dijkstra`) over the cells
DRIVE_INFLATE clear of anything, with explore's wall cost (`soft_cost`: a doorway is passed in its middle), **rooted at
the goal**: one field gives every cell's cost to the goal, so the route kept from last time can be priced against the
new one. Then thinned (Ramer-Douglas-Peucker, RDP_EPS: the staircase of cells gone, the doorway's middle kept within
4 cm) and cut GAP short of the goal **along the path** (not along the straight line).
- every 1 / REPLAN_HZ s; the old route is **kept** (extended from its end to where the goal is now) unless the new one
  is cheaper by KEEP_MARGIN or the old one is blocked (Nav2's oscillation between two ways round a thing).
- pursuit: `path_follow.PathFollower` (turns on the spot at sharp corners, slows to stop at the path's end).

**The recovery ladder** (the nav4 review's bug: held 0.7 m short of a door for 4 minutes, saying nothing). Held = the
core wants to move and the watch (or the turn guard) says no, or there is no route. Each step has a limit:
1. wait WAIT_S (someone walking through);
2. mark the blocker in the costmap (MARK_R, MARK_S) and plan again, at most REPLAN_TRIES times;
3. back up BACKUP_M along the way it came (only when the trail it drove lies straight behind it), plan again;
4. say the goal's ask line out loud and hold, planning again; still held after ASK_HOLD_S: the drive ends "blocked".
Getting PROGRESS_M nearer the goal than when the hold began starts the ladder over; a watch that flickers
on and off does not.

**PlannedFollow** adds to the core:
- the **direct shortcut**: the person seen and the straight line to them DIRECT_CLEAR clear of the costmap -> today's
  `FollowController` steering (no planning lag in open space); the core keeps planning beside it;
- the **head** stays on the person (FollowController's head yaw; `follow_head` slews it) while the body follows the path;
- the **lost person**: drive to the last-seen point (never past it toward someone unseen), look the way they were
  going, then the frontiers near that heading (the doorways and openings they may have taken), then LOST_LINE.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.base_limits import ARRIVE_POS, PED_RESUME, PED_STOP, TRACK_GATE, Limits
from roplay.runtime.navigation.costmap import MARK_R, MARK_S, PERSON_CLEAR_R, LiveCostmap
from roplay.runtime.navigation.explore import SOFT_R, TURN_CLEAR, clip_path, grid_dijkstra, soft_cost
from roplay.runtime.navigation.follow import (FOLLOWING, HOLDING, LOST, LOST_LINE, SEARCHING, SENSE_LAG, STOPPED,
                                              FollowCmd, FollowController, PersonTrack)
from roplay.runtime.navigation.path_follow import PathFollower, path_length
from roplay.runtime.navigation.places import Pose, wrap
from roplay.runtime.navigation.watch import FOOTPRINT, SIDE_MARGIN

FLAG_ENV = "ROPLAY_NAV_REPLAN"  # "1": follow-me drives by the planner and "go around" is offered (default off)

# --- planning ---------------------------------------------------------------------------------------------------------
DRIVE_INFLATE = FOOTPRINT[2] + 0.01  # m: a cell is standable when its clearance (cell centre to the nearest occupied
#   cell's centre) is over this: the half-width 0.33 + 1 cm. A wall's face lies anywhere in its cell, so a 0.8 m door
#   reads 0.375-0.425 at its middle (twin: at +3 cm it flickered shut with one LiDAR-noise cell, the route flipping
#   between the door and a dead end). Optimistic on purpose: the wall cost and the centring keep the route in the middle,
#   and the watch (strip 0.38) still holds the base where it truly doesn't fit -- then the ladder.
REPLAN_HZ = 2.0  # Hz: plans per second (brief: start at 2 Hz; replan_twin measures the ms)
SIDE_KEEP = 1.5  # m of cost: a new route round the other side of the base-goal line replaces the kept one only if cheaper
#                  by this (nav-smooth: equal sides of a box flipped every 0.5 s on LiDAR noise)
SIDE_EPS = 0.05  # m^2 per m of base-goal line: closer to the line than this a route has no side
KEEP_MARGIN = 0.30  # m of cost: a new route replaces the kept one only if cheaper by this (Nav2 oscillation: ~one base width
#                     of detour is not worth switching sides of a table for)
CREEP_M = 0.50  # m rolled straight on (watch ahead clear) to find room to turn: a doorway's depth + the base's length
CREEP_V = 0.10  # m/s while creeping (a third of the ceiling: BACKUP_SPEED's)
SNAP_M = 0.15  # m: route vertices this close to the base or the goal are dropped where the line past them is clear
REJOIN_M = 1.0  # m: a kept route's last metre is planned again to where the goal is now (else, with a goal that moves, its
#                 end piles up detours: the kept route grew dearer every replan and flipped -- unit test, nav5)
BLOCK_TOL = 0.05  # m (one cell): a kept route is blocked where its clearance falls this far under DRIVE_INFLATE
RDP_EPS = 0.04  # m: path thinning tolerance (under the 7 cm a side a 0.8 m door leaves)
ALIGN_TOL = math.radians(4)  # rad: a turn on the spot at a corner goes on until this close (path_follow.turn_to): 0.5 m on,
#                              4 deg is 3.5 cm sideways -- half the 7 cm a side of a 0.8 m door
TIGHT_TURN = math.radians(10)  # rad: a corner turning more than this where things are near (clearance under explore's
#   SOFT_R) is turned on the spot, not arced, where there is room to turn (TURN_CLEAR): the watch's strip looks straight
#   ahead along the heading, and an arc toward a corner points it at the wall beside the route (twin nav5: a 26 deg
#   corner 0.5 m from a hallway wall held the base). Where there's no room to turn (inside a doorway) it still arcs
CENTRE_BELOW = 0.60  # m: where the route passes closer than this to things on either side, it is moved to the middle of
#                      the gap (sub-cell: the grid's cell centres alone leave it up to 2.5 cm off)
CENTRE_STEP = 0.10  # m between the route's points re-centred
CENTRE_PROBE = 0.01  # m steps of the sideways probe for the gap's sides
CENTRE_MAX = 0.15  # m: a point is moved sideways at most this far
UNREACHED_M = DRIVE_INFLATE + 0.15  # m: the field's root further than this from the goal = the goal can't be reached (a
#   person against a wall roots ~0.15-0.35 m from them; behind a shut door, metres): treated as no route (the ladder)
START_FREE = 0.8  # x DRIVE_INFLATE: the base's own cells count as standable down to this clearance (explore's rule: it
#                   stands there; a door's jamb beside it mid-passage must not leave it with no route)
DIRECT_CLEAR = FOOTPRINT[2] + SIDE_MARGIN + 0.07  # m: the direct shortcut's line keeps this from anything (the watch's
#                     strip 0.38 + the 7 cm of a 0.8 m door: a doorway always goes by the path)
DIRECT_TURN_CLEAR = TURN_CLEAR  # m: and the base itself this clear (explore: the footprint's corners sweep 0.52 m as it
#   turns; the direct steering turns while it drives -- twin nav5: switched to direct half out of a 0.8 m door, the rear
#   corner swung into the jamb)
DIRECT_STEP = 0.05  # m between the direct line's samples (one cell)

# --- the recovery ladder ----------------------------------------------------------------------------------------------
WAIT_S = 2.0  # s held before the ladder acts (a person crossing at 1 m/s clears the 0.76 m strip in < 1 s + the
#               watch's 2 confirming sweeps each way)
REPLAN_TRIES = 2  # marked replans before backing up
BACKUP_M = 0.30  # m backed up along the trail (the brief; the stopping strip at 0.3 m/s is 0.155 m)
BACKUP_SPEED = 0.10  # m/s reversing (real_nav.BACKOFF_SPEED: a third of the ceiling, the rear strip is short)
BACKUP_TRAIL_OFF = 0.10  # m: the straight reverse line keeps this close to the trail driven (only cells just driven)
BACKUP_MAX_S = BACKUP_M / BACKUP_SPEED + 2.0  # s: a back-up gives up after this (the rear watch holding it)
MARK_POINT_R = 0.05  # m round each obstacle point that held the drive (one cell: the planner's inflation does the rest)
MARK_POINTS_MAX = 40  # points marked at most per hold (evenly picked)
MARK_DEPTH = 0.15  # m past the hit's distance whose strip points count as the blocker
TRAIL_STEP = 0.05  # m between the trail's points
TRAIL_KEEP_M = 2.0  # m of trail kept
ASK_HOLD_S = 30.0  # s held after the ask before the drive ends "blocked" (the person had time to come back / clear it)
PROGRESS_M = 0.30  # m nearer the goal (straight) than when the hold began: the ladder starts over (backing up and
#                    coming back to the same spot is no progress; a new, shorter route isn't either)
ARC_GUARD_W = 0.10  # rad/s: a twist turning faster than this, driving or not, is held to w = 0 by the driver while the
#   turn guard sees something inside the corners' circle (real_nav.TURN_SWEEP_R): at 0.1 rad/s the corners (0.52 m out)
#   swing 5 cm/s sideways, where the forward watch doesn't look (twin nav5: an arc at 0.5 rad/s by a hallway wall touched)
STALL_S = 3.0  # s commanding motion with the base not moving (STALL_M / STALL_YAW) counts as held: the vendor's smart
#   mode stops ~0.40 m short of a box on its own (robot 12-15), where our watch may not -- else a silent hold
STALL_M = 0.02  # m ...
STALL_YAW = math.radians(2)  # rad ... moved less than these since the wish began
MOVE_EPS = 0.02  # m/s: a command under this is no wish to move

ASK_FOLLOW = "I can't get through here. Can you come back, or move what's in the way?"
ASK_GOAL = "I can't get around it. Can you move what's in the way?"

# --- the lost person --------------------------------------------------------------------------------------------------
LOST_AFTER = SENSE_LAG * 1.5  # s unseen: lost (follow's own rule: one missed head frame)
SEEK_REACHED = 0.30  # m from the last-seen point: there
LOOK_S = 2.0  # s turned toward where they were going, watching, at each look
LOOK_TOL = math.radians(10)  # rad: facing that way
K_LOOK = 1.5  # 1/s: turn rate per rad while looking (follow.K_TURN)
SEARCH_R = 3.0  # m round the last-seen point where frontiers are searched
SEARCH_CONE = math.radians(60)  # rad either side of their last heading
SEARCH_POINTS = 2  # frontiers visited at most
SEARCH_BUDGET_S = 30.0  # s from unseen to LOST_LINE (today: 5 s turning on the spot)
WALK_SEEN = 0.2  # m/s: slower than this the track's speed gives no heading (look toward the last-seen point instead)
REACQUIRE_R = SEARCH_R + TRACK_GATE  # m: lost, a person seen this close to the last-seen point is taken back

# states
DRIVING, WAITING, REPLANNING, BACKING, ASKING, DONE, BLOCKED = (
    "driving", "waiting", "replanning", "backing", "asking", "done", "blocked")
SEEKING, LOOKING = "seeking", "looking"
CREEPING = "creeping"


@dataclass
class Goal:
    """What the core drives to this tick. `gap`: stop this far short of xy along the path; `resume`: start again only
    once the path is longer than this (hysteresis; 0: always); `yaw`: face it at the end (gap 0 only); `keep_out`:
    discs left free in the costmap (the followed person); a new `tag` is a new goal (plan at once, the ladder reset)."""
    xy: Tuple[float, float]
    gap: float = 0.0
    resume: float = 0.0
    yaw: Optional[float] = None
    keep_out: Tuple[Tuple[float, float, float], ...] = ()
    tag: str = ""
    ask: str = ASK_GOAL


@dataclass
class Watch:
    """The driver's latest watch verdicts: stop ahead (and how far), stop behind, no room to turn (the turn guard,
    checked every LiDAR sweep whatever was asked: the core needs it while it isn't turning, too)."""
    stop: bool = False
    distance: Optional[float] = None
    rear_stop: bool = False
    turn_blocked: bool = False
    points: Optional[np.ndarray] = None  # base frame xy of what held it (the obstacle points in the strip, near the hit)


@dataclass
class DriveCmd:
    v: float
    w: float
    state: str
    say: Optional[str] = None
    turn: float = 0.0  # rad still to turn on the spot (the driver's turn guard)
    done: bool = False
    status: str = ""  # with done: done / blocked
    why: str = ""
    left: Optional[float] = None  # m of path to the goal (before the gap cut)


# --- the planner ------------------------------------------------------------------------------------------------------
@dataclass
class Field:
    clear: np.ndarray
    stand: np.ndarray
    soft: np.ndarray
    D: np.ndarray
    pred: np.ndarray
    idx: np.ndarray
    nodes: Tuple[np.ndarray, np.ndarray]
    root: Tuple[int, int]
    ms: float


class RoutePlanner:
    """Cost-to-goal fields on the costmap window and the routes they give (pure)."""

    def __init__(self, cm: LiveCostmap, inflate: float = DRIVE_INFLATE):
        self.cm, self.inflate = cm, inflate
        # nav-goto2: (clearance, extra cost per m) -- cells standable but under that clearance cost this much more (go_to's
        # planned drive: the smart mode's envelope; a door narrower than it is taken only when there is no other way)
        self.prefer: Optional[Tuple[float, float]] = None

    def field(self, occ: np.ndarray, start_xy, goal_xy) -> Optional[Field]:
        """The field rooted at the standable cell nearest the goal in the start's own connected area; None: the start
        or the goal is outside the window, or nothing standable joins them."""
        t0 = time.perf_counter()
        cm, res = self.cm, self.cm.res
        s = cm.cell(np.array(start_xy[:2]))
        g = cm.cell(np.array(goal_xy[:2]))
        if not cm.inside(s) or not cm.inside(g):
            return None
        clear = ndimage.distance_transform_edt(~occ) * res
        stand = clear > self.inflate
        r = int(math.ceil(self.inflate / res)) + 1
        sx, sy = int(s[0]), int(s[1])
        a0, a1, b0, b1 = max(0, sx - r), sx + r + 1, max(0, sy - r), sy + r + 1
        stand[a0:a1, b0:b1] |= clear[a0:a1, b0:b1] > self.inflate * START_FREE
        stand[sx, sy] = True
        lab, _ = ndimage.label(stand, structure=np.ones((3, 3)))
        mine = lab == lab[sx, sy]
        ii, jj = np.nonzero(mine)
        k = int(np.argmin((ii - g[0]) ** 2 + (jj - g[1]) ** 2))
        root = (int(ii[k]), int(jj[k]))
        soft = soft_cost(clear, self.inflate)
        if self.prefer is not None:
            soft = soft + self.prefer[1] * (clear < self.prefer[0])
        D, pred, idx, nodes = grid_dijkstra(mine, soft, root, res)
        return Field(clear, mine, soft, D, pred, idx, nodes, root, (time.perf_counter() - t0) * 1e3)

    def cells_from(self, f: Field, xy) -> Optional[List[Tuple[float, float]]]:
        """The route (cell centres) from xy to the field's root, or None (xy not on the field)."""
        c = self.cm.cell(np.array(xy[:2]))
        if not self.cm.inside(c):
            return None
        k = int(f.idx[c[0], c[1]])
        if k < 0 or not np.isfinite(f.D[c[0], c[1]]):
            return None
        ii, jj = f.nodes
        out = []
        while k >= 0:
            out.append(tuple(self.cm.centre((ii[k], jj[k]))))
            k = int(f.pred[k])
        return out

    def cost_to_go(self, f: Field, xy) -> float:
        c = self.cm.cell(np.array(xy[:2]))
        return float(f.D[c[0], c[1]]) if self.cm.inside(c) else math.inf

    def _samples(self, path: Sequence[Tuple[float, float]]):
        pts = []
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(math.dist(a, b) / (self.cm.res * 0.5)))
            pts.append(np.c_[np.linspace(a[0], b[0], n, endpoint=False), np.linspace(a[1], b[1], n, endpoint=False)])
        if path:
            pts.append(np.array([path[-1]], float))
        return np.vstack(pts) if pts else np.zeros((0, 2))

    def path_cost(self, f: Field, path: Sequence[Tuple[float, float]]) -> float:
        """The route's cost on this field's wall cost (inf where it leaves the window)."""
        if len(path) < 2:
            return 0.0
        xy = self._samples(path)
        ij = self.cm.cell(xy)
        if not np.all(self.cm.inside(ij)):
            return math.inf
        step = path_length(path) / max(1, len(xy) - 1)
        return float(f.soft[ij[:, 0], ij[:, 1]].sum() * step)

    def blocked(self, f: Field, path: Sequence[Tuple[float, float]], skip_m: float = 0.0) -> bool:
        """Does the route pass closer than DRIVE_INFLATE - BLOCK_TOL to anything (after its first skip_m: the base's own
        spot)?"""
        if len(path) < 2:
            return False
        xy = self._samples(path)
        d0 = np.hypot(xy[:, 0] - path[0][0], xy[:, 1] - path[0][1])
        xy = xy[d0 > skip_m]
        if not len(xy):
            return False
        ij = self.cm.cell(xy)
        ok = self.cm.inside(ij)
        if not np.all(ok):
            return True
        return bool(np.any(f.clear[ij[:, 0], ij[:, 1]] < self.inflate - BLOCK_TOL))

    def line_clear(self, f: Field, a, b, clear: float) -> bool:
        n = max(2, int(math.dist(a[:2], b[:2]) / DIRECT_STEP) + 1)
        xy = np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)]
        ij = self.cm.cell(xy)
        if not np.all(self.cm.inside(ij)):
            return False
        return bool(np.all(f.clear[ij[:, 0], ij[:, 1]] > clear))


def strip_points(pts_base: np.ndarray, distance: Optional[float], direction: Tuple[float, float] = (1.0, 0.0),
                 depth: float = MARK_DEPTH) -> np.ndarray:
    """The obstacle points (base frame xy) the watch's strip test would meet within `distance` + depth: what held the
    drive, for the ladder's mark (watch.travel_to_contact, the watch's own footprint and side margin)."""
    from roplay.runtime.navigation.watch import travel_to_contact

    p = np.asarray(pts_base, float).reshape(-1, 2)
    if not len(p) or distance is None:
        return np.zeros((0, 2))
    t = travel_to_contact(p, direction)
    return p[np.isfinite(t) & (t <= distance + depth)]


def route_side(route: Sequence[Tuple[float, float]], pose: Pose, goal_xy: Tuple[float, float]) -> int:
    """Which side of the straight line from the base to the goal a route mostly runs: +1 left, -1 right, 0 on it
    (SIDE_EPS m^2 of signed area between them, its inner vertices)."""
    ax, ay = pose[0], pose[1]
    gx, gy = goal_xy
    area = 0.0
    pts = list(route)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        c0 = (gx - ax) * (y0 - ay) - (gy - ay) * (x0 - ax)
        c1 = (gx - ax) * (y1 - ay) - (gy - ay) * (x1 - ax)
        area += 0.5 * (c0 + c1) * math.dist((x0, y0), (x1, y1))
    L = max(math.dist((ax, ay), (gx, gy)), 1e-6)
    area /= L
    return 0 if abs(area) < SIDE_EPS else (1 if area > 0 else -1)


def rdp(path: Sequence[Tuple[float, float]], eps: float = RDP_EPS) -> List[Tuple[float, float]]:
    """Ramer-Douglas-Peucker: the fewest vertices that keep every dropped point within eps of the line kept."""
    pts = [tuple(p) for p in path]
    if len(pts) <= 2:
        return pts
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        (ax, ay), (bx, by) = pts[i], pts[j]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        best, k_best = -1.0, -1
        for k in range(i + 1, j):
            px, py = pts[k]
            d = abs(dy * (px - ax) - dx * (py - ay)) / L if L > 1e-9 else math.hypot(px - ax, py - ay)
            if d > best:
                best, k_best = d, k
        if best > eps:
            keep[k_best] = True
            stack += [(i, k_best), (k_best, j)]
    return [p for p, k in zip(pts, keep) if k]


def cut_short(path: Sequence[Tuple[float, float]], gap: float) -> List[Tuple[float, float]]:
    """The path less its last `gap` metres (along it); at least its first point."""
    L = path_length(path)
    if L <= gap:
        return [tuple(path[0])]
    return clip_path(list(path), L - gap)


# --- the core ---------------------------------------------------------------------------------------------------------
class ReplanCore:
    """See the module doc. `ms`: every plan's milliseconds (the bench's p50 / p90)."""

    def __init__(self, cm: LiveCostmap, lim: Limits = Limits.ceiling(), replan_hz: float = REPLAN_HZ,
                 inflate: float = DRIVE_INFLATE):
        self.cm, self.lim = cm, lim
        self.planner = RoutePlanner(cm, inflate)
        self.period = 1.0 / replan_hz
        self.ms: List[float] = []
        self.events: List[str] = []
        self.field: Optional[Field] = None
        self.route: Optional[List[Tuple[float, float]]] = None  # the full route to the goal (thinned)
        self.fol: Optional[PathFollower] = None
        self.tag: Optional[str] = None
        self.next_plan = -math.inf
        self.moving = False
        self.trail: List[Tuple[float, float]] = []
        self._still: Optional[Tuple[float, Pose]] = None
        self._creep_from: Optional[Tuple[float, float]] = None  # (since, pose) while it asks to move and the base doesn't
        self._reset_ladder(None)
        self.asked = False

    # --- the ladder's bookkeeping ------------------------------------------------------------------------------------
    def _reset_ladder(self, pose: Optional[Pose]) -> None:
        self.held_s = 0.0
        self.level = 0  # 0 driving, 1..REPLAN_TRIES marked replans done, then BACKING, then ASKING
        self.episode_at: Optional[Tuple[float, float]] = None
        self.episode_left: Optional[float] = None  # m (straight) to the goal when the hold began
        self.backing: Optional[Tuple[float, float, float]] = None  # (x, y, t0) while backing up
        self.backed = False
        self.ask_t: Optional[float] = None
        self.asked = False

    def _note(self, s: str) -> None:
        self.events.append(s)

    def _trail_add(self, pose: Pose) -> None:
        if not self.trail or math.dist(self.trail[-1], pose[:2]) >= TRAIL_STEP:
            self.trail.append(tuple(pose[:2]))
            n_keep = int(TRAIL_KEEP_M / TRAIL_STEP)
            if len(self.trail) > n_keep:
                del self.trail[:-n_keep]

    def _backup_ok(self, pose: Pose) -> bool:
        """Straight back BACKUP_M stays on the trail the base's centre just drove (every point within BACKUP_TRAIL_OFF of
        it): only cells it has just driven through."""
        if len(self.trail) < 2:
            return False
        tr = np.asarray(self.trail, float)
        a, b = tr[:-1], tr[1:]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        for d in np.arange(TRAIL_STEP, BACKUP_M + 1e-9, TRAIL_STEP):
            p = np.array([pose[0] - d * c, pose[1] - d * s_])
            f = np.clip(((p - a) * ab).sum(1) / L2, 0.0, 1.0)
            if float(np.min(np.hypot(*(a + f[:, None] * ab - p).T))) > BACKUP_TRAIL_OFF:
                return False
        return True

    # --- planning ----------------------------------------------------------------------------------------------------
    def plan(self, t: float, pose: Pose, goal: Goal, force: bool = False) -> None:
        t0 = time.perf_counter()
        gxy = self.cm.fit(pose[:2], goal.xy)
        occ = self.cm.occupied(t, goal.keep_out)
        f = self.planner.field(occ, pose, gxy)
        self.field = f
        self.next_plan = t + self.period
        if f is None:
            self.route, self.fol = None, None
            self.ms.append((time.perf_counter() - t0) * 1e3)
            return
        new = self.planner.cells_from(f, pose)
        if new is not None and math.dist(self.cm.centre(f.root), gxy) > UNREACHED_M:
            new = None  # (the nearest standable cell to it is elsewhere: shut off)
        if new is None:
            self.route, self.fol = None, None
            self.ms.append((time.perf_counter() - t0) * 1e3)
            return
        new = [tuple(pose[:2])] + new[1:]
        chosen = new
        if self.route is not None and self.fol is not None and not force and len(self.route) >= 2:
            old = self._remaining(pose)
            if old is not None and path_length(old) > REJOIN_M:
                old = clip_path(old, path_length(old) - REJOIN_M)  # (its last metre is re-planned to the goal now)
            if old is not None and not self.planner.blocked(f, old, skip_m=DRIVE_INFLATE):
                tail = self.planner.cells_from(f, old[-1])
                if tail is not None:
                    old_cost = self.planner.path_cost(f, old) + self.planner.cost_to_go(f, old[-1])
                    new_cost = self.planner.cost_to_go(f, pose)
                    # nav-smooth: a new route round the other side of what's ahead must be a lot cheaper (twin
                    # around_box: the side flipped every replan for 26 s, the base turning left, right, left on the spot)
                    other = route_side(new, pose, gxy) * route_side(self.route, pose, gxy) < 0
                    if new_cost > old_cost - (SIDE_KEEP if other else KEEP_MARGIN):
                        chosen = old + tail[1:]
        route = rdp(self.centred(f, rdp(chosen)))
        gx, gy = gxy
        if math.dist(route[-1], (gx, gy)) > 1e-6:
            route = route + [(gx, gy)]  # (to the goal itself: the gap is measured to it; the cut drops this leg)
        route = self._snap_ends(f, route)
        self.route = route
        self._new_follower(goal)
        self.ms.append((time.perf_counter() - t0) * 1e3)

    def _snap_ends(self, f: Field, route: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Drop the vertices within SNAP_M of the base and of the goal where the straight line past them stays as clear:
        a cell centre a few cm off the base or the goal is a corner the follower would stop and turn at for nothing
        (twin nav5: spinning on the spot at the start and at the goal)."""
        def ok(a, b) -> bool:
            n = max(2, int(math.dist(a, b) / (self.cm.res * 0.5)) + 1)
            ij = self.cm.cell(np.c_[np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)])
            if not np.all(self.cm.inside(ij)):
                return False
            return bool(np.all(f.clear[ij[:, 0], ij[:, 1]] > self.planner.inflate * START_FREE))
        while len(route) > 2 and math.dist(route[0], route[1]) < SNAP_M and ok(route[0], route[2]):
            del route[1]
        while len(route) > 2 and math.dist(route[-1], route[-2]) < SNAP_M and ok(route[-3], route[-1]):
            del route[-2]
        return route

    def centred(self, f: Field, route: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """The route moved to the middle of every narrow gap it passes (CENTRE_BELOW): at points every CENTRE_STEP, probe
        sideways on the occupied cells for the gap's two sides and move the point halfway between (at most CENTRE_MAX,
        and only where both sides are found and the moved point stays standable). The first point (the base) stays."""
        if len(route) < 2:
            return list(route)
        cm = self.cm
        occ = f.clear <= cm.res * 0.5  # (the occupied cells themselves: their clearance is 0)
        out = [tuple(route[0])]
        narrow: set = set()
        for a, b in zip(route[:-1], route[1:]):
            L = math.dist(a, b)
            n = max(1, int(L / CENTRE_STEP))
            ux, uy = (b[0] - a[0]) / max(L, 1e-9), (b[1] - a[1]) / max(L, 1e-9)
            nx, ny = -uy, ux
            for k in range(1, n + 1):
                fr = k / n
                p = (a[0] + fr * (b[0] - a[0]), a[1] + fr * (b[1] - a[1]))
                c = cm.cell(np.array(p))
                if not cm.inside(c) or f.clear[c[0], c[1]] >= CENTRE_BELOW:
                    out.append(p)
                    continue
                side = []
                for sgn in (1.0, -1.0):
                    d = np.arange(CENTRE_PROBE, CENTRE_BELOW + CENTRE_MAX, CENTRE_PROBE)
                    q = cm.cell(np.c_[p[0] + sgn * nx * d, p[1] + sgn * ny * d])
                    ok = cm.inside(q)
                    hit = np.zeros(len(d), bool)
                    hit[ok] = occ[q[ok, 0], q[ok, 1]]
                    side.append(float(d[np.argmax(hit)]) if hit.any() else None)
                if side[0] is None or side[1] is None:
                    out.append(p)
                    continue
                shift = max(-CENTRE_MAX, min(CENTRE_MAX, (side[0] - side[1]) / 2))
                q = (p[0] + nx * shift, p[1] + ny * shift)
                qc = cm.cell(np.array(q))
                out.append(q if cm.inside(qc) and f.clear[qc[0], qc[1]] >= f.clear[c[0], c[1]] - cm.res else p)
                narrow.add(len(out) - 1)
        return self._straighten(out, narrow)

    @staticmethod
    def _straighten(pts: List[Tuple[float, float]], narrow: set) -> List[Tuple[float, float]]:
        """Each run of re-centred points (a doorway, a gap) put on one straight line (total least squares): the gap's
        middle averaged over its length, no 5 cm jogs from single probes for the follower to steer at (twin nav5: a jog
        inside a doorway turned the base where the turn guard then held it)."""
        out = list(pts)
        runs, cur = [], []
        for i in range(len(pts)):
            if i in narrow:
                cur.append(i)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 3:
                continue
            P = np.array([pts[i] for i in run])
            m = P.mean(0)
            _, _, vt = np.linalg.svd(P - m)
            u = vt[0]
            for i, q in zip(run, P):
                out[i] = tuple(m + u * float(np.dot(q - m, u)))
        return out

    def _remaining(self, pose: Pose) -> Optional[List[Tuple[float, float]]]:
        """The kept route from the base's projection on it to its end (before the goal leg)."""
        if self.route is None or len(self.route) < 2:
            return None
        best, bi, bf = math.inf, 0, 0.0
        for i, (a, b) in enumerate(zip(self.route[:-1], self.route[1:])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            f = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((pose[0] - a[0]) * dx + (pose[1] - a[1]) * dy) / L2))
            d = math.hypot(a[0] + f * dx - pose[0], a[1] + f * dy - pose[1])
            if d < best:
                best, bi, bf = d, i, f
        if best > DRIVE_INFLATE:  # off the route (backed up, swerved): not kept
            return None
        a, b = self.route[bi], self.route[bi + 1]
        out = [tuple(pose[:2]), (a[0] + bf * (b[0] - a[0]), a[1] + bf * (b[1] - a[1]))] + list(self.route[bi + 1:-1])
        return out if len(out) >= 2 else None

    def _new_follower(self, goal: Goal) -> None:
        drive = cut_short(self.route, goal.gap) if goal.gap > 0 else list(self.route)
        if len(drive) < 2:
            drive = [drive[0], drive[0]]
        turning = self.fol._turning if self.fol is not None else False
        tight = []
        f = self.field
        for k in range(1, len(drive) - 1):
            (ax, ay), (bx, by), (cx, cy) = drive[k - 1], drive[k], drive[k + 1]
            turn = abs(wrap(math.atan2(cy - by, cx - bx) - math.atan2(by - ay, bx - ax)))
            c = self.cm.cell(np.array(drive[k]))
            if turn > TIGHT_TURN and f is not None and self.cm.inside(c) and TURN_CLEAR <= f.clear[c[0], c[1]] < SOFT_R:
                tight.append(k)
        self.fol = PathFollower(drive, self.lim, goal.yaw if goal.gap <= 0 else None, turn_to=ALIGN_TOL, sharp_at=tight)
        self.fol._turning = turning  # (a turn on the spot carries on across a replan)

    def left(self, pose: Pose) -> Optional[float]:
        """Path length from the base to the goal along the route."""
        if self.route is None:
            return None
        rem = self._remaining(pose)
        if rem is None:
            return path_length([tuple(pose[:2])] + list(self.route[1:]))
        return path_length(rem) + math.dist(rem[-1], self.route[-1])

    # --- one tick ----------------------------------------------------------------------------------------------------
    def _creep_ok(self, pose: Pose) -> bool:
        """May it roll on straight (no room to turn)? At most CREEP_M from where the creep began."""
        if self._creep_from is None:
            self._creep_from = tuple(pose[:2])
        return math.dist(self._creep_from, pose[:2]) < CREEP_M

    def update_plan(self, t: float, pose: Pose, goal: Goal) -> None:
        """A new goal (tag): plan now, the ladder reset; else plan again when due."""
        if goal.tag != self.tag:
            self.tag, self.moving = goal.tag, False
            self._reset_ladder(pose)
            self.route, self.fol = None, None
            self.plan(t, pose, goal, force=True)
        elif t >= self.next_plan:
            self.plan(t, pose, goal)

    def step(self, t: float, dt: float, pose: Pose, goal: Goal, watch: Optional[Watch] = None) -> DriveCmd:
        watch = watch or Watch()
        self._trail_add(pose)
        self.update_plan(t, pose, goal)
        if self.episode_at is not None and self.backing is None and self.episode_left is not None and \
                math.dist(pose[:2], goal.xy) <= self.episode_left - PROGRESS_M:
            if self.level or self.asked:
                self._note(f"t={t:.1f} {PROGRESS_M} m nearer the goal: the ladder starts over")
            self._reset_ladder(pose)

        # asked and still not on its way ASK_HOLD_S later: blocked on time, whether this tick is a held one or not (a
        # stall is only seen every STALL_S: the end came up to 3 s late -- nav-smooth)
        if self.asked and self.ask_t is not None and t - self.ask_t >= ASK_HOLD_S and self.backing is None:
            return DriveCmd(0.0, 0.0, BLOCKED, done=True, status="blocked",
                            why=f"{getattr(self, '_why', None) or 'held'}: still in the way {ASK_HOLD_S:.0f} s after I asked")

        # backing up (ladder step 3) runs on its own
        if self.backing is not None:
            bx, by, b0 = self.backing
            if math.dist((bx, by), pose[:2]) >= BACKUP_M or watch.rear_stop or t - b0 > BACKUP_MAX_S:
                self._note(f"t={t:.1f} backed up {math.dist((bx, by), pose[:2]):.2f} m"
                           + (" (the rear watch stopped it)" if watch.rear_stop else ""))
                self.backing, self.backed = None, True
                self.held_s = 0.0
                self.plan(t, pose, goal, force=True)
                return DriveCmd(0.0, 0.0, REPLANNING)
            return DriveCmd(-BACKUP_SPEED, 0.0, BACKING)

        L = self.left(pose)
        if self.fol is None or L is None:
            cmd = DriveCmd(0.0, 0.0, WAITING, why="no route")
            wish = True
        else:
            if goal.resume > 0:
                if L > goal.resume:
                    self.moving = True
                elif L <= goal.gap + ARRIVE_POS:
                    self.moving = False
            else:
                self.moving = True
            if not self.moving:
                self.held_s = 0.0
                return DriveCmd(0.0, 0.0, HOLDING, left=L)
            c = self.fol.step(pose, watch.distance if watch.distance is not None else math.inf)
            if c.done:
                if goal.gap <= 0:
                    return DriveCmd(0.0, 0.0, DONE, done=True, status="done", why="arrived", left=L)
                self.held_s = 0.0
                return DriveCmd(0.0, 0.0, HOLDING, left=L)
            cmd = DriveCmd(c.vx, c.wz, DRIVING, turn=c.turn, left=L)
            if c.vx <= MOVE_EPS and abs(c.wz) > ARC_GUARD_W and watch.turn_blocked and not watch.stop and \
                    self._creep_ok(pose):
                # no room to turn here (a doorway, a gap): roll straight on until there is, the watch ahead clear
                cmd = DriveCmd(CREEP_V, 0.0, CREEPING, turn=c.turn, left=L)
            else:
                self._creep_from = None
            wish = cmd.v > MOVE_EPS or abs(cmd.w) > ARC_GUARD_W
        # held: what it asks for is what the driver refuses (the same tests: the watch ahead, the turn guard)
        held = wish and (cmd.why == "no route" or (cmd.v > MOVE_EPS and watch.stop) or
                         (cmd.v <= MOVE_EPS and abs(cmd.w) > ARC_GUARD_W and watch.turn_blocked))
        stalled = False
        if wish and cmd.why != "no route":
            if self._still is None or math.dist(self._still[1][:2], pose[:2]) > STALL_M or \
                    abs(wrap(self._still[1][2] - pose[2])) > STALL_YAW:
                self._still = (t, pose)
            stalled = t - self._still[0] >= STALL_S
        else:
            self._still = None
        if stalled and not held:
            held, cmd.why = True, "not moving"
            cmd = DriveCmd(0.0, 0.0, cmd.state, turn=cmd.turn, left=cmd.left, why="the base isn't moving")
        if not held:  # (inside a hold episode the held time is kept: a watch that flickers on and off must not reset
            #           the ladder -- only PROGRESS_M moved does; after an ask, likewise)
            if self.episode_at is None:
                self.held_s = 0.0
            return cmd
        return self._ladder(t, dt, pose, goal, watch, cmd)

    def _ladder(self, t: float, dt: float, pose: Pose, goal: Goal, watch: Watch, cmd: DriveCmd) -> DriveCmd:
        if self.episode_at is None:
            self.episode_at = tuple(pose[:2])
            self.episode_left = math.dist(pose[:2], goal.xy)
        self.held_s += dt
        why = cmd.why or ("something ahead" if watch.stop else "no room to turn")
        self._why = why
        if cmd.why == "the base isn't moving":
            self.held_s = max(self.held_s, WAIT_S - dt)  # (the stall was the wait: the next step at once)
        if self.held_s + dt >= WAIT_S or self.asked:
            self._still = None  # (a ladder step: the stall clock starts again)
        if self.asked:
            if self.ask_t is not None and t - self.ask_t >= ASK_HOLD_S:
                return DriveCmd(0.0, 0.0, BLOCKED, done=True, status="blocked",
                                why=f"{why}: still in the way {ASK_HOLD_S:.0f} s after I asked")
            if t >= self.next_plan:
                self.plan(t, pose, goal, force=True)
            return DriveCmd(0.0, 0.0, ASKING, why=why)
        if self.held_s < WAIT_S:
            return DriveCmd(0.0, 0.0, WAITING, why=why)
        self.held_s = 0.0
        if self.level < REPLAN_TRIES:
            self.level += 1
            if watch.points is not None and len(watch.points):
                pts = np.asarray(watch.points, float)
                pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), MARK_POINTS_MAX)).astype(int)]
                c, s_ = math.cos(pose[2]), math.sin(pose[2])
                for u, v in pts:
                    self.cm.mark((pose[0] + c * u - s_ * v, pose[1] + s_ * u + c * v), MARK_POINT_R, t + MARK_S)
                self._note(f"t={t:.1f} held {WAIT_S:.0f} s: marked the blocker ({len(pts)} points, "
                           f"{watch.distance or 0:.2f} m ahead), replanning")
            elif watch.stop and watch.distance is not None:
                d = FOOTPRINT[0] + watch.distance + MARK_R * 0.5
                at = (pose[0] + d * math.cos(pose[2]), pose[1] + d * math.sin(pose[2]))
                self.cm.mark(at, MARK_R, t + MARK_S)
                self._note(f"t={t:.1f} held {WAIT_S:.0f} s: marked the blocker at ({at[0]:.2f}, {at[1]:.2f}), replanning")
            else:
                self._note(f"t={t:.1f} held {WAIT_S:.0f} s ({why}): replanning")
            self.plan(t, pose, goal, force=True)
            return DriveCmd(0.0, 0.0, REPLANNING, why=why)
        if not self.backed and self._backup_ok(pose):
            self._note(f"t={t:.1f} still held: backing up {BACKUP_M} m along the trail")
            self.backing = (pose[0], pose[1], t)
            return DriveCmd(-BACKUP_SPEED, 0.0, BACKING, why=why)
        self.backed = True
        self.asked, self.ask_t = True, t
        self._note(f"t={t:.1f} still held: asking ({why})")
        return DriveCmd(0.0, 0.0, ASKING, say=goal.ask, why=why)


# --- follow-me by the planner -----------------------------------------------------------------------------------------
class PlannedFollow:
    """`follow.FollowController`'s interface (start / step / stop / v / state / track), driven by the core.
    `step(t, dt, pose, seen, watch)` -> FollowCmd (with `.done` / `.status` / `.why` when the core ends the drive)."""

    uses_watch = True  # real_nav: pass the last tick's Watch

    def __init__(self, cm: LiveCostmap, lim: Limits = Limits.ceiling(), replan_hz: float = REPLAN_HZ):
        self.cm, self.lim = cm, lim
        self.fc = FollowController(lim)
        self.core = ReplanCore(cm, lim, replan_hz)
        self.state = FOLLOWING
        self.why: Optional[str] = None
        self.mode = "direct"
        self.phase = FOLLOWING  # following / seeking / looking / searching / lost
        self._lost_said = False
        self._look_t = 0.0
        self._search: List[Tuple[float, float]] = []
        self._search_i = 0
        self._last: Optional[Tuple[float, float]] = None
        self._heading: Optional[float] = None
        self.modes: dict = {"direct": 0, "path": 0, "lost": 0}  # ticks per mode (the bench)
        self._v = 0.0

    @property
    def track(self) -> Optional[PersonTrack]:
        return self.fc.track

    @property
    def v(self) -> float:
        return self._v

    @v.setter
    def v(self, value: float) -> None:  # real_nav sets what it really sent
        self._v = value
        self.fc.v = value

    @property
    def ms(self) -> List[float]:
        return self.core.ms

    @property
    def events(self) -> List[str]:
        return self.core.events

    def start(self, t: float, xy: Tuple[float, float]) -> None:
        self.fc.start(t, xy)
        self.state, self.phase, self.why, self._lost_said = FOLLOWING, FOLLOWING, None, False

    def stop(self, why: str) -> None:
        self.state, self.why = STOPPED, why
        self.fc.stop(why)

    def _ramp(self, want: float, dt: float) -> float:
        rate = self.lim.accel if want > self._v else self.lim.brake
        if want < 0 <= self._v or want < self._v < 0:
            rate = self.lim.brake if want > self._v else self.lim.accel
        self._v = self._v + max(-rate * dt, min(rate * dt, want - self._v))
        self.fc.v = self._v
        return self._v

    def _out(self, v: float, w: float, head: float, state: str, dt: float, say=None, gap=None, cmd=None) -> FollowCmd:
        out = FollowCmd(self._ramp(v, dt), w, head, state, say, gap)
        out.done = bool(cmd is not None and cmd.done)  # type: ignore[attr-defined]
        out.status = cmd.status if cmd is not None else ""  # type: ignore[attr-defined]
        out.why = cmd.why if cmd is not None else ""  # type: ignore[attr-defined]
        out.turn = cmd.turn if cmd is not None else 0.0  # type: ignore[attr-defined]
        out.mode = self.mode  # type: ignore[attr-defined]
        return out

    def step(self, t: float, dt: float, pose: Pose, seen: Optional[Tuple[float, float]],
             watch: Optional[Watch] = None) -> FollowCmd:
        if self.fc.track is None:
            raise RuntimeError("follow: start() first")
        if self.state in (STOPPED, LOST):
            return self._out(0.0, 0.0, 0.0, self.state, dt)
        tr = self.fc.track
        lost_phase = self.phase in (SEEKING, LOOKING, SEARCHING)
        if lost_phase and seen is not None and self._last is not None and \
                math.dist(seen, self._last) <= REACQUIRE_R and math.dist(seen, tr.predict(t)) > tr.gate(t):
            self.fc.track = tr = PersonTrack(t, seen)  # lost, and someone where they may have got to: taken back
            self.core._note(f"t={t:.1f} taken back {math.dist(seen, self._last):.1f} m from the last-seen point")
        if self.fc.state == LOST:
            self.fc.state = SEARCHING  # (the lost search is ours: keep the controller's track updating)
        d = self.fc.step(t, dt, pose, seen)
        unseen = t - tr.last_seen
        if unseen > LOST_AFTER:
            return self._lost(t, dt, pose, watch)
        if lost_phase:
            self.core._note(f"t={t:.1f} seen again")
            self._search, self._search_i = [], 0
        self.phase, self._last = FOLLOWING, (tr.x, tr.y)
        sp = math.hypot(tr.vx, tr.vy)
        self._heading = math.atan2(tr.vy, tr.vx) if sp > WALK_SEEN else self._heading
        px, py = tr.predict(t)
        gap = math.hypot(px - pose[0], py - pose[1])
        goal = Goal((px, py), PED_STOP, PED_RESUME, keep_out=((px, py, PERSON_CLEAR_R),), tag="person", ask=ASK_FOLLOW)
        self.core.update_plan(t, pose, goal)
        if self._direct_ok(pose, (px, py), gap, watch):
            self.mode = "direct"
            self.modes["direct"] += 1
            self.core.held_s = 0.0
            self.state = d.state
            return self._direct(d, dt, gap)
        if self.mode != "path":
            self.core.moving = self.fc.moving  # (carry on rolling if the direct steering was)
        self.mode = "path"
        self.modes["path"] += 1
        c = self.core.step(t, dt, pose, goal, watch)
        self.fc.moving = self.core.moving
        self.state = FOLLOWING if c.state in (DRIVING,) else (HOLDING if c.state == HOLDING else c.state)
        return self._out(c.v, c.w, d.head_yaw, self.state, dt, c.say, gap, c)

    def _direct(self, d: FollowCmd, dt: float, gap: float) -> FollowCmd:
        self._v = d.v  # (the controller ramped it already)
        out = FollowCmd(d.v, d.w, d.head_yaw, d.state, None, gap)
        out.done, out.status, out.why, out.turn, out.mode = False, "", "", 0.0, "direct"  # type: ignore[attr-defined]
        return out

    def _direct_ok(self, pose: Pose, person: Tuple[float, float], gap: float, watch: Optional[Watch]) -> bool:
        f = self.core.field
        if f is None or self.core.level or self.core.asked or self.core.backing is not None or self.core.cm.marks:
            return False  # (the ladder is at work, or a blocker is marked: the path's)
        if watch is not None and watch.stop and self.mode == "direct":
            return False
        c = self.core.cm.cell(np.array(pose[:2]))
        if not self.core.cm.inside(c) or f.clear[c[0], c[1]] <= DIRECT_TURN_CLEAR:
            return False
        if gap <= PED_STOP:
            return True  # (holding at the gap: nothing to drive)
        hd = math.atan2(person[1] - pose[1], person[0] - pose[0])
        end = (person[0] - PED_STOP * math.cos(hd), person[1] - PED_STOP * math.sin(hd))
        return self.core.planner.line_clear(f, pose, end, DIRECT_CLEAR)

    # --- the lost person -----------------------------------------------------------------------------------------------
    def _lost(self, t: float, dt: float, pose: Pose, watch: Optional[Watch]) -> FollowCmd:
        tr = self.fc.track
        self.mode = "lost"
        self.modes["lost"] += 1
        last = self._last or (tr.x, tr.y)
        head = max(-1.2217, min(1.2217, wrap(math.atan2(last[1] - pose[1], last[0] - pose[0]) - pose[2])))
        gap = math.dist(last, pose[:2])
        if t - tr.last_seen > SEARCH_BUDGET_S:
            return self._give_up(dt, head)
        if self.phase == FOLLOWING:
            self.phase = SEEKING
            self.core._note(f"t={t:.1f} lost sight: to the last-seen point ({last[0]:.2f}, {last[1]:.2f})")
        if self.phase == SEEKING:
            if gap <= SEEK_REACHED:
                self.phase, self._look_t = LOOKING, t
            else:
                c = self.core.step(t, dt, pose, Goal(last, 0.0, 0.0, tag="seek", ask=ASK_FOLLOW), watch)
                if c.done:  # (no route there: the core's ladder runs -- it asks -- while the search budget lasts)
                    self.phase, self._look_t = LOOKING, t
                else:
                    self.state = SEARCHING
                    return self._out(c.v, c.w, head, SEARCHING, dt, c.say, gap, c)
        if self.phase == LOOKING:
            want = self._heading if self._heading is not None else math.atan2(last[1] - pose[1], last[0] - pose[0])
            err = wrap(want - pose[2])
            head = max(-1.2217, min(1.2217, err))
            if t - self._look_t < LOOK_S:
                w = 0.0 if abs(err) <= LOOK_TOL or (watch is not None and watch.turn_blocked) else \
                    max(-self.lim.wz, min(self.lim.wz, K_LOOK * err))
                self.state = SEARCHING
                return self._out(0.0, w, head, SEARCHING, dt, gap=gap)
            if not self._search and self._search_i == 0:
                self._search = self._frontiers(t, last, want)
                self.core._note(f"t={t:.1f} looked: searching {len(self._search)} openings toward their heading")
            if self._search_i >= len(self._search):
                return self._give_up(dt, head)
            self.phase = SEARCHING
        if self.phase == SEARCHING:
            tgt = self._search[self._search_i]
            c = self.core.step(t, dt, pose, Goal(tgt, 0.0, 0.0, tag=f"search{self._search_i}", ask=ASK_FOLLOW), watch)
            if c.done or math.dist(tgt, pose[:2]) <= SEEK_REACHED or \
                    (c.why == "no route" and self.core.held_s >= WAIT_S) or c.state == ASKING:
                self._search_i += 1
                self.phase, self._look_t = LOOKING, t
                return self._out(0.0, 0.0, head, SEARCHING, dt, gap=gap)
            self.state = SEARCHING
            return self._out(c.v, c.w, head, SEARCHING, dt, None, gap, c)
        return self._give_up(dt, head)

    def _give_up(self, dt: float, head: float) -> FollowCmd:
        self.phase = self.state = LOST
        say, self._lost_said = (None if self._lost_said else LOST_LINE), True
        return self._out(0.0, 0.0, head, LOST, dt, say)

    def _frontiers(self, t: float, last: Tuple[float, float], heading: float) -> List[Tuple[float, float]]:
        """Openings the person may have taken: frontier cells (seen free beside never-seen) the base can stand on,
        within SEARCH_R of the last-seen point and SEARCH_CONE of their heading, one per cluster, the most
        straight-ahead first."""
        cm, f = self.cm, self.core.field
        if f is None:
            return []
        seen_free = cm.seen & f.stand
        unseen = ~cm.seen
        nb = ndimage.binary_dilation(unseen, structure=ndimage.generate_binary_structure(2, 1))
        fr = seen_free & nb
        lab, k = ndimage.label(fr, structure=np.ones((3, 3)))
        out = []
        for c in range(1, k + 1):
            cells = np.argwhere(lab == c)
            xy = cm.centre(cells)
            d = np.hypot(xy[:, 0] - last[0], xy[:, 1] - last[1])
            ang = np.abs((np.arctan2(xy[:, 1] - last[1], xy[:, 0] - last[0]) - heading + np.pi) % (2 * np.pi) - np.pi)
            ok = (d <= SEARCH_R) & (ang <= SEARCH_CONE)
            if not ok.any():
                continue
            i = int(np.argmin(np.where(ok, ang, np.inf)))
            out.append((float(ang[i]), (float(xy[i, 0]), float(xy[i, 1]))))
        out.sort()
        return [p for _, p in out[:SEARCH_POINTS]]


def enabled(env=None) -> bool:
    import os

    return (env if env is not None else os.environ).get(FLAG_ENV, "") == "1"


__all__ = ["ARC_GUARD_W", "ASK_FOLLOW", "ASK_GOAL", "DriveCmd", "FLAG_ENV", "Goal", "PlannedFollow", "ReplanCore", "RoutePlanner",
           "Watch", "cut_short", "enabled", "rdp", "strip_points"]
