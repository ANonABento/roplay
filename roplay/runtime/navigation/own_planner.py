"""Our own planner and local controller (sim2-ownnav, 12-22; user: "investigate the maker's planner, but rip it out and
make our own if we can't adjust it"). Pure: grids in, commands out; no robot, no threads. own_goto.py drives it.

**Global: a cost-to-go field** (Dijkstra from the goal over the window, explore.grid_dijkstra) on two height bands:
- `low`: what the chassis hits (the vendor map / static layer, the LiDAR + floor-watch costmap, local_map3d.BASE_BAND);
- `high`: what the carried arms and torso hit (local_map3d.ARM_BAND: table tops, shelf edges, counters, a box on the
  wall). The base's centre may stand where clear_low > BASE_R and clear_high > ARM_R (the whole-body footprint: the
  chassis is 0.66 m wide, the carry-pose elbows 0.688 m). The soft cost keeps routes to the middle of gaps.
A field, not a path: wherever the base ends up (pushed, held, around a person), the next step knows the way on.

**Local: a small MPPI** over (v, w) on that field: K rollouts of H steps; each starts with the command already sent for
LATENCY_S (the measured 0.15 s from twist to wheels), keeps to the measured braking (ACCEL), and is scored by
- the cost-to-go where it ends (progress),
- collision: the footprint rectangle (FOOTPRINT, sampled on its edge) against clear_low, and the wider carry-pose
  rectangle against clear_high, at every step: a rollout that touches is dropped (inf);
- clearance: closer than SOFT_CLEAR costs (quadratic), so it keeps off things when it can;
- speed by clearance: faster than speed_cap(the least clearance on the next second) costs heavily -- 0.08 m/s with
  5 cm to spare, the ceiling with ~0.5 m;
- near the goal, the heading error to the goal's yaw.
The command is the cost-weighted mean of the first controls (softmin, temperature LAMBDA), checked once more as a
rollout of its own; if that one touches, the best single rollout's first control; if none is free, stop (`stuck`).

Everything here is a guess to tune in the bench, marked as such; the physics constants are the robot's measured ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from roplay.runtime.navigation.explore import grid_dijkstra

FOOTPRINT = (0.40, 0.39, 0.33)  # m front / back / side of base_link (watch.FOOTPRINT, the vendor's polygon)
ARM_SIDE = 0.344  # m: the carry pose's elbows (nav_doorway §6 R0: the twin's FK), 1.0-1.2 m up
ARM_FRONT = 0.382  # m: the carry pose's front reach
BASE_R = FOOTPRINT[2] + 0.04  # m: the base's centre stands where nothing low is nearer (side + 4 cm) -- GUESS
ARM_R = ARM_SIDE + 0.03  # m: ... and nothing high is nearer -- GUESS
START_FREE_R = 0.20  # m: the start's own cells count as standable this close (it is standing there: a final approach
#                      left it 0.46 m from a table face, inside BASE_R of a leg's inflation)
SOFT_R = 0.80  # m: a route closer than this to anything costs more (keeps to the middle of a door) -- GUESS
SOFT_COST = 3.0  # extra cost per metre at BASE_R, falling to 0 at SOFT_R (explore.soft_cost's shape)

# the controller
DT = 0.1  # s per rollout step (the loop's TWIST_DT)
H = 15  # steps: 1.5 s ahead (the stopping distance at 0.5 m/s is 0.25 m + 0.075 m of latency)
K = 64  # rollouts
LATENCY_S = 0.15  # s from a twist to the wheels (measured, nav_doorway §1)
ACCEL = 0.5  # m/s^2 (measured braking; used both ways)
ALPHA = 2.0  # rad/s^2 -- GUESS (the vendor's own turns reach 1 rad/s within ~0.5 s)
V_BACK = 0.15  # m/s: the reverse ceiling (nav_backing: half the 0.3 forward ceiling); the driver's rear watch and
#               seen-floor rule still apply to every reverse
W_UNSEEN = 1.5  # m of cost-to-go per rollout whose whole footprint edge would sweep unseen floor (pro rata) -- GUESS;
#                nav-lowbox's rule as a cost: turn and reverse over floor something saw, prefer seen floor ahead
ESCAPE_S = 1.0  # s standing still short of the goal -> reversing is free and the heading to the way on weighs 3x (a
#                base nose-in at a table must back out before it can turn: the horizon alone never sees it pay) -- GUESS
W_REV = 3.0  # cost per (m/s of reverse) per s -- GUESS: reversing only when going on can't
W_MAX = 0.8  # rad/s our turn ceiling (the vendor turns at 1.0; ours stays under it)
SIGMA = (0.10, 0.35)  # m/s, rad/s: the rollouts' noise
LAMBDA = 0.05  # softmin temperature (m of cost-to-go)
MARGIN = 0.02  # m: the footprint keeps this from anything (the LiDAR's 2 cm sigma), on top of half a cell (the obstacle
#                cell's centre is up to res / 2 further than its near face): 4.5 cm in all -- GUESS
CREEP = 0.0  # m a rollout may come nearer than the base is now, inside MARGIN (sim2-ownnav: 0.01 -- each tick allowed
#              1 cm more, and the base crept into a wall at its front-left corner, the LiDARs' blind corner, in 8 runs)
SOFT_CLEAR = 0.25  # m: closer than this costs (W_CLEAR per m^2 per step)
W_CLEAR = 0.5  # (small: the field's soft cost already keeps to the middle; a big one kept it out of doors)
W_HEAD = 0.25  # m of cost per rad between the end heading and the field's way on there -- GUESS
SQUARE_R = 0.15  # m: sim2-ownnav2, a rollout passing closer than this to anything (a door, a gap between tables) ...
SQUARE_K = 4.0  # ... has its heading term weighted up to (1 + SQUARE_K) x: it squares up to the passage (the field's way
#                 through it) before it is in it, instead of swinging its corners at the jambs -- GUESS
W_SPEED = 20.0  # per (m/s over the cap) per step
W_YAW = 0.3  # m of cost per rad of heading error at the goal (fades in within YAW_NEAR)
YAW_NEAR = 0.6  # m
GOAL_TOL = 0.08  # m: within this the base stops translating (then it turns to the yaw)
NEAR_R = 0.6  # m: nearer the goal than this, a go-to-point regulator (checked by a rollout) instead of the MPPI
LOOKAHEAD = 0.45  # m along the field's steepest descent: the pure-pursuit candidates' aim point
YAW_TOL = 0.06  # rad
STOP_V = 0.08  # m/s: the cap with 5 cm to spare (a crawl); the ceiling with ~0.5 m (speed_cap)
CRAWL_V = 0.05  # m/s: sim2-ownnav2, the cap with any room past MARGIN (was ~0: the clearance is cell-conservative by up to
#                 3.5 cm, so a 0.86 m gap read 2.5 cm a side and the base stood in it; a rollout that touches is dropped
#                 anyway, and the watch's band at 0.05 m/s is 6.5 cm)


K_RHO, K_ALPHA, K_BETA = 0.6, 1.6, -0.5  # the polar pose law's gains (stable: K_RHO > 0, K_BETA < 0, K_ALPHA > K_RHO)
POLAR_TURN_FIRST = 1.2  # rad: the goal further off the heading than this -> turn toward it first (no backward arcs)
TURN_REFUSED = "turn refused"  # step's `what` when every good command turns over floor the driver won't sweep
VETO_TRIES = 12  # the best candidates tried against the veto


def speed_cap(clear: np.ndarray, v_max: float) -> np.ndarray:
    """m/s allowed with `clear` m from the footprint to anything (the stopping distance with latency, and a crawl near
    things): v + v^2 / (2 a) + v L <= clear - MARGIN, at least STOP_V once there is any room."""
    d = np.maximum(np.asarray(clear, float) - MARGIN, 0.0)
    # v^2 / (2a) + v L - d = 0  ->  v = a (-L + sqrt(L^2 + 2 d / a))
    v = ACCEL * (-LATENCY_S + np.sqrt(LATENCY_S ** 2 + 2.0 * d / ACCEL))
    return np.clip(np.maximum(v, np.where(d > 0.02, STOP_V, np.where(d > 0.0, CRAWL_V, 0.0))), 0.0, v_max)


def _rect(front: float, back: float, side: float, step: float = 0.08) -> np.ndarray:
    """Points on a rectangle's edge (base frame), about `step` apart."""
    xs = np.linspace(-back, front, max(2, int(math.ceil((front + back) / step)) + 1))
    ys = np.linspace(-side, side, max(2, int(math.ceil(2 * side / step)) + 1))
    return np.unique(np.vstack([np.c_[xs, np.full_like(xs, side)], np.c_[xs, np.full_like(xs, -side)],
                                np.c_[np.full_like(ys, front), ys], np.c_[np.full_like(ys, -back), ys]]), axis=0)


BASE_PTS = _rect(*FOOTPRINT)
ARM_PTS = _rect(ARM_FRONT, 0.10, ARM_SIDE)  # (the arms are in front of the torso; the back of the robot is the base's)


@dataclass
class Grid:
    """A window: occupancy per band, its corner and cell size (cell [i, j] = x0 + (i + .5) res, y0 + (j + .5) res)."""
    low: np.ndarray
    high: np.ndarray
    x0: float
    y0: float
    res: float
    unseen: Optional[np.ndarray] = None  # floor with no evidence (local_map3d.seen_free's complement, driven cells free)

    def cell(self, xy) -> np.ndarray:
        return np.floor((np.asarray(xy, float)[..., :2] - [self.x0, self.y0]) / self.res).astype(np.int64)

    def inside(self, ij: np.ndarray) -> np.ndarray:
        return (ij[..., 0] >= 0) & (ij[..., 0] < self.low.shape[0]) & (ij[..., 1] >= 0) & (ij[..., 1] < self.low.shape[1])


@dataclass
class Field:
    grid: Grid
    clear_low: np.ndarray  # m from each cell's centre to the nearest low obstacle
    clear_high: np.ndarray
    D: np.ndarray  # cost-to-go (m, soft-weighted); inf: no way from there
    goal: Tuple[float, float]
    root_off: float  # m between the goal and the cell the field is rooted at (the goal itself not standable: > 0)
    ms: float = 0.0
    root_xy: Optional[Tuple[float, float]] = None  # the root cell's centre

    def aim(self) -> Tuple[float, float]:
        """Where the base ends: the goal, or the root when the goal isn't standable (sim2-ownnav2: the regulator drove
        at an unreachable goal from root_off + NEAR_R away and crawled through a 0.70 m door the field had refused)."""
        return self.root_xy if self.root_xy is not None and self.root_off > GOAL_TOL else self.goal

    def at(self, xy: np.ndarray, arr: np.ndarray, outside: float) -> np.ndarray:
        """arr at world points xy (..., 2) by cell; `outside` off the window."""
        g = self.grid
        n0, n1 = arr.shape
        i = np.floor((xy[..., 0] - g.x0) / g.res).astype(np.int64)
        j = np.floor((xy[..., 1] - g.y0) / g.res).astype(np.int64)
        ok = (i >= 0) & (i < n0) & (j >= 0) & (j < n1)
        return np.where(ok, arr[np.clip(i, 0, n0 - 1), np.clip(j, 0, n1 - 1)], outside)


def plan(grid: Grid, start: Tuple[float, float], goal: Tuple[float, float]) -> Optional[Field]:
    """The cost-to-go field to `goal` (module doc). None: the start is off the window or boxed in (nothing standable
    joins it)."""
    import time

    t0 = time.perf_counter()
    res = grid.res
    cl = ndimage.distance_transform_edt(~grid.low) * res
    ch = ndimage.distance_transform_edt(~grid.high) * res if grid.high.any() else np.full(grid.low.shape, np.inf)
    stand = (cl > BASE_R) & (ch > ARM_R)
    s, g = grid.cell(np.array(start)), grid.cell(np.array(goal))
    if not grid.inside(s):
        return None
    sx, sy = int(s[0]), int(s[1])
    r = int(math.ceil(START_FREE_R / res))
    ii, jj = np.ogrid[-r:r + 1, -r:r + 1]
    disc = (ii * ii + jj * jj) <= r * r
    a0, b0 = sx - r, sy - r
    for di, dj in zip(*np.nonzero(disc)):
        i, j = a0 + di, b0 + dj
        if 0 <= i < stand.shape[0] and 0 <= j < stand.shape[1] and cl[i, j] > FOOTPRINT[2] * 0.5:
            stand[i, j] = True
    stand[sx, sy] = True
    lab, _ = ndimage.label(stand)  # (4-connected: grid_dijkstra cuts no corner, an 8-connected label put cells it can't
    #   reach in the start's set -- sim2-ownnav2: "no way to the place" with the way open)
    mine = lab == lab[sx, sy]
    gi, gj = np.nonzero(mine)
    gx = int(np.clip(g[0], 0, stand.shape[0] - 1))
    gy = int(np.clip(g[1], 0, stand.shape[1] - 1))
    k = int(np.argmin((gi - gx) ** 2 + (gj - gy) ** 2))
    root = (int(gi[k]), int(gj[k]))
    soft = 1.0 + SOFT_COST * np.clip((SOFT_R - np.minimum(cl, ch + (BASE_R - ARM_R))) / (SOFT_R - BASE_R), 0.0, 1.0)
    D, _, _, _ = grid_dijkstra(mine, soft, root, res)
    rx, ry = grid.x0 + (root[0] + 0.5) * res, grid.y0 + (root[1] + 0.5) * res
    off = math.dist((rx, ry), goal)
    D = D + off  # (the rest of the way, straight: a goal inside furniture ranks by how near its root gets)
    return Field(grid, cl, ch, D, (float(goal[0]), float(goal[1])), off, (time.perf_counter() - t0) * 1e3, (rx, ry))


def _footprint_world(xs: np.ndarray, ys: np.ndarray, th: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(..., P, 2): the body points `pts` (P, 2, base frame) at poses (...)."""
    c, s = np.cos(th)[..., None], np.sin(th)[..., None]
    return np.stack([xs[..., None] + c * pts[:, 0] - s * pts[:, 1], ys[..., None] + s * pts[:, 0] + c * pts[:, 1]], -1)


@dataclass
class Rollouts:
    xs: np.ndarray  # (K, H)
    ys: np.ndarray
    th: np.ndarray
    cost: np.ndarray  # (K,)
    min_clear: np.ndarray  # (K,)


@dataclass
class Controller:
    """The MPPI (module doc). `step(field, pose, v_now, w_now, v_max, goal_yaw)` -> (v, w, why)."""
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    nominal: Optional[np.ndarray] = None  # (H, 2): last plan's controls, shifted
    last: Optional[Rollouts] = None
    idle_s: float = 0.0  # s it has chosen to stand still away from the goal (ESCAPE_S: escape mode)
    refused: Optional[Tuple[float, float]] = None  # the step's best command the veto refused (None: none)

    def _rollout(self, f: Field, pose, v0: float, w0: float, U: np.ndarray, goal_yaw: Optional[float],
                 v_max: float) -> Rollouts:
        Kn = U.shape[0]
        lat = int(round(LATENCY_S / DT))
        v = np.concatenate([np.full((Kn, lat), v0), U[:, :, 0]], 1)[:, :H]
        w = np.concatenate([np.full((Kn, lat), w0), U[:, :, 1]], 1)[:, :H]
        th = pose[2] + np.cumsum(w * DT, 1)
        xs = pose[0] + np.cumsum(v * np.cos(th) * DT, 1)
        ys = pose[1] + np.cumsum(v * np.sin(th) * DT, 1)
        bw = _footprint_world(xs, ys, th, BASE_PTS)  # (K, H, P, 2)
        cl = f.at(bw, f.clear_low, 0.0).min(-1)  # (K, H): the least clearance of the footprint's edge (cell centre)
        aw = _footprint_world(xs, ys, th, ARM_PTS)
        ch = f.at(aw, f.clear_high, 0.0).min(-1) if np.isfinite(f.clear_high).any() else np.full_like(cl, np.inf)
        clear = np.minimum(cl, ch) - f.grid.res * 0.5  # (the nearest obstacle cell's centre is up to half a cell nearer)
        here = self.clear_here(f, pose)
        hit = (clear < min(MARGIN, here - CREEP)).any(1)  # (starting closer than MARGIN: no nearer still, way out ok)
        D_end = f.at(np.stack([xs[:, -1], ys[:, -1]], -1), f.D, np.inf)
        cost = np.where(np.isfinite(D_end), D_end, 1e3)
        way = _field_dir(f, xs[:, -1], ys[:, -1])
        ok = np.isfinite(way)
        herr = np.where(ok, np.abs((th[:, -1] - np.where(ok, way, 0.0) + math.pi) % (2 * math.pi) - math.pi), 0.0)
        esc = self.idle_s >= ESCAPE_S  # (stood still too long: the 1.5 s horizon sees no gain in backing out)
        square = 1.0 + SQUARE_K * np.clip((SQUARE_R - clear.min(1)) / SQUARE_R, 0.0, 1.0)
        cost = cost + W_HEAD * (3.0 if esc else 1.0) * square * herr
        cost = cost + W_CLEAR * DT * (np.clip(SOFT_CLEAR - clear, 0, None) ** 2).sum(1)
        ahead = np.minimum.accumulate(clear[:, ::-1], 1)[:, ::-1]  # the least clearance from each step on
        over = np.clip(np.abs(v) - speed_cap(ahead, v_max), 0, None)
        cost = cost + W_SPEED * DT * over.sum(1) + (0.0 if esc else W_REV) * DT * np.clip(-v, 0, None).sum(1)
        if goal_yaw is not None:
            dg = np.hypot(xs[:, -1] - f.goal[0], ys[:, -1] - f.goal[1])
            yerr = np.abs((th[:, -1] - goal_yaw + math.pi) % (2 * math.pi) - math.pi)
            cost = cost + W_YAW * yerr * np.clip(1.0 - dg / YAW_NEAR, 0.0, 1.0)
        if f.grid.unseen is not None:
            us = f.at(bw, f.grid.unseen.astype(float), 1.0)  # (K, H, P): 1 on unseen floor
            cost = cost + W_UNSEEN * us.mean(-1).mean(-1)
        cost = np.where(hit, np.inf, cost)
        return Rollouts(xs, ys, th, cost, clear.min(1))

    @staticmethod
    def clear_here(f: Field, pose) -> float:
        """m from the footprint (and the arms' rectangle) to anything at `pose`."""
        x, y, th = (np.array([v]) for v in pose[:3])
        cl = f.at(_footprint_world(x, y, th, BASE_PTS), f.clear_low, 0.0).min()
        ch = f.at(_footprint_world(x, y, th, ARM_PTS), f.clear_high, 0.0).min() if np.isfinite(f.clear_high).any() \
            else np.inf
        return float(min(cl, ch)) - f.grid.res * 0.5

    def _samples(self, v0: float, w0: float, v_max: float) -> np.ndarray:
        n = H
        if self.nominal is None:
            self.nominal = np.zeros((n, 2))
        base = np.vstack([self.nominal[1:], self.nominal[-1:]])
        eps = self.rng.normal(0.0, 1.0, (K, n, 2)) * SIGMA
        eps = np.cumsum(eps, 1) * 0.5  # (smooth noise: a random walk, half-weighted)
        U = base[None] + eps
        # fixed candidates: stop, the nominal, straight on, turns on the spot both ways
        fixed = np.zeros((9, n, 2))
        fixed[1] = base
        fixed[2, :, 0] = v_max
        fixed[3, :, 1] = W_MAX * 0.6
        fixed[4, :, 1] = -W_MAX * 0.6
        fixed[5, :, 0] = -V_BACK  # straight back, then back and turning
        fixed[6, :, 0], fixed[6, :, 1] = -V_BACK, W_MAX * 0.3
        fixed[7, :, 0], fixed[7, :, 1] = -V_BACK, -W_MAX * 0.3
        fixed[8, :, 0], fixed[8, :, 1] = -V_BACK * 0.5, 0.0
        U = np.concatenate([U, fixed], 0)
        return self._limit(U, v0, w0, v_max)

    @staticmethod
    def _limit(U: np.ndarray, v0: float, w0: float, v_max: float) -> np.ndarray:
        """Clamp to the ceilings and the acceleration limits (from the command now)."""
        U = U.copy()
        U[:, :, 0] = np.clip(U[:, :, 0], -V_BACK, v_max)
        U[:, :, 1] = np.clip(U[:, :, 1], -W_MAX, W_MAX)
        pv, pw = np.full(U.shape[0], v0), np.full(U.shape[0], w0)
        for k in range(U.shape[1]):
            U[:, k, 0] = pv = np.clip(U[:, k, 0], pv - ACCEL * DT, pv + ACCEL * DT)
            U[:, k, 1] = pw = np.clip(U[:, k, 1], pw - ALPHA * DT, pw + ALPHA * DT)
        return U

    def _polar(self, f: Field, pose, v_now: float, w_now: float, v_max: float, goal_yaw: float
               ) -> Optional[Tuple[float, float]]:
        """sim2-ownnav2, near a goal with a heading: the polar pose law (Astolfi 1999; K_RHO, K_ALPHA, K_BETA) closed
        loop over the horizon -- it curves in to arrive facing the goal's heading, instead of driving at the point and
        turning on the spot there (a 90 deg turn at a lead-in beside a wall: the turn's corners had no room, or the
        floor they swept nobody had seen). None if its rollout touches."""
        lat = int(round(LATENCY_S / DT))
        aim = f.aim()
        x, y, th, v, w = pose[0], pose[1], pose[2], v_now, w_now
        U = np.zeros((1, H, 2))
        for _ in range(lat):
            th += w * DT
            x, y = x + v * math.cos(th) * DT, y + v * math.sin(th) * DT
        for h in range(H):
            dx, dy = aim[0] - x, aim[1] - y
            rho = math.hypot(dx, dy)
            if rho < GOAL_TOL * 0.5:
                break
            a = (math.atan2(dy, dx) - th + math.pi) % (2 * math.pi) - math.pi
            b = (goal_yaw - th - a + math.pi) % (2 * math.pi) - math.pi
            vt = 0.0 if abs(a) > POLAR_TURN_FIRST else min(v_max, K_RHO * rho + 0.03) * math.cos(a)
            wt = 1.5 * a if vt == 0.0 else K_ALPHA * a + K_BETA * b
            v = float(np.clip(vt, v - ACCEL * DT, v + ACCEL * DT))
            w = float(np.clip(np.clip(wt, -W_MAX * 0.6, W_MAX * 0.6), w - ALPHA * DT, w + ALPHA * DT))
            U[0, h] = v, w
            th += w * DT
            x, y = x + v * math.cos(th) * DT, y + v * math.sin(th) * DT
        cap = float(speed_cap(np.array([self.clear_here(f, pose)]), v_max)[0]) + 0.02
        U[0, :, 0] = np.minimum(U[0, :, 0], cap)
        U = self._limit(U, v_now, w_now, v_max)
        r = self._rollout(f, pose, v_now, w_now, U, None, v_max)
        return (float(U[0, 0, 0]), float(U[0, 0, 1])) if np.isfinite(r.cost[0]) else None

    def _regulate(self, f: Field, pose, v_now: float, w_now: float, v_max: float,
                  goal_yaw: Optional[float] = None) -> Optional[Tuple[float, float]]:
        """Near the goal: turn toward it, then drive at it slowing as it nears; None if its rollout touches. With a
        heading to arrive at: the polar law first (_polar), this if its rollout touches."""
        if goal_yaw is not None and (got := self._polar(f, pose, v_now, w_now, v_max, goal_yaw)) is not None:
            return got
        aim = f.aim()
        dx, dy = aim[0] - pose[0], aim[1] - pose[1]
        e = (math.atan2(dy, dx) - pose[2] + math.pi) % (2 * math.pi) - math.pi
        dg = math.hypot(dx, dy)
        w = float(np.clip(1.5 * e, -W_MAX * 0.6, W_MAX * 0.6))
        v = 0.0 if abs(e) > 0.35 else min(v_max, 0.6 * dg + 0.03) * math.cos(e)
        v = float(min(v, speed_cap(np.array([self.clear_here(f, pose)]), v_max)[0] + 0.02, v_now + ACCEL * DT))
        U = self._limit(np.tile([[v, w]], (1, H, 1)), v_now, w_now, v_max)
        U[0, int(math.ceil(dg / max(v, 1e-3) / DT)):, 0] = 0.0  # (it stops at the goal, not past it)
        r = self._rollout(f, pose, v_now, w_now, U, None, v_max)
        return (float(U[0, 0, 0]), float(U[0, 0, 1])) if np.isfinite(r.cost[0]) else None

    def _pursuit(self, f: Field, pose, v_now: float, w_now: float, v_max: float) -> np.ndarray:
        """(3, H, 2): pure pursuit on the field's steepest descent at three speeds, closed loop over the horizon (the
        MPPI's guided candidates: the noise alone rarely threads a door)."""
        out = np.zeros((3, H, 2))
        lat = int(round(LATENCY_S / DT))
        for k, sc in enumerate((1.0, 0.5, 0.2)):
            x, y, th, v, w = pose[0], pose[1], pose[2], v_now, w_now
            for _ in range(lat):  # (what was sent already)
                th += w * DT
                x, y = x + v * math.cos(th) * DT, y + v * math.sin(th) * DT
            for h in range(H):
                aim = descent(f, (x, y), LOOKAHEAD)
                if aim is None:
                    break
                e = (math.atan2(aim[1] - y, aim[0] - x) - th + math.pi) % (2 * math.pi) - math.pi
                vt = 0.0 if abs(e) > 0.6 else v_max * sc * math.cos(e)
                wt = 2.0 * max(vt, 0.1) * math.sin(e) / LOOKAHEAD if vt > 0 else 1.5 * e
                v = float(np.clip(vt, v - ACCEL * DT, v + ACCEL * DT))
                w = float(np.clip(np.clip(wt, -W_MAX, W_MAX), w - ALPHA * DT, w + ALPHA * DT))
                out[k, h] = v, w
                th += w * DT
                x, y = x + v * math.cos(th) * DT, y + v * math.sin(th) * DT
        return out

    def _at_goal(self, f: Field, pose, w_now: float, v_max: float, goal_yaw: Optional[float], ok_cmd
                 ) -> Tuple[float, float, str]:
        """There: done, or the turn on the spot to the goal's heading (rollout-checked, veto-checked)."""
        if goal_yaw is None:
            return 0.0, 0.0, "at goal"
        e = (goal_yaw - pose[2] + math.pi) % (2 * math.pi) - math.pi
        if abs(e) <= YAW_TOL:
            return 0.0, 0.0, "at goal"
        w = float(np.clip(1.2 * e, -W_MAX * 0.6, W_MAX * 0.6))
        r = self._rollout(f, pose, 0.0, w_now, np.tile([[0.0, w]], (1, H, 1)), None, v_max)
        if not np.isfinite(r.cost[0]):
            return 0.0, 0.0, "stuck"
        return (0.0, w, "turning to the goal's heading") if ok_cmd(0.0, w) else (0.0, 0.0, TURN_REFUSED)

    @staticmethod
    def _allowed(Uk: np.ndarray, ok_cmd) -> Optional[np.ndarray]:
        """The first candidate (best first) whose first command the veto lets through, or None."""
        for u in Uk:
            if ok_cmd(float(u[0, 0]), float(u[0, 1])):
                return u
        return None

    def step(self, f: Field, pose, v_now: float, w_now: float, v_max: float,
             goal_yaw: Optional[float] = None, veto=None) -> Tuple[float, float, str]:
        """(v, w, what). `veto(v, w) -> bool` (sim2-ownnav2): False for a first command the driver would refuse (the
        seen-floor turn rule: a turn over floor nobody saw); the next best allowed candidate is taken instead."""
        self.refused = None
        allow = veto or (lambda v, w: True)

        def ok_cmd(v: float, w: float) -> bool:
            if allow(v, w):
                return True
            if self.refused is None:  # (the best command refused: the driver's gaze is asked to look there)
                self.refused = (v, w)
            return False
        dg = math.dist(pose[:2], f.aim())
        if dg <= GOAL_TOL:
            self.nominal = None
            return self._at_goal(f, pose, w_now, v_max, goal_yaw, ok_cmd)
        if dg <= NEAR_R and (reg := self._regulate(f, pose, v_now, w_now, v_max, goal_yaw)) is not None \
                and ok_cmd(*reg):
            self.nominal = None
            return reg[0], reg[1], "closing in"
        U = np.concatenate([self._samples(v_now, w_now, v_max),
                            self._limit(self._pursuit(f, pose, v_now, w_now, v_max), v_now, w_now, v_max)], 0)
        r = self._rollout(f, pose, v_now, w_now, U, goal_yaw, v_max)
        self.last = r
        ok = np.isfinite(r.cost)
        if not ok.any():
            self.nominal = None
            return 0.0, 0.0, "stuck"
        c = r.cost[ok]
        wts = np.exp(-(c - c.min()) / LAMBDA)
        wts /= wts.sum()
        Um = (U[ok] * wts[:, None, None]).sum(0)
        Um = self._limit(Um[None], v_now, w_now, v_max)[0]
        chk = self._rollout(f, pose, v_now, w_now, Um[None], goal_yaw, v_max)
        if not np.isfinite(chk.cost[0]):
            Um = U[ok][int(np.argmin(c))]
        if not ok_cmd(float(Um[0, 0]), float(Um[0, 1])):
            Um = self._allowed(U[ok][np.argsort(c)][:VETO_TRIES], ok_cmd)
            if Um is None:
                self.nominal = None
                self.idle_s += DT
                return 0.0, 0.0, TURN_REFUSED
        self.nominal = Um
        idle = abs(Um[0, 0]) < 0.02 and abs(Um[0, 1]) < 0.05
        self.idle_s = self.idle_s + DT if idle else 0.0
        return float(Um[0, 0]), float(Um[0, 1]), ("escaping" if self.idle_s >= ESCAPE_S else "driving")


def _field_dir(f: Field, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """The field's way on (rad, down its gradient) at points; nan where flat or off the field."""
    g = f.grid
    ij = g.cell(np.stack([xs, ys], -1))
    n0, n1 = f.D.shape
    i = np.clip(ij[:, 0], 1, n0 - 2)
    j = np.clip(ij[:, 1], 1, n1 - 2)
    D = np.where(np.isfinite(f.D), f.D, np.nan)
    gx = D[i + 1, j] - D[i - 1, j]
    gy = D[i, j + 1] - D[i, j - 1]
    ok = np.isfinite(gx) & np.isfinite(gy) & (np.hypot(gx, gy) > 1e-6) & g.inside(ij)
    return np.where(ok, np.arctan2(-np.nan_to_num(gy), -np.nan_to_num(gx)), np.nan)


def descent(f: Field, xy, reach: float) -> Optional[Tuple[float, float]]:
    """The point `reach` m down the field's steepest descent from xy (8-neighbour steps), or None (off the field)."""
    g = f.grid
    ij = g.cell(np.array(xy[:2]))
    if not g.inside(ij) or not np.isfinite(f.D[ij[0], ij[1]]):
        return None
    i, j = int(ij[0]), int(ij[1])
    n0, n1 = f.D.shape
    walked = 0.0
    while walked < reach:
        best, bi, bj = f.D[i, j], i, j
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < n0 and 0 <= b < n1 and f.D[a, b] < best:
                    best, bi, bj = f.D[a, b], a, b
        if (bi, bj) == (i, j):
            break
        walked += g.res * math.hypot(bi - i, bj - j)
        i, j = bi, bj
    return g.x0 + (i + 0.5) * g.res, g.y0 + (j + 0.5) * g.res


__all__ = ["Controller", "Field", "Grid", "plan", "speed_cap"]
