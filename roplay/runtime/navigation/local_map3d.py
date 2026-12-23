"""A rolling local 3-D map round the base, fed every frame from both Mid-360 LiDARs and the head depth camera
(sim2-ownnav, 12-22; user: "combine both stereo camera and LiDAR to form a 3D map for the decision maker and path
planner, constantly during movement").

    m = LocalMap3D()                                    # SIZE_M square x Z_MAX high at RES, in the odometry/map frame
    m.add(t, pose, pts, origin, kind="lidar")           # base-frame points (x, y, z OVER THE FLOOR), the sensor's origin
    m.add_depth(t, pose, head_pts, cam_xyz)             # the head depth, lifted (table_eyes.head_points: z over floor),
                                                        # levelled by the floor it shows (floor_watch.fit_floor)
    low = m.occupied(t, BASE_BAND)                      # (n, n) bool: what the chassis would hit
    high = m.occupied(t, ARM_BAND)                      # (n, n) bool: overhangs the carried arms / torso would hit
    free = m.seen_free(t)                               # (n, n) bool: floor seen lately with nothing on it (reversing)
    m.mask_on(t, band, x0, y0, shape, res)              # the same, resampled onto another grid (the planner's window)

**Why 3-D.** Our 2-D watch keeps 0.05-0.60 m (the chassis). A table top (0.72-0.78 m), a shelf edge, a counter or a
fire-extinguisher box on a wall sit above it: the vendor's sphere check sees them in its smart mode, ours doesn't. Once
the planning is ours (the vendor check off), the map must hold the whole body's height (0.05-1.80 m, smooth.BODY_BAND)
and know which height band each thing is in, so the base footprint and the carry-pose arms each get their own clearance.

**Voxels.** RES 5 cm cells, NZ = Z_MAX / RES layers (0-2.0 m over the floor). Per voxel a small hit count (log-odds
style, integer: +1 per frame with a point in it, -1 per frame a ray passes through it, clamped 0..HIT_CAP) and the time
of its last hit. Occupied = count >= HIT_MIN and hit within DECAY_S. HIT_MIN 3: one or two frames' speck (range noise,
a depth flying pixel, a LiDAR mixed edge point) is never an obstacle; a thing seen three times is. A ray that grazes a thing's edge in one frame lowers its count
by one, not to zero (the costmap's reset-on-carve flickered a table edge in a test).

**Free space ("seen free").** Rays are carved from the sensor to each point (a subsample: MAX_RAYS per frame), stopping
one voxel short. A column whose floor was hit (a return within FLOOR_TOL of z = 0) or whose low band was carved within
the last SEEN_S is "seen free" unless a low voxel is occupied now: the evidence a reverse or a turn over floor needs
(seen_sweep's rule, nav-lowbox), now from every sensor and every frame instead of the head's strip only.

**Phantoms.** Depth noise grows ~ r^2 (sigma ~ 0.004 r^2 m, house_twin / the 12-17 real frames), so a depth point counts
as an obstacle only above floor_margin(r) = DEPTH_FLOOR_A + DEPTH_FLOOR_B r^2 and within DEPTH_RANGE; the LiDAR above
LIDAR_FLOOR. Points inside the robot's own box (perception.lidar.SELF_BOX, every height: the arms in the carry pose,
the head seeing its own hands) are dropped. The rest of the phantom filter is HIT_MIN.

**Frame.** The map frame is whatever the poses are in (the odometry for a follow, the vendor map pose for a go_to): a
pose jump (relocalisation) moves everything, so a caller that sees one calls reset().

**Cost** (the Thor's 3 user cores): one numpy insert per frame, ~2-6 ms on a Mac core (scripts/local_map3d_replay.py
times it on the recordings). At the LiDARs' 2 x 10 Hz plus the head's 10 Hz that is ~0.1-0.2 core. A torch-CUDA
insert (the same arithmetic) or NVIDIA nvblox would move it to the GPU; see docs/research/nav_sim2_sim2-ownnav.md.
Pure: no robot, no threads (a caller that feeds it from several threads holds `lock`).
"""

from __future__ import annotations

import math
import threading
from typing import Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]

RES = 0.05  # m per voxel (the vendor map's grid, the costmap's)
SIZE_M = 8.0  # m: the window's side (the LiDAR's useful 4 m each way, as costmap.WINDOW_M)
Z_MAX = 2.0  # m over the floor: the top layer (the robot's crouched top 1.5-1.6 m, carried arms ~1.8 m; a 2.05 m lintel
#              is out)
RECENTRE_M = 1.5  # m off the window's centre -> it moves (whole cells)
HIT_MIN = 3  # frames a voxel must be hit (net of carves) to count (sim2-ownnav2: was 2; the realistic LiDAR's mixed edge
#             points left count-2 specks over open floor -- 88 % of the false voxels on proc 20001, 5-8 % of the true)
CARVE_GRACE_S = 0.5  # s after a hit a voxel can't be carved (glass, thin legs: sim2-world's proposal, 0.3-0.5 s)
HIT_CAP = 4  # the count's ceiling (a thing seen long is cleared by 3 carving frames, after a person walks off)
DECAY_S = 30.0  # s a voxel stays occupied without a new hit (out of view: behind the base, beside it under the head's
#                view -- a low box seen on the way in must still be there when the base turns beside it on the way out;
#                what is in view is cleared by rays, not by time)
SEEN_S = 30.0  # s a floor / low-band observation (or the base standing there) counts as "seen free" (seen_sweep's
#               20 s seen / 60 s driven, in between)
MAX_RAYS = 400  # rays carved per frame (an even subsample of the points; hits use every point)
CARVE_RANGE = 5.0  # m: rays carved this far (the Mid-360's 2 cm sigma; a 0.5 deg pose error is 4 cm here)
LIDAR_RANGE = 6.0  # m: LiDAR hits kept this far
LIDAR_FLOOR = 0.05  # m over the floor: a LiDAR return above it is an obstacle (OBSTACLE_BAND's floor)
FLOOR_TOL = 0.03  # m: a return within this of z = 0 is the floor (free-space evidence for its column)
DEPTH_MIN = 0.50  # m from the camera (3-D): nearer depth points are dropped (the stereo's near-range speckle and the
#                   carried hands' fingertips past SELF_BOX: the 12-17 replay's only certain phantoms were 0.3-0.5 m in
#                   front of the camera at 1.2-1.55 m; a real thing there was seen from further away first)
DEPTH_MAX_PTS = 4000  # head depth points per frame at most (stride 4 gives ~16k)
DEPTH_RANGE = 3.0  # m: head depth points kept this far (sigma 0.004 r^2: 3.6 cm at 3 m)
DEPTH_FLOOR_A, DEPTH_FLOOR_B = 0.05, 0.008  # m, 1/m: a depth point is an obstacle above A + B r^2 (5 / 5.8 / 8.2 /
#                                             12.2 cm at 0 / 1 / 2 / 3 m: ~3 sigma of the range noise + a 0.5 deg pitch)
UNLEVELLED_A, UNLEVELLED_B = 0.04, 0.12  # m, m/m: a depth frame with too little floor to level it -- its obstacles
#                                          must also clear the head model's possible error (floor_watch.FIT_MAX_OFF,
#                                          tan(FIT_MAX_TILT))
SELF_BOX = (0.44, 0.38)  # m half length / width round base_link, below BASE_BAND's top: the chassis
#                          (perception.lidar.SELF_BOX 0.40 / 0.34 + 4 cm: sim2-realism's self-hits and mixed edge returns sat at
#                          |y| 0.34-0.38 and boxed the start in; a learned self-mask, turn_guard.SelfMask, is the real fix)
SELF_HIGH = (0.44, 0.40)  # m, above it: the torso and the carry-pose arms (elbows at +-0.344 m, the twin's FK; the
#                           realistic LiDAR's self-hits on them boxed the first own-planner runs in at the start). A real
#                           thing that close was seen from further away first and stays in the map (only new points
#                           are dropped)
DRIVEN_SHRINK = 0.05  # m off each side of the footprint for mark_driven (odometry / map pose error)
LOW_SEEN_Z = 0.30  # m: a ray carving a column below this saw its low band (a 21 cm box would have stopped it)

BASE_BAND = (0.05, 0.60)  # m over the floor: the chassis (perception.lidar.OBSTACLE_BAND)
ARM_BAND = (0.60, 1.80)  # m: the torso and the carry-pose arms (smooth.BODY_BAND's top)
BODY_BAND = (0.05, 1.80)


def floor_margin(r) -> np.ndarray:
    """m over the floor a head-depth point at range r (m, horizontal) must reach to be an obstacle."""
    r = np.asarray(r, float)
    return DEPTH_FLOOR_A + DEPTH_FLOOR_B * r * r


def to_world(pts_base: np.ndarray, pose: Pose) -> np.ndarray:
    """Base-frame points (x, y[, z]) to the pose's frame (z unchanged)."""
    p = np.asarray(pts_base, float)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    out = p.copy()
    out[:, 0] = pose[0] + c * p[:, 0] - s * p[:, 1]
    out[:, 1] = pose[1] + s * p[:, 0] + c * p[:, 1]
    return out


class LocalMap3D:
    """See the module doc."""

    def __init__(self, res: float = RES, size_m: float = SIZE_M, z_max: float = Z_MAX,
                 centre: Tuple[float, float] = (0.0, 0.0), decay_s: float = DECAY_S, max_rays: int = MAX_RAYS,
                 self_mask=None):
        self.res, self.decay_s, self.max_rays = res, decay_s, max_rays
        # sim2-ownnav2: `self_mask(points) -> bool` (own_selfmask.SelfMask.inside: the body in its drive posture) in
        # place of the SELF_BOX / SELF_HIGH boxes; None: the boxes (the replay's numbers)
        self.self_mask = self_mask
        n = int(math.ceil(size_m / res))
        self.nz = int(math.ceil(z_max / res))
        self.shape = (n, n)
        # the window's corner on the res lattice (so two maps / a grid at the same res line up cell for cell)
        self.x0 = math.floor((centre[0] - n * res / 2) / res) * res
        self.y0 = math.floor((centre[1] - n * res / 2) / res) * res
        self.count = np.zeros((n, n, self.nz), np.int8)
        self.hit_t = np.full((n, n, self.nz), -np.inf, np.float32)
        self.floor_t = np.full((n, n), -np.inf, np.float32)  # last time the column's floor / low band was seen
        self.lock = threading.Lock()
        self.frames = 0
        self._scratch = np.zeros(self.count.size, bool)  # (add: this frame's hit voxels, kept from its own carving)

    # --- the grid ------------------------------------------------------------------------------------------------
    def cell(self, xy) -> np.ndarray:
        return np.floor((np.asarray(xy, float)[..., :2] - [self.x0, self.y0]) / self.res).astype(np.int64)

    def centres(self) -> Tuple[np.ndarray, np.ndarray]:
        n0, n1 = self.shape
        return self.x0 + (np.arange(n0) + 0.5) * self.res, self.y0 + (np.arange(n1) + 0.5) * self.res

    def reset(self) -> None:
        with self.lock:
            self.count[:] = 0
            self.hit_t[:] = -np.inf
            self.floor_t[:] = -np.inf

    def recentre(self, xy: Sequence[float]) -> bool:
        """Move the window (whole cells, the contents kept) when xy is RECENTRE_M off its centre."""
        n = self.shape[0]
        cx, cy = self.x0 + n * self.res / 2, self.y0 + self.shape[1] * self.res / 2
        if abs(xy[0] - cx) <= RECENTRE_M and abs(xy[1] - cy) <= RECENTRE_M:
            return False
        di, dj = int(round((xy[0] - cx) / self.res)), int(round((xy[1] - cy) / self.res))
        with self.lock:
            for name, fill in (("count", 0), ("hit_t", -np.inf), ("floor_t", -np.inf)):
                a = getattr(self, name)
                b = np.full_like(a, fill)
                si0, si1, sj0, sj1 = max(0, di), min(n, n + di), max(0, dj), min(self.shape[1], self.shape[1] + dj)
                if si0 < si1 and sj0 < sj1:
                    b[si0 - di:si1 - di, sj0 - dj:sj1 - dj] = a[si0:si1, sj0:sj1]
                setattr(self, name, b)
            self.x0 += di * self.res
            self.y0 += dj * self.res
        return True

    # --- one frame ---------------------------------------------------------------------------------------------------
    def add_depth(self, t: float, pose: Pose, pts_base: np.ndarray, cam: Sequence[float]) -> bool:
        """A head depth frame, levelled first by the floor it shows (floor_watch.fit_floor / level: the head model's
        pitch / roll / height error, up to ~5 deg, would put the floor 10 cm up at 1.2 m). With too little floor in view
        (a fit under FIT_GOOD inliers) the frame is not levelled and its obstacles must clear the floor the error allows
        (floor_watch's own rule). True: levelled."""
        from roplay.runtime.navigation import floor_watch as fw

        p = np.asarray(pts_base, float).reshape(-1, 3)
        if not len(p):
            return False
        if len(p) > DEPTH_MAX_PTS:  # (an even subsample: 5 cm voxels need ~1 point each at 3 m; the floor watch keeps all)
            p = p[np.linspace(0, len(p) - 1, DEPTH_MAX_PTS).astype(np.int64)]
        fit = fw.fit_floor(p)
        if fit.ok and fit.n >= fw.FIT_GOOD:
            xy, h = fw.level(p, fit, cam)
            self.add(t, pose, np.c_[xy, h], cam, kind="depth")
            return True
        self.add(t, pose, p, cam, kind="depth_unlevelled")
        return False

    def split(self, pts: np.ndarray, kind: str, origin: Optional[Sequence[float]] = None
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Masks over base-frame points (z over the floor): obstacle, floor, and kept at all (inside range, outside the
        robot's own box; depth: at least DEPTH_MIN from `origin`, the camera). Pure."""
        p = np.asarray(pts, float)
        r = np.hypot(p[:, 0], p[:, 1])
        z = p[:, 2]
        if self.self_mask is not None:
            own = self.self_mask(p)
        else:
            hi = z >= BASE_BAND[1]
            own = (np.abs(p[:, 0]) < np.where(hi, SELF_HIGH[0], SELF_BOX[0])) & \
                (np.abs(p[:, 1]) < np.where(hi, SELF_HIGH[1], SELF_BOX[1]))
        if kind.startswith("depth"):
            keep = ~own & (r < DEPTH_RANGE) & np.isfinite(z)
            if origin is not None:
                keep &= np.linalg.norm(p - np.asarray(origin, float)[None, :3], axis=1) >= DEPTH_MIN
            lo = floor_margin(r)
            if kind == "depth_unlevelled":  # (floor_watch: FIT_MAX_OFF 4 cm + tan(FIT_MAX_TILT 7 deg) r)
                lo = lo + UNLEVELLED_A + UNLEVELLED_B * r
            obst = keep & (z > lo) & (z < self.nz * self.res)
        else:
            keep = ~own & (r < LIDAR_RANGE) & np.isfinite(z)
            obst = keep & (z > LIDAR_FLOOR) & (z < self.nz * self.res)
        floor = keep & (np.abs(z) < FLOOR_TOL)
        return obst, floor, keep

    def add(self, t: float, pose: Pose, pts_base: np.ndarray, origin_base: Sequence[float], kind: str = "lidar") -> None:
        """One frame: `pts_base` (N, 3) base-frame x, y and z over the floor; `origin_base` the sensor's (x, y, z over
        the floor); kind "lidar" or "depth" (its floor margin). Carves first, then stamps the hits (a voxel hit in this
        frame is never cleared by this frame's own rays)."""
        p = np.asarray(pts_base, float).reshape(-1, 3)
        self.recentre(pose[:2])
        if not len(p):
            return
        obst, floor, keep = self.split(p, kind, origin_base)
        w = to_world(p[keep], pose)
        o = to_world(np.asarray(origin_base, float).reshape(1, 3), pose)[0]
        hit_flat = self._flat3(to_world(p[obst], pose))
        carve_flat, low_cols = self._rays(o, w)
        floor_cols = self._flat2(to_world(p[floor], pose))
        with self.lock:
            c = self.count.reshape(-1)
            if len(carve_flat):
                # (duplicates in a fancy-index assignment write the same value: no np.unique needed)
                self._scratch[hit_flat] = True
                carve_flat = carve_flat[~self._scratch[carve_flat]]
                self._scratch[hit_flat] = False
                # a voxel hit within CARVE_GRACE_S isn't carved: glass returns head-on and passes the grazing rays, a
                # 1.2 cm tripod leg is hit one sweep in several (sim2-world's contacts); a person who walks off is
                # cleared that much later
                carve_flat = carve_flat[(t - self.hit_t.reshape(-1)[carve_flat]) >= CARVE_GRACE_S]
                c[carve_flat] = np.maximum(c[carve_flat] - 1, 0)
            if len(hit_flat):
                c[hit_flat] = np.minimum(c[hit_flat] + 1, HIT_CAP)
                self.hit_t.reshape(-1)[hit_flat] = t
            ft = self.floor_t.reshape(-1)
            ft[floor_cols] = t
            ft[low_cols] = t
            self.frames += 1

    def _inside3(self, ijk: np.ndarray) -> np.ndarray:
        return ((ijk[:, 0] >= 0) & (ijk[:, 0] < self.shape[0]) & (ijk[:, 1] >= 0) & (ijk[:, 1] < self.shape[1])
                & (ijk[:, 2] >= 0) & (ijk[:, 2] < self.nz))

    def _flat3(self, w: np.ndarray) -> np.ndarray:
        if not len(w):
            return np.zeros(0, np.int64)
        ijk = np.floor((w - [self.x0, self.y0, 0.0]) / self.res).astype(np.int64)
        ijk = ijk[self._inside3(ijk)]
        return (ijk[:, 0] * self.shape[1] + ijk[:, 1]) * self.nz + ijk[:, 2]

    def _flat2(self, w: np.ndarray) -> np.ndarray:
        if not len(w):
            return np.zeros(0, np.int64)
        ij = self.cell(w)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < self.shape[1])
        ij = ij[ok]
        return ij[:, 0] * self.shape[1] + ij[:, 1]

    def _rays(self, o: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Voxels the rays from o to (a subsample of) w pass, stopping one voxel short of each end; and the columns
        whose low band (< LOW_SEEN_Z) a ray passed (seen free)."""
        if not len(w):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        if len(w) > self.max_rays:  # (an even subsample whose phase moves every frame: over a few frames every ray)
            step = len(w) / self.max_rays
            w = w[(np.arange(self.max_rays) * step + (self.frames * 0.618 % 1.0) * step).astype(np.int64) % len(w)]
        w = w.astype(np.float32)
        o = np.asarray(o, np.float32)
        d = w - o
        L = np.linalg.norm(d, axis=1)
        ok = L > 2 * self.res
        d, L = d[ok], L[ok]
        if not len(d):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        u = d / L[:, None]
        L = np.minimum(L - self.res, CARVE_RANGE)
        n = np.ceil(L / self.res).astype(np.int64)  # samples per ray (each ray only as long as itself)
        ray = np.repeat(np.arange(len(n)), n)
        first = np.cumsum(n) - n
        s = ((np.arange(int(n.sum())) - np.repeat(first, n)) * self.res).astype(np.float32)
        q = o[None, :] + u[ray] * s[:, None]
        q = q[q[:, 2] >= 0.0]
        flat = self._flat3(q)
        low = self._flat2(q[q[:, 2] < LOW_SEEN_Z])
        return flat, low

    def mark_driven(self, t: float, pose: Pose, footprint: Tuple[float, float, float] = (0.40, 0.39, 0.33)) -> None:
        """The cells under the base's footprint (front, back, side of base_link; shrunk DRIVEN_SHRINK for the pose's
        error) are floor seen now, and nothing is in their base band: the chassis stands there. (The LiDARs can't see
        the ring round the base: what they saw there before -- a person's feet, a speck -- would otherwise stay for
        DECAY_S under the robot; the 12-17 replay had 41 such ticks of 136 with the LiDARs alone.)"""
        self.recentre(pose[:2])
        f, b, sd = (v - DRIVEN_SHRINK for v in footprint)
        u, v = np.meshgrid(np.arange(-b, f, self.res / 2), np.arange(-sd, sd, self.res / 2), indexing="ij")
        w = to_world(np.c_[u.ravel(), v.ravel()], pose)
        cols = self._flat2(w)
        k1 = int(math.ceil(BASE_BAND[1] / self.res))
        with self.lock:
            self.floor_t.reshape(-1)[cols] = t
            self.count.reshape(-1, self.nz)[cols, :k1] = 0

    # --- the masks ---------------------------------------------------------------------------------------------------
    def occupied(self, t: float, band: Tuple[float, float] = BODY_BAND) -> np.ndarray:
        """(n, n) bool: a voxel in `band` (m over the floor) occupied now."""
        k0 = max(0, int(math.floor(band[0] / self.res)))
        k1 = min(self.nz, int(math.ceil(band[1] / self.res)))
        with self.lock:
            c = self.count[:, :, k0:k1]
            h = self.hit_t[:, :, k0:k1]
            return ((c >= HIT_MIN) & ((t - h) < self.decay_s)).any(2)

    def heights(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """(n, n) lowest and highest occupied voxel's bottom (m over the floor; nan: none)."""
        k = np.arange(self.nz) * self.res
        with self.lock:
            occ = (self.count >= HIT_MIN) & ((t - self.hit_t) < self.decay_s)
        any_ = occ.any(2)
        lo = np.where(any_, k[np.argmax(occ, 2)], np.nan)
        hi = np.where(any_, k[self.nz - 1 - np.argmax(occ[:, :, ::-1], 2)], np.nan)
        return lo, hi

    def seen_free(self, t: float, max_age: float = SEEN_S) -> np.ndarray:
        """(n, n) bool: the column's floor or low band seen (or driven: mark_driven) within max_age and nothing
        occupied in the base band."""
        with self.lock:
            seen = (t - self.floor_t) < max_age
        return seen & ~self.occupied(t, BASE_BAND)

    def seen_on(self, t: float, x0: float, y0: float, shape: Tuple[int, int], res: float,
                max_age: float = SEEN_S) -> np.ndarray:
        """seen_free resampled onto another grid (False outside this window)."""
        sf = self.seen_free(t, max_age)
        xs = x0 + (np.arange(shape[0]) + 0.5) * res
        ys = y0 + (np.arange(shape[1]) + 0.5) * res
        i = np.floor((xs - self.x0) / self.res).astype(np.int64)
        j = np.floor((ys - self.y0) / self.res).astype(np.int64)
        oki = (i >= 0) & (i < self.shape[0])
        okj = (j >= 0) & (j < self.shape[1])
        out = np.zeros(shape, bool)
        out[np.ix_(oki, okj)] = sf[np.ix_(i[oki], j[okj])]
        return out

    def points(self, t: float, band: Tuple[float, float] = BODY_BAND) -> np.ndarray:
        """(M, 2) xy (the map frame) of the occupied columns in `band`."""
        ii, jj = np.nonzero(self.occupied(t, band))
        return np.c_[self.x0 + (ii + 0.5) * self.res, self.y0 + (jj + 0.5) * self.res]

    def mask_on(self, t: float, band: Tuple[float, float], x0: float, y0: float, shape: Tuple[int, int],
                res: float) -> np.ndarray:
        """occupied(t, band) resampled onto another grid (cell centres looked up; False outside this window)."""
        occ = self.occupied(t, band)
        xs = x0 + (np.arange(shape[0]) + 0.5) * res
        ys = y0 + (np.arange(shape[1]) + 0.5) * res
        i = np.floor((xs - self.x0) / self.res).astype(np.int64)
        j = np.floor((ys - self.y0) / self.res).astype(np.int64)
        oki = (i >= 0) & (i < self.shape[0])
        okj = (j >= 0) & (j < self.shape[1])
        out = np.zeros(shape, bool)
        out[np.ix_(oki, okj)] = occ[np.ix_(i[oki], j[okj])]
        return out


__all__ = ["ARM_BAND", "BASE_BAND", "BODY_BAND", "LocalMap3D", "floor_margin", "to_world"]
