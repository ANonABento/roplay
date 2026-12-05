"""Scene layer: what the space is like, from one head look. Geometry only: no names, no objects.

    view = build_scene(load_head_frames("data/robot/items_1130/mix_04"))
    view.surfaces[0].height          # the work surface, metres above the floor
    view.regions                     # raised regions: candidates for the object layer, not objects
    view.map.is_occupied(pts)        # SceneMap: what space is filled

Steps (docs/vision_plan.md, step 1):
1. Depth (median of the frames given) -> points, put in the robot's floor frame with our FK + the
   profile's camera mount. The head depth image arrives registered to the colour image (profile:
   registered_to_color), so it is read with the colour camera's pose, intrinsics and lens; what
   was used is in `view.reading`. Frame: on the floor under base_link, +x ahead, +y left (the frame
   `sim/tabletop.py` uses), so heights are heights above the floor.
2. The robot's own body is cut out in 3-D by the self-filter (self_filter.py: built from the robot
   model, so any gripper or hand; joints without a reading are swept over their range). Depth
   pixels on a depth jump ("flying pixels", mid-air between an edge and what's behind it) go too.
3. Support surfaces: horizontal planes (height histogram peaks, then RANSAC with the normal kept
   near vertical, then a least-squares fit on the inliers). A list, not one table: demo 1 uses the
   biggest one above 0.3 m; shelves and the floor are more entries of the same kind.
4. Raised regions: points 1-45 cm above a surface and over it, gridded at 1 cm and joined, then
   split where they don't connect in 3-D (a vertical gap of 2 cm+). One region can be two touching
   items (its `peaks` say so), one item can show as two regions; the object layer decides. Each
   region has its box in the head colour image (1-99 % of its pixels: the prompt for the
   segmenter). Small regions right by a wrist or gripper are the robot's own (`robot_part`).
5. SceneMap: a 1 cm voxel grid of everything filled that isn't a support surface or the robot.

Nothing here reads the place or the items from config: only the robot profile and model.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay

from roplay.embodiment import load_profile
from roplay.embodiment.profile import EmbodimentProfile
from roplay.perception.camera import CameraGeometry, project

PROFILE = "agibot_g2_omnipicker"
MAX_RANGE = 2.0  # m: head depth is checked to ~1.24 m (A0); past ~2 m it is too noisy to plan with
ROBOT_MARGIN_MM = 80  # a pixel is "robot" if the twin's robot is at most this far behind the measured depth
ROBOT_DILATE = 8  # px around the robot's silhouette (edges, cables)
PLANE_BIN = 0.005  # m, height histogram bin
PLANE_TOL = 0.008  # m, RANSAC inlier distance
PLANE_MAX_TILT = np.deg2rad(10.0)  # a support surface is within this of horizontal
PLANE_MIN_FRAC = 0.03  # a surface holds at least this share of the points
RAISED = (0.01, 0.45)  # m above a surface: what counts as standing on it
GRID = 0.01  # m, region grid and voxel size
MIN_REGION_PTS = 30
GAP_Z = 0.02  # m: points of one 2-D region with an empty vertical gap of this or more between them are two
#                things (3 gripper-bracket points 26 cm over the cube joined its region and its prompt box, 12-04)
BOX_PCT = 1.0  # % trimmed at each side of a region's prompt box in the colour image (a stray point can't stretch it)
ROBOT_PART_PTS = 150  # a region with fewer points than this ...
ROBOT_PART_DIST = 0.08  # ... whose points are (median) this close to a wrist or gripper body is the robot's own
#                         (cable, bracket, camera module the model lacks), never a thing
ROBOT_PART_BODIES = r"^(arm_[lr]_link[4-7]|arm_[lr]_end_link|gripper_[lr]_.*)$"
PEAK_SEP = 0.04  # m, two peaks closer than this are one
PEAK_DIP = 0.015  # m, the dip between two peaks that makes them two things


# --- input ---------------------------------------------------------------------------------------
@dataclass
class HeadFrames:
    """One head look: colour, depth frames (one or more of the same still scene) and the joints."""

    color: np.ndarray  # HxWx3 uint8 RGB
    depths: List[np.ndarray]  # HxW uint16 mm each
    joints: Dict[str, float]
    name: str = ""
    twin: bool = False  # rendered by the twin, not taken by the robot

    def depth_median(self) -> np.ndarray:
        """Per-pixel median over the frames, ignoring missing readings (0)."""
        if len(self.depths) == 1:
            return self.depths[0]
        st = np.stack(self.depths).astype(float)
        st[st == 0] = np.nan
        with np.errstate(all="ignore"):
            med = np.nanmedian(st, axis=0)
        return np.nan_to_num(med, nan=0.0).astype(np.uint16)


def load_head_frames(path: str | Path) -> HeadFrames:
    """A saved look, in any of the layouts we record:
    - twin_snapshot folder: head_color.jpg, head_depth.npy, pose_tf.json (data/robot/snap_1130);
    - A1 live folder: <name>_color.jpg, <name>_depth.npy, <name>_alljoints.json (data/robot/a1/live2);
    - capture_view label: <label>_head_color.jpg, <label>_head_depth.npy, <label>.json
      (pass data/robot/items_1130/mix_04)."""
    from PIL import Image

    p = Path(path)
    twin = False
    if p.is_dir() and (p / "head_depth.npy").exists():
        img, dep = p / "head_color.jpg", p / "head_depth.npy"
        tf = json.loads((p / "pose_tf.json").read_text())
        joints, twin = tf["joints"], bool(tf.get("twin", False))
    elif p.is_dir() and (p / f"{p.name}_depth.npy").exists():
        img, dep = p / f"{p.name}_color.jpg", p / f"{p.name}_depth.npy"
        joints = json.loads((p / f"{p.name}_alljoints.json").read_text())
    else:
        img, dep = p.parent / f"{p.name}_head_color.jpg", p.parent / f"{p.name}_head_depth.npy"
        joints = json.loads((p.parent / f"{p.name}.json").read_text())["joints"]
    return HeadFrames(np.asarray(Image.open(img).convert("RGB")), [np.load(dep)],
                      {k: float(v) for k, v in joints.items() if v is not None}, p.name, twin)


# --- what comes out ------------------------------------------------------------------------------
@dataclass
class SupportSurface:
    """A horizontal surface things can stand on: n . p + d = 0 (n up), floor frame."""

    normal: np.ndarray  # (3,) unit, z > 0
    d: float
    height: float  # m above the floor at its centre
    polygon: np.ndarray  # (K, 2) x, y convex outline of what was seen of it
    near_x: float  # its edge nearest the robot, in front of the robot (|y| < 0.3 m)
    n_points: int
    label: str = "surface"  # "floor" when at the floor's height; never a name like "table"
    near_edge_seen: bool = True  # False: just past `near_x` is outside the view or behind the robot,
    #                              so the surface may go on toward the robot (it's where the view ends)

    def above(self, pts: np.ndarray) -> np.ndarray:
        """Signed height of points above the plane (m)."""
        return pts @ self.normal + self.d

    def over(self, xy: np.ndarray, margin: float = 0.03) -> np.ndarray:
        """Which (x, y) lie over the surface's seen outline, grown by `margin`."""
        poly = self.polygon
        c = poly.mean(0)
        grown = c + (poly - c) * (1 + margin / max(1e-6, float(np.linalg.norm(poly - c, axis=1).min())))
        return Delaunay(grown).find_simplex(xy) >= 0


@dataclass
class RaisedRegion:
    """Something standing on a surface, as geometry sees it. A candidate, not an object."""

    rid: int
    surface: int  # index into SceneView.surfaces
    points: np.ndarray  # (N, 3) floor frame
    colors: np.ndarray  # (N, 3) uint8, from the head colour image
    lo: np.ndarray  # (2,) x, y footprint (3rd percentile)
    hi: np.ndarray  # (2,) (97th percentile)
    height: float  # m, top above the surface
    box2d: Tuple[int, int, int, int]  # u0, v0, u1, v1 in head colour pixels (the segmenter prompt)
    peaks: List[Tuple[float, float, float]] = field(default_factory=list)  # x, y, height of separate tops
    structure: bool = False  # it goes on above the 45 cm cap (a wall, a person, a monitor): an
    #                          obstacle, never a pick candidate
    touches_robot: float = 0.0  # share of its pixels next to the robot's cut-out: ~1 = a sliver of
    #                             the robot's own edge (forearm, wrist cable), not a thing
    idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # its points' indices in SceneView.cloud
    robot_dist: float = float("inf")  # m, median distance of its points to the wrist / gripper bodies (small regions only)
    robot_part: bool = False  # few points right by a wrist or gripper: the robot's own (a cable, a bracket), not a thing

    @property
    def candidate(self) -> bool:
        """Could be a thing: not structure, not the robot's own."""
        return not self.structure and not self.robot_part

    @property
    def centre(self) -> np.ndarray:
        return np.r_[(self.lo + self.hi) / 2, float(np.median(self.points[:, 2]))]

    @property
    def size(self) -> np.ndarray:
        return self.hi - self.lo


class SceneMap(Protocol):
    """What space is filled. Demo 1: VoxelMap from one head view; later nvblox behind the same calls."""

    def update_view(self, cloud: np.ndarray, camera_pose: np.ndarray) -> None: ...

    def is_occupied(self, points: np.ndarray) -> np.ndarray: ...

    def obstacles_for_twin(self, explained: Optional[np.ndarray] = None) -> List[Tuple[np.ndarray, np.ndarray]]: ...


class VoxelMap:
    """1 cm voxels of filled space (floor frame). One view: what is behind a surface stays unknown,
    and unknown is not filled -- the twin's surfaces and the objects' completed shapes cover that."""

    def __init__(self, res: float = GRID):
        self.res = res
        self.cells: set = set()

    def _ijk(self, pts: np.ndarray) -> np.ndarray:
        return np.floor(np.atleast_2d(pts) / self.res).astype(np.int64)

    def update_view(self, cloud: np.ndarray, camera_pose: Optional[np.ndarray] = None) -> None:
        self.cells |= set(map(tuple, np.unique(self._ijk(cloud), axis=0)))

    def is_occupied(self, points: np.ndarray) -> np.ndarray:
        return np.array([tuple(c) in self.cells for c in self._ijk(points)], bool)

    def obstacles_for_twin(self, explained: Optional[np.ndarray] = None,
                           min_cells: int = 3) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Filled space no object explains, as boxes (centre, half size) for the rehearsal. `explained`:
        points of the objects the object layer built (their own shapes go in instead)."""
        cells = self.cells - (set(map(tuple, self._ijk(explained))) if explained is not None and len(explained) else set())
        if not cells:
            return []
        ijk = np.array(sorted(cells))
        lo = ijk.min(0)
        g = np.zeros(ijk.max(0) - lo + 1, bool)
        g[tuple((ijk - lo).T)] = True
        lab, n = ndimage.label(g, structure=np.ones((3, 3, 3)))
        out = []
        for s in ndimage.find_objects(lab):
            if s is None:
                continue
            a = np.array([sl.start for sl in s]) + lo
            b = np.array([sl.stop for sl in s]) + lo
            if np.prod(b - a) < min_cells:
                continue
            out.append(((a + b) / 2 * self.res, (b - a) / 2 * self.res))
        return out


@dataclass
class SceneView:
    """One look, geometry only."""

    frames: HeadFrames
    cloud: np.ndarray  # (N, 3) floor frame, robot cut out, within MAX_RANGE
    colors: np.ndarray  # (N, 3) uint8
    pixels: np.ndarray  # (N, 2) int: each point's depth pixel (u, v)
    robot_mask: np.ndarray  # HxW bool, depth image
    surfaces: List[SupportSurface]
    regions: List[RaisedRegion]
    map: VoxelMap
    T_color: np.ndarray  # 4x4 head colour camera -> floor frame
    timings: Dict[str, float]
    reading: Dict = field(default_factory=dict)  # how the depth image was read (registered or not, corrections,
    #                                              from the profile / ROPLAY_HEAD_CALIB / an argument; twin frames)
    depth_cam: Optional[object] = None  # the camera.DepthReading used (floor frame)

    @property
    def work_surface(self) -> Optional[SupportSurface]:
        """The biggest surface that isn't the floor (demo 1: the table)."""
        s = [x for x in self.surfaces if x.label != "floor"]
        return max(s, key=lambda x: x.n_points) if s else None

    def color_uv(self, pts: np.ndarray) -> np.ndarray:
        """(N, 2) int head colour pixels (u, v) of floor-frame points (may fall outside the image)."""
        cc = _Robot.get().P.cameras["head_color"]
        uv = project(pts, self.T_color, cc.intrinsics, cc.distortion)[0]
        return np.round(np.nan_to_num(uv, nan=-1.0)).astype(int)

    def pixel_rays(self, uv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Head colour pixels -> (camera centre (3,), unit ray directions (N, 3)) in the floor frame."""
        from roplay.perception.camera import undistort

        cc = _Robot.get().P.cameras["head_color"]
        fx, fy, cx, cy = cc.intrinsics
        xy = undistort((np.asarray(uv, float) - [cx, cy]) / [fx, fy], cc.distortion)
        d = np.c_[xy, np.ones(len(xy))] @ self.T_color[:3, :3].T
        return self.T_color[:3, 3].copy(), d / np.linalg.norm(d, axis=1, keepdims=True)


# --- building it ---------------------------------------------------------------------------------
class _Robot:
    """Profile, model and FK, loaded once."""

    _cache: Dict[str, "_Robot"] = {}

    def __init__(self, profile_name: str):
        import mujoco

        from roplay.perception.lidar import base_link_height
        from roplay.sim.g2_model import load_model

        self.P: EmbodimentProfile = load_profile(profile_name)
        self.m = load_model().compile()
        self.d = mujoco.MjData(self.m)
        self.geo = CameraGeometry(self.P, self.m)
        self.base_z = base_link_height(self.m, self.P)

    @classmethod
    def get(cls, name: str = PROFILE) -> "_Robot":
        if name not in cls._cache:
            cls._cache[name] = cls(name)
        return cls._cache[name]

    def to_floor(self, T: np.ndarray) -> np.ndarray:
        T = T.copy()
        T[2, 3] += self.base_z
        return T

    def robot_mask(self, depth: np.ndarray, joints: Dict[str, float]) -> np.ndarray:
        """Pixels of the head depth image where the robot itself is (the twin rendered at these joints)."""
        import mujoco

        from roplay.sim.sensors import SimCameras

        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        for n, v in joints.items():
            try:
                d.qpos[m.jnt_qposadr[m.joint(n).id]] = v
            except KeyError:
                pass
        mujoco.mj_kinematics(m, d)
        twin = SimCameras(m, d, self.P, None, np.random.default_rng(0)).render("head_depth").astype(float)
        real = depth.astype(float)
        robot = (twin > 0) & ((real == 0) | (twin <= real + ROBOT_MARGIN_MM))
        return ndimage.binary_dilation(robot, iterations=ROBOT_DILATE)

    @property
    def chassis_front_x(self) -> float:
        """Front of the robot's parts that never move (chassis, base), floor frame, from the model."""
        import mujoco

        if not hasattr(self, "_front"):
            m, d = self.m, self.d
            d.qpos[:] = m.qpos0
            mujoco.mj_kinematics(m, d)
            base_j = {j for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or
                      m.joint(j).name.startswith("base_")}

            def static(b):
                while b > 0:
                    if any(m.jnt_bodyid[j] == b and j not in base_j for j in range(m.njnt)):
                        return False
                    b = int(m.body_parentid[b])
                return True

            from roplay.perception.eyes.self_filter import _surface_points

            xs = []
            for g in range(m.ngeom):
                b = int(m.geom_bodyid[g])
                if b > 0 and static(b):
                    p = _surface_points(m, g, 0.01)
                    if len(p):
                        xs.append(float((p @ d.xmat[b].reshape(3, 3).T + d.xpos[b])[:, 0].max()))
            self._front = max(xs) if xs else 0.3
        return self._front

    @property
    def self_filter(self):
        from roplay.perception.eyes.self_filter import SelfFilter

        return SelfFilter.for_model(self.m)


def flying_pixels(depth_m: np.ndarray, jump: float = 0.03) -> np.ndarray:
    """Depth pixels on a depth jump (their 3x3 neighbourhood spans more than `jump` + 2 % of the
    range). At an edge the sensor mixes foreground and background, and those readings land in mid
    air between them (a halo around the hands, the cans, everything). Costs one pixel at every edge."""
    z = np.where(depth_m > 0, depth_m, np.nan)
    hi = ndimage.maximum_filter(np.nan_to_num(z, nan=0.0), size=3)
    lo = -ndimage.maximum_filter(np.nan_to_num(-z, nan=-1e3), size=3)
    return (depth_m > 0) & (hi - lo > jump + 0.02 * depth_m)


HOLE_WIN = 5  # px: a depth reading whose HOLE_WIN x HOLE_WIN neighbourhood is this much no-reading...
HOLE_FRAC = 0.1  # ...is dropped: inside sensor holes (dark, shiny, low-texture) the multi-frame median keeps
# junk from the few frames that read anything (robot day 12-05: a 0.58 / 0.70 m streak in the holes along a
# dark bin's front edge, 0.3 m in front of the bin, became an obstacle floating 26 cm over the table)


def hole_pixels(depth_m: np.ndarray, win: int = HOLE_WIN, frac: float = HOLE_FRAC) -> np.ndarray:
    """Depth readings among sensor holes (see HOLE_FRAC): not trusted."""
    holes = ndimage.uniform_filter((depth_m <= 0).astype(float), size=win)
    return (depth_m > 0) & (holes >= frac)


def _close(g: np.ndarray, it: int) -> np.ndarray:
    """Binary closing that keeps the grid's own border: scipy's erodes it (outside counts as empty),
    which cut the first 2 cm rows off every surface and region (the twin's table lost its front 4 cm)."""
    return ndimage.binary_closing(np.pad(g, it), iterations=it)[(slice(it, -it),) * g.ndim]


def _fit_plane(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    c = pts.mean(0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]
    n = n if n[2] > 0 else -n
    return n, -float(n @ c)


def _ransac_horizontal(pts: np.ndarray, rng: np.random.Generator, iters: int = 150) -> Optional[np.ndarray]:
    """Inlier mask of the best near-horizontal plane in `pts`."""
    best, best_n = None, 0
    cos_max = np.cos(PLANE_MAX_TILT)
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n)
        if L < 1e-9:
            continue
        n /= L
        if abs(n[2]) < cos_max:
            continue
        inl = np.abs((pts - a) @ n) < PLANE_TOL
        k = int(inl.sum())
        if k > best_n:
            best, best_n = inl, k
    if best is None:
        return None
    n, d = _fit_plane(pts[best])  # refine, then re-select with the refined plane
    if np.arccos(min(1.0, n[2])) > PLANE_MAX_TILT:
        return None
    return np.abs(pts @ n + d) < PLANE_TOL


def find_surfaces(cloud: np.ndarray, seed: int = 0) -> Tuple[List[SupportSurface], np.ndarray]:
    """Horizontal support surfaces, biggest first, and which points belong to any of them."""
    rng = np.random.default_rng(seed)
    z = cloud[:, 2]
    bins = np.arange(min(-0.05, z.min()), z.max() + PLANE_BIN, PLANE_BIN)
    h, e = np.histogram(z, bins=bins)
    hs = ndimage.uniform_filter1d(h.astype(float), 3)
    peaks = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1]
             and h[max(0, i - 1):i + 2].sum() >= PLANE_MIN_FRAC * len(cloud)]
    taken = np.zeros(len(cloud), bool)
    out: List[SupportSurface] = []
    for i in sorted(peaks, key=lambda i: -hs[i]):
        zc = (e[i] + e[i + 1]) / 2
        cand = np.flatnonzero(~taken & (np.abs(z - zc) < 0.03))
        if len(cand) < PLANE_MIN_FRAC * len(cloud):
            continue
        sub = cand if len(cand) <= 20000 else rng.choice(cand, 20000, replace=False)
        inl_sub = _ransac_horizontal(cloud[sub], rng)
        if inl_sub is None or inl_sub.sum() < 0.5 * PLANE_MIN_FRAC * len(cloud):
            continue
        n, d = _fit_plane(cloud[sub[inl_sub]])
        # select -> keep the biggest connected patch -> refit, twice: the RANSAC plane can be tilted a
        # little, which drops one end of the surface (the twin lost the table's front 4 cm this way)
        inl = np.zeros(0, int)
        for _ in range(2):
            inl = cand[np.abs(cloud[cand] @ n + d) < PLANE_TOL]
            if not len(inl):
                break
            # biggest connected patch (2 cm cells): other things at the same height are other surfaces
            xy = cloud[inl, :2]
            lo = xy.min(0)
            ij = np.floor((xy - lo) / 0.02).astype(int)
            g = np.zeros(ij.max(0) + 1, bool)
            g[ij[:, 0], ij[:, 1]] = True
            lab, k = ndimage.label(_close(g, 2))
            if k == 0:
                inl = np.zeros(0, int)
                break
            big = np.bincount(lab[ij[:, 0], ij[:, 1]])[1:].argmax() + 1
            inl = inl[lab[ij[:, 0], ij[:, 1]] == big]
            n, d = _fit_plane(cloud[inl])
        if len(inl) < PLANE_MIN_FRAC * len(cloud):
            continue
        taken[inl] = True
        p = cloud[inl]
        hull = p[ConvexHull(p[:, :2]).vertices, :2]
        mid = p[np.abs(p[:, 1]) < 0.3]
        near = float(np.percentile(mid[:, 0], 1)) if len(mid) > 20 else float(np.percentile(p[:, 0], 1))
        height = float(-(n[0] * p[:, 0].mean() + n[1] * p[:, 1].mean() + d) / n[2])
        out.append(SupportSurface(n, d, height, hull, near, len(inl), "floor" if abs(height) < 0.1 else "surface"))
    out.sort(key=lambda s: -s.n_points)
    return out, taken


def _peaks(pts: np.ndarray, base: float) -> List[Tuple[float, float, float]]:
    """Separate tops in a region: local maxima of the height grid with a real dip between them."""
    lo = pts[:, :2].min(0)
    ij = np.floor((pts[:, :2] - lo) / GRID).astype(int)
    hmap = np.full(ij.max(0) + 1, -np.inf)
    np.maximum.at(hmap, (ij[:, 0], ij[:, 1]), pts[:, 2] - base)
    filled = np.where(np.isfinite(hmap), hmap, 0.0)
    loc = (filled == ndimage.maximum_filter(filled, size=int(round(PEAK_SEP / GRID)) + 1)) & (filled > RAISED[0] + 0.01)
    cand = sorted(zip(*np.nonzero(loc)), key=lambda c: -filled[c])
    keep: List[Tuple[int, int]] = []
    for c in cand:
        ok = True
        for k in keep:
            if np.hypot(c[0] - k[0], c[1] - k[1]) * GRID < PEAK_SEP:
                ok = False
                break
            # the lowest point on the straight line between them must dip below the lower top
            t = np.linspace(0, 1, 2 + int(np.hypot(c[0] - k[0], c[1] - k[1])))
            line = filled[np.round(k[0] + t * (c[0] - k[0])).astype(int), np.round(k[1] + t * (c[1] - k[1])).astype(int)]
            if min(filled[c], filled[k]) - line.min() < PEAK_DIP:
                ok = False
                break
        if ok:
            keep.append(c)
    return [(float(lo[0] + (i + 0.5) * GRID), float(lo[1] + (j + 0.5) * GRID), float(filled[i, j])) for i, j in keep]


def _split_vertical(cloud: np.ndarray, idx: np.ndarray) -> List[np.ndarray]:
    """One 2-D region's points split where they don't connect in 3-D: 1 cm cells, neighbours up to
    GAP_Z apart vertically still join (depth holes on a side), an empty gap of GAP_Z or more splits
    (a stray point or a cable over an item is its own piece). Biggest piece first."""
    if len(idx) < 2 * MIN_REGION_PTS and np.ptp(cloud[idx, 2]) < GAP_Z:
        return [idx]
    q = cloud[idx]
    ijk = np.floor((q - q.min(0)) / GRID).astype(int)
    g = np.zeros(ijk.max(0) + 1, bool)
    g[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    gd = g.copy()  # each cell grown up by gz - 1: a gap of fewer than gz empty cells is bridged
    for t in range(1, int(round(GAP_Z / GRID))):
        gd[:, :, t:] |= g[:, :, :-t]
    lab, n = ndimage.label(gd, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return [idx]
    lp = lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    parts = [idx[lp == k] for k in range(1, n + 1)]
    return sorted(parts, key=len, reverse=True)


def _robust_box(q: np.ndarray, T_color: np.ndarray, color_cam) -> Tuple[int, int, int, int]:
    """The region's box in the colour image: BOX_PCT..100-BOX_PCT percentiles of its points' pixels
    (min/max let one stray point make the prompt box 2-3x the thing)."""
    uv = project(q, T_color, color_cam.intrinsics, color_cam.distortion)[0]
    uv = uv[np.isfinite(uv).all(1)]
    if not len(uv):
        return (0, 0, 0, 0)
    w, h = color_cam.size
    a, b = np.percentile(uv, [BOX_PCT, 100 - BOX_PCT], axis=0) if len(uv) >= 50 else (uv.min(0), uv.max(0))
    return (int(max(0, np.floor(a[0]))), int(max(0, np.floor(a[1]))), int(min(w - 1, np.ceil(b[0]))), int(min(h - 1, np.ceil(b[1]))))


def mark_robot_parts(regions: Sequence[RaisedRegion], sf, joints: Dict[str, float]) -> None:
    """Small regions (< ROBOT_PART_PTS points) whose points sit (median) within ROBOT_PART_DIST of a
    wrist or gripper body are the robot's own: covers, cables, the wrist camera's bracket."""
    for r in regions:
        if len(r.points) >= ROBOT_PART_PTS or r.structure:
            continue
        r.robot_dist = float(np.median(sf.distance(r.points, joints, ROBOT_PART_BODIES)))
        r.robot_part = r.robot_dist < ROBOT_PART_DIST


def find_regions(cloud: np.ndarray, colors: np.ndarray, surfaces: Sequence[SupportSurface], on_surface: np.ndarray,
                 T_color: np.ndarray, color_cam, pixels: Optional[np.ndarray] = None,
                 robot_mask: Optional[np.ndarray] = None) -> List[RaisedRegion]:
    regions: List[RaisedRegion] = []
    near_robot = ndimage.binary_dilation(robot_mask, iterations=4) if robot_mask is not None else None
    free = ~on_surface
    for si, s in enumerate(surfaces):  # every surface, the floor too (a bin stands there; under-table clutter is structure)
        hgt = s.above(cloud)
        tall = cloud[hgt >= RAISED[1], :2]  # what rises past the cap, for the structure flag
        sel = np.flatnonzero(free & (hgt > RAISED[0]) & (hgt < RAISED[1]))
        if not len(sel):
            continue
        sel = sel[s.over(cloud[sel, :2])]
        if not len(sel):
            continue
        p = cloud[sel]
        lo = p[:, :2].min(0)
        ij = np.floor((p[:, :2] - lo) / GRID).astype(int)
        grid = np.zeros(ij.max(0) + 1, int)
        np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
        lab, n = ndimage.label(_close(grid >= 2, 1))
        lab_pt = lab[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            for idx in _split_vertical(cloud, sel[lab_pt == k]):
                if len(idx) < MIN_REGION_PTS:
                    continue
                q = cloud[idx]
                lo_, hi_ = np.percentile(q[:, :2], 3, axis=0), np.percentile(q[:, :2], 97, axis=0)
                box = _robust_box(q, T_color, color_cam)
                base = -(s.d + s.normal[0] * q[:, 0].mean() + s.normal[1] * q[:, 1].mean()) / s.normal[2]
                top = float(np.percentile(s.above(q), 98))
                qlo, qhi = q[:, :2].min(0), q[:, :2].max(0)
                above_cap = int(((tall >= qlo) & (tall <= qhi)).all(1).sum()) if len(tall) else 0
                tr = float(near_robot[pixels[idx, 1], pixels[idx, 0]].mean()) if near_robot is not None else 0.0
                regions.append(RaisedRegion(len(regions), si, q, colors[idx], lo_, hi_, top, box, _peaks(q, base),
                                            structure=top > RAISED[1] - 0.03 or above_cap >= 20, touches_robot=tr,
                                            idx=idx))
    regions.sort(key=lambda r: -len(r.points))
    for i, r in enumerate(regions):
        r.rid = i
    return regions


def build_scene(frames: HeadFrames, profile: str = PROFILE, robot_cut: str = "model", calib=None) -> SceneView:
    """The scene layer for one head look. robot_cut: "model" (3-D self-filter from the robot model,
    any end effector; joints without readings are swept), "render" (the twin's depth image at the
    joints: needs every joint read, the old way), or "none". The depth image is read as the profile
    says (head_depth `registered_to_color`: on the colour camera's grid, with its pose, intrinsics and
    lens). calib: a `selfcal.HeadCalib` (small camera pose corrections, or a forced reading for an
    A/B); None: the robot's own (ROPLAY_HEAD_CALIB, else configs/robots/<profile>_head_calib.json),
    never for twin frames; none = the profile's chain as is. `view.reading` records which was used."""
    t: Dict[str, float] = {}
    t0 = time.perf_counter()
    R = _Robot.get(profile)
    sf = R.self_filter if robot_cut == "model" else None
    t["load"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    depth = frames.depth_median()
    cd, cc = R.P.cameras["head_depth"], R.P.cameras["head_color"]
    scale = cd.depth_scale_m or 0.001
    mask = R.robot_mask(depth, frames.joints) if robot_cut == "render" else np.zeros(depth.shape, bool)
    d2 = depth.copy()
    d2[mask | flying_pixels(depth * scale)] = 0  # (hole_pixels: the obstacles only -- items keep their edges)
    t["depth"] = time.perf_counter() - t0  # the depth read (median of the frames) and cleaned

    t0 = time.perf_counter()
    from roplay.perception.eyes.selfcal import HeadCalib, head_cameras

    src = "arg"
    if calib is None:  # the robot's corrections are for the robot's camera: never on twin frames
        calib, src = HeadCalib.for_robot(profile) if not frames.twin else (None, "")
        if calib is None:
            calib, src = HeadCalib(), "profile"
    dcam, T_c = head_cameras(R, frames.joints, calib)
    T_d, scale = dcam.T, dcam.scale
    pc, pixels = dcam.points_cam(d2, (d2 > 0) & (d2 * scale < MAX_RANGE))
    cloud = dcam.to_floor(pc)
    reading = dict(calib.describe(R.P), given_by=src, twin=bool(frames.twin))
    t["cloud"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if sf is not None:
        robot = sf.mask(cloud, frames.joints)
        mask[pixels[robot, 1], pixels[robot, 0]] = True
        mask = _close(mask, 2)  # one image of the robot, for the console + flags
        cloud, pixels = cloud[~robot], pixels[~robot]
    t["robot_cut"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    uv = project(cloud, T_c, cc.intrinsics, cc.distortion)[0]
    h, w = frames.color.shape[:2]
    ui = np.clip(np.round(uv[:, 0]), 0, w - 1).astype(int)
    vi = np.clip(np.round(uv[:, 1]), 0, h - 1).astype(int)
    colors = frames.color[vi, ui]
    t["colour"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    surfaces, on_surface = find_surfaces(cloud)
    for s in surfaces:  # is the near edge a real edge, or where the view (or the robot) cuts it off?
        ys = np.linspace(-0.3, 0.3, 25)
        probe = np.c_[np.full(25, s.near_x - 0.03), ys, -(s.d + s.normal[1] * ys + s.normal[0] * (s.near_x - 0.03)) / s.normal[2]]
        uvp = dcam.project(probe)[0]
        h_, w_ = depth.shape
        inside = np.isfinite(uvp).all(1) & (uvp[:, 0] >= 0) & (uvp[:, 0] < w_) & (uvp[:, 1] >= 0) & (uvp[:, 1] < h_)
        ui_, vi_ = np.clip(uvp[:, 0], 0, w_ - 1).astype(int), np.clip(uvp[:, 1], 0, h_ - 1).astype(int)
        s.near_edge_seen = bool((inside & ~mask[vi_, ui_]).mean() > 0.5)
    t["surfaces"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    regions = find_regions(cloud, colors, surfaces, on_surface, T_c, cc, pixels, mask if robot_cut != "none" else None)
    if robot_cut != "none":
        mark_robot_parts(regions, sf if sf is not None else R.self_filter, frames.joints)
    t["regions"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    vm = VoxelMap()
    vm.update_view(cloud[~on_surface & (cloud[:, 2] > 0.02)], T_d)
    t["map"] = time.perf_counter() - t0
    return SceneView(frames, cloud, colors, pixels, mask, surfaces, regions, vm, T_c, t, reading, dcam)


# --- picture ---------------------------------------------------------------------------------------
COLS = [(255, 0, 0), (0, 200, 255), (255, 200, 0), (0, 255, 0), (255, 0, 255), (255, 255, 255), (255, 128, 0),
        (128, 0, 255)]


def draw(view: SceneView, out: str | Path, max_regions: int = 8) -> None:
    """Head colour image with the work surface's outline, its near edge and the numbered regions."""
    from PIL import Image, ImageDraw

    R = _Robot.get()
    cc = R.P.cameras["head_color"]
    img = Image.fromarray(view.frames.color.copy())
    dr = ImageDraw.Draw(img)
    s = view.work_surface
    if s is not None:
        poly = np.r_[s.polygon, s.polygon[:1]]
        dense = np.concatenate([np.linspace(a, b, 40) for a, b in zip(poly[:-1], poly[1:])])
        z = -(s.d + dense @ s.normal[:2]) / s.normal[2]
        for u, v in project(np.c_[dense, z], view.T_color, cc.intrinsics, cc.distortion)[0]:
            if np.isfinite(u):
                dr.point((u, v), fill=(0, 255, 0))
        edge = np.array([[s.near_x, y, s.height] for y in np.linspace(-0.6, 0.6, 200)])
        for u, v in project(edge, view.T_color, cc.intrinsics, cc.distortion)[0]:
            if np.isfinite(u):
                dr.point((u, v), fill=(0, 255, 120))
    for r in view.regions[:max_regions]:
        c = (128, 128, 128) if r.structure else COLS[r.rid % len(COLS)]
        dr.rectangle(r.box2d, outline=c)
        dr.text((r.box2d[0], max(0, r.box2d[1] - 11)), f"#{r.rid}" + (f"x{len(r.peaks)}" if len(r.peaks) > 1 else ""),
                fill=c)
    img.save(out)
