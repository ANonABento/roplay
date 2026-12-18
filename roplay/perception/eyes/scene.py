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
   near vertical, then a least-squares fit on the inliers). A list, not one table: the work surface is
   chosen by `choose_work_surface` (within reach, the most candidate regions within reach, then the
   biggest -- not simply the biggest); shelves and the floor are more entries of the same kind. Each
   carries what the look measured of it: its noise model (sigma(r) = c r^2 on its inliers: the inlier
   band, the floor band and the support tolerance follow it), its near edge as a line (yaw: the robot
   not square to the table), coplanar patches joined across gaps that show no floor.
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
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay

from roplay.embodiment import load_profile
from roplay.embodiment.profile import EmbodimentProfile
from roplay.perception.camera import CameraGeometry, project

log = logging.getLogger(__name__)
_SAID: Dict[str, bool] = {}  # one-off warnings already given in this process

# the robot whose profile / model the eyes read (EYE-34: robot 2 or another gripper sets ROPLAY_PROFILE; the
# G2 omnipicker is the default because it is the only robot the eyes have been run on)
PROFILE = os.environ.get("ROPLAY_PROFILE", "agibot_g2_omnipicker")
MAX_RANGE = 2.0  # m: head depth is checked to ~1.24 m (A0); past ~2 m it is too noisy to plan with
ROBOT_MARGIN_MM = 80  # a pixel is "robot" if the twin's robot is at most this far behind the measured depth
ROBOT_DILATE = 8  # px around the robot's silhouette (edges, cables)
PLANE_BIN = 0.005  # m, height histogram bin
PLANE_TOL = 0.008  # m, RANSAC inlier distance -- and the floor of the final inlier band (below)
# The final inlier band grows with range (EYE-26): PLANE_NOISE_K x the plane's own noise at the point's range
# (`SupportSurface.sigma_at`: fitted per look on the plane's inliers, sigma = c * r^2, the stereo depth law), never
# under PLANE_TOL (the 12-05 fixture's value: it holds the near table) nor over PLANE_TOL_MAX (a 2 cm band would
# take in a mat, a lip, a sheet of paper as table).
PLANE_NOISE_K = 3.0
PLANE_TOL_MAX = 0.02  # m
NOISE_FLOOR = 0.001  # m: the noise model's floor (the depth's mm quantisation)
PLANE_SLAB = 0.03  # m: a plane's candidate points lie within this of it (first of the histogram peak's height, then
#                    of the fitted plane itself: a tilt of 1.2 deg over 1.5 m is 3 cm, EYE-25)
PLANE_MAX_TILT = np.deg2rad(10.0)  # a support surface is within this of horizontal
PLANE_MIN_FRAC = 0.03  # a surface holds at least this share of the points ...
PLANE_MIN_AREA = 0.10  # m^2: ... or covers at least this metric area (EYE-24: a share alone loses a cluttered or
#                        far table when the look sees much floor or wall; 0.1 m^2 = a 30 x 33 cm tray, the smallest
#                        top demo 1 works on). Only when the camera is known (each point's pixel footprint).
FLOOR_LABEL_M = 0.10  # m: a plane this close to the floor frame's z = 0 is the floor (EYE-23: base_link height from
#                       the model + the head calibration put the real floor at -17..-20 mm; a low coffee table is not
#                       a work surface for demo 1)
# coplanar patches of one surface (EYE-27): a table split by a row of items, a shadow, a seam or a stripe of depth
# holes is one surface when the gap between the patches shows no floor (points below the plane, moved to their ray's
# crossing). PATCH_MIN: patches smaller than this share of the main one are left out (specks at table height);
# PATCH_GAP_FLOOR: this share of the gap's cells showing the floor keeps them apart (two tables with floor between)
PATCH_MIN = 0.02
PATCH_GAP_FLOOR = 0.10
PATCH_GAP_OTHER = 0.25  # share of a gap's cells holding another, already-found surface: that surface splits them (12-14)
PATCH_CELL = 0.02  # m, the patch grid (as before)
# the near edge as a line (EYE-20 / EYE-09): the table's yaw relative to the robot, from the straightest near edge
EDGE_YAW_MAX = np.deg2rad(25.0)  # searched over +-this (the operator parks it at an angle; demo 2 drives up)
EDGE_BIN = 0.02  # m along the edge
EDGE_TOL = 0.01  # m: a bin's nearest point this close to the line is on the edge
YAW_SQUARE = np.deg2rad(1.0)  # |yaw| under this (or under the estimate's own resolution, EDGE_TOL / edge span): square
RAISED = (0.01, 0.45)  # m above a surface: what counts as standing on it
GRID = 0.01  # m, region grid and voxel size
MIN_REGION_PTS = 30  # (EYE-30, deferred: scaled by range it let 21-29 point slivers under the parked grippers back in
#                      on the 11-30 snapshots; the object layer's sweep finds small far things instead)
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
    # --- measured per look (defaults: a surface built by hand, a test) ---
    inliers: Optional[np.ndarray] = None  # its points' indices in the cloud it was found in
    residual_m: float = 0.0  # robust sigma (1.4826 MAD) of the inliers' distance to the plane
    noise_c: Optional[float] = None  # sigma(r) = noise_c * r^2 (m, r: range from the camera), fitted on the inliers
    yaw: float = 0.0  # rad: the near edge's direction (the table's own +x = robot +x rotated by yaw); 0 = square to
    #                   the robot, or not known (near edge unseen). See `edge`.
    near_u: Optional[float] = None  # the near edge line: x cos(yaw) + y sin(yaw) = near_u
    edge: Dict[str, Any] = field(default_factory=dict)  # the edge fit: yaw_est (deg), span_m, share (bins on the line),
    #                                                    near_x_band (the old |y| < 0.3 m percentile, EYE-20)
    patches: Dict[str, Any] = field(default_factory=dict)  # coplanar patches merged / left out (EYE-27)

    def above(self, pts: np.ndarray) -> np.ndarray:
        """Signed height of points above the plane (m)."""
        return pts @ self.normal + self.d

    def sigma_at(self, r) -> np.ndarray:
        """The plane's depth noise (1 sigma, m) at range(s) r from the camera: the per-look model, else its
        residual; never under NOISE_FLOOR."""
        r = np.asarray(r, float)
        if self.noise_c is not None:
            return np.maximum(NOISE_FLOOR, self.noise_c * r * r)
        return np.maximum(NOISE_FLOOR, np.full(r.shape, float(self.residual_m)))

    def height_at(self, xy) -> float:
        """The plane's height under (x, y)."""
        return float(-(self.d + self.normal[0] * xy[0] + self.normal[1] * xy[1]) / self.normal[2])

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(min(1.0, abs(float(self.normal[2]))))))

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
    work: Optional[SupportSurface] = None  # the surface build_scene chose to work on (choose_work_surface)
    surface_choice: Dict = field(default_factory=dict)  # why: each surface's score, the runner-up
    health: Dict = field(default_factory=dict)  # per-look calibration monitor (head pose vs the calib's validity,
    #                                             table tilt, floor height, plane noise): checks.py reads it

    @property
    def work_surface(self) -> Optional[SupportSurface]:
        """The surface to work on (demo 1: the table): build_scene's choice (`choose_work_surface`: within
        reach, holding the most candidate regions, then the biggest), else the biggest that isn't the floor."""
        if self.work is not None and any(x is self.work for x in self.surfaces):
            return self.work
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
            if not xs:  # (EYE-10: was a silent 0.3 m; a model with no static geometry is a broken model)
                raise RuntimeError("the robot model has no static (chassis / base) geometry: no chassis front")
            self._front = max(xs)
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


def _point_area(cloud: np.ndarray, origin: np.ndarray, focal: Tuple[float, float]) -> np.ndarray:
    """Each point's pixel footprint (m^2) on a horizontal plane through it: (r / fx) (r / fy) / cos(incidence)."""
    v = cloud - origin
    r = np.linalg.norm(v, axis=1)
    cos = np.clip(np.abs(v[:, 2]) / np.maximum(r, 1e-6), 0.2, 1.0)  # (grazing rays: capped at 5x)
    return (r / focal[0]) * (r / focal[1]) / cos


def _noise_c(dist: np.ndarray, r: np.ndarray) -> Optional[float]:
    """sigma(r) = c r^2 fitted on a plane's inliers (distance to the plane, range): c = the median over 10 cm range
    bins (>= 50 points each) of 1.4826 MAD(dist) / r^2. None: too few points."""
    if len(dist) < 50:
        return None
    k = np.floor(r / 0.10).astype(int)
    cs = []
    for b in np.unique(k):
        sel = k == b
        if sel.sum() < 50:
            continue
        dd = dist[sel]
        cs.append(1.4826 * float(np.median(np.abs(dd - np.median(dd)))) / float(np.mean(r[sel])) ** 2)
    return float(np.median(cs)) if cs else None


def _patches(cloud: np.ndarray, inl: np.ndarray, n: np.ndarray, d: float, origin: Optional[np.ndarray],
             merge: bool, other: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """A plane's inliers -> its biggest connected patch (PATCH_CELL cells, closed twice) plus, with `merge`, every
    other coplanar patch (>= PATCH_MIN of the main one) whose gap to the kept ones shows no floor: fewer than
    PATCH_GAP_FLOOR of the gap's cells hold floor points (points below the plane by obstacles.BELOW, moved to
    where their camera ray crosses the plane). A row of items, a shadow, a seam or a stripe of depth holes splits
    a table; a strip of floor between two tables does not join them (EYE-27). Nor does another surface found before
    this one (`other`: a bool mask over the cloud) filling >= PATCH_GAP_OTHER of the gap: robot 12-14, the table
    cloth's front hem (0.70 m), a far desk and a conveyor at the same height joined across the real 0.78 m table
    into one "surface" whose outline held the table's items. Returns (inliers kept, note)."""
    xy = cloud[inl, :2]
    lo = xy.min(0)
    ij = np.floor((xy - lo) / PATCH_CELL).astype(int)
    g = np.zeros(ij.max(0) + 1, bool)
    g[ij[:, 0], ij[:, 1]] = True
    lab, k = ndimage.label(_close(g, 2))
    if k == 0:
        return np.zeros(0, int), {}
    lp = lab[ij[:, 0], ij[:, 1]]
    counts = np.bincount(lp, minlength=k + 1)
    counts[0] = 0
    big = int(counts.argmax())
    keep = {big}
    note: Dict[str, Any] = {"merged": [], "left_out": [], "n_patches": int(k), "main_points": int(counts[big])}
    others = [int(c) for c in np.argsort(-counts) if c not in (0, big) and counts[c] >= PATCH_MIN * counts[big]]

    def centre(c):
        return [round(float(v), 3) for v in cloud[inl[lp == c], :2].mean(0)]

    if merge and others and origin is not None:
        from roplay.perception.eyes.obstacles import BELOW

        hgt = cloud @ n + d
        idx = np.flatnonzero(hgt < -BELOW)
        ho = float(origin @ n + d)
        floor = np.zeros(g.shape, int)
        if len(idx) and ho > 0:
            t = ho / (ho - hgt[idx])
            q = origin[:2] + t[:, None] * (cloud[idx, :2] - origin[:2])
            qi = np.floor((q - lo) / PATCH_CELL).astype(int)
            ok = (qi >= 0).all(1) & (qi < g.shape).all(1)
            np.add.at(floor, (qi[ok, 0], qi[ok, 1]), 1)
        floor_cell = floor >= 3
        other_cell = np.zeros(g.shape, bool)
        if other is not None and other.any():
            oq = np.floor((cloud[other, :2] - lo) / PATCH_CELL).astype(int)
            ok = (oq >= 0).all(1) & (oq < g.shape).all(1)
            cnt = np.zeros(g.shape, int)
            np.add.at(cnt, (oq[ok, 0], oq[ok, 1]), 1)
            other_cell = cnt >= 3
        main = lab == big
        centres = np.argwhere(np.ones(g.shape, bool)) + 0.5
        for c in others:
            comp = lab == c
            both = main | comp
            try:
                inside = (Delaunay(np.argwhere(both) + 0.5).find_simplex(centres) >= 0).reshape(g.shape)
            except Exception:  # noqa: BLE001 -- collinear cells: no area between them
                inside = both
            gap = inside & ~both
            share = float((gap & floor_cell).sum() / max(1, gap.sum()))
            oshare = float((gap & other_cell).sum() / max(1, gap.sum()))
            rec = dict(points=int(counts[c]), centre=centre(c), gap_floor_share=round(share, 3),
                       gap_other_share=round(oshare, 3))
            if share < PATCH_GAP_FLOOR and oshare < PATCH_GAP_OTHER:
                keep.add(c)
                main = main | comp
                note["merged"].append(rec)
            else:
                note["left_out"].append(rec)
    else:
        note["left_out"] = [dict(points=int(counts[c]), centre=centre(c)) for c in others]
    return inl[np.isin(lp, sorted(keep))], note


def near_edge_line(xy: np.ndarray, yaws: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """The surface's near edge as a line (EYE-20 / EYE-09): for each yaw, the points in EDGE_BIN strips along the
    edge direction and each strip's nearest point (along the yaw); the yaw whose strips line up best (most strips
    within EDGE_TOL of one level) is the edge's. Returns yaw (rad), near_u (x cos yaw + y sin yaw of the edge, None:
    no edge), span_m (the edge's seen length), share (strips on the line / strips), n (strips on the line)."""
    if len(xy) > 20000:
        xy = xy[np.random.default_rng(0).choice(len(xy), 20000, replace=False)]

    def score(a):
        c, s_ = np.cos(a), np.sin(a)
        u, v = xy @ [c, s_], xy @ [-s_, c]
        jb = np.floor((v - v.min()) / EDGE_BIN).astype(int)
        m = np.full(jb.max() + 1, np.inf)
        np.minimum.at(m, jb, u)
        ok = np.bincount(jb) >= 3
        mm = np.sort(m[ok])
        if len(mm) < 5:
            return (0, a, None, 0.0, 0.0)
        # the level most strips share: for each strip's value, how many lie within EDGE_TOL of it; the nearest wins
        cnt = np.searchsorted(mm, mm + EDGE_TOL, side="right") - np.searchsorted(mm, mm - EDGE_TOL, side="left")
        level = mm[int(np.argmax(cnt))]
        on = ok & (np.abs(m - level) < EDGE_TOL)
        vs = (np.flatnonzero(on) + 0.5) * EDGE_BIN + v.min()
        return (int(on.sum()), a, float(np.median(m[on])), float(np.ptp(vs)), float(on.sum() / ok.sum()))

    grid = np.arange(-EDGE_YAW_MAX, EDGE_YAW_MAX + 1e-9, np.deg2rad(0.5)) if yaws is None else yaws
    res = [score(a) for a in grid]
    top = max(r[0] for r in res)
    best = min((r for r in res if r[0] == top), key=lambda r: abs(r[1]))  # ties: the squarest
    if top and yaws is None:  # refine to 0.1 deg
        fine = [score(a) for a in best[1] + np.deg2rad(np.arange(-0.5, 0.51, 0.1))]
        top2 = max(r[0] for r in fine)
        b0 = best[1]
        best = min((r for r in fine if r[0] == top2), key=lambda r: abs(r[1] - b0))
    return dict(yaw=float(best[1]), near_u=best[2], span_m=round(best[3], 3), share=round(best[4], 3), n=int(best[0]))


def find_surfaces(cloud: np.ndarray, seed: int = 0, origin: Optional[np.ndarray] = None,
                  focal: Optional[Tuple[float, float]] = None) -> Tuple[List[SupportSurface], np.ndarray]:
    """Horizontal support surfaces, biggest first, and which points belong to any of them.
    origin / focal: the depth camera's centre (floor frame) and (fx, fy). With them a surface may be small in share
    but big in metric area (PLANE_MIN_AREA), the inlier band follows the plane's noise at range, coplanar patches
    split by items or shadows are joined, and each surface carries its noise model. Without them (a cloud from
    elsewhere: the rally's table, selfcal) the share and the fixed band apply as before."""
    rng = np.random.default_rng(seed)
    z = cloud[:, 2]
    N = len(cloud)
    area = _point_area(cloud, origin, focal) if origin is not None and focal is not None else None
    ranges = np.linalg.norm(cloud - origin, axis=1) if origin is not None else None

    def big_enough(count: float, m2: Optional[float], share: float = 1.0) -> bool:
        return count >= share * PLANE_MIN_FRAC * N or (m2 is not None and m2 >= share * PLANE_MIN_AREA)

    # (two empty bins past the highest point: a surface at the very top of the cloud -- a counter with nothing over
    # it -- is a peak too; the last bin never was)
    bins = np.arange(min(-0.05, z.min()), z.max() + 3 * PLANE_BIN, PLANE_BIN)
    h, e = np.histogram(z, bins=bins)
    ha = np.histogram(z, bins=bins, weights=area)[0] if area is not None else None
    hs = ndimage.uniform_filter1d(h.astype(float), 3)
    peaks = [i for i in range(1, len(hs) - 1) if hs[i] >= hs[i - 1] and hs[i] >= hs[i + 1]
             and big_enough(h[max(0, i - 1):i + 2].sum(), None if ha is None else float(ha[max(0, i - 1):i + 2].sum()))]
    taken = np.zeros(len(cloud), bool)
    out: List[SupportSurface] = []
    for i in sorted(peaks, key=lambda i: -hs[i]):
        zc = (e[i] + e[i + 1]) / 2
        cand = np.flatnonzero(~taken & (np.abs(z - zc) < PLANE_SLAB))
        if not big_enough(len(cand), None if area is None else float(area[cand].sum())):
            continue
        sub = cand if len(cand) <= 20000 else rng.choice(cand, 20000, replace=False)
        inl_sub = _ransac_horizontal(cloud[sub], rng)
        if inl_sub is None or not big_enough(
                inl_sub.sum(), None if area is None else float(area[sub[inl_sub]].sum()) * len(cand) / len(sub), 0.5):
            continue
        n, d = _fit_plane(cloud[sub[inl_sub]])
        floorish = abs(zc) < FLOOR_LABEL_M
        # select -> keep the biggest connected patch (and the coplanar patches whose gaps show no floor) -> refit,
        # twice: the RANSAC plane can be tilted a little, which drops one end of the surface (the twin lost the
        # table's front 4 cm this way). Candidates by their distance to the plane, not to the peak's height (EYE-25)
        inl = np.zeros(0, int)
        noise_c, pnote = None, {}
        for it in range(2):
            free = np.flatnonzero(~taken)
            cand = free[np.abs(cloud[free] @ n + d) < PLANE_SLAB]
            dc = cloud[cand] @ n + d
            tol = np.clip(PLANE_NOISE_K * noise_c * ranges[cand] ** 2, PLANE_TOL, PLANE_TOL_MAX) \
                if it and noise_c is not None and ranges is not None else PLANE_TOL
            inl = cand[np.abs(dc) < tol]
            if not len(inl):
                break
            inl, pnote = _patches(cloud, inl, n, d, origin, merge=not floorish, other=taken)
            if not len(inl):
                break
            n, d = _fit_plane(cloud[inl])
            if ranges is not None:
                noise_c = _noise_c(cloud[inl] @ n + d, ranges[inl])
        if not len(inl) or not big_enough(len(inl), None if area is None else float(area[inl].sum())):
            continue
        taken[inl] = True
        p = cloud[inl]
        res = p @ n + d
        hull = p[ConvexHull(p[:, :2]).vertices, :2]
        mid = p[np.abs(p[:, 1]) < 0.3]
        near = float(np.percentile(mid[:, 0], 1)) if len(mid) > 20 else float(np.percentile(p[:, 0], 1))
        height = float(-(n[0] * p[:, 0].mean() + n[1] * p[:, 1].mean() + d) / n[2])
        s = SupportSurface(n, d, height, hull, near, len(inl), "floor" if abs(height) < FLOOR_LABEL_M else "surface",
                           inliers=inl, residual_m=1.4826 * float(np.median(np.abs(res - np.median(res)))),
                           noise_c=noise_c, patches=pnote)
        if s.label != "floor":
            _edge(s, p[:, :2])
        out.append(s)
    out.sort(key=lambda s: -s.n_points)
    return out, taken


def _edge(s: SupportSurface, xy: np.ndarray) -> None:
    """The near edge line on s (near_edge_line): its yaw when the edge is long and straight enough to tell one
    (else square), near_u, and the line's x on the robot's centre line (s.edge["near_x_line"]). s.near_x stays the
    |y| < 0.3 m percentile (also s.edge["near_x_band"]; EYE-20 compares the two). build_scene squares the
    surface up again when its near edge turns out unseen (then the line is the view's edge, not the table's)."""
    e = near_edge_line(xy)
    e["near_x_band"] = round(float(s.near_x), 4)
    yaw = e["yaw"]
    res = float(np.arctan2(EDGE_TOL, max(e["span_m"], 1e-3)))  # the estimate's own resolution
    e["yaw_est_deg"], e["yaw_res_deg"] = round(float(np.degrees(yaw)), 2), round(float(np.degrees(res)), 2)
    s.edge = e
    if e["near_u"] is None:
        s.near_u = float(s.near_x)
        return
    if abs(yaw) < max(YAW_SQUARE, res):
        sq = near_edge_line(xy, np.array([0.0]))
        e["near_x_line"] = round(float(sq["near_u"]), 4) if sq["near_u"] is not None else None
        s.near_u = float(s.near_x)
    else:
        s.yaw, s.near_u = float(yaw), float(e["near_u"])
        # (near_x stays the |y| < 0.3 m value every consumer reads -- the twin, the tape checks; the line's x on the
        # robot's centre line is here, and the yawed table rectangle starts at near_u)
        e["near_x_line"] = round(float(s.near_u / np.cos(yaw)), 4)


def square_up(s: SupportSurface) -> None:
    """s back to square (its near edge wasn't seen: the line found is where the view ends, not the table)."""
    if s.yaw:
        s.edge["yaw_dropped"] = "near edge unseen"
        s.yaw = 0.0
    s.near_u = float(s.near_x)


def choose_work_surface(surfaces: Sequence[SupportSurface], regions: Sequence[RaisedRegion], cloud: np.ndarray,
                        reach: Sequence[Tuple[np.ndarray, float]]) -> Tuple[Optional[SupportSurface], Dict]:
    """The surface to work on (EYE-22: was the biggest non-floor plane by points). Each non-floor surface is
    scored, in order: within an arm's reach (some of its seen points within reach of a shoulder: `reach` =
    [(shoulder, arm length + lean)], tidy.arm_reach), the candidate regions it holds within reach, then its
    points. Returns
    (the surface or None, a note: every surface's score, the chosen one, the runner-up, and whether the choice
    differs from the old biggest-plane rule)."""
    rows = []
    for i, s in enumerate(surfaces):
        if s.label == "floor":
            continue
        idx = s.inliers if s.inliers is not None and len(s.inliers) else None
        if idx is not None and reach:
            P = cloud[idx[:: max(1, len(idx) // 4000)]]
            gap = min(float(np.min(np.linalg.norm(P - sh, axis=1))) - L for sh, L in reach)
        else:
            gap = 0.0  # not known: as reachable
        # candidates it holds within reach (clutter on the next table, out of reach, doesn't make it the work table)
        n_c = sum(1 for r in regions if r.surface == i and r.candidate
                  and (not reach or min(float(np.linalg.norm(r.centre - sh)) - L for sh, L in reach) <= 0.0))
        rows.append(dict(i=i, height=round(float(s.height), 3), n_points=int(s.n_points), candidates=int(n_c),
                         reachable=bool(gap <= 0.0), reach_gap_m=round(gap, 3), near_x=round(float(s.near_x), 3)))
    if not rows:
        return None, {"surfaces": [], "why": "no surface other than the floor"}
    ranked = sorted(rows, key=lambda r: (not r["reachable"], -r["candidates"], -r["n_points"]))
    biggest = max(rows, key=lambda r: r["n_points"])
    note = {"surfaces": rows, "chosen": ranked[0]["i"], "runner_up": ranked[1]["i"] if len(ranked) > 1 else None,
            "biggest": biggest["i"], "why": "within reach, most candidate regions, then most points"}
    return surfaces[ranked[0]["i"]], note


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
                 robot_mask: Optional[np.ndarray] = None, origin: Optional[np.ndarray] = None) -> List[RaisedRegion]:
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
        # a point that also stands on a higher surface under it is that surface's, not this one's (robot 12-14: the
        # table cloth's hem, 8 cm under the table top, had an outline around the whole table and took its items)
        for t in surfaces:
            if len(sel) and t is not s and t.label != "floor" and t.height > s.height + RAISED[0]:
                sel = sel[~(t.over(cloud[sel, :2]) & (t.above(cloud[sel]) > -PLANE_TOL))]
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


def build_scene(frames: HeadFrames, profile: str = PROFILE, robot_cut: str = "model", calib=None,
                geometry_only: bool = False) -> SceneView:
    """The scene layer for one head look. robot_cut: "model" (3-D self-filter from the robot model,
    any end effector; joints without readings are swept), "render" (the twin's depth image at the
    joints: needs every joint read, the old way), or "none". The depth image is read as the profile
    says (head_depth `registered_to_color`: on the colour camera's grid, with its pose, intrinsics and
    lens). calib: a `selfcal.HeadCalib` (small camera pose corrections, or a forced reading for an
    A/B); None: the robot's own (ROPLAY_HEAD_CALIB, else configs/robots/<profile>_head_calib.json),
    never for twin frames; none = the profile's chain as is. `view.reading` records which was used.
    geometry_only: a side look's (eyes/sweep.py: only its cloud, floor plane and camera are used -- obstacles and
    seen space): no raised regions, work surface or voxel map (about a third of a scene; 12-11)."""
    t: Dict[str, float] = {}
    t0 = time.perf_counter()
    if (os.environ.get("ROPLAY_EYES_DEPTH") or "sensor").lower() != "sensor" and not _SAID.get("depth"):
        # (EYE-65) the learned depth is a bench option only (eyes_bench.py --depth): setting this does nothing here
        log.warning("ROPLAY_EYES_DEPTH=%s is not wired into the look: the raw sensor depth is used",
                    os.environ["ROPLAY_EYES_DEPTH"])
        _SAID["depth"] = True
    R = _Robot.get(profile)
    sf = R.self_filter if robot_cut == "model" else None
    t["load"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    depth = frames.depth_median()
    cd, cc = R.P.cameras["head_depth"], R.P.cameras["head_color"]
    if not cd.depth_scale_m:  # (EYE-19: was a silent 0.001 -- a sensor in 0.1 mm units would read 10x far)
        raise ValueError(f"profile {profile}: head_depth has no depth_scale_m")
    scale = cd.depth_scale_m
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
    origin = np.asarray(T_d, float)[:3, 3]
    surfaces, on_surface = find_surfaces(cloud, origin=origin, focal=(float(dcam.intrinsics[0]), float(dcam.intrinsics[1])))
    for s in surfaces:
        s.near_edge_seen = near_edge_seen(s, dcam, mask, depth.shape)
        if not s.near_edge_seen:
            square_up(s)
    t["surfaces"] = time.perf_counter() - t0

    if geometry_only:
        regions, work, choice, vm = [], None, {"skipped": "geometry only (a side look)"}, VoxelMap()
        view = SceneView(frames, cloud, colors, pixels, mask, surfaces, regions, vm, T_c, t, reading, dcam, work, choice)
        view.health = look_health(view, calib_valid=None if frames.twin else calib_validity(profile, src))
        return view

    t0 = time.perf_counter()
    regions = find_regions(cloud, colors, surfaces, on_surface, T_c, cc, pixels, mask if robot_cut != "none" else None,
                           origin=origin)
    if robot_cut != "none":
        mark_robot_parts(regions, sf if sf is not None else R.self_filter, frames.joints)
    t["regions"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    from roplay.perception.eyes.tidy import REACH_LEAN, arm_reach

    work, choice = choose_work_surface(surfaces, regions, cloud,
                                       [(sh, L + REACH_LEAN) for sh, L in arm_reach(frames.joints)])
    t["work_surface"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    vm = VoxelMap()
    vm.update_view(cloud[~on_surface & (cloud[:, 2] > 0.02)], T_d)
    t["map"] = time.perf_counter() - t0
    view = SceneView(frames, cloud, colors, pixels, mask, surfaces, regions, vm, T_c, t, reading, dcam, work, choice)
    view.health = look_health(view, calib_valid=None if frames.twin else calib_validity(profile, src))
    return view


NEAR_PROBE_M = 0.03  # m in front of the near edge: where the probes look for what lies past it
NEAR_PROBES = 25  # probes along +-0.3 m of the edge (the arms' work zone in front of the robot)


def near_edge_seen(s: SupportSurface, dcam, robot_mask: np.ndarray, shape: Tuple[int, int]) -> bool:
    """Is the near edge a real edge, or where the view (or the robot) cuts the surface off? Probes NEAR_PROBE_M in
    front of the edge line (along its yaw: EYE-21), over +-0.3 m: seen when most probes that aren't behind the
    robot fall inside the image. Probes behind the robot (its arms parked in front of the table) are unknown, not
    unseen; with fewer than 5 left the edge counts as unseen (as before: the robot hides it)."""
    c, s_ = np.cos(s.yaw), np.sin(s.yaw)
    nu = float(s.near_u if s.near_u is not None else s.near_x) - NEAR_PROBE_M
    vs = np.linspace(-0.3, 0.3, NEAR_PROBES)
    xs, ys = nu * c - vs * s_, nu * s_ + vs * c
    probe = np.c_[xs, ys, -(s.d + s.normal[0] * xs + s.normal[1] * ys) / s.normal[2]]
    uvp = dcam.project(probe)[0]
    h_, w_ = shape
    inside = np.isfinite(uvp).all(1) & (uvp[:, 0] >= 0) & (uvp[:, 0] < w_) & (uvp[:, 1] >= 0) & (uvp[:, 1] < h_)
    ui_, vi_ = np.clip(np.nan_to_num(uvp[:, 0]), 0, w_ - 1).astype(int), np.clip(np.nan_to_num(uvp[:, 1]), 0, h_ - 1).astype(int)
    behind_robot = inside & robot_mask[vi_, ui_]
    known = ~behind_robot
    s.edge["probes"] = dict(inside=int(inside.sum()), behind_robot=int(behind_robot.sum()), of=NEAR_PROBES)
    if known.sum() < 5:
        return False
    return bool((inside & known).sum() > 0.5 * known.sum())


def calib_validity(profile: str, src: str) -> Optional[Dict]:
    """The head calibration's validity block (configs/robots/<profile>_head_calib.json `valid`: the joint ranges of
    the looks it was fitted on) when the robot's own calibration was used, else None."""
    if src not in ("file", "env"):
        return None
    from roplay.embodiment.profile import REPO_ROOT

    f = Path(os.environ["ROPLAY_HEAD_CALIB"]) if src == "env" and os.environ.get("ROPLAY_HEAD_CALIB") else \
        REPO_ROOT / "configs" / "robots" / f"{profile}_head_calib.json"
    try:
        return json.loads(f.read_text()).get("valid")
    except (OSError, ValueError):
        return None


FLOOR_CHECK_MIN_POINTS = 20000  # floor points the floor-height check needs in the image's central part ...
FLOOR_CHECK_EDGE = 0.15  # ... the image's outer 15 % on every side left out (12-15: the check read image-edge
#                          patches of ~5k points, left -49 mm and right +13 mm, flipping with which had more points;
#                          the registered depth's rim reads low, obstacles.BORDER_PX)


def floor_check(view) -> Dict[str, Any]:
    """The floor's height (and tilt) from a large central patch of it: the floor surfaces' points away from the image
    edges, when there are at least FLOOR_CHECK_MIN_POINTS of them; else `floor_check_skipped` and why (the floor
    shows only at the image's edges, or not at all). Floor frame: a right calibration reads ~0 mm."""
    fl = [x for x in view.surfaces if x.label == "floor"]
    if not fl:
        return {"floor_check_skipped": "no floor seen"}
    px = getattr(view, "pixels", None)
    shape = getattr(getattr(view, "robot_mask", None), "shape", None)
    if px is None or shape is None or any(x.inliers is None for x in fl):
        return {"floor_check_skipped": "the floor's pixels aren't known"}
    H, W = shape[:2]
    idx = np.concatenate([np.asarray(x.inliers) for x in fl])
    p = px[idx]
    mu, mv = max(FLOOR_CHECK_EDGE * W, 40), max(FLOOR_CHECK_EDGE * H, 40)
    central = (p[:, 0] >= mu) & (p[:, 0] < W - mu) & (p[:, 1] >= mv) & (p[:, 1] < H - mv)
    n = int(central.sum())
    if n < FLOOR_CHECK_MIN_POINTS:
        return {"floor_check_skipped": f"{n} floor points in the image's central part (< {FLOOR_CHECK_MIN_POINTS}; "
                                       f"{len(idx)} in all): the floor shows only at the edges", "floor_central_n": n}
    P = view.cloud[idx[central]]
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    tilt = float(np.degrees(np.arctan(np.hypot(coef[0], coef[1]))))
    return {"floor_height_mm": round(float(np.median(P[:, 2])) * 1e3, 1), "floor_tilt_deg": round(tilt, 3),
            "floor_central_n": n}


def look_health(view: SceneView, calib_valid: Optional[Dict] = None) -> Dict:
    """The per-look calibration monitor (RT-61 / EYE-62 / SIM-56): the head pose against the joint ranges the head
    calibration was fitted on (with its tolerance), the work plane's tilt (the table's own: scene info, the twin builds
    it), the floor's height and tilt from a large central patch (floor_check), and the work plane's noise. checks.py
    turns these into warnings / info; the numbers go in the look's record either way."""
    out: Dict[str, Any] = {}
    s = view.work_surface
    if s is not None:
        out.update(table_tilt_deg=round(s.tilt_deg, 3), table_residual_mm=round(s.residual_m * 1e3, 2),
                   table_sigma_1m_mm=round(float(s.sigma_at(1.0)) * 1e3, 2))
    if s is not None:
        n = np.asarray(s.normal, float)
        out.update(table_pitch_deg=round(float(np.degrees(np.arctan2(n[0], n[2]))), 3),
                   table_roll_deg=round(float(np.degrees(np.arctan2(n[1], n[2]))), 3))
    out.update(floor_check(view))
    if calib_valid:
        tol = float(calib_valid.get("tol_rad", 0.0))
        outside = []
        for j, (lo, hi) in (calib_valid.get("joints") or {}).items():
            v = view.frames.joints.get(j)
            if v is not None and not (lo - tol <= v <= hi + tol):
                outside.append(dict(joint=j, value=round(float(v), 4), fitted=[lo, hi], tol_rad=tol))
        out["calib_outside"] = outside
        out["calib_limits"] = {k: calib_valid.get(k) for k in ("table_tilt_deg", "floor_abs_mm") if k in calib_valid}
    return out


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
