"""Where a camera is and what its pixels mean, from our own FK -- the same on the twin and the robot.

A camera's pose comes from the robot model (URDF) at the joint angles stored with the frame, plus
the profile's factory-calibrated mount (checked on the robot 2026-11-28: our FK matches the robot's
own TF tree to 0.00 mm). Everything here is in OpenCV pixels and optical frames (+z forward, +x
right, +y down); color lenses distort (OpenCV k1 k2 p1 p2 k3 in the profile and on each frame).

    geo = CameraGeometry(profile)
    T = geo.pose(frame.name, frame.joints)        # 4x4 camera -> base_link
    pts = depth_points(frame, T)                  # Nx3 in base_link
    uv, z = project(pts, geo.pose("head_color", frame.joints), color_frame.intrinsics,
                    color_frame.distortion)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.robot.interface import CameraFrame


def quat_xyzw_to_mat(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)  # rounded profile quats aren't unit
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mount_transform(profile: EmbodimentProfile, name: str) -> Tuple[str, np.ndarray]:
    """(robot link, 4x4 camera -> link) following mounts on other cameras (head_depth -> head_color)."""
    T = np.eye(4)
    while True:
        mount = profile.cameras[name].mount
        if mount.q is None:
            raise ValueError(f"camera {name}: mount rotation not measured yet")
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = quat_xyzw_to_mat(mount.q), mount.t
        T = M @ T
        if mount.parent not in profile.cameras:
            return mount.parent, T
        name = mount.parent


class CameraGeometry:
    """Camera poses in base_link by FK on the robot model (no world, no noise)."""

    def __init__(self, profile: EmbodimentProfile, model: Optional[mujoco.MjModel] = None):
        if model is None:
            from roplay.sim.g2_model import load_model

            model = load_model().compile()
        self.profile, self.m = profile, model
        self.d = mujoco.MjData(model)
        self._base = model.body(profile.base_frame).id

    def link_pose(self, link: str, joints: Mapping[str, float]) -> np.ndarray:
        """4x4 link -> base_link at these joint angles (missing joints: 0)."""
        d = self.d
        d.qpos[:] = self.m.qpos0
        for n, v in joints.items():
            try:
                jid = self.m.joint(n).id
            except KeyError:
                continue
            d.qpos[self.m.jnt_qposadr[jid]] = v
        mujoco.mj_kinematics(self.m, d)
        b = self.m.body(link).id

        def T(i):
            M = np.eye(4)
            M[:3, :3], M[:3, 3] = d.xmat[i].reshape(3, 3), d.xpos[i]
            return M

        return np.linalg.inv(T(self._base)) @ T(b)

    def pose(self, name: str, joints: Mapping[str, float]) -> np.ndarray:
        """4x4 camera (optical frame) -> base_link. For a depth camera this is the sensor's own pose;
        where its pixels are, see `image_pose` / `depth_reading`."""
        link, T = mount_transform(self.profile, name)
        return self.link_pose(link, joints) @ T

    def image_pose(self, name: str, joints: Mapping[str, float]) -> np.ndarray:
        """4x4 optical frame -> base_link of the camera whose pixel grid `name`'s images are on (a
        depth camera registered to colour: the colour camera)."""
        return self.pose(image_camera(self.profile, name), joints)


def image_camera(profile: EmbodimentProfile, name: str) -> str:
    """The camera whose pixel grid `name`'s images are on: itself, or for a depth camera flagged
    `registered_to_color`, the colour camera it is mounted on (the driver aligns depth to it)."""
    spec = profile.cameras[name]
    if spec.registered_to_color:
        parent = spec.mount.parent
        if parent not in profile.cameras:
            raise ValueError(f"camera {name}: registered_to_color, but mounted on {parent!r}, not a camera")
        return parent
    return name


@lru_cache(maxsize=16)
def _ray_grid(intrinsics: Tuple[float, float, float, float], distortion: Optional[Tuple[float, ...]],
              h: int, w: int) -> np.ndarray:
    """(h, w, 2) normalized pinhole coordinates (x/z, y/z) each pixel looks along (lens undone)."""
    fx, fy, cx, cy = intrinsics
    v, u = np.mgrid[0:h, 0:w].astype(np.float64)
    xy = np.stack([(u - cx) / fx, (v - cy) / fy], axis=-1)
    if distortion and any(distortion):
        xy = undistort(xy, distortion)
    xy.setflags(write=False)
    return xy


@dataclass
class DepthReading:
    """What a depth image's pixels mean: the pose of the camera whose pixel grid it is on (optical
    frame -> the frame of `T`: base_link from `depth_reading`), its intrinsics and lens, and metres
    per depth unit. Pixel (u, v) with value z lies at z * (undistorted ray of (u, v))."""

    T: np.ndarray
    intrinsics: Tuple[float, float, float, float]
    distortion: Optional[Tuple[float, ...]]
    scale: float
    registered: bool = False  # read on the colour camera's grid (the profile's registered_to_color)

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """(N, 3) camera-frame directions with z = 1 for pixels (u, v) (any, not only integer ones)."""
        fx, fy, cx, cy = self.intrinsics
        xy = np.stack([(np.asarray(u, float) - cx) / fx, (np.asarray(v, float) - cy) / fy], -1)
        if self.distortion and any(self.distortion):
            xy = undistort(xy, self.distortion)
        return np.c_[xy, np.ones(len(xy))]

    def points_cam(self, depth: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Camera-frame points of the depth pixels in `mask` (row-major order, as np.nonzero), and (u, v)."""
        v, u = np.nonzero(mask)
        z = depth[v, u].astype(float) * self.scale
        g = _ray_grid(tuple(float(x) for x in self.intrinsics),
                      tuple(float(x) for x in self.distortion) if self.distortion else None, *depth.shape)
        xy = g[v, u]
        return np.c_[xy * z[:, None], z], np.c_[u, v]

    def to_frame(self, pc: np.ndarray) -> np.ndarray:
        return pc @ self.T[:3, :3].T + self.T[:3, 3]

    to_floor = to_frame  # selfcal's name (its T is in the floor frame)

    def points(self, depth: np.ndarray, mask: Optional[np.ndarray] = None, stride: int = 1,
               max_range: float = math.inf) -> Tuple[np.ndarray, np.ndarray]:
        """(N, 3) points in T's frame of the valid pixels (0 < z < max_range, and `mask` where given;
        every `stride`-th pixel each way), and their (u, v). Works on the strided grid only (the same points, in
        the same row-major order, as `points_cam` on a full-size mask; 12-17: the full-size nonzero was the floor
        watch's biggest cost on the Thor)."""
        z = depth[::stride, ::stride].astype(np.float64) * self.scale
        sub = (z > 0) & (z < max_range)
        if mask is not None:
            sub &= mask[::stride, ::stride]
        vi, ui = np.nonzero(sub)
        zz = z[vi, ui]
        v, u = vi * stride, ui * stride
        g = _ray_grid(tuple(float(x) for x in self.intrinsics),
                      tuple(float(x) for x in self.distortion) if self.distortion else None, *depth.shape)
        xy = g[v, u]
        return self.to_frame(np.c_[xy * zz[:, None], zz]), np.c_[u, v]

    def project(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) and z (N,) of points in T's frame."""
        return project(pts, self.T, self.intrinsics, self.distortion)


def depth_reading(profile: EmbodimentProfile, geo: "CameraGeometry", name: str,
                  joints: Mapping[str, float]) -> DepthReading:
    """How to read depth camera `name`'s image at these joints, in base_link (see `image_camera`)."""
    spec = profile.cameras[name]
    img = image_camera(profile, name)
    s = profile.cameras[img]
    return DepthReading(geo.pose(img, joints), tuple(s.intrinsics), tuple(s.distortion) if s.distortion else None,
                        float(spec.depth_scale_m or 0.001), registered=img != name)


def depth_points(frame: CameraFrame, T_base_cam: Optional[np.ndarray] = None, stride: int = 1,
                 max_range: float = math.inf) -> np.ndarray:
    """Nx3 points from a depth frame (valid pixels only), in base_link if `T_base_cam` is given,
    else in the camera's optical frame. Reads the frame's own intrinsics and lens (`distortion`):
    for a registered depth image, give the colour camera's (or use `depth_reading`)."""
    if not frame.is_depth:
        raise ValueError(f"{frame.name} is not a depth frame")
    rd = DepthReading(np.eye(4) if T_base_cam is None else T_base_cam, tuple(frame.intrinsics),
                      tuple(frame.distortion) if frame.distortion else None, float(frame.depth_scale_m))
    return rd.points(frame.image, stride=stride, max_range=max_range)[0]


def distort(xy: np.ndarray, k: Optional[Sequence[float]]) -> np.ndarray:
    """Normalized pinhole coords (x/z, y/z) -> where the lens puts them (OpenCV k1 k2 p1 p2 k3)."""
    if not k:
        return xy
    k1, k2, p1, p2, k3 = (list(k) + [0.0] * 5)[:5]
    x, y = xy[..., 0], xy[..., 1]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    return np.stack([x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                     y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=-1)


def undistort(xy_d: np.ndarray, k: Optional[Sequence[float]], iters: int = 20) -> np.ndarray:
    """Inverse of `distort` (fixed-point iteration, as OpenCV's undistortPoints)."""
    if not k:
        return xy_d
    xy = xy_d.copy()
    for _ in range(iters):
        xy = xy + (xy_d - distort(xy, k))
    return xy


def project(points_base: np.ndarray, T_base_cam: np.ndarray,
            intrinsics: Tuple[float, float, float, float],
            distortion: Optional[Sequence[float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) and depths (N,) of base_link points in a camera; depth <= 0 = behind it.
    `distortion`: the lens (frame.distortion / the profile's); None = ideal pinhole."""
    p = np.atleast_2d(points_base)
    c = (p - T_base_cam[:3, 3]) @ T_base_cam[:3, :3]
    fx, fy, cx, cy = intrinsics
    z = c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = distort(c[:, :2] / z[:, None], distortion)
    uv = np.stack([fx * xy[:, 0] + cx, fy * xy[:, 1] + cy], axis=1)
    return uv, z


def base_to_map(points_base: np.ndarray, base_pose: Tuple[float, float, float],
                base_z: float = 0.0) -> np.ndarray:
    """base_link points -> map frame for a base at (x, y, yaw); `base_z` = base_link height."""
    x, y, yaw = base_pose
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.atleast_2d(points_base) @ R.T + np.array([x, y, base_z])


def depth_in_color(depth: CameraFrame, color_size: Tuple[int, int],
                   color_intrinsics: Tuple[float, float, float, float],
                   T_color_depth: np.ndarray,
                   color_distortion: Optional[Sequence[float]] = None) -> np.ndarray:
    """Depth reprojected into the color image (metres, 0 = none), for a depth camera that is not
    registered to colour (different pose and intrinsics; the G2 head's is: there, depth pixel (u, v)
    already is colour pixel (u, v) -- see `depth_reading`). Nearest point wins per color pixel."""
    p = depth_points(depth)
    uv, z = project(p, np.linalg.inv(T_color_depth), color_intrinsics, color_distortion)
    w, h = color_size
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full((h, w), np.inf)
    np.minimum.at(out, (v[ok], u[ok]), z[ok])
    out[np.isinf(out)] = 0.0
    return out
