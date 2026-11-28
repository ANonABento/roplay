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
        """4x4 camera (optical frame) -> base_link."""
        link, T = mount_transform(self.profile, name)
        return self.link_pose(link, joints) @ T


def depth_points(frame: CameraFrame, T_base_cam: Optional[np.ndarray] = None, stride: int = 1,
                 max_range: float = math.inf) -> np.ndarray:
    """Nx3 points from a depth frame (valid pixels only), in base_link if `T_base_cam` is given,
    else in the camera's optical frame."""
    if not frame.is_depth:
        raise ValueError(f"{frame.name} is not a depth frame")
    z = frame.image[::stride, ::stride].astype(np.float64) * frame.depth_scale_m
    h, w = z.shape
    fx, fy, cx, cy = frame.intrinsics
    v, u = np.mgrid[0:h, 0:w]
    u, v = u * stride, v * stride
    ok = (z > 0) & (z < max_range)
    p = np.stack([(u[ok] - cx) / fx * z[ok], (v[ok] - cy) / fy * z[ok], z[ok]], axis=1)
    if T_base_cam is not None:
        p = p @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    return p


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
    """Depth reprojected into the color image (metres, 0 = none): the head depth is not registered
    to color (2.4 cm apart, different intrinsics). Nearest point wins per color pixel."""
    p = depth_points(depth)
    uv, z = project(p, np.linalg.inv(T_color_depth), color_intrinsics, color_distortion)
    w, h = color_size
    u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    out = np.full((h, w), np.inf)
    np.minimum.at(out, (v[ok], u[ok]), z[ok])
    out[np.isinf(out)] = 0.0
    return out
