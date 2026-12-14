"""LiDAR points -> base_link, minus the robot itself, and the low points that block the base."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from roplay.embodiment.profile import EmbodimentProfile
from roplay.perception.camera import quat_xyzw_to_mat
from roplay.robot.interface import LidarScan

# The robot's own body as a box in base_link (chassis 0.76 x 0.64 m + a little): torso, wheels and
# tucked arms fall inside. Arms reaching out over a table stay above OBSTACLE_BAND.
SELF_BOX = (0.40, 0.34)  # half length (x), half width (y)
OBSTACLE_BAND = (0.05, 0.60)  # m above the floor: what the base would hit (floor and tabletops excluded)
OBSTACLE_RANGE = 3.0  # m from the base: farther out, a mount tilt of a few tenths of a degree lifts
# floor hits (through a doorway) into the band


def base_link_height(model, profile: EmbodimentProfile) -> float:
    """base_link above the floor (the model stands on its wheels at z = 0 at qpos0)."""
    import mujoco

    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    return float(d.xpos[model.body(profile.base_frame).id][2])


def mount_transform(profile: EmbodimentProfile, name: str) -> np.ndarray:
    """4x4 sensor -> base_link."""
    mount = profile.lidars[name].mount
    if mount.parent != profile.base_frame:
        raise ValueError(f"lidar {name}: mounted on {mount.parent}, expected the base")
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = quat_xyzw_to_mat(mount.q or (0, 0, 0, 1)), mount.t
    return T


def scan_to_base(scan: LidarScan, profile: EmbodimentProfile) -> np.ndarray:
    T = mount_transform(profile, scan.name)
    return scan.points.astype(np.float64) @ T[:3, :3].T + T[:3, 3]


def drop_self(points_base: np.ndarray, box: Tuple[float, float] = SELF_BOX) -> np.ndarray:
    inside = (np.abs(points_base[:, 0]) < box[0]) & (np.abs(points_base[:, 1]) < box[1])
    return points_base[~inside]


def blocks_base(points_base: np.ndarray, base_z: float, band: Tuple[float, float] = OBSTACLE_BAND,
                max_range: float = OBSTACLE_RANGE, box: Tuple[float, float] = SELF_BOX) -> np.ndarray:
    """Mask: which base_link points the obstacle filter keeps (outside the robot's own box, within
    `band` above the floor, within `max_range`). Also how a pose of the robot's own arms is checked:
    an arm part this mask keeps is one the base's LiDAR would take for an obstacle beside it."""
    p = np.asarray(points_base, float)
    h = p[:, 2] + base_z
    inside = (np.abs(p[:, 0]) < box[0]) & (np.abs(p[:, 1]) < box[1])
    return ~inside & (h > band[0]) & (h < band[1]) & (np.hypot(p[:, 0], p[:, 1]) < max_range)


def obstacles_2d(points_base: np.ndarray, base_z: float, band: Tuple[float, float] = OBSTACLE_BAND,
                 max_range: float = OBSTACLE_RANGE) -> np.ndarray:
    """Nx2 (x, y) in base_link of points that would block the base: robot removed, only heights
    within `band` above the floor (`base_z` = base_link height above the floor), within `max_range`."""
    return np.asarray(points_base)[blocks_base(points_base, base_z, band, max_range), :2]
