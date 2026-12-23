"""The robot's head look for navigation 3 (landmarks while driving, find's looks): the head feed's newest RGB-D frame
as the view the landmark code lifts (`FrameView`: the same interface as the twin's house_twin.HeadView), and a grab
for `LandmarkRig` that reads it with the base's map pose at that moment.

    view = FrameView.from_frames(rgb, depth_raw, joints)             # one frame of the head feed
    grab = head_grab(frames, pose, head=None)                         # LandmarkRig(grab, Sam3Detector(), ...)

The camera's pose in the base frame comes from our FK at the frame's head joints (`perception.camera.depth_reading`:
the registered depth read with the colour camera's pose, intrinsics and lens), the same reading the eyes and the
follow tracker use. The head is turned only through `head(yaw, pitch)` when one is given (the session's head owner;
while the base drives the head stays put: RealG2's arm guard holds every motion during a base job, nav2 report
decision 4); without it a look asked at another yaw than the head's own is skipped (None), never faked.
Robot-day rows L1 / F1 check the frame's timing against the pose (docs/nav_robot_session.md).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.places import Pose

HEAD_YAW_JOINT, HEAD_PITCH_JOINT = "idx11_head_joint1", "idx13_head_joint3"  # eyes/sweep.HEAD_YAW, table_eyes.HEAD_PITCH
YAW_TOL = 0.05  # rad: a look asked at a yaw this close to the head's own is taken as is


class FrameView:
    """One head RGB-D frame read in the base frame (HeadView's interface: depth, K, points_cam, cam_in_base, rgb)."""

    def __init__(self, rgb: Optional[np.ndarray], depth_m: np.ndarray, reading, base_z: float, joints: Dict[str, float]):
        self.rgb, self.depth, self.reading, self.base_z, self.joints = rgb, depth_m, reading, base_z, joints
        self.K = tuple(float(v) for v in reading.intrinsics)
        self.head_yaw = float(joints.get(HEAD_YAW_JOINT, 0.0))

    @classmethod
    def from_frames(cls, rgb, depth_raw: np.ndarray, joints: Dict[str, float]) -> "FrameView":
        from roplay.perception.camera import depth_reading
        from roplay.perception.eyes.scene import _Robot

        R = _Robot.get()
        rd = depth_reading(R.P, R.geo, "head_depth", joints)
        return cls(rgb, np.asarray(depth_raw, np.float32) * float(rd.scale), rd, float(R.base_z), dict(joints))

    def points_cam(self, mask: np.ndarray, stride: int = 1, max_range: float = math.inf) -> np.ndarray:
        m = np.zeros_like(mask, bool)
        m[::stride, ::stride] = mask[::stride, ::stride]
        m &= (self.depth > 0) & (self.depth < max_range)
        raw = self.depth / float(self.reading.scale)
        pts, _ = self.reading.points_cam(raw, m)  # (the lens undistorted)
        return pts

    def cam_in_base(self) -> Tuple[np.ndarray, np.ndarray]:
        """The camera in the floor frame under base_link (z over the floor), rotation columns = optical x, y, z."""
        T = np.asarray(self.reading.T, float)
        return T[:3, 3] + np.array([0.0, 0.0, self.base_z]), T[:3, :3]


def head_grab(frames: Callable[[], Optional[Tuple[Optional[np.ndarray], np.ndarray, Dict[str, float]]]],
              pose: Callable[[], Optional[Pose]], head: Optional[Callable[[float, float], None]] = None):
    """A LandmarkRig grab on the robot: `frames()` -> (rgb, raw depth, head joints) of the newest head frame or None;
    `pose()` -> the map pose now; `head(yaw, pitch)` turns the head and returns once it has settled (None: it doesn't
    turn: looks at another yaw are skipped)."""
    def grab(yaw: float = 0.0, pitch: Optional[float] = None):
        moved = False
        if head is not None:
            moved = head(yaw, pitch if pitch is not None else 0.0) is not False  # (False: refused, it didn't move)
        got = frames()
        p = pose()
        if got is None or p is None:
            return None
        rgb, depth, joints = got
        if abs(float(joints.get(HEAD_YAW_JOINT, 0.0)) - yaw) > (YAW_TOL if not moved else 2 * YAW_TOL):
            return None  # (the frame's own joints say where it looked: never a look at another yaw passed off)
        return FrameView.from_frames(rgb, depth, joints), p
    return grab


__all__ = ["FrameView", "head_grab"]
