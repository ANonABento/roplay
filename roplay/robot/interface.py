"""The one interface the brain talks to. Backends: FakeRobot (tests), SimRobot (digital twin,
Phase 2), RealG2 (agibot_gdk on the Thor, Phase 6). The brain never knows which one it has.

Grows per phase: flange poses / Cartesian streaming once FK/IK exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from roplay.embodiment.profile import EmbodimentProfile


class PathBlocked(RuntimeError):
    """The base stopped for an obstacle and it did not clear. Not a fault: the robot is healthy."""


class Interrupted(RuntimeError):
    """The reflex lane held the robot mid-motion (the customer spoke). Not a fault: every joint
    and the base hold where they are, and the skill that was running reports where it stopped."""

    def __init__(self, reason: str, at: float):
        super().__init__(reason)
        self.reason, self.at = reason, at


@dataclass(frozen=True)
class EndEffectorState:
    position: List[float]  # raw command units, as the profile defines them
    effort: List[float]


@dataclass(frozen=True)
class CameraFrame:
    """One image as the robot's camera driver gives it. The camera's pose is NOT included: work it
    out from `joints` with our own FK + the profile's mount (our FK matches the robot's own TF tree
    to 0.00 mm, and needs no TF connection)."""
    name: str  # profile.cameras key
    stamp: float  # capture time on the backend clock; color and depth of one head frame share it
    image: np.ndarray  # color: HxWx3 uint8 RGB; depth: HxW uint16 (x depth_scale_m, 0 = no reading)
    intrinsics: Tuple[float, float, float, float]  # fx, fy, cx, cy (OpenCV pixels)
    depth_scale_m: Optional[float] = None  # set for depth images
    joints: Dict[str, float] = field(default_factory=dict)  # body/head joints at capture
    base_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (x, y, yaw) map frame at capture
    distortion: Optional[Tuple[float, ...]] = None  # lens, OpenCV k1 k2 p1 p2 k3 (None = pinhole)

    @property
    def is_depth(self) -> bool:
        return self.depth_scale_m is not None


@dataclass(frozen=True)
class LidarScan:
    """One LiDAR sweep as the driver gives it: points in the sensor's own frame (+x forward, +z up).
    Its mount is fixed on the base (profile.lidars[name].mount)."""
    name: str
    stamp: float
    points: np.ndarray  # Nx3 float32, metres
    base_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (x, y, yaw) map frame at capture


@runtime_checkable
class Robot(Protocol):
    profile: EmbodimentProfile

    def now(self) -> float:
        """Backend clock in seconds (virtual in fake/sim, wall clock on the robot)."""

    def health(self) -> List[str]:
        """Empty = healthy; anything else means stop commanding."""

    def wait(self, dt: float) -> None:
        """Let `dt` seconds pass with every target held (sleep on the robot, sim time in the twin)."""

    # --- joints ---------------------------------------------------------------
    def joint_positions(self, names: Sequence[str]) -> List[float]: ...

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        """The last position we commanded per joint (what the motor holds). A new servo stream
        must start here: the per-tick speed check compares against it, and the measured position
        lags it a little under load."""
        ...

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        """One tick of the joint servo stream (profile.control.joint_servo_rate_hz).
        Gaps longer than profile.control.watchdog_gap_s between ticks are faults."""

    def end_servo(self) -> None:
        """Stop streaming; joints hold their last target."""

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        """Blocking point-to-point move at <= vel rad/s."""

    # --- end effectors --------------------------------------------------------
    def command_end_effector(self, name: str, command: Sequence[float]) -> None: ...

    def end_effector_state(self, name: str) -> EndEffectorState: ...

    # --- base (navigation API on the real G2 not verified yet) ---------------
    def base_pose(self) -> Tuple[float, float, float]:
        """(x, y, yaw) in the map frame."""

    def move_base_to(self, x: float, y: float, yaw: float) -> None:
        """Navigate there; stops a few cm off (navigation accuracy). Raises PathBlocked if something
        stays in the way."""

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        """Short precise move relative to where the base is now (base frame): docking and stance
        shifts. Errors are a small fraction of the move, not navigation's few cm."""

    # --- cameras ---------------------------------------------------------------
    def camera_frame(self, name: str) -> CameraFrame:
        """Latest frame of camera `name` (a profile.cameras key; rate profile.cameras[name].rate_hz)."""
        ...

    def lidar_scan(self, name: str) -> LidarScan:
        """Latest sweep of LiDAR `name` (a profile.lidars key)."""
        ...

    # --- character ------------------------------------------------------------
    def say(self, text: str) -> None: ...

    def set_led(self, rgb: Tuple[int, int, int], mode: str = "hold") -> None: ...
