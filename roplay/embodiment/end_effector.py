"""End-effector interface: the brain asks for widths and grasps, adapters turn them into the
robot's raw commands. Parallel gripper first; dexterous hands implement the same calls later.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Protocol

from roplay.embodiment.profile import ParallelGripperSpec

if TYPE_CHECKING:
    from roplay.robot.interface import Robot


class EndEffector(Protocol):
    name: str

    def open_to(self, width_m: float) -> None: ...

    def grasp(self, object_width_m: float, max_force_n: Optional[float] = None) -> None: ...

    def release(self) -> None: ...

    def is_holding(self) -> bool: ...

    def width(self) -> float: ...


class ParallelGripper:
    """Two fingers, one command. Grasp = command a little narrower than the object so the
    fingers stall on it and squeeze; holding = fingers stopped wider than commanded."""

    def __init__(self, robot: "Robot", name: str, spec: ParallelGripperSpec,
                 squeeze_m: float = 0.010, holding_tol_m: float = 0.004):
        self.robot, self.name, self.spec = robot, name, spec
        self.squeeze_m, self.holding_tol_m = squeeze_m, holding_tol_m
        self._grasp_target: Optional[float] = None

    def _send_width(self, width_m: float) -> None:
        self.robot.command_end_effector(self.name, [self.spec.command_for_width(width_m)])

    def width(self) -> float:
        return self.spec.width_for_command(self.robot.end_effector_state(self.name).position[0])

    def open_to(self, width_m: float) -> None:
        if width_m > self.spec.max_width_m:
            raise ValueError(f"{self.name}: {width_m * 1e3:.0f} mm > max opening {self.spec.max_width_m * 1e3:.0f} mm")
        self._grasp_target = None
        self._send_width(width_m)

    def grasp(self, object_width_m: float, max_force_n: Optional[float] = None) -> None:
        # max_force_n: the OmniPicker has no force command; squeeze depth stands in for it.
        if object_width_m > self.spec.max_width_m:
            raise ValueError(f"{self.name}: object {object_width_m * 1e3:.0f} mm wider than gripper")
        self._grasp_target = max(0.0, object_width_m - self.squeeze_m)
        self._send_width(self._grasp_target)

    def release(self) -> None:
        self.open_to(self.spec.max_width_m)

    def is_holding(self) -> bool:
        if self._grasp_target is None:
            return False
        return self.width() > self._grasp_target + self.holding_tol_m


def make_end_effector(robot: "Robot", name: str) -> EndEffector:
    spec = robot.profile.end_effectors[name]
    if isinstance(spec, ParallelGripperSpec):
        return ParallelGripper(robot, name, spec)
    raise NotImplementedError(f"no adapter for {type(spec).__name__}")
