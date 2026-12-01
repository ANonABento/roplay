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
    """Two fingers, one command. Grasp = close in small steps from just inside the item's width
    until the fingers stall on it; holding = fingers stopped wider than commanded.

    Why steps and not one squeeze: the item's width is only known to a few mm (depth error grows to
    ~5 mm at the far end of the table), a fixed squeeze past it crushes soft items (6 mm dents an
    empty can), and the OmniPicker has no force command. Its effort reading spikes to ~22 on every
    move, so it can't tell contact; position can: a finger blocked by the item settles > ~1.5 mm
    wider than commanded (robot log 2026-11-28: commanded 60 mm on a 66 mm can, stayed at 64.4)."""

    START_INSIDE_M = 0.002  # first command: this much narrower than the item
    STEP_M = 0.002  # then narrower by this much per step
    MAX_SQUEEZE_M = 0.012  # never command narrower than item width - this (no contact by then = missed)
    CONTACT_LAG_M = 0.0015  # settled this much wider than commanded = stalled on the item
    SETTLE_S, STABLE_M, STABLE_MAX_S = 0.3, 0.0005, 1.5

    def __init__(self, robot: "Robot", name: str, spec: ParallelGripperSpec, holding_tol_m: float = 0.001):
        self.robot, self.name, self.spec = robot, name, spec
        self.holding_tol_m = holding_tol_m
        self._grasp_target: Optional[float] = None
        self.steps: list = []  # (commanded, settled) widths of the last grasp, for receipts

    def _send_width(self, width_m: float) -> None:
        self.robot.command_end_effector(self.name, [self.spec.command_for_width(width_m)])

    def width(self) -> float:
        return self.spec.width_for_command(self.robot.end_effector_state(self.name).position[0])

    def _settled_width(self) -> float:
        """Wait until the fingers stop moving, then the width."""
        self.robot.wait(self.SETTLE_S)
        w, t = self.width(), self.SETTLE_S
        while t < self.STABLE_MAX_S:
            self.robot.wait(0.1)
            t += 0.1
            w2 = self.width()
            if abs(w2 - w) < self.STABLE_M:
                return w2
            w = w2
        return w

    def open_to(self, width_m: float) -> None:
        if width_m > self.spec.max_width_m:
            raise ValueError(f"{self.name}: {width_m * 1e3:.0f} mm > max opening {self.spec.max_width_m * 1e3:.0f} mm")
        self._grasp_target = None
        self._send_width(width_m)

    def grasp(self, object_width_m: float, max_force_n: Optional[float] = None) -> None:
        # max_force_n: the OmniPicker has no force command; stopping at the first stall stands in.
        if object_width_m > self.spec.max_width_m:
            raise ValueError(f"{self.name}: object {object_width_m * 1e3:.0f} mm wider than gripper")
        floor = max(0.0, object_width_m - self.MAX_SQUEEZE_M)
        target = max(floor, object_width_m - self.START_INSIDE_M)
        self.steps = []
        while True:
            self._send_width(target)
            got = self._settled_width()
            self.steps.append((round(target, 4), round(got, 4)))
            if got > target + self.CONTACT_LAG_M or target <= floor:
                break  # stalled on the item, or closed as far as allowed without meeting it
            target = max(floor, target - self.STEP_M)
        self._grasp_target = target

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
