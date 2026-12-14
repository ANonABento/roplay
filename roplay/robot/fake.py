"""FakeRobot: records every command and rejects anything the real robot (or our rules) would not
accept. No physics -- joints jump to commanded targets, the clock is virtual.

Use it for unit tests of the brain; use the digital twin (Phase 2) for physics and robustness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.embodiment.profile import EmbodimentProfile, ParallelGripperSpec
from roplay.robot.interface import CameraFrame, EndEffectorState, LidarScan
from roplay.robot.safety import SafetyViolation, position_violations, step_violations


@dataclass
class LogEntry:
    t: float
    kind: str
    data: Dict[str, Any] = field(default_factory=dict)


def _default_start(profile: EmbodimentProfile) -> Dict[str, float]:
    """Mid-range of each safe range: a valid pose without guessing the real rest pose."""
    out = {}
    for n in profile.joints:
        lo, hi = profile.safe_range(n)
        out[n] = 0.0 if lo <= 0.0 <= hi else (lo + hi) / 2
    return out


class FakeRobot:
    def __init__(self, profile: EmbodimentProfile, start: Optional[Dict[str, float]] = None):
        from roplay.robot import speed_policy

        self.profile = profile
        self.operator_only: bool = speed_policy.operator_only(profile)  # (ROPLAY_OPERATOR_ONLY, as the twin)
        self.t = 0.0
        self.q: Dict[str, float] = _default_start(profile)
        if start:
            self.q.update(start)
        bad = position_violations(profile, self.q)
        if bad:
            raise SafetyViolation(f"start pose unsafe: {bad}")
        self.ee_cmd: Dict[str, float] = {}
        for name, spec in profile.end_effectors.items():
            self.ee_cmd[name] = spec.closed_command
        self.held_width: Dict[str, float] = {}  # simulated object between the fingers
        self.base = (0.0, 0.0, 0.0)
        self.log: List[LogEntry] = []
        self.faults: List[str] = []
        self._last_servo_t: Optional[float] = None

    # --- helpers --------------------------------------------------------------
    def _record(self, kind: str, **data: Any) -> None:
        self.log.append(LogEntry(self.t, kind, data))

    def _fail(self, msg: str) -> None:
        self.faults.append(msg)
        self._record("fault", msg=msg)
        raise SafetyViolation(msg)

    def _check_alive(self) -> None:
        if self.faults:
            raise SafetyViolation(f"robot faulted: {self.faults[0]}")

    def advance(self, dt: float) -> None:
        """Let virtual time pass (e.g. the brain thinking). Gaps while streaming fault the arms."""
        self.t += dt
        if self._last_servo_t is not None:
            gap = self.t - self._last_servo_t
            if gap > self.profile.control.watchdog_gap_s + 1e-9:
                self._last_servo_t = None
                self._fail(f"servo gap {gap * 1e3:.1f} ms > watchdog {self.profile.control.watchdog_gap_s * 1e3:.0f} ms")

    def entries(self, kind: str) -> List[LogEntry]:
        return [e for e in self.log if e.kind == kind]

    # --- Robot interface -------------------------------------------------------
    def now(self) -> float:
        return self.t

    def health(self) -> List[str]:
        return list(self.faults)

    def joint_positions(self, names: Sequence[str]) -> List[float]:
        return [self.q[n] for n in names]

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        return [self.q[n] for n in names]  # the fake tracks perfectly

    def _cap(self) -> float:
        """The joint cap in force (roplay.robot.speed_cap.current_cap: NEAR, or the operator-only session's)."""
        from roplay.robot.speed_cap import current_cap

        return current_cap(self)

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        self._check_alive()
        dt = 1.0 / self.profile.control.joint_servo_rate_hz
        if self._last_servo_t is not None:
            self.advance(dt)
        target = dict(zip(names, positions, strict=True))
        bad = position_violations(self.profile, {**self.q, **target})
        bad += step_violations(self.profile, self.q, target, dt, self._cap())
        if bad:
            self._fail("servo: " + "; ".join(bad))
        self.q.update(target)
        self._last_servo_t = self.t
        self._record("servo", q=target)

    def end_servo(self) -> None:
        self._last_servo_t = None
        self._record("end_servo")

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_joints while a servo stream is active")
        if not 0 < vel <= self._cap() + 1e-9:
            self._fail(f"move_joints vel {vel} outside (0, {self._cap()}]")
        target = dict(zip(names, positions, strict=True))
        bad = position_violations(self.profile, {**self.q, **target})
        if bad:
            self._fail("move_joints: " + "; ".join(bad))
        dist = max((abs(target[n] - self.q[n]) for n in target), default=0.0)
        self.t += dist / vel
        self.q.update(target)
        self._record("move_joints", q=target, vel=vel)

    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        self._check_alive()
        spec = self.profile.end_effectors.get(name)
        if spec is None:
            self._fail(f"unknown end effector {name}")
        if isinstance(spec, ParallelGripperSpec):
            if len(command) != 1:
                self._fail(f"{name}: parallel gripper takes 1 value, got {len(command)}")
            lo, hi = sorted((spec.open_command, spec.closed_command))
            c = command[0]
            if not (lo - 1e-9 <= c <= hi + 1e-9) or math.isnan(c):
                self._fail(f"{name}: command {c} outside [{lo}, {hi}]")
            self.ee_cmd[name] = c
        self._record("end_effector", name=name, command=list(command))

    def end_effector_state(self, name: str) -> EndEffectorState:
        spec = self.profile.end_effectors[name]
        cmd = self.ee_cmd[name]
        if isinstance(spec, ParallelGripperSpec):
            held = self.held_width.get(name)
            if held is not None and spec.width_for_command(cmd) < held:
                # fingers stall on the object
                return EndEffectorState([spec.command_for_width(held)], [spec.squeeze_effort or 1.0])
            return EndEffectorState([cmd], [0.0])
        raise NotImplementedError(type(spec))

    def base_pose(self) -> Tuple[float, float, float]:
        return self.base

    def wait(self, dt: float) -> None:
        self.advance(dt)

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("shift_base while arms are streaming")
        x, y, yaw = self.base
        c, s = math.cos(yaw), math.sin(yaw)
        self.base = (x + c * dx - s * dy, y + s * dx + c * dy, yaw + dyaw)
        self._record("shift_base", dx=dx, dy=dy, dyaw=dyaw)

    def move_base_to(self, x: float, y: float, yaw: float) -> None:
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_base_to while arms are streaming")
        self.base = (x, y, yaw)
        self._record("move_base_to", x=x, y=y, yaw=yaw)

    def camera_frame(self, name: str) -> CameraFrame:
        """Blank frame of the right size and type (depth all 0 = no readings): no world to see."""
        spec = self.profile.cameras[name]
        w, h = spec.size
        img = np.zeros((h, w), np.uint16) if spec.depth_scale_m else np.zeros((h, w, 3), np.uint8)
        return CameraFrame(name, self.t, img, spec.intrinsics, spec.depth_scale_m,
                           joints=dict(self.q), base_pose=self.base, distortion=spec.distortion)

    def lidar_scan(self, name: str) -> LidarScan:
        """Empty sweep: nothing around."""
        self.profile.lidars[name]
        return LidarScan(name, self.t, np.zeros((0, 3), np.float32), self.base)

    def say(self, text: str) -> None:
        self._record("say", text=text)

    def set_led(self, rgb: Tuple[int, int, int], mode: str = "hold") -> None:
        if not all(0 <= c <= 255 for c in rgb):
            self._fail(f"led rgb {rgb} out of range")
        self._record("led", rgb=tuple(rgb), mode=mode)

    # --- test hooks -------------------------------------------------------------
    def place_object_between_fingers(self, ee: str, width_m: Optional[float]) -> None:
        """Simulate an object of width_m in the gripper (None = remove)."""
        if width_m is None:
            self.held_width.pop(ee, None)
        else:
            self.held_width[ee] = width_m
