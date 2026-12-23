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

    def pre_shape(self, object_width_m: float, open_m: Optional[float] = None) -> None: ...

    def grasp(self, object_width_m: float, max_force_n: Optional[float] = None, expect_m: Optional[float] = None,
              width_std: Optional[float] = None, squeeze_m: Optional[float] = None,
              squeeze_effort: Optional[float] = None) -> None: ...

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
    MAX_SQUEEZE_M = 0.012  # never command narrower than item width - max(this, 3 sigma of the width): no contact by then = missed
    CONTACT_LAG_M = 0.0015  # settled this much wider than commanded = stalled on the item
    SETTLE_S, STABLE_M, STABLE_MAX_S = 0.3, 0.0005, 1.5
    # Slow first contact. The OmniPicker ignores its speed argument (0.5 s from open to 45 mm at any
    # setting, robot 2026-12-01) and a fast snap flicks light items and squeezes rigid ones out of
    # the fingers (they splay toward the tips). So: pre-shape to a little wider than the item away
    # from it, then walk the fingers in 1 mm at a time (25 mm/s) to the first stall check.
    # The plan's finger fit chooses the opening (roplay/motion/fingers.py: the fingers splay into a V
    # when open, so "item + 15 mm" put a finger root on a cube's top edge, real 2026-12-04) and the
    # grab passes it as pre_shape(open_m=...): one source of truth. PRESHAPE_M only when there's none.
    PRESHAPE_M = 0.015  # pre-shape without a planned opening: item width + this, at the pre-grasp
    RAMP_STEP_M, RAMP_DT_S = 0.001, 0.04
    # The walk in only needs to be slow near the item: from the opening to FAST_TO_M (+ 3 sigma of the
    # width, when known) wider than the first close command the fingers go in one command -- no contact
    # there even when the item is that much wider than seen (depth error: up to ~5 mm at the table's far
    # end) -- then walk the last ~1 cm 1 mm at a time as before (the slow first contact, the same steps).
    # Measured from the wider of the item's width and the expected stall reading (expect_m), not from the
    # first command: the reading at first contact sits well above the item's width (V-shaped fingers; the
    # 12-05 cube, 70.7 mm, stalled at 81-82 mm real / 78 mm twin), so "first command + 10 mm" (~79 mm)
    # sent the fingers into the cube at full speed and knocked a held side50 grip out in the twin.
    FAST_TO_M = 0.010  # m wider than the first step's command
    FAST_WAIT_S = 0.15  # s for that command to get there before the walk (~0.1 m/s fingers)
    # The squeeze after the stall (grasp's squeeze_m; roplay.motion.squeeze sizes it): never more than this share of
    # the stalled reading inside it (never shut on a thin item), and nothing sent for less than SQUEEZE_MIN_EXTRA_M
    # past the command the stall already has
    SQUEEZE_SHARE_MAX = 0.25
    SQUEEZE_MIN_EXTRA_M = 0.0005
    # The squeeze to an effort (grasp's squeeze_effort; roplay.motion.squeeze effort mode): a target at or over
    # EFFORT_FULL_SHARE of the spec's squeeze_effort commands fully closed in one go (the vendor teleop trigger's grip:
    # the drive pushes as hard as it can, ~22.4 on a full can, 12-14). Under it: a first step EFFORT_FIRST_M inside the
    # stall, then up to EFFORT_STEPS more, each sized from the effort the last one read (effort ~ depth), until the
    # settled effort reaches EFFORT_DONE_SHARE of the target. The effort is read only settled: moving fingers read ~22
    EFFORT_FULL_SHARE = 0.9
    EFFORT_FIRST_M = 0.004
    EFFORT_STEPS = 3
    EFFORT_DONE_SHARE = 0.9
    EFFORT_STEP_MIN_M = 0.002

    def __init__(self, robot: "Robot", name: str, spec: ParallelGripperSpec, holding_tol_m: float = 0.001):
        self.robot, self.name, self.spec = robot, name, spec
        self.holding_tol_m = holding_tol_m
        self._grasp_target: Optional[float] = None
        self.steps: list = []  # (commanded, settled) widths of the last grasp, for receipts
        self.contact_m: Optional[float] = None  # the reading the last grasp stalled at on the item (None: no stall)
        self.efforts: list = []  # (commanded width, settled effort) of the last grasp's squeeze, for receipts

    def _send_width(self, width_m: float) -> None:
        self.robot.command_end_effector(self.name, [self.spec.command_for_width(width_m)])

    def width(self) -> float:
        return self.spec.width_for_command(self.robot.end_effector_state(self.name).position[0])

    def effort(self) -> Optional[float]:
        """The gripper's effort reading (its own units; the spec's squeeze_effort = as hard as it can). Meaningful
        only with the fingers settled: they read ~22 while moving. None when the backend gives none."""
        e = self.robot.end_effector_state(self.name).effort
        return float(e[0]) if e else None

    def _squeeze_to_effort(self, contact: float, target: float, want: float) -> float:
        """After the stall at `contact` (the last command `target`): close on until the settled effort reads `want`.
        Returns the last commanded width."""
        full = float(self.spec.squeeze_effort or 0.0)
        if full and want >= self.EFFORT_FULL_SHARE * full:
            self._send_width(0.0)  # fully closed: the drive pushes as hard as it can
            got = self._settled_width()
            self.steps.append((0.0, round(got, 4)))
            self.efforts.append((0.0, self.effort()))
            return 0.0
        # the stall already squeezes by its lag (the last command sits inside where the fingers stopped): enough? done
        e0 = self.effort()
        self.efforts.append((round(target, 4), None if e0 is None else round(e0, 3)))
        if e0 is None or e0 >= self.EFFORT_DONE_SHARE * want:
            return target
        lag = max(contact - target, 1e-4)
        # effort ~ depth past the contact: the first step from what the stall's lag gave, never past EFFORT_FIRST_M
        depth = min(self.EFFORT_FIRST_M, max(lag + self.EFFORT_STEP_MIN_M, lag * want / max(e0, 0.5)))
        for _ in range(1 + self.EFFORT_STEPS):
            cmd = max(0.0, contact - depth)
            if cmd >= target - self.SQUEEZE_MIN_EXTRA_M:
                cmd = max(0.0, target - self.EFFORT_STEP_MIN_M)
            self._send_width(cmd)
            got = self._settled_width()
            e = self.effort()
            self.steps.append((round(cmd, 4), round(got, 4)))
            self.efforts.append((round(cmd, 4), None if e is None else round(e, 3)))
            target = cmd
            if e is None or e >= self.EFFORT_DONE_SHARE * want or cmd <= 0.0:
                break
            # effort ~ depth past the stall: size the next depth from what this one gave (at least a little deeper)
            depth = max(contact - cmd + self.EFFORT_STEP_MIN_M, (contact - cmd) * want / max(e, 0.5))
        return target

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

    def pre_shape(self, object_width_m: float, open_m: Optional[float] = None) -> None:
        """Narrow to the opening the plan verified (`open_m`), else to just wider than the item (only
        ever narrows; never past the opening)."""
        w = min(self.spec.max_width_m, open_m if open_m is not None else object_width_m + self.PRESHAPE_M)
        if w < self.width() - 0.001:
            self._send_width(w)
            self._settled_width()

    def _ramp_to(self, target_m: float) -> None:
        """Walk the fingers from where they are to target_m in small steps (slow, no snap)."""
        w = self.width()
        while w - target_m > self.RAMP_STEP_M:
            w -= self.RAMP_STEP_M
            self._send_width(w)
            self.robot.wait(self.RAMP_DT_S)

    def grasp(self, object_width_m: float, max_force_n: Optional[float] = None, expect_m: Optional[float] = None,
              width_std: Optional[float] = None, squeeze_m: Optional[float] = None,
              squeeze_effort: Optional[float] = None) -> None:
        """Close in steps until the fingers stall. `squeeze_effort`: after the stall, close on until the gripper's
        settled effort reads this (roplay.motion.squeeze effort mode; replaces squeeze_m; at or near the spec's
        squeeze_effort: fully closed, the drive's hardest). `expect_m`: the reading the finger model says they
        stall at on this item (the width reading is not the gap between the pads: twin tip gap ~
        reading + 7 mm, and the faces taper); the first command goes just inside the nearer of it and
        the item's width. `width_std`: the width's spread (1 sigma): the floor is never above
        width - 3 sigma (a smaller item than seen still gets squeezed). `squeeze_m`: after the first stall,
        command this far inside the stalled reading (roplay.motion.squeeze: from the item's weight and rigidity),
        so the squeeze doesn't depend on where the last step happened to land (1.5-3.8 mm of lag: ~8-19 N in the
        twin; robot 12-12 a full can stopped at 2.3 mm and slipped out at the lift). Never more than
        SQUEEZE_SHARE_MAX of the reading; None / 0: stop at the stall (as before). `contact_m`: the stalled reading."""
        # max_force_n: the OmniPicker has no force command; stopping at the first stall stands in.
        if object_width_m > self.spec.max_width_m:
            raise ValueError(f"{self.name}: object {object_width_m * 1e3:.0f} mm wider than gripper")
        meet = object_width_m if expect_m is None else min(object_width_m, expect_m)
        floor = max(0.0, meet - max(self.MAX_SQUEEZE_M, 3.0 * float(width_std or 0.0)))
        target = max(floor, meet - self.START_INSIDE_M)
        self.steps, self.efforts = [], []
        near = max(target, object_width_m, expect_m or 0.0) + self.FAST_TO_M + 3.0 * float(width_std or 0.0)
        if self.width() - near > 2 * self.RAMP_STEP_M:
            self._send_width(near)
            self.robot.wait(self.FAST_WAIT_S)
        self._ramp_to(target)
        self.contact_m = None
        while True:
            self._send_width(target)
            got = self._settled_width()
            self.steps.append((round(target, 4), round(got, 4)))
            if got > target + self.CONTACT_LAG_M or target <= floor:
                break  # stalled on the item, or closed as far as allowed without meeting it
            target = max(floor, target - self.STEP_M)
        if got > target + self.CONTACT_LAG_M:
            self.contact_m = got  # the reading the fingers stalled at, on the item
            if squeeze_effort is not None and self.spec.squeeze_effort:
                target = self._squeeze_to_effort(got, target, float(squeeze_effort))
            else:
                # the squeeze: on from the stall by the item's depth (beyond the lag the stall already has)
                depth = min(float(squeeze_m or 0.0), self.SQUEEZE_SHARE_MAX * got)
                deeper = got - depth
                if deeper < target - self.SQUEEZE_MIN_EXTRA_M:
                    self._send_width(deeper)
                    self.steps.append((round(deeper, 4), round(self._settled_width(), 4)))
                    target = deeper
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
