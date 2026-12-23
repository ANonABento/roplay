"""Slow down, pause and resume whatever the robot is playing, from the per-tick hook, without the skill knowing
(twin prototype, 2026-12-10).

Today the reflex can only hold: the robot freezes where it is, `Interrupted` goes up through the skill, the tool
ends "stopped" and the brain must call it again (it restarts: plans again from the held pose). For speech that
turns out to be chat that is a needless restart. `TimeWarp` sits in the same hook (`SimRobot.reflex`, called every
control tick while something is commanded) and plays the commanded stream at a speed s in [0, 1]:

- each control tick the skill commands the next target; the hook walks the actuators from the last target to this
  one in 1/s physics ticks (so joint speeds scale by s; the path is the same), and hands the tick back only when
  the target is reached: the skill sees a slow tick, nothing else;
- s ramps toward its goal at `ramp_s` per full speed change (decelerate / accelerate: speed stays continuous);
- s = 0 is a pause: the arm stands on the commanded path, mid-tick, the physics keeps running;
- "go" ramps back up and the same motion carries on from the same point: nothing is re-planned (resume from the
  held pose is literal: the pose it held on is on the plan);
- "halt" ends it as the reflex does today (the hook returns the reason, the robot holds and raises Interrupted).

The decision of what to do comes from `policy(now) -> Command`, asked every physics tick while slowed or paused
(the interrupt lane: roplay.orchestrator.next.interrupts). At s = 1 the hook only asks the policy once per tick and
changes nothing: the stream is exactly today's.

Twin only. On the real robot the stream belongs to the motion gate (roplay/runtime/g2/motion_gate.py, off limits
here): the same time warp would live there (a speed scale on the streamed targets); the doc has the proposal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np

GO, PAUSE, HALT = "go", "pause", "halt"
EPS = 1e-9
STALE_TICKS = 1.5  # a tick longer ago than this many control periods ended the last motion


@dataclass(frozen=True)
class Command:
    what: str = GO  # go / pause / halt
    why: str = ""


def ramp_from_profile(profile) -> float:
    """Seconds for a full speed change: the NEAR joint cap over the NEAR acceleration (0.3 / 0.5 = 0.6 s on the G2):
    a joint at the cap slows to rest at no more than the acceleration the planners keep to."""
    cap = float(profile.control.max_joint_vel_rad_s)
    acc = float(getattr(getattr(profile, "speed_classes", None), "near_accel_rad_s2", 0.0) or 0.0)
    return cap / acc if acc > 0 else 0.0


class TimeWarp:
    """The hook (module doc). `robot`: a SimRobot. `ramp_s`: None = from the profile (`ramp_from_profile`)."""

    def __init__(self, robot, policy: Callable[[float], Command], ramp_s: Optional[float] = None):
        self.r, self.policy = robot, policy
        self.ramp_s = ramp_from_profile(robot.profile) if ramp_s is None else float(ramp_s)
        self.dt = 1.0 / robot.profile.control.joint_servo_rate_hz
        self.s = 1.0  # the speed now
        self._prev: Optional[np.ndarray] = None  # the actuators' commands at the end of the last tick
        self.trace: List[Tuple[float, float]] = []  # (time, s) whenever s changes
        self.paused_s = 0.0  # extra time the warp added (the twin's clock)
        self._last_t: Optional[float] = None  # when the last tick ended

    def _toward(self, goal: float) -> None:
        old = self.s
        if self.ramp_s <= 0:
            self.s = goal
        else:
            step = self.dt / self.ramp_s
            self.s = min(goal, self.s + step) if goal > self.s else max(goal, self.s - step)
        if abs(self.s - old) > EPS:
            self.trace.append((round(self.r.now(), 4), round(self.s, 4)))

    def reset(self) -> None:
        """Forget the last tick (a new motion starts from where the robot is)."""
        self._prev = None

    def __call__(self, now: float) -> Optional[str]:
        d = self.r.d
        target = np.array(d.ctrl, float)
        if self._last_t is None or now - self._last_t > STALE_TICKS * self.dt:
            self._prev = None  # a new motion (the last tick was a while ago): it starts from where the robot is
        cmd = self.policy(now)
        if cmd.what == HALT:
            self._prev, self.s, self._last_t = None, 1.0, None
            return cmd.why or "halt"
        goal = 0.0 if cmd.what == PAUSE else 1.0
        if self._prev is None or self._prev.shape != target.shape:
            self._prev = target
            if goal >= 1.0 and self.s >= 1.0:
                return None
        prev = self._prev
        phase = 0.0
        while True:
            self._toward(goal)
            if self.s >= 1.0 and phase <= EPS:
                break  # full speed: the robot's own tick plays it
            if phase + self.s >= 1.0 - EPS:
                break  # this tick's target is reached on the robot's own last step
            phase += self.s
            d.ctrl[:] = prev + (target - prev) * phase
            self.r._step(self.r._substeps)
            self.paused_s += self.dt
            cmd = self.policy(self.r.now())
            if cmd.what == HALT:
                self._prev, self.s, self._last_t = None, 1.0, None
                return cmd.why or "halt"
            goal = 0.0 if cmd.what == PAUSE else 1.0
        d.ctrl[:] = target
        self._prev = target
        self._last_t = self.r.now()
        return None
