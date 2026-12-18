"""Smooth driving near things in the vendor's smart velocity mode (nav-smooth, robot 12-18).

**The cause of the wiggle** (the user: "when there's an object ahead the wheels wiggle around a lot -- trying to go left,
trying to go right, not really going"): the smart mode (request_chassis_control(2), MPPI-filtered, collision check on)
slows a forward command from ~0.8-1 m and holds it ~0.35-0.40 m short of a box (12-15, 12-18). Our watch's own stop band
at 0.3 m/s is only stopping_distance(0.3) = 0.20 m, so it never fired: our loops went on commanding 0.3 m/s forward into
the vendor's hold, and the vendor's MPPI, given a forward wish it may not obey, kept trying sideways ways out (12-18
brake: 8 s at 0.002-0.024 m/s, the pose swinging +-1.2 cm, +-1 deg; the wheels steering back and forth). drive_path's
heading control then chased that yaw (small wz of flipping sign), and drive_path only gave up once the path's end came
inside our band (12-18 speed: 0.9 m in 38 s, "blocked 0.58 m ahead").

**The answer**: never ask the smart mode for what it won't do.
- `cap(distance)`: forward speed tapered to stop HOLD_GAP short of what our watch sees ahead (a stop band larger than
  the vendor's, never smaller than ours: our watch's limits stay as they are on top);
- `held(distance)`: inside HOLD_GAP a forward wish is held by us: a zero twist (no wz either while held), and the loop's
  own held path runs (drive_path: blocked after WATCH_HOLD_S -> "Should I wait, or go around?"; the replanning core:
  its ladder);
- `StallWatch`: commanding forward but not moving for STALL_S (the vendor holding for something our LiDAR doesn't see:
  low, glass, its ultrasonics) -> held the same way, a zero twist for STALL_PAUSE before trying again;
- `WzFilter`: a deadband with hysteresis on the turn: no heading trims of a few mrad/s flipping sign on the pose's
  noise (each flip re-steers the wheels), most of all at the taper's low speeds.
`ROPLAY_NAV_SMOOTH=0` turns it all off (the old behaviour, for A/B in the twin: smooth_twin).
"""

from __future__ import annotations

import math
import os
from typing import Optional

SMOOTH_ENV = "ROPLAY_NAV_SMOOTH"
VENDOR_HOLD = 0.40  # m ahead (our strip distance) where the smart mode holds a forward command (12-15: 0.40; 12-18:
#                     0.31-0.39 while dithering)
HOLD_GAP = 0.45  # m: we stop this far short ourselves (VENDOR_HOLD + 5 cm: the vendor never has to hold us)
HOLD_K = 0.8  # 1/s: the taper's speed per metre beyond HOLD_GAP (the vendor's own slope, 12-18: 0.22 m/s at 0.48 m,
#               0.09 at 0.38 -- at most what it lets through, so it never fights us; full 0.3 m/s from 0.83 m)
MIN_V = 0.04  # m/s: the taper's slowest forward command short of HOLD_GAP (path_follow.MIN_DRIVE)
STALL_S = 1.0  # s commanding forward (> STALL_CMD) while the base is still (< STALL_SPEED) -> held
STALL_CMD = 0.05  # m/s
STALL_SPEED = 0.03  # m/s (the pose speed's noise is ~0.01; the 12-18 dither 0.002-0.024)
STALL_PAUSE = 1.0  # s of zero twist after a stall before a forward command is tried again
WZ_DEAD = 0.05  # rad/s: a turn command smaller than this while slower than LOW_V is sent as 0
LOW_V = 0.05  # m/s
WZ_TRIM_ON = 0.03  # rad/s: driving, a heading trim starts at this (path_follow K_HEAD 1.8: a 1 deg error) ...
WZ_TRIM_OFF = 0.015  # rad/s ... and ends under this


def enabled(env=None) -> bool:
    return (os.environ if env is None else env).get(SMOOTH_ENV, "1") != "0"


def cap(distance: Optional[float]) -> float:
    """The fastest forward command with `distance` m free ahead (None / inf: nothing seen)."""
    if distance is None or not math.isfinite(distance):
        return math.inf
    if distance <= HOLD_GAP:
        return 0.0
    return max(MIN_V, HOLD_K * (distance - HOLD_GAP))


def held(distance: Optional[float]) -> bool:
    return distance is not None and distance <= HOLD_GAP


class WzFilter:
    """A deadband with hysteresis on the turn command: a trim starts at `on` rad/s and ends under `off` (driving:
    WZ_TRIM_ON / OFF; slower than LOW_V: WZ_DEAD / half); a trim that flips sign under `on` ends (no left-right
    hunting on the pose's 3 mm noise: each flip re-steers the wheels -- twin: 4 reversals/s in the taper)."""

    def __init__(self):
        self.sign = 0

    def __call__(self, vx: float, wz: float) -> float:
        on, off = (WZ_TRIM_ON, WZ_TRIM_OFF) if abs(vx) >= LOW_V else (WZ_DEAD, WZ_DEAD / 2)
        s = 1 if wz > 0 else -1 if wz < 0 else 0
        if abs(wz) >= on:
            self.sign = s
        elif abs(wz) < off or s != self.sign:
            self.sign = 0
        return wz if self.sign else 0.0


class StallWatch:
    """Forward commanded, base still: after STALL_S -> stalled; then STALL_PAUSE of hold (`holding(t)`)."""

    def __init__(self):
        self.since: Optional[float] = None
        self.until = -math.inf
        self.count = 0

    def holding(self, t: float) -> bool:
        return t < self.until

    def update(self, t: float, cmd_vx: float, speed: Optional[float]) -> bool:
        """One tick (after the command is known): True when it just stalled (hold from now)."""
        if cmd_vx <= STALL_CMD or speed is None or speed >= STALL_SPEED:
            self.since = None
            return False
        if self.since is None:
            self.since = t
            return False
        if t - self.since >= STALL_S:
            self.since, self.until = None, t + STALL_PAUSE
            self.count += 1
            return True
        return False


__all__ = ["HOLD_GAP", "StallWatch", "VENDOR_HOLD", "WzFilter", "cap", "enabled", "held"]
