"""The base's speed and stop numbers for go_to and follow-me, one place, each with where it comes from
(docs/research/navigation_plan_1212.md §3, §5). The vendor numbers are read from the Thor's nav configs
(docs/research/vendor_assets_thor_1212.md §9); "ours" are decisions still open for the robot-day stop tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --- vendor (Thor `~/app/bin/navigation/share/bringup/params/`, read 12-11/12) -----------------------------------
VENDOR_VX = 0.7  # m/s, MPPI omni vx_max (normal_navi's speed; no GDK speed argument)
VENDOR_WZ = 1.0  # rad/s, MPPI wz_max
VENDOR_BRAKE = 1.0  # m/s^2, stabilization controller brake decel (what a cancel_task stops at)
PED_STOP = 1.2  # m, guarded navigation (mppi_controller_omni_stop.yaml): stop for a pedestrian this close ...
PED_RESUME = 1.5  # m ... resume once they are this far ...
PED_CLEAR_S = 1.0  # s ... and clear this long (after >= 0.5 s stopped) ...
PED_ABORT_S = 5.0  # s ... and give up after held this long
PED_CONE = math.pi / 2  # rad, half-angle of the pedestrian cone ahead (+-90 deg)
SMART_TIMEOUT_S = 0.2  # s, velocity mode drops a command not renewed within this (bt_tree/remote_control.xml)
TRACK_DROP_S = 0.3  # s, vendor tracker drops a track unseen this long (perception_tracking/tracking_config.yaml)
TRACK_GATE = 2.0  # m, vendor tracker association gate (same file)

# --- ours ---------------------------------------------------------------------------------------------------
CEIL_VX = 0.3  # m/s, our base ceiling until the robot-day stop tests (12-06 cap decisions; navigation_plan_1211 §4)
CEIL_WZ = 0.5  # rad/s, same decision
ACCEL = 0.5  # m/s^2, speeding up: watch.DECEL's guess (no measurement yet); braking uses VENDOR_BRAKE
ARRIVE_POS = 0.05  # m, go_to arrival bar (navigation_plan_1211 test 4); the table dock (dock.py) then takes it to 5 mm
ARRIVE_YAW = math.radians(3.0)  # rad, same bar


CEILING, VENDOR = "ceiling", "vendor"
SPEEDS = (CEILING, VENDOR)  # the base speed settings (undecided, plan §10 q1): default ours


@dataclass(frozen=True)
class Limits:
    """One speed setting for the base. `vendor()` is the vendor's own (what normal_navi drives at today);
    `ceiling()` is ours until the stop tests."""
    vx: float = CEIL_VX
    wz: float = CEIL_WZ
    accel: float = ACCEL
    brake: float = VENDOR_BRAKE

    @classmethod
    def ceiling(cls) -> "Limits":
        return cls()

    @classmethod
    def vendor(cls) -> "Limits":
        return cls(vx=VENDOR_VX, wz=VENDOR_WZ)

    @classmethod
    def named(cls, name: str) -> "Limits":
        """The speed setting by name (SPEEDS: `ceiling` / `vendor`), for configs and env vars."""
        key = (name or CEILING).strip().lower()
        if key not in SPEEDS:
            raise ValueError(f"base speed {name!r}: one of {', '.join(SPEEDS)}")
        return getattr(cls, key)()

    def stop_distance(self, v: float) -> float:
        """Distance to brake from v."""
        return v * v / (2 * self.brake)

    def v_for_room(self, room: float) -> float:
        """The fastest speed that still stops within `room` metres."""
        return math.sqrt(2 * self.brake * max(0.0, room))
