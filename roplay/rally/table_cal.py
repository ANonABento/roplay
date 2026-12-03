"""Table calibration check between points: has the table (or the robot) moved since the session's
calibration? Compares the table's four corners as seen now with the calibrated ones.

v4 thresholds (profile `rally.drift_check_*`): 2 cm / 1 deg -- the spec's 5 mm / 0.5 deg is below
what the head depth camera can see at ~2 m; tightening it needs ArUco markers on the table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from roplay.rally.config import RallyConfig


@dataclass
class DriftResult:
    ok: bool
    shift_m: float
    tilt_deg: float
    yaw_deg: float
    detail: str = ""


def _plane_normal(c: np.ndarray) -> np.ndarray:
    n = np.cross(c[1] - c[0], c[3] - c[0])
    return n / np.linalg.norm(n)


def check_drift(calibrated: np.ndarray, seen: np.ndarray, cfg: RallyConfig) -> DriftResult:
    """calibrated / seen: (4, 3) table corners in the robot's base frame, same order."""
    calibrated, seen = np.asarray(calibrated, float), np.asarray(seen, float)
    shift = float(np.linalg.norm(seen.mean(0) - calibrated.mean(0)))
    tilt = math.degrees(math.acos(float(np.clip(abs(np.dot(_plane_normal(calibrated), _plane_normal(seen))), -1, 1))))
    e0, e1 = calibrated[1] - calibrated[0], seen[1] - seen[0]
    yaw = abs(math.degrees(math.atan2(e1[1], e1[0]) - math.atan2(e0[1], e0[0])))
    yaw = min(yaw, 360 - yaw)
    ok = shift <= cfg.drift_check_pos_m and max(tilt, yaw) <= cfg.drift_check_angle_deg
    detail = "" if ok else (f"table moved {shift * 100:.1f} cm, tilted {tilt:.1f} deg, turned {yaw:.1f} deg "
                            f"(limits {cfg.drift_check_pos_m * 100:.0f} cm / {cfg.drift_check_angle_deg:.0f} deg)")
    return DriftResult(ok, shift, tilt, yaw, detail)
