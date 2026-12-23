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


@dataclass
class HeldResult(DriftResult):
    """check_held: shift_m = the larger of end_m and height_m (what the limit applies to); side_m has its own limit."""
    end_m: float = 0.0  # the near end line along the table's length, worst of the two near corners
    height_m: float = 0.0  # the top's height at the near corners, worst of the two
    side_m: float = 0.0  # along the end line (sideways): limited by cfg.drift_check_side_m, see check_held
    centre_m: float = 0.0  # check_drift's corner-mean shift, for the record


def check_held(calibrated: np.ndarray, seen: np.ndarray, cfg: RallyConfig) -> DriftResult:
    """Has the table moved where it matters for the paddle? (12-17, pp9) calibrated / seen: (4, 3) corners in the
    base frame (near-right, near-left, far-left, far-right: TableFit.corners).

    Compared, each against the drift limits (cfg.drift_check_pos_m / drift_check_angle_deg, unchanged):
    - the near end line, along the table's length, at both near corners (the end face the paddle works behind:
      geometry.table_distance is the distance to the top slab's box, and every zone / ready pose sits behind the end
      line inside the table's width, routine.zones_for, so the end face's x and the top's height are its distance);
    - the top's height at both near corners (geometry.clearances: the paddle's height over the top);
    - the tilt of the top and the turn of the end line (as check_drift);
    - the slide along the end line, against its own looser cfg.drift_check_side_m (6 cm): inside the width the end face
      is the same plane wherever the table sits along it, but a big slide brings a side edge toward the forehand /
      backhand zone and moves the planner's bounce zones; a side edge's position is fitted from one edge + the ITTF
      width when only one side is in view, and repeats ~3 cm worst on a robot that did not move (12-17 robot 1).
    Not compared: the corner mean (check_drift): the far corners sit 2.7-3.5 m out, so the ~1 deg the head
    depth's angle disagrees between head poses moves the mean 2-3 cm (12-17: 2.6 / 2.9 cm, stance never passed)."""
    C, S = np.asarray(calibrated, float), np.asarray(seen, float)
    n = _plane_normal(C)
    n = n if n[2] > 0 else -n
    ex = (C[2] + C[3]) - (C[0] + C[1])
    ex -= n * (ex @ n)
    ex /= np.linalg.norm(ex)
    ey = np.cross(n, ex)
    d = S[:2] - C[:2]  # the near corners
    end = float(np.abs(d @ ex).max())
    height = float(np.abs(d @ n).max())
    side = float(abs(d.mean(0) @ ey))
    tilt = math.degrees(math.acos(float(np.clip(abs(np.dot(_plane_normal(C), _plane_normal(S))), -1, 1))))
    e0, e1 = C[1] - C[0], S[1] - S[0]
    yaw = abs(math.degrees(math.atan2(e1[1], e1[0]) - math.atan2(e0[1], e0[0])))
    yaw = min(yaw, 360 - yaw)
    shift = max(end, height)
    ok = (shift <= cfg.drift_check_pos_m and side <= cfg.drift_check_side_m
          and max(tilt, yaw) <= cfg.drift_check_angle_deg)
    detail = "" if ok else (f"near end moved {end * 100:.1f} cm, top {height * 100:.1f} cm, side {side * 100:.1f} cm (limit "
                            f"{cfg.drift_check_side_m * 100:.0f} cm), tilted {tilt:.1f} deg, "
                            f"turned {yaw:.1f} deg (limits {cfg.drift_check_pos_m * 100:.0f} cm / "
                            f"{cfg.drift_check_angle_deg:.0f} deg)")
    return HeldResult(ok, shift, tilt, yaw, detail, end_m=end, height_m=height, side_m=side,
                      centre_m=float(np.linalg.norm(S.mean(0) - C.mean(0))))
