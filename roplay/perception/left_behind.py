"""Is the item still standing where it was picked, while the hand is up? (grip trials' in-the-air label)

At the top of the lift (the hand LIFT above the table) the head depth frame is saved with the joints
(RealG2.snap_top). A lifted item left the column above its spot: from just over the table to just under its lifted
bottom, nothing but the robot is there. An item the fingers never lifted (closed beside it, slid off it) still fills
that column. Counted here, after the fact, in its own process: never inside the run that holds the item.

    python -m roplay.perception.left_behind top.npz --x 0.65 --y -0.10 --radius 0.035 --table-z 0.78 --lift 0.10

Prints {"points": n, "left_behind": n >= MIN_POINTS, ...}. x, y: the item's centre (robot base frame, as the scene's);
table_z: the surface it stood on (floor frame, as the scene's); radius: its half footprint.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, Mapping, Optional

import numpy as np

MARGIN_M = 0.01  # m in from the column's ends: the table's own points (noise) below, the lifted item's bottom above
MIN_POINTS = 40  # points of item in the column = still standing there (a 66 mm can 7 cm up: hundreds)


def count(depth_mm: np.ndarray, joints: Mapping[str, float], x: float, y: float, radius: float, table_z: float,
          lift: float, widths: Optional[Mapping[str, float]] = None, profile=None) -> Dict:
    """Points that aren't the robot in the column over (x, y): from table_z + MARGIN_M up to table_z + lift - MARGIN_M
    (floor frame). The robot's own parts are filtered as the in-hand check filters them (perception.in_hand)."""
    from roplay.embodiment.profile import load_profile
    from roplay.perception.in_hand import FLY_JUMP, InHand

    from roplay.perception.camera import depth_reading
    from roplay.perception.eyes.scene import flying_pixels

    P = profile or load_profile("agibot_g2_omnipicker")
    ih = InHand(P)
    ih._set(joints, widths)
    rd = depth_reading(P, ih.geo, ih.camera, joints)
    ok = ~flying_pixels(depth_mm.astype(float) * rd.scale, FLY_JUMP)
    pts, _ = rd.points(depth_mm, ok, max_range=2.5)
    pts = pts + [0.0, 0.0, ih.hb]  # base_link -> the floor frame (the scene's heights)
    lo, hi = table_z + MARGIN_M, table_z + max(lift - MARGIN_M, MARGIN_M + 0.01)
    sel = np.flatnonzero((np.hypot(pts[:, 0] - x, pts[:, 1] - y) < radius) & (pts[:, 2] > lo) & (pts[:, 2] < hi))
    col = pts[sel]
    robot = ih.sf.mask(col, ih._joints(joints, widths)) if len(col) else np.zeros(0, bool)
    n = int((~robot).sum())
    return {"points": n, "left_behind": n >= MIN_POINTS, "column_points": int(len(sel)), "robot_points": int(robot.sum()),
            "z_band": [round(lo, 3), round(hi, 3)], "radius_m": round(radius, 3)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz")
    ap.add_argument("--x", type=float, required=True)
    ap.add_argument("--y", type=float, required=True)
    ap.add_argument("--radius", type=float, required=True)
    ap.add_argument("--table-z", type=float, required=True)
    ap.add_argument("--lift", type=float, default=0.10)
    a = ap.parse_args(argv)
    f = np.load(a.npz, allow_pickle=False)
    joints = json.loads(str(f["joints"]))
    widths = json.loads(str(f["widths"])) if "widths" in f.files else None
    print(json.dumps(count(f["depth"], joints, a.x, a.y, a.radius, a.table_z, a.lift, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
