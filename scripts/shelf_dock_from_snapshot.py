"""Robot day, shelf step: the LiDAR dock fit on a recorded snapshot (offline, Mac; nothing touches the robot).

    python3 twin_snapshot.py /data/roplay/snap_shelf_1                  # on the Thor (read-only), then copy it over
    .venv/bin/python scripts/shelf_dock_from_snapshot.py data/robot/snap_shelf_1 --expect 0.46 --length 0.59
    .venv/bin/python scripts/shelf_dock_from_snapshot.py data/robot/snap_1130          # any snapshot, no expectation

Reads lidar_static.npz (raw Livox sweeps: x, y, z float32 at offsets 0/4/8, 22-byte points; both
LiDARs, all sweeps), moves the points into base_link with the profile's mounts (scan_to_base), keeps the
obstacle band like the robot's dock does (obstacles_2d at the model's base_link height), and runs the
same fit the dock uses (runtime.navigation.dock.fit_edge, with each point's sensor origin). Prints the
fit; with --expect / --length it also prints PASS/FAIL against the shelf pass line: the face at
expect +- --tol-d (0.01 m), length +- --tol-len (0.03 m), centred within --tol-c (0.02 m) of
--centre (0), and the face found is not a wall behind it (the fit only looks within the dock's own
EXPECT_TOL of --expect). Exit 0 when every check passes (or nothing was asked).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roplay.embodiment import load_profile  # noqa: E402
from roplay.perception.lidar import base_link_height, mount_transform, obstacles_2d, scan_to_base  # noqa: E402
from roplay.robot import LidarScan  # noqa: E402
from roplay.runtime.navigation.dock import EXPECT_TOL, fit_edge  # noqa: E402

LIVOX = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [0, 4, 8], "itemsize": 22})
KEYS = {"front": "lidar_front", "back": "lidar_rear"}  # twin_snapshot key -> profile LiDAR name


def load_sweeps(snap: Path):
    """[(profile lidar name, Nx3 float32 points in the sensor frame)] for every sweep in the snapshot."""
    z = np.load(snap / "lidar_static.npz")
    meta_p = snap / "lidar_meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    out = []
    for key, name in KEYS.items():
        m = meta.get(key) or {}
        if m and (m.get("point_step") != LIVOX.itemsize or [f[1] for f in m.get("fields", [])][:3] != [0, 4, 8]):
            raise SystemExit(f"{key}: unexpected point layout {m.get('point_step')} / {m.get('fields')[:3]}")
        i = 0
        while f"{key}_{i}" in z.files:
            p = np.frombuffer(z[f"{key}_{i}"].tobytes(), dtype=LIVOX)
            xyz = np.c_[p["x"], p["y"], p["z"]].astype(np.float32)
            xyz = xyz[np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 0.05)]
            out.append((name, xyz))
            i += 1
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot")
    ap.add_argument("--expect", type=float, default=None, help="m: where the face should be (base_link -> face)")
    ap.add_argument("--length", type=float, default=None, help="m: the face's true length (shelf deck 0.59)")
    ap.add_argument("--centre", type=float, default=0.0, help="m: where its middle should be (left +)")
    ap.add_argument("--tol-d", type=float, default=0.01)
    ap.add_argument("--tol-len", type=float, default=0.03)
    ap.add_argument("--tol-c", type=float, default=0.02)
    a = ap.parse_args(argv)

    from roplay.sim.g2_model import load_model

    P = load_profile("agibot_g2_omnipicker")
    base_z = base_link_height(load_model().compile(), P)
    sweeps = load_sweeps(Path(a.snapshot))
    if not sweeps:
        print("FAIL  no LiDAR sweeps in the snapshot")
        return 1
    pts, orig = [], []
    for name, xyz in sweeps:
        xy = obstacles_2d(scan_to_base(LidarScan(name, 0.0, xyz), P), base_z)
        pts.append(xy)
        orig.append(np.broadcast_to(mount_transform(P, name)[:2, 3], xy.shape))
    pts, orig = np.vstack(pts), np.vstack(orig)
    print(f"{len(sweeps)} sweeps, {len(pts)} obstacle points (base_link {base_z:.3f} m above the floor)")
    fit = fit_edge(pts, a.length, a.centre, expect_distance=a.expect, origins=orig)
    if fit is None:
        print("FAIL  no straight face found" + (f" within {EXPECT_TOL} m of {a.expect} m" if a.expect else ""))
        return 1
    print(f"face: distance {fit.distance:.3f} m, angle {math.degrees(fit.angle):+.2f} deg "
          f"(+-{math.degrees(fit.angle_sigma):.2f}), length {fit.length:.3f} m, centre "
          f"{'none' if fit.centre is None else f'{fit.centre:+.3f} m'}, {fit.inliers} inliers, rms {fit.rms * 1000:.1f} mm")
    ok = True

    def check(good: bool, what: str) -> None:
        nonlocal ok
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {what}")

    if a.expect is not None:
        check(abs(fit.distance - a.expect) <= a.tol_d, f"distance {fit.distance:.3f} vs {a.expect:.3f} +- {a.tol_d}")
    if a.length is not None:
        check(abs(fit.length - a.length) <= a.tol_len, f"length {fit.length:.3f} vs {a.length:.3f} +- {a.tol_len}")
        check(fit.centre is not None and abs(fit.centre - a.centre) <= a.tol_c,
              f"centre {fit.centre if fit.centre is None else round(fit.centre, 3)} vs {a.centre:+.3f} +- {a.tol_c}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
