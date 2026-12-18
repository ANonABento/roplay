"""Robot 1's real room (map 4) as a fixed nav-simbench case, built from the vendor's own map files (orchestrator 12-18:
data/robot/nav_1217/map4/, a read-only copy: grid_map/ occupancy PNGs + grid_map_info.txt, map.pcd, 4/places.json).

    sc = room1_real(seed, map_dir)       # simbench_rooms.Scenario: the map's walls, the table it shows, home at the origin
    rep = compare_twin(map_dir)          # room1_twin's assumed room vs this map: the mismatch per wall / station, in cm

**Reading the map** (checked against the point cloud, not assumed): grid_map_info.txt "20 / 200 200 / 1092 750" =
20 cells per metre (0.05 m cells -- not 20 mm: at 20 mm the room would be 1.8 x 1.5 m), the map origin at pixel
(200, 200) counted from the image's TOP-left (y up: rows above it are +y), the image 1092 x 750. With that alone the
occupied cells sit 0.11 m (median) off the point cloud; shifted by GRID_OFFSET (-0.20, -0.175) m (fitted) they sit
0.007 m off (p90 0.03 m): the info file's origin pixel is ~4 cells off the map origin. The colour PNG has three values: dark (157, 166, 189) = occupied, light = free, white =
unknown. map.pcd: 106k points, binary_compressed (LZF), map frame, the floor at z = -0.326 (the cloud's height mode).

**What the map shows** (map frame = the world here: home, the taped start, at the origin facing +x):
- an enclosure: west wall x = -2.87; north y = 1.55 (x < -0.3), stepping to 1.35 (x 0..1.0); south y = -2.00
  (x < -1.5), -2.23 (x -1.3..0.4), -2.62 (x 0.8..1.5); the east side is open past a surface at x = 1.82
  (0.55-0.92 m high, y -1.2..0.7) with sparse returns beyond -- closed in the bench by a crop wall at EAST_CROP;
- one flat top: x 0.71..1.36, y -0.81..0.42 (0.65 x 1.23 m), top 0.87 m. Its place matches the runbook's table
  (12-15: home 0.57 m from a table edge, the map leg refused by a table 0.97 m ahead); its height (0.87) is the
  conveyor's (0.85) more than the twin table's (0.75): **labelled `table` here, to confirm on the robot**;
- no conveyor belt or shelf can be told apart in the map (no 3 m flat top at 0.85, no three decks): the bench places
  them by the generator's rules against the enclosure's free walls (seeded) -- an assumption, said in `notes`.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from roplay.runtime.navigation.house_twin import WALL_RGBA, House, Solid
from roplay.runtime.navigation.simbench_rooms import (STATIONS, Scenario, Station, _finish, _front_free, _place_station,
                                                      table_solids)

MAP_DIR = Path(__file__).resolve().parents[3] / "data" / "robot" / "nav_1217" / "map4"
CROP = (-3.2, 2.3, -2.95, 2.2)  # m, map frame: the enclosure and its walls (beyond: unknown / another space)
EAST_CROP = 2.05  # m: the open east side closed here (the surface at 1.82 + the base can't go past it anyway)
WALL_H = 1.2  # m: an occupied cell as a box this tall (the vendor grid is 2-D)
OCC_RGB_MAX = 200  # a colour PNG cell darker than this (red channel) is occupied
FLOOR_Z = -0.326  # m: the point cloud's floor (its height mode)
# m: the grid's cells shifted onto the point cloud (fitted: occupied cell -> nearest cloud point in 0.05-1.8 m, median
# 0.112 m unshifted, 0.007 m (p90 0.03) with this): the origin pixel reads ~4 cells off the map origin in x, 3.5 in y
GRID_OFFSET = (-0.20, -0.175)
CLOUD_SUPPORT = 5  # map.pcd returns within 0.1 m an occupied grid cell needs to be kept (room1_real)
TABLE = (0.709, 1.358, -0.811, 0.416, 0.865)  # x0, x1, y0, y1, top (the cloud's 2-98 % extent, 0.75-0.95 m band)
ENCLOSURE = (-2.87, 1.82, -2.62, 1.55)  # m: x0, x1, y0, y1 (the walls' lines, the room's bounding box)
INNER = (-2.78, 1.72, -1.93, 1.28)  # m: the largest box inside every wall line (stations are put against it)
FIT = {"west_x": -2.873, "north_y": 1.550, "north_y_east": 1.352, "south_y": -2.001, "south_y_mid": -2.230,
       "south_y_east": -2.621, "east_x": 1.821}


def grid_info(map_dir: Path = MAP_DIR) -> Tuple[float, Tuple[int, int], Tuple[int, int]]:
    """(cell m, origin pixel (col, row from the top), size (w, h)) from grid_map_info.txt."""
    v = (Path(map_dir) / "grid_map" / "grid_map_info.txt").read_text().split()
    return 1.0 / float(v[0]), (int(v[1]), int(v[2])), (int(v[3]), int(v[4]))


def occupied_xy(map_dir: Path = MAP_DIR) -> np.ndarray:
    """Map-frame xy of the occupied cells' centres."""
    from PIL import Image

    res, (ox, oy), (w, h) = grid_info(map_dir)
    img = np.asarray(Image.open(Path(map_dir) / "grid_map" / "occupancy_map_color.png"))[..., 0]
    r, c = np.nonzero(img < OCC_RGB_MAX)
    return np.c_[(c - ox + 0.5) * res + GRID_OFFSET[0], (oy - r - 0.5) * res + GRID_OFFSET[1]]


def read_pcd(path: Path) -> np.ndarray:
    """A binary_compressed PCD's x, y, z (N, 3) float32 (LZF, field-major: the PCL layout)."""
    raw = Path(path).read_bytes()
    tag = b"DATA binary_compressed\n"
    end = raw.index(tag) + len(tag)
    hdr = dict(ln.split(" ", 1) for ln in raw[:end].decode().strip().split("\n") if not ln.startswith("#"))
    fields, sizes, types = hdr["FIELDS"].split(), list(map(int, hdr["SIZE"].split())), hdr["TYPE"].split()
    n = int(hdr["POINTS"])
    csize, usize = struct.unpack("<II", raw[end:end + 8])
    buf = _lzf(raw[end + 8:end + 8 + csize], usize)
    out, off = {}, 0
    for name, sz, ty in zip(fields, sizes, types):
        dt = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4"}[(ty, sz)]
        out[name] = np.frombuffer(buf, dt, n, off)
        off += sz * n
    return np.c_[out["x"], out["y"], out["z"]].astype(np.float32)


def _lzf(data: bytes, out_len: int) -> bytes:
    out = bytearray(out_len)
    i = o = 0
    while i < len(data):
        ctrl = data[i]
        i += 1
        if ctrl < 32:
            n = ctrl + 1
            out[o:o + n] = data[i:i + n]
            i += n
            o += n
        else:
            n = ctrl >> 5
            ref = o - ((ctrl & 0x1F) << 8) - 1
            if n == 7:
                n += data[i]
                i += 1
            ref -= data[i]
            i += 1
            for _ in range(n + 2):
                out[o] = out[ref]
                o += 1
                ref += 1
    return bytes(out)


def fit_map(map_dir: Path = MAP_DIR) -> Dict[str, float]:
    """The walls' lines and the flat top, measured again from map.pcd (medians of the 0.05-1.35 m band near each)."""
    P = read_pcd(Path(map_dir) / "map.pcd")
    x, y, z = P[:, 0], P[:, 1], P[:, 2] - FLOOR_Z
    wall = (z > 0.05) & (z < 1.35)

    def med(v, m):
        return round(float(np.median(v[m])), 3) if m.any() else math.nan
    out = {"west_x": med(x, wall & (x < -2.5) & (np.abs(y) < 1.3)),
           "north_y": med(y, wall & (x > -2.6) & (x < -0.6) & (y > 1.3) & (y < 1.8)),
           "north_y_east": med(y, wall & (x > 0.1) & (x < 0.9) & (y > 1.2) & (y < 1.5)),
           "south_y": med(y, wall & (x > -2.6) & (x < -1.7) & (y < -1.8) & (y > -2.15)),
           "south_y_mid": med(y, wall & (x > -1.3) & (x < 0.4) & (y < -2.1) & (y > -2.4)),
           "south_y_east": med(y, wall & (x > 0.8) & (x < 1.5) & (y < -2.45) & (y > -2.8)),
           "east_x": med(x, (z > 0.55) & (z < 0.92) & (x > 1.7) & (x < 2.0) & (y > -1.2) & (y < 0.7))}
    t = (z > 0.75) & (z < 0.95) & (x > 0.6) & (x < 1.5) & (y > -1.0) & (y < 0.7)
    out.update(table_x0=round(float(np.quantile(x[t], 0.02)), 3), table_x1=round(float(np.quantile(x[t], 0.98)), 3),
               table_y0=round(float(np.quantile(y[t], 0.02)), 3), table_y1=round(float(np.quantile(y[t], 0.98)), 3),
               table_top=round(float(np.quantile(z[t], 0.9)), 3))
    return out


def compare_twin(map_dir: Path = MAP_DIR) -> Dict:
    """room1_twin's assumed room (ROOM / TABLE / CONVEYOR / SHELF) vs this map, cm (+: the twin's is larger x / y)."""
    from roplay.runtime.navigation import room1_twin as rt

    f = fit_map(map_dir)
    x0, x1, y0, y1 = rt.OLD_ROOM  # (nav-goto2: room1_twin is rebuilt from this map; the comparison is the old room's)
    T = rt.OLD_TABLE
    tcx, tcy = (f["table_x0"] + f["table_x1"]) / 2, (f["table_y0"] + f["table_y1"]) / 2
    cm = lambda v: round(100 * v, 1)  # noqa: E731
    out = {"map": f, "walls_cm": {"west": cm(x0 - f["west_x"]), "north": cm(y1 - f["north_y"]),
                                  "south": cm(y0 - f["south_y"]), "east (open; the surface at x)": cm(x1 - f["east_x"])},
           "twin_room_m": [x1 - x0, y1 - y0],
           "map_room_m": [round(f["east_x"] - f["west_x"], 2), round(f["north_y"] - f["south_y_mid"], 2)],
           "table_cm": {"centre_dx": cm(T["x"] - tcx), "centre_dy": cm(T["y"] - tcy),
                        "near_face_dx": cm((T["x"] - T["depth"] / 2) - f["table_x0"]),
                        "depth": cm(T["depth"] - (f["table_x1"] - f["table_x0"])),
                        "length": cm(T["length"] - (f["table_y1"] - f["table_y0"])),
                        "top": cm(T["top"] - f["table_top"])},
           "conveyor": f"twin: along the north wall at y {rt.OLD_CONVEYOR['y']:.2f} (x {rt.OLD_CONVEYOR['x'] - 1.5:.1f}.."
                       f"{rt.OLD_CONVEYOR['x'] + 1.5:.1f}); the map's north wall is at y {f['north_y']:.2f} -- the twin's "
                       f"conveyor stands {cm(rt.OLD_CONVEYOR['y'] - f['north_y'])} cm outside the room; no 3 m top at "
                       "0.85 m is in the map",
           "shelf": f"twin: by the east wall at x {rt.OLD_SHELF['x']:.2f}; the map has no wall there (open past x "
                    f"{f['east_x']:.2f}: {cm(rt.OLD_SHELF['x'] - f['east_x'])} cm beyond it); no decked shelf seen"}
    return out


def room1_real(seed: int, map_dir: Path = MAP_DIR) -> Scenario:
    """The real room as a Scenario: occupied cells (merged into row strips) as walls, the table from the cloud,
    the conveyor and the shelf placed by the generator (seeded), clutter and people as every scenario."""
    pts = occupied_xy(map_dir)
    res = grid_info(map_dir)[0]
    # only cells the point cloud backs (>= CLOUD_SUPPORT returns, 0.05-1.8 m up, within 0.1 m): the grid also holds
    # what stood there during mapping and left -- a cluster 0.2-0.9 m front-left of home with ~no cloud returns
    # (the operator, most likely) put the base in contact at its own start
    from scipy.spatial import cKDTree

    P = read_pcd(Path(map_dir) / "map.pcd")
    zc = P[:, 2] - FLOOR_Z
    tree = cKDTree(P[(zc > 0.05) & (zc < 1.8)][:, :2])
    support = np.array([len(v) for v in tree.query_ball_point(pts, 0.10)])
    pts = pts[support >= CLOUD_SUPPORT]
    x0c, x1c, y0c, y1c = CROP
    tx0, tx1, ty0, ty1, top = TABLE
    keep = (pts[:, 0] > x0c) & (pts[:, 0] < min(x1c, EAST_CROP)) & (pts[:, 1] > y0c) & (pts[:, 1] < y1c)
    keep &= ~((pts[:, 0] > tx0 - 0.08) & (pts[:, 0] < tx1 + 0.08) & (pts[:, 1] > ty0 - 0.08) & (pts[:, 1] < ty1 + 0.08))
    pts = pts[keep]
    S: List[Solid] = []
    # row strips: consecutive occupied cells along x in one row -> one box
    rows: Dict[int, List[float]] = {}
    for x, y in pts:
        rows.setdefault(int(round((y - GRID_OFFSET[1]) / res)), []).append(x)
    k = 0
    for j, xs in sorted(rows.items()):
        xs = sorted(xs)
        start = prev = xs[0]
        for x in xs[1:] + [math.inf]:
            if x - prev > res * 1.5:  # (kind mapcell: a station / clutter never overlaps one; not movable)
                S.append(Solid(f"map{k}", (start + prev) / 2, j * res + GRID_OFFSET[1], (prev - start) / 2 + res / 2,
                               res / 2, 0.0, WALL_H, kind="mapcell", rgba=WALL_RGBA))
                k += 1
                start = x
            prev = x
    # the crop's east edge closed (the open side), and the enclosure's frame where the grid has gaps
    S.append(Solid("crop_east", EAST_CROP + 0.05, (y0c + y1c) / 2, 0.05, (y1c - y0c) / 2, 0.0, WALL_H, kind="wall",
                   rgba=WALL_RGBA))
    for name, sx, sy, hx, hy in (("crop_w", x0c - 0.05, (y0c + y1c) / 2, 0.05, (y1c - y0c) / 2),
                                 ("crop_n", (x0c + EAST_CROP) / 2, y1c + 0.05, (EAST_CROP - x0c) / 2 + 0.1, 0.05),
                                 ("crop_s", (x0c + EAST_CROP) / 2, y0c - 0.05, (EAST_CROP - x0c) / 2 + 0.1, 0.05)):
        S.append(Solid(name, sx, sy, hx, hy, 0.0, WALL_H, kind="wall", rgba=WALL_RGBA))
    rect = ((tx0 + tx1) / 2, (ty0 + ty1) / 2, (tx1 - tx0) / 2, (ty1 - ty0) / 2)
    table_solids(S, *rect, top=top)
    stations: Dict[str, Station] = {"table": Station("table", rect, (-1.0, 0.0), 0)}  # worked from home's side
    room = INNER  # (stations go against the inner box: the walls step in, the grid lines are 1-2 cells thick)
    rng = np.random.default_rng([seed, 4])
    notes = ["walls from map 4's occupancy grid", "table from map.pcd (top 0.87 m: to confirm table vs conveyor)"]
    for lab in ("conveyor belt", "shelf"):
        st = None
        for attempt in range(4):
            st = _place_station(rng, S, [room], lab)
            if st is not None:
                break
        if st is None:
            raise RuntimeError(f"room1_real({seed}): no wall stretch for the {lab}")
        stations[lab] = st
        notes.append(f"{lab} placed by the generator (not identified in map 4)")
    for _ in range(20):
        # home is the taped start: the map origin facing +x (places.json `home`), not a random spot
        sc = _finish("room1real", seed, [room], [room], list(S), dict(stations), [], rng, None, list(notes),
                     home=(0.0, 0.0, 0.0))
        if sc is not None:
            return sc
    raise RuntimeError(f"room1_real({seed}): no valid layout")


__all__ = ["compare_twin", "fit_map", "grid_info", "occupied_xy", "read_pcd", "room1_real"]
