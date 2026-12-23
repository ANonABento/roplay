"""local_map3d over the robot's own recordings (sim2-ownnav): scripts/local_map3d_replay.py runs it.

Each watchrec recording (head depth uint16 + joints, both Mid-360s in base_link, arrival-stamped; scripts/watch_rec.py)
is fed, at each tick of the nav run recorded alongside (its odometry; follow_replay.align puts the two clocks
together), into two maps:
- `all`: both LiDARs + the head depth (lifted by the robot's own head FK, table_eyes.head_points);
- `lidar`: the LiDARs alone (what the depth adds is the difference).
A recording with no nav run (the base parked) is fed at 10 Hz with the base still. The depth is cleaned first
(clean_depth: flying pixels and readings among holes, the eyes' own filters).

What it reports, per recording:
- **overhang**: columns occupied in ARM_BAND (0.60-1.80 m) and free in BASE_BAND within OVER_R of the base: what our
  2-D watch (0.05-0.60 m) never holds. With the ping pong table's corners in meta.json (the table fit, base frame at
  the start: a parked base) also the **table top's coverage**: the share of the top's cells (inset TABLE_INSET) the map
  holds in the arm band, against the share the 2-D band's LiDAR points hold.
- **depth only**: columns occupied in `all` with no `lidar` column within SUPPORT_R (a low thing the LiDARs miss, or a
  phantom). **Later driven**: those the base's footprint (shrunk DRIVEN_SHRINK) later drove over, away from the
  tracked person (PERSON_R) -- an upper bound on phantoms: a person who stood there and left, a cable that swung, count
  too; their heights are printed (`certain_examples`).
- **under the base**: occupied BASE_BAND columns inside the base's own (shrunk) footprint at the tick (before the tick's
  mark_driven clears them), per map: the map contradicting the robot standing there -- a phantom, or a stale memory of something that moved, that would hold a
  planner. `under_base_ticks_depth_added` = ticks where the depth made it worse than the LiDARs alone.
- **ms**: the insert time per frame kind (p50 / p95), on whatever machine runs it.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np

from roplay.runtime.navigation import local_map3d as L

OVER_R = 2.5  # m round the base: overhang columns counted this near
SUPPORT_R = 0.15  # m: a depth-only column this near a LiDAR column is the LiDARs' thing too
PERSON_R = 0.6  # m round the tracked person (their legs, arms, the 0.5 m body): not a phantom
DRIVEN_SHRINK = 0.05  # m off each side of the footprint for "drove over" (odometry noise)
TABLE_INSET = 0.05  # m: the table top's cells this far inside its corners
STILL_HZ = 10.0
FOOT = (0.40, 0.39, 0.33)  # watch.FOOTPRINT


def _lidar_origins():
    from roplay.embodiment.profile import load_profile
    from roplay.perception.lidar import mount_transform
    from roplay.runtime.navigation.real_nav import base_link_z

    prof = load_profile("agibot_g2_omnipicker")
    bz = base_link_z(prof)
    out = {}
    for src, name in (("lidar_front", "lidar_front"), ("lidar_rear", "lidar_rear")):
        try:
            out[src] = mount_transform(prof, name)[:3, 3] + [0.0, 0.0, bz]
        except Exception:  # noqa: BLE001 -- an unknown mount: the base's middle at LiDAR height
            out[src] = np.array([0.0, 0.0, bz + 0.3])
    return out, bz


def _head_lift(depth: np.ndarray, joints: Dict[str, float]):
    from roplay.perception.eyes.scene import HeadFrames
    from roplay.runtime.navigation.floor_watch import CAM_PIVOT, camera_xyz
    from roplay.runtime.navigation.table_eyes import head_points

    depth = clean_depth(depth)
    f = HeadFrames(None, [depth], joints)
    pts = head_points(f, max_range=L.DEPTH_RANGE + 0.5, stride=4)[0]
    cam = camera_xyz(f)
    return pts, (np.asarray(cam, float) if cam is not None else np.asarray(CAM_PIVOT, float))


def clean_depth(depth: np.ndarray, scale: float = 1e-3) -> np.ndarray:
    """The raw uint16 head depth (mm) with the flying pixels (mid-air readings on a depth edge) and the readings among
    sensor holes zeroed (perception.eyes.scene's filters, the eyes' own): before the lift into the map."""
    from roplay.perception.eyes.scene import flying_pixels, hole_pixels

    d = np.asarray(depth)
    m = d.astype(np.float32) * scale
    bad = flying_pixels(m) | hole_pixels(m)
    out = d.copy()
    out[bad] = 0
    return out


def _base(xy: np.ndarray, pose) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    q = np.asarray(xy, float).reshape(-1, 2) - pose[:2]
    return np.c_[c * q[:, 0] + s * q[:, 1], -s * q[:, 0] + c * q[:, 1]]


def _near(q: np.ndarray, ref: np.ndarray, r: float) -> np.ndarray:
    if not len(q) or not len(ref):
        return np.zeros(len(q), bool)
    from scipy.spatial import cKDTree

    d, _ = cKDTree(ref).query(q, k=1, distance_upper_bound=r)
    return np.isfinite(d)


def _ticks(rec, nav_dir: Optional[str], offset: Optional[float] = None):
    from roplay.runtime.navigation import follow_replay as F

    ticks = F.load_ticks(nav_dir) if nav_dir else []
    ticks = [tk for tk in ticks if tk.get("odom") or tk.get("pose")]
    if len(ticks) >= 20:
        return ticks, (F.align(ticks, rec) if offset is None else offset), "odom"
    t0, t1 = float(rec.idx["head_depth"]["arrival"][0]), float(rec.idx["head_depth"]["arrival"][-1])
    still = [{"t": t, "wall": t, "odom": [0.0, 0.0, 0.0], "person": None} for t in np.arange(t0 + 0.5, t1, 1 / STILL_HZ)]
    return still, 0.0, "parked"


def _col_heights(heights, k, w, pose):
    """The lowest / highest voxel of depth-only columns w (seen at tick k), from the replay's height log."""
    h = [x for x in heights if len(x) and x[0, 0] == k]
    if not h:
        return [], []
    r = np.hypot(w[:, 0] - pose[0], w[:, 1] - pose[1])
    H = h[0]
    lo, hi = [], []
    for rv in r:
        i = int(np.argmin(np.abs(H[:, 1] - rv)))
        lo.append(float(H[i, 2]))
        hi.append(float(H[i, 3]))
    return lo, hi


def table_cells(meta: Dict[str, Any], m: L.LocalMap3D, pose0=(0.0, 0.0, 0.0)) -> Optional[np.ndarray]:
    """(n, n) bool: the cells inside the ping pong table's top (its 4 corners in meta.json: the base frame when the
    recording started, put in the map frame by the first tick's pose), inset TABLE_INSET."""
    c = meta.get("corners")
    if not c or len(c) != 4:
        return None
    from matplotlib.path import Path

    poly = L.to_world(np.asarray(c, float), pose0)[:, :2]
    xs, ys = m.centres()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    inside = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()], radius=-2 * TABLE_INSET).reshape(X.shape)
    if inside.sum() == 0:
        inside = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()], radius=2 * TABLE_INSET).reshape(X.shape)
    return inside


def _in_foot(b: np.ndarray) -> np.ndarray:
    """Mask over base-frame xy: inside the footprint shrunk DRIVEN_SHRINK each side."""
    return (b[:, 0] <= FOOT[0] - DRIVEN_SHRINK) & (b[:, 0] >= -FOOT[1] + DRIVEN_SHRINK) & \
        (np.abs(b[:, 1]) <= FOOT[2] - DRIVEN_SHRINK)


def _pc(v, q):
    return round(float(np.percentile(v, q)), 2) if len(v) else None


class _Replay:
    """One recording through both maps (module doc); replay() runs it."""

    def __init__(self, rec_dir: str, nav_dir: Optional[str], every: int, limit: Optional[int],
                 offset: Optional[float]):
        from roplay.runtime.navigation import follow_replay as F

        self.rec_dir, self.nav_dir = rec_dir, nav_dir
        self.rec = F.Recording(rec_dir)
        self.origins, self.bz = _lidar_origins()
        ticks, self.off, self.how = _ticks(self.rec, nav_dir, offset)
        self.ticks = ticks[::every][:limit]
        self.p0 = self.pose_of(self.ticks[0])
        self.m_all, self.m_lid = L.LocalMap3D(centre=self.p0[:2]), L.LocalMap3D(centre=self.p0[:2])
        self.last: Dict[str, int] = {}
        self.ms: Dict[str, List[float]] = {"lidar": [], "depth": []}
        self.rows: List[Dict[str, Any]] = []
        self.only_world: List[np.ndarray] = []
        self.heights: List[np.ndarray] = []  # (tick, range, lowest, highest) of every depth-only column
        self.tbl = table_cells(self.rec.meta, self.m_all, self.p0)

    @staticmethod
    def pose_of(tk):
        return tuple(tk.get("odom") or tk.get("pose"))

    def feed(self, tk, pose, t: float) -> None:
        """Every source's newest frame (by the recording clock) not fed yet, into both maps."""
        r = tk["wall"] - self.off
        for src in ("lidar_front", "lidar_rear", "head_depth"):
            if src not in self.rec.idx or not len(self.rec.idx[src]["arrival"]):
                continue
            i = self.rec.latest(src, r)
            if i < 0 or self.last.get(src) == i:
                continue
            self.last[src] = i
            data, joints = self.rec.load(src, i)
            if src == "head_depth":
                pts, cam = _head_lift(data, joints)
                t1 = time.perf_counter()
                self.m_all.add_depth(t, pose, pts, cam)
                self.ms["depth"].append((time.perf_counter() - t1) * 1e3)
                continue
            pts = np.asarray(data, float).copy()
            pts[:, 2] += self.bz
            t1 = time.perf_counter()
            self.m_all.add(t, pose, pts, self.origins[src], kind="lidar")
            self.ms["lidar"].append((time.perf_counter() - t1) * 1e3)
            self.m_lid.add(t, pose, pts, self.origins[src], kind="lidar")

    def _depth_only(self, k: int, tk, pose, t: float, a_body: np.ndarray, near: np.ndarray) -> np.ndarray:
        l_body = self.m_lid.points(t, L.BODY_BAND)
        only = a_body[near & ~_near(a_body, l_body, SUPPORT_R)]
        per = tk.get("person")
        if per is not None and len(only):
            only = only[np.hypot(only[:, 0] - per[0], only[:, 1] - per[1]) > PERSON_R]
        self.only_world.append(only)
        if len(only):
            lo, hi = self.m_all.heights(t)
            ij = self.m_all.cell(only)
            zs = np.c_[lo[ij[:, 0], ij[:, 1]], hi[ij[:, 0], ij[:, 1]]]
            self.heights.append(np.c_[np.full(len(only), k), np.hypot(only[:, 0] - pose[0], only[:, 1] - pose[1]), zs])
        return only

    def score(self, k: int, tk, pose, t: float) -> Dict[str, Any]:
        m_all, m_lid = self.m_all, self.m_lid
        a_body = m_all.points(t, L.BODY_BAND)
        a_low = m_all.points(t, L.BASE_BAND)
        near = np.hypot(a_body[:, 0] - pose[0], a_body[:, 1] - pose[1]) < OVER_R
        over = a_body[near & ~_near(a_body, a_low, 0.01)]  # in the body band, nothing in the base band there
        only = self._depth_only(k, tk, pose, t, a_body, near)
        b = _base(only, pose) if len(only) else np.zeros((0, 2))
        ahead = b[(b[:, 0] > FOOT[0]) & (b[:, 0] < FOOT[0] + 1.0) & (np.abs(b[:, 1]) < FOOT[2] + 0.05)] if len(b) else b
        row = {"t": round(t, 2), "overhang_cols": int(len(over)), "depth_only_cols": int(len(only)),
               "depth_only_ahead": int(len(ahead)), "k": k}
        for name, mm in (("under_all", m_all), ("under_lidar", m_lid)):
            lb = mm.points(t, L.BASE_BAND)
            row[name] = int(_in_foot(_base(lb, pose)).sum()) if len(lb) else 0
        if self.tbl is not None:
            self.tbl = table_cells(self.rec.meta, m_all, self.p0)  # (the window moves)
            row["table_top_3d"] = round(float(m_all.occupied(t, L.ARM_BAND)[self.tbl].mean()), 3)
            row["table_top_2d"] = round(float(m_lid.occupied(t, L.BASE_BAND)[self.tbl].mean()), 3)
        return row

    def later_driven(self) -> int:
        """Depth-only columns the footprint later drove over (an upper bound on phantoms: module doc)."""
        if self.how != "odom":
            return 0
        poses = np.array([self.pose_of(tk) for tk in self.ticks], float)
        total = 0
        for j, w in enumerate(self.only_world):
            k = self.rows[j]["k"]
            later = poses[k + 1:]
            if not len(w) or not len(later):
                continue
            hit = np.zeros(len(w), bool)
            for q in later[::3]:
                hit |= _in_foot(_base(w, q))
            self.rows[j]["certain_phantom_cols"] = int(hit.sum())
            total += int(hit.sum())
            if hit.any():
                self._example(j, k, w[hit])
        return total

    def _example(self, j: int, k: int, w: np.ndarray) -> None:
        pk = self.pose_of(self.ticks[k])
        lo, hi = _col_heights(self.heights, k, w, pk)
        pb = _base(w, pk)
        per = self.ticks[k].get("person")
        dp = np.hypot(w[:, 0] - per[0], w[:, 1] - per[1]) if per is not None else np.full(len(pb), -1.0)
        self.rows[j]["certain_phantom"] = [[round(float(x), 2), round(float(y), 2), round(a, 2), round(b, 2),
                                            round(float(e), 2)] for x, y, a, b, e in zip(pb[:, 0], pb[:, 1], lo, hi, dp)][:6]

    def summary(self, certain: int) -> Dict[str, Any]:
        rows = self.rows
        odom = self.how == "odom"
        moved = 0.0
        if odom:
            P = np.array([self.pose_of(tk) for tk in self.ticks], float)
            moved = float(np.hypot(*np.diff(P[:, :2], axis=0).T).sum())
        out = {"rec": os.path.basename(self.rec_dir), "nav": os.path.basename(self.nav_dir) if self.nav_dir else None,
               "how": self.how, "ticks": len(self.ticks), "metres": round(moved, 1),
               "ms": {k: {"n": len(v), "p50": _pc(v, 50), "p95": _pc(v, 95)} for k, v in self.ms.items()},
               "overhang_cols_p50": _pc([r["overhang_cols"] for r in rows], 50),
               "overhang_cols_max": max((r["overhang_cols"] for r in rows), default=0),
               "depth_only_cols_p50": _pc([r["depth_only_cols"] for r in rows], 50),
               "depth_only_ahead_ticks": int(sum(r["depth_only_ahead"] >= 3 for r in rows)),
               "under_base_ticks_all": int(sum(r["under_all"] > 0 for r in rows)),
               "under_base_ticks_lidar": int(sum(r["under_lidar"] > 0 for r in rows)),
               "under_base_ticks_depth_added": int(sum(r["under_all"] > r["under_lidar"] for r in rows)),
               "under_base_cols_max": max((r["under_all"] for r in rows), default=0),
               "certain_phantom_cols": certain if odom else None,
               "certain_phantom_ticks": int(sum(r.get("certain_phantom_cols", 0) > 0 for r in rows)) if odom else None,
               "scored_ticks": len(rows)}
        if self.tbl is not None and rows:
            out["table_top_3d_p50"] = _pc([r["table_top_3d"] for r in rows], 50)
            out["table_top_2d_p50"] = _pc([r["table_top_2d"] for r in rows], 50)
            out["table_cells"] = int(self.tbl.sum())
        out["rows_sample"] = rows[:: max(1, len(rows) // 12)]
        out["certain_examples"] = [{"t": r["t"], "cols": r["certain_phantom"]} for r in rows
                                   if r.get("certain_phantom")][:10]
        return out


def replay(rec_dir: str, nav_dir: Optional[str], every: int = 1, limit: Optional[int] = None,
           offset: Optional[float] = None, log=lambda s: None) -> Dict[str, Any]:
    """One recording through both maps (module doc)."""
    rp = _Replay(rec_dir, nav_dir, every, limit, offset)
    for k, tk in enumerate(rp.ticks):
        pose, t = rp.pose_of(tk), float(tk["t"])
        rp.feed(tk, pose, t)
        if k % 5 == 0:
            rp.rows.append(rp.score(k, tk, pose, t))
            if k % 200 == 0:
                log(f"  tick {k}/{len(rp.ticks)}: {rp.rows[-1]}")
        if rp.how == "odom":  # (own_goto's rule: the base stands there; scored before, so "under" is what it found)
            rp.m_all.mark_driven(t, pose)
            rp.m_lid.mark_driven(t, pose)
    return rp.summary(rp.later_driven())


def save(path: str, results: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
