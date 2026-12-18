"""Every vendor GDK call the robot's navigation makes, in one place (Slam, Map, Pnc, Lidar, Robot, TF).

`real_nav` (the driver), `scripts/nav_robot.py` (the robot runbook) and the fake vendor (`fake_vendor`, tests and
the twin lane) all go through `VendorNav`, so a signature found wrong on the robot is fixed here once.

Where each call comes from (GDK 4.1.5 `help()` on the Thor and the local GDK docs, docs/research/agibot_self_answers_1208.md
§C; docs/research/navigation_plan_1211.md §2). **CONFIRMED** = called on the robot before; **DOCS** = in the GDK docs /
help() but never called by us; **GUESS** = shape assumed, to check on robot day (`nav_robot.py status` prints the raw
objects so a wrong guess shows in one run):

| call | status | what we assume |
|---|---|---|
| Pnc.get_task_state() -> PNCTaskState{id,state,type,message} | CONFIRMED (11-28) | g2base.task() parses it |
| Pnc.relative_move(NaviReq) / cancel_task(id) | CONFIRMED (11-28, 11-30) | |
| Pnc.normal_navi(NaviReq) | DOCS | NaviReq.target = map-frame Pose; raises RuntimeError when refused |
| Pnc.pause_task(id) / resume_task(id) | DOCS | the task id, like cancel_task |
| Pnc.request_chassis_control(int) | DOCS, **mode numbers GUESS** | 2 = "smart" (collision check on), from bt_tree/remote_control.xml |
| Pnc.move_chassis(Twist) | DOCS, **Twist GUESS** | `g.Twist()` with linear.x/.y, angular.z (m/s, rad/s, base frame) |
| Slam.get_curr_pose() stamp | **GUESS** (nav4) | `timestamp_ns` / `header.stamp` / `stamp` if any (`stamp_of`); speeds use it |
| Slam.get_curr_pose() | DOCS, **return GUESS** | a Pose (position + orientation quaternion), maybe wrapped (`.pose`); raises "Slam odom is null" unlocalised (seen 12-08) |
| Slam.get_odom_info() | **robot 12-15** | `.loc_state` 1 while localised and tracking (not 0: see LOC_OK), `.loc_confidence` (80 then) |
| Slam.get_slam_state() -> int | CONFIRMED read (12-08: 0) | 1 mapping, 2 mapping stopped, 0 cancelled/idle (docs §1) |
| Slam.global_local(grid_map_pt, map_pt) | DOCS | [origin x, origin y, resolution], [x, y, yaw]; raises on failure |
| Slam.start_mapping / stop_mapping (saves) / cancel_mapping | DOCS | |
| Slam.check_arrived_hd(Pose, max_dist, max_yaw) -> bool | DOCS | HD (tag) map only: not used for arrival (we judge on get_curr_pose) |
| Map.get_curr_map() -> .id / Map.get_map(id) -> MapInfo.grid_map | CONFIRMED read (12-08) | grid_map.origin.position.x/.y, .resolution, .width/.height (GUESS: the size fields) |
| Lidar.get_latest_pointcloud(LidarType, timeout_ms) | CONFIRMED (11-28) | 22-byte points: x y z f32, reflectivity, tag, t (robot_rig.LIDAR_STEP) |

Nothing here decides anything: no gate, no retries. A call that raises is let out (the driver decides).
"""

from __future__ import annotations

import math
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

Pose = Tuple[float, float, float]

SMART_MODE = 2  # request_chassis_control: "smart" remote control, collision check on (GUESS: bt_tree/remote_control.xml)
PLAIN_MODE = 0  # request_chassis_control: plain remote control, NO vendor collision check (remote_controller.yaml
#                 enable_collision_check: false; arrive.PLAIN_MODE, nav-doorway's squeeze)
LIDAR_STEP = 22  # bytes per GDK LiDAR point (roplay.rally.robot_rig.LIDAR_STEP: x y z f32, reflectivity u8, tag u8, t u64)
LIDAR_TIMEOUT_MS = 0.0  # get_latest_pointcloud: the newest sweep, never wait (robot_rig reads it the same way)
LIDAR_NAMES = {"lidar_front": "kLidarFront", "lidar_rear": "kLidarBack"}  # profile name -> g.LidarType (base_move.py)
# get_odom_info().loc_state while localised. The docs' guess was 0; on the robot (12-15, map 4) it read 1 the whole time
# the SLAM tracked: 5 relocalisations agreed within 1 mm / 0.01 deg, the pose followed a 55 cm drive live, confidence 80,
# ~2 800 LiDAR features matched per scan (slam_state_machine log). Any other value = not localised (refuse, safe side).
LOC_OK = 1
SLAM_STATES = {0: "idle / cancelled", 1: "mapping", 2: "mapping stopped (saved)"}


def yaw_of(q) -> float:
    """Yaw (rad) of a quaternion with x, y, z, w attributes."""
    x, y, z, w = (float(getattr(q, k, 0.0) or 0.0) for k in ("x", "y", "z", "w"))
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _get(o, *names, default=None):
    """The first of `names` found on o (attribute or dict key)."""
    for n in names:
        if isinstance(o, dict) and n in o:
            return o[n]
        if hasattr(o, n):
            return getattr(o, n)
    return default


def pose_of(o) -> Optional[Pose]:
    """(x, y, yaw) from what Slam.get_curr_pose() returns (GUESS: a Pose, a PoseStamped-like `.pose`, a dict, or a
    3-sequence). None: nothing readable."""
    if o is None:
        return None
    if isinstance(o, (list, tuple)) and len(o) >= 3 and all(isinstance(v, (int, float)) for v in o[:3]):
        return float(o[0]), float(o[1]), float(o[2])
    inner = _get(o, "pose")
    if inner is not None and inner is not o:
        return pose_of(inner)
    p, q = _get(o, "position"), _get(o, "orientation")
    if p is None or q is None:
        return None
    x, y = _get(p, "x"), _get(p, "y")
    if x is None or y is None:
        return None
    if isinstance(q, dict):
        q = types.SimpleNamespace(**q)
    out = (float(x), float(y), yaw_of(q))
    return out if all(math.isfinite(v) for v in out) else None


def stamp_of(o) -> Optional[float]:
    """The pose's own time stamp (s, the vendor's clock) from what Slam.get_curr_pose() returns, or None (GUESS: a
    `timestamp_ns` as the GDK's point clouds carry, a ROS-like `header.stamp` {sec, nanosec}, or a `stamp`). Speeds
    are measured over stamps when there are any (nav4: a SLAM output not in step with our poll reads too fast)."""
    if o is None or isinstance(o, (list, tuple)):
        return None
    ns = _get(o, "timestamp_ns")
    if isinstance(ns, (int, float)) and ns > 0:
        return float(ns) * 1e-9
    st = _get(_get(o, "header"), "stamp")
    if st is None:
        st = _get(o, "stamp")
    if isinstance(st, (int, float)) and st > 0:
        return float(st)
    sec, nsec = _get(st, "sec"), _get(st, "nanosec", "nsec")
    if isinstance(sec, (int, float)) and sec > 0:
        return float(sec) + float(nsec or 0) * 1e-9
    inner = _get(o, "pose")
    return stamp_of(inner) if inner is not None and inner is not o else None


def loc_of(o) -> Tuple[Optional[int], Optional[float]]:
    """(loc_state, loc_confidence) from Slam.get_odom_info() (GUESS: the field names of the docs)."""
    if o is None:
        return None, None
    st, conf = _get(o, "loc_state"), _get(o, "loc_confidence")
    try:
        return (int(st) if st is not None else None), (float(conf) if conf is not None else None)
    except (TypeError, ValueError):
        return None, None


def describe(o, depth: int = 0) -> Any:
    """A GDK object as plain data (for the runbook's raw dumps: a wrong guess shows what the robot really returns)."""
    if depth > 4:
        return repr(o)[:80]
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    if isinstance(o, dict):
        return {str(k): describe(v, depth + 1) for k, v in list(o.items())[:40]}
    if isinstance(o, (list, tuple)):
        return [describe(v, depth + 1) for v in list(o)[:12]] + (["..."] if len(o) > 12 else [])
    names = [n for n in dir(o) if not n.startswith("_") and not callable(getattr(o, n, None))][:40]
    if not names:
        return repr(o)[:120]
    return {n: describe(getattr(o, n, None), depth + 1) for n in names}


def decode_cloud(pc) -> Optional[np.ndarray]:
    """GDK point cloud -> (N, 3) float32 points in the sensor frame, or None (no sweep / another layout)."""
    if pc is None or getattr(pc, "point_step", None) != LIDAR_STEP:
        return None
    a = np.frombuffer(bytes(pc.data), np.uint8) if not isinstance(pc.data, np.ndarray) else pc.data.view(np.uint8)
    n = len(a) // LIDAR_STEP
    xyz = np.ascontiguousarray(a[:n * LIDAR_STEP].reshape(n, LIDAR_STEP)[:, :12]).view("<f4").reshape(n, 3)
    return xyz[np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0.05)]


class VendorNav:
    """The GDK handles navigation needs. `g`: the agibot_gdk module (types: NaviReq, Twist, LidarType); the rest are
    its objects (g.Robot(), g.TF(), g.Pnc(), g.Slam(), g.Map(), g.Lidar()). The fake vendor builds the same."""

    def __init__(self, g, robot, tf, pnc, slam, map_, lidar=None):
        self.g, self.robot, self.tf, self.pnc, self.slam, self.map, self.lidar = g, robot, tf, pnc, slam, map_, lidar

    @classmethod
    def from_gdk(cls, g, robot=None) -> "VendorNav":
        lidar = g.Lidar() if hasattr(g, "Lidar") else None
        return cls(g, robot if robot is not None else g.Robot(), g.TF(), g.Pnc(), g.Slam(), g.Map(), lidar)

    # --- where am I (map frame) ----------------------------------------------------------------------------------
    def pose_raw(self):
        return self.slam.get_curr_pose()

    def pose(self) -> Optional[Pose]:
        """The map pose, or None (raises like the GDK when SLAM has no odometry: "Slam odom is null")."""
        return pose_of(self.pose_raw())

    def pose_stamped(self) -> Tuple[Optional[Pose], Optional[float]]:
        """(map pose, its own stamp in s or None): one get_curr_pose."""
        raw = self.pose_raw()
        return pose_of(raw), stamp_of(raw)

    def odom_info_raw(self):
        return self.slam.get_odom_info()

    def loc(self) -> Tuple[Optional[int], Optional[float]]:
        return loc_of(self.odom_info_raw())

    def slam_state(self) -> int:
        return int(self.slam.get_slam_state())

    # --- the map ---------------------------------------------------------------------------------------------------
    def map_id(self) -> str:
        return str(_get(self.map.get_curr_map(), "id"))

    def grid(self, map_id: Optional[str] = None) -> Dict[str, Any]:
        """The current map's grid: origin (m, map frame), resolution, size in cells (None where not readable)."""
        mid = map_id if map_id is not None else self.map_id()
        try:
            key = int(mid)
        except (TypeError, ValueError):
            key = mid
        gm = _get(self.map.get_map(key), "grid_map")
        org = _get(_get(gm, "origin"), "position")
        w, h = _get(gm, "width"), _get(gm, "height")
        info = _get(gm, "info")  # (a nav_msgs-like OccupancyGrid keeps them in .info: GUESS)
        return {"map_id": str(mid), "origin": [float(_get(org, "x", default=0.0)), float(_get(org, "y", default=0.0))],
                "resolution": float(_get(gm, "resolution", default=_get(info, "resolution", default=0.05))),
                "width": int(w if w is not None else _get(info, "width", default=0) or 0),
                "height": int(h if h is not None else _get(info, "height", default=0) or 0)}

    def all_maps(self) -> List[str]:
        got = self.map.get_all_map()
        return [str(_get(m, "id", default=m)) for m in (got or [])]

    # --- localise and map --------------------------------------------------------------------------------------------
    def relocalise(self, at: Pose, grid: Optional[Dict[str, Any]] = None) -> None:
        """Slam.global_local([origin x, origin y, resolution], [x, y, yaw]): raises on failure (docs §8)."""
        gr = grid or self.grid()
        self.slam.global_local([gr["origin"][0], gr["origin"][1], gr["resolution"]], [float(at[0]), float(at[1]), float(at[2])])

    def start_mapping(self) -> None:
        self.slam.start_mapping()

    def stop_mapping(self) -> None:
        self.slam.stop_mapping()

    def cancel_mapping(self) -> None:
        self.slam.cancel_mapping()

    # --- tasks -------------------------------------------------------------------------------------------------------
    def _req(self, pose: Pose):
        req = self.g.NaviReq()
        req.target.position.x, req.target.position.y, req.target.position.z = float(pose[0]), float(pose[1]), 0.0
        req.target.orientation.x = req.target.orientation.y = 0.0
        req.target.orientation.z, req.target.orientation.w = math.sin(pose[2] / 2), math.cos(pose[2] / 2)
        return req

    def normal_navi(self, pose: Pose) -> None:
        """Start a navigation task to a map pose (the vendor plans, avoids, and drives at its yaml's speed)."""
        self.pnc.normal_navi(self._req(pose))

    def task_state(self):
        return self.pnc.get_task_state()

    def pause(self, tid: int) -> None:
        self.pnc.pause_task(tid)

    def resume(self, tid: int) -> None:
        self.pnc.resume_task(tid)

    def cancel(self, tid: int) -> None:
        self.pnc.cancel_task(tid)

    # --- velocity mode -------------------------------------------------------------------------------------------------
    def chassis_control(self, mode: int = SMART_MODE) -> None:
        self.pnc.request_chassis_control(int(mode))

    def twist(self, vx: float, vy: float, wz: float) -> None:
        """One velocity command (base frame). The vendor drops it if not renewed within 200 ms."""
        t = self.g.Twist()
        t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(wz)
        self.pnc.move_chassis(t)

    # --- sensors ---------------------------------------------------------------------------------------------------
    def lidar_points(self, name: str) -> Optional[Tuple[float, np.ndarray]]:
        """(stamp s, (N, 3) sensor-frame points) of the newest sweep of `name` (lidar_front / lidar_rear), or None."""
        if self.lidar is None:
            return None
        try:
            pc = self.lidar.get_latest_pointcloud(getattr(self.g.LidarType, LIDAR_NAMES[name]), LIDAR_TIMEOUT_MS)
        except RuntimeError:
            return None
        pts = decode_cloud(pc)
        return None if pts is None else (float(getattr(pc, "timestamp_ns", 0) or 0) * 1e-9, pts)


def raw_status(v: VendorNav) -> Dict[str, Any]:
    """Every read-only getter once, each as plain data or its error (the runbook's `status` dump)."""
    out: Dict[str, Any] = {}
    for k, f in (("slam_state", v.slam.get_slam_state), ("curr_pose", v.slam.get_curr_pose),
                 ("odom_info", v.slam.get_odom_info), ("curr_map", v.map.get_curr_map), ("task", v.pnc.get_task_state)):
        try:
            out[k] = describe(f())
        except Exception as e:  # noqa: BLE001 -- a getter that raises is a finding, not a crash
            out[k] = {"error": repr(e)[:200]}
    return out


def cloud_bytes(points: Sequence[Sequence[float]]) -> bytes:
    """(N, 3) points -> the GDK's 22-byte layout (the fake vendor's sweeps, tests)."""
    p = np.asarray(points, np.float32).reshape(-1, 3)
    rec = np.zeros(len(p), dtype=np.dtype([("xyz", "<f4", 3), ("refl", "u1"), ("tag", "u1"), ("t", "<u8")]))
    rec["xyz"] = p
    return rec.tobytes()
