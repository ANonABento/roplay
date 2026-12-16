"""Ping pong on the robot: the rally assembled from the real robot's parts (robot day; runs ON the Thor).

Same Rally / gate / planner as the twin, with the robot's own senses in place of the twin's:

- ball: `StereoTracker` fed by `GdkStereoSource` (head stereo pair, a thread);
- table: `calibrate_table` (head depth, a few frames, `table_from_depth`);
- people: `PersonWatch` fed by `SenseLoop` (head depth + both LiDARs, a thread; fails closed); it also
  feeds the two-cap speed governor (`speed_watch`, roplay.robot.speed_cap) build_rally puts on the arm;
- arm: `RealG2` (motion gate, 0.3 rad/s Servo, safety checks, watchdog) -- built by the caller.

Sensor reading is read-only (`GdkSensors`: GDK Camera / Lidar / joint states, the calls the console's
feed uses). `TwinSensors` is the same interface on the twin (rendered head depth and LiDAR), so the
robot-day scripts rehearse on the Mac (scripts/play_rally_robot.py --twin).
"""

from __future__ import annotations

import threading
import time
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch, TableFit, _robot, head_depth_points, table_from_depth

LIDARS = ("lidar_front", "lidar_rear")
LIDAR_STEP = 22  # bytes per GDK LiDAR point: x y z f32, reflectivity u8, tag u8, timestamp u64


class StampClock:
    """Sensor stamps (ns) -> the robot clock (`now()`, seconds). Wall-clock stamps (within 5 s of
    time.time()) are shifted by (robot clock - wall clock); others by the smallest (read - stamp) seen."""

    def __init__(self, now: Callable[[], float]):
        self.now = now
        self.min_lag: Optional[float] = None
        self.domain = "unknown"

    def __call__(self, stamp_ns: int) -> float:
        s = stamp_ns * 1e-9
        t_robot, t_wall = self.now(), time.time()
        if abs(s - t_wall) < 5.0:
            self.domain = "wall"
            return s + (t_robot - t_wall)
        self.domain = "other"
        lag = t_robot - s
        self.min_lag = lag if self.min_lag is None else min(self.min_lag, lag)
        return s + self.min_lag


def head_pose_table(joints: Dict[str, float], table: TableFrame) -> np.ndarray:
    """head_link3 in the table frame (4x4), from the robot model's FK at these joints."""
    from roplay.rally.head_depth import GEO_LOCK

    with GEO_LOCK:
        T_b = _robot().geo.link_pose("head_link3", joints)
    T_tb = np.eye(4)
    T_tb[:3, :3], T_tb[:3, 3] = table.R, table.t
    return T_tb @ T_b


class HeadPoseRecord:
    """12-13, a moving head: the head joints recorded with their robot-clock times (`note`, every control tick), and
    the head's table-frame pose at any camera stamp, interpolated (`__call__`: StereoTracker(head_at=...)). Outside
    the record the nearest end is held. `keep_s`: how much history is kept (far past any camera latency)."""

    HEAD = ("idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3")

    def __init__(self, joints: Callable[[], Dict[str, float]], now: Callable[[], float], table: TableFrame,
                 keep_s: float = 2.0):
        self.joints, self.now, self.table, self.keep_s = joints, now, table, float(keep_s)
        self.t: List[float] = []
        self.q: List[Dict[str, float]] = []

    def note(self) -> None:
        t, q = float(self.now()), self.joints()
        if self.t and t <= self.t[-1]:
            return
        self.t.append(t)
        self.q.append(q)
        while self.t and self.t[0] < t - self.keep_s:
            self.t.pop(0)
            self.q.pop(0)

    def joints_at(self, stamp: float) -> Dict[str, float]:
        if not self.t:
            return self.joints()
        i = int(np.searchsorted(self.t, stamp))
        if i <= 0:
            return dict(self.q[0])
        if i >= len(self.t):
            return dict(self.q[-1])
        a = (stamp - self.t[i - 1]) / max(self.t[i] - self.t[i - 1], 1e-9)
        q0, q1 = self.q[i - 1], self.q[i]
        return {**q1, **{j: q0[j] + a * (q1[j] - q0[j]) for j in self.HEAD if j in q0 and j in q1}}

    def __call__(self, stamp: float) -> np.ndarray:
        return head_pose_table(self.joints_at(stamp), self.table)


# --- sensors ---------------------------------------------------------------------------------------
class GdkSensors:
    """Read-only robot senses: joints, head depth (mm), head colour (JPEG), LiDAR (base_link points)."""

    def __init__(self, g, gdk_robot, now: Callable[[], float], lidar: bool = True):
        self.g, self.robot = g, gdk_robot
        self.D, self.C = g.CameraType.kHeadDepth, g.CameraType.kHeadColor
        self.cam = g.Camera([self.D, self.C])
        self.lid = g.Lidar() if lidar else None
        self.ltypes = {"lidar_front": g.LidarType.kLidarFront, "lidar_rear": g.LidarType.kLidarBack}
        self.clock = StampClock(now)

    def joints(self) -> Dict[str, float]:
        return {s["name"]: float(s["position"]) for s in self.robot.get_joint_states()["states"]}

    def head_depth(self) -> Optional[Tuple[float, np.ndarray]]:
        try:
            im = self.cam.get_latest_image(self.D, 0.0)
        except RuntimeError:
            return None
        if im is None:
            return None
        d = np.asarray(im.data, np.uint8).view("<u2").reshape(im.height, im.width).copy()
        return self.clock(im.timestamp_ns), d

    def head_color_jpeg(self) -> Optional[Tuple[float, bytes]]:
        try:
            im = self.cam.get_latest_image(self.C, 0.0)
        except RuntimeError:
            return None
        return (self.clock(im.timestamp_ns), bytes(im.data)) if im is not None else None

    def lidar(self, name: str) -> Optional[Tuple[float, np.ndarray]]:
        from roplay.perception.lidar import mount_transform

        if self.lid is None:
            return None
        try:
            pc = self.lid.get_latest_pointcloud(self.ltypes[name], 0.0)
        except RuntimeError:
            return None
        if pc is None or pc.point_step != LIDAR_STEP:
            return None
        a = np.asarray(pc.data, np.uint8)
        n = len(a) // LIDAR_STEP
        xyz = np.ascontiguousarray(a[:n * LIDAR_STEP].reshape(n, LIDAR_STEP)[:, :12]).view("<f4").reshape(n, 3)
        xyz = xyz[np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 0.05)].astype(float)
        T = mount_transform(_robot().P, name)
        return self.clock(pc.timestamp_ns), xyz @ T[:3, :3].T + T[:3, 3]


class TwinSensors:
    """The same interface on the twin: head depth and LiDAR rendered from the ping-pong scene at the
    twin's true table (`truth`), the robot's joints from the twin. For rehearsing the robot-day scripts."""

    def __init__(self, twin, seed: int = 0):
        from roplay.rally.stereo_sim import HeadDepthRenderer

        self.twin = twin
        names = list(twin.robot.profile.joints)
        self._names = names
        self.r = HeadDepthRenderer(twin.table, self.joints(), seed=seed)
        self.person_xy: Optional[Tuple[float, float]] = None  # a test puts the stand-in somewhere

    def joints(self) -> Dict[str, float]:
        return dict(zip(self._names, self.twin.robot.joint_positions(self._names)))

    def _paddle(self):
        return getattr(self.twin, "blade", None), getattr(self.twin, "blade_R", None)

    def head_depth(self):
        p, R = self._paddle()
        self.r.set_view(self.twin.table, self.joints())  # 12-13: the head may have moved (the setup's looks)
        return self.twin.robot.now(), self.r.render(self.person_xy, ball=self.twin.scene.ball_pos(), paddle=p, paddle_R=R)

    def lidar(self, name: str):
        return self.twin.robot.now(), self.r.lidar(self.twin.table, name, self.person_xy)


# --- table ------------------------------------------------------------------------------------------
def calibrate_table(sensors, frames: int = 5, wait: Callable[[float], None] = time.sleep) -> Tuple[Optional[TableFit], List]:
    """The table from `frames` head depth looks (median depth, full resolution); also each look's own
    fit, for repeatability. Returns (fit of the median, [per-frame fits])."""
    deps, singles = [], []
    joints = sensors.joints()
    for _ in range(frames * 4):
        r = sensors.head_depth()
        if r is not None and (not deps or not np.array_equal(r[1], deps[-1])):
            deps.append(r[1])
            singles.append(table_from_depth(*head_depth_points(r[1], joints, stride=1, border=True)))
        if len(deps) >= frames:
            break
        wait(0.07)
    if not deps:
        return None, []
    st = np.stack(deps).astype(float)
    st[st == 0] = np.nan
    with warnings.catch_warnings():  # pixels with no reading in any look: 0, as the camera gives them
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nan_to_num(np.nanmedian(st, 0), nan=0).astype(np.uint16)
    return table_from_depth(*head_depth_points(med, joints, stride=1, border=True)), singles


# --- people ------------------------------------------------------------------------------------------
def paddle_geometry(joints: Dict[str, float], table: TableFrame):
    """(cfg, PaddleKin, SafetyGate) at the robot's pose now (torso, head, other arm frozen): what
    play_rally_robot.geometry builds, for processes that build their own (roplay.rally.sense_procs)."""
    from roplay.embodiment.profile import load_profile
    from roplay.rally.config import load_rally
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.safety_gate import SafetyGate

    cfg, prof = load_rally(), load_profile("agibot_g2_omnipicker")
    body = prof.groups["body"] + prof.groups["head"]
    other = [n for a, s in prof.arms.items() if a != cfg.arm for n in s.joints]
    kin = PaddleKin(prof, cfg, {n: joints[n] for n in body + other if n in joints})
    return cfg, kin, SafetyGate(cfg, kin, table)


def blade_from(kin, table: TableFrame, joints_fn: Callable[[], Dict[str, float]]):
    """() -> (blade centre, blade rotation) in the table frame from the joints now, or (None, None)."""
    def f():
        j = joints_fn()
        try:
            p, R = kin.fk({n: j[n] for n in kin.joints})
        except KeyError:
            return None, None
        return table.to_table(p), table.rot_to_table(R)
    return f


class SenseLoop:
    """A thread feeding PersonWatch: head depth (as fast as it comes, ~15 Hz on the Mac) and each
    LiDAR sweep. `paddle()` -> (blade centre, blade rotation) in the table frame, or (None, None)."""

    def __init__(self, sensors, watch: PersonWatch, paddle: Callable[[], Tuple], lidars=LIDARS):
        self.sensors, self.watch, self.paddle, self.lidars = sensors, watch, paddle, lidars
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None
        self.errors: List[str] = []
        self.nearest: List[Tuple[float, float]] = []  # (stamp, nearest person point to the shoulder)
        self._last: Dict[str, float] = {}

    def step(self) -> None:
        joints = self.sensors.joints()
        p, R = self.paddle()
        r = self.sensors.head_depth()
        if r is not None and r[0] != self._last.get("head_depth"):
            self._last["head_depth"] = r[0]
            pts = self.watch.update(r[0], r[1], joints, p, R)
            self._note(r[0], pts)
        for name in self.lidars:
            r = self.sensors.lidar(name)
            if r is not None and r[0] != self._last.get(name):
                self._last[name] = r[0]
                pts = self.watch.update_points(name, r[0], r[1], joints, p, R)
                self._note(r[0], pts)

    def _note(self, stamp, pts):
        if pts:
            d = min(float(np.linalg.norm(q.pos_table_m - self.watch.shoulder)) for q in pts)
            self.nearest.append((stamp, d))

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 -- keep watching; a silent source fails closed anyway
                self.errors.append(f"{type(e).__name__}: {e}")
                time.sleep(0.05)

    def start(self) -> None:
        self._t = threading.Thread(target=self._run, name="sense", daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t:
            self._t.join(1.0)


# --- the rally -----------------------------------------------------------------------------------------
def build_rally(robot, table: TableFrame, tracker, persons, on_tick=None, vel_override=None,
                profile_name: str = "agibot_g2_omnipicker"):
    """Rally on `robot` (RealG2 on the Thor; SimRobot in a rehearsal) at the robot's own speed cap:
    torso, head and the other arm frozen where they are now."""
    from roplay.rally.config import load_rally
    from roplay.rally.paddle import PaddleKin
    from roplay.rally.routine import Rally
    from roplay.rally.safety_gate import SafetyGate

    prof = robot.profile
    cfg = load_rally(profile_name)
    body = prof.groups["body"] + prof.groups["head"]
    other = [j for a, s in prof.arms.items() if a != cfg.arm for j in s.joints]
    frozen = dict(zip(body + other, robot.joint_positions(body + other)))
    kin = PaddleKin(prof, cfg, frozen)
    gate = SafetyGate(cfg, kin, table)
    rally = Rally(robot, kin, gate, cfg, tracker, table, persons=persons, on_tick=on_tick, vel_override=vel_override)
    # the two-cap speed: NEAR (the profile cap, with its link-point limit) unless the person watch sees nobody
    # inside the clear radius. Ping pong's CLEAR stays the NEAR cap (side-track rule: the robot's cap stays 0.3 until
    # the user says otherwise), whatever the demo's speed classes allow: so this changes nothing
    from roplay.robot.speed_cap import SpeedGovernor

    robot.speed_cap = SpeedGovernor.from_profile(prof, speed_watch(rally), clear=prof.control.max_joint_vel_rad_s)
    return rally


def speed_watch(rally):
    """The governor's watch from the rally's person watch (`rally.persons`, read each tick: the scripts set it
    after build_rally). It sees all round out to WATCH_RADIUS only with both LiDARs among its sources (the head
    camera alone looks forward); without them, or without a watch, it covers nothing: NEAR."""
    from roplay.rally.head_depth import WATCH_RADIUS

    def read(now: float):
        p = rally.persons
        if p is None:
            return None
        covers = WATCH_RADIUS if set(LIDARS) <= set(getattr(p, "latest", {}) or {}) else 0.0
        return rally.gate.speed_watch(p, covers)(now)

    return read
