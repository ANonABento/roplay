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
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from roplay.rally.geometry import TableFrame
from roplay.rally.head_depth import PersonWatch, TableFit, _robot, head_depth_points, table_from_depth

LIDARS = ("lidar_front", "lidar_rear")
LIDAR_STEP = 22  # bytes per GDK LiDAR point: x y z f32, reflectivity u8, tag u8, timestamp u64


OFFSET_RESYNC_S = 2e-3  # the wall offset is re-read only when it moved this much (a clock step), see StampClock


class StampClock:
    """Sensor stamps (ns) -> the robot clock (`now()`, seconds). Wall-clock stamps (within 5 s of
    time.time()) are shifted by (robot clock - wall clock); others by the smallest (read - stamp) seen.

    The wall offset is held (re-read only if it moved > OFFSET_RESYNC_S: a clock step): read afresh on every call it
    differs by the microseconds between the two clock reads, so the same frame got a new stamp each time the getter
    returned it again and SenseLoop processed every LiDAR scan ~5 times (12-15 recording: 5.1 reads per scan)."""

    def __init__(self, now: Callable[[], float]):
        self.now = now
        self.min_lag: Optional[float] = None
        self.offset: Optional[float] = None
        self.domain = "unknown"

    def __call__(self, stamp_ns: int) -> float:
        s = stamp_ns * 1e-9
        t_robot, t_wall = self.now(), time.time()
        if abs(s - t_wall) < 5.0:
            self.domain = "wall"
            off = t_robot - t_wall
            if self.offset is None or abs(off - self.offset) > OFFSET_RESYNC_S:
                self.offset = off
            return s + self.offset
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

    def __init__(self, g, gdk_robot, now: Callable[[], float], lidar: bool = True, camera: bool = True,
                 grippers: bool = False):
        """camera / lidar: open the head camera / the LiDARs (a watch process opens only its own source's);
        grippers: joints() also carries each parallel gripper's driver joint, read from the GDK's end state (the self
        filter then places the fingers where they are instead of sweeping them; `gripper_joints`)."""
        self.g, self.robot = g, gdk_robot
        self.D, self.C = g.CameraType.kHeadDepth, g.CameraType.kHeadColor
        self.cam = g.Camera([self.D, self.C]) if camera else None
        self.lid = g.Lidar() if lidar else None
        self.ltypes = {"lidar_front": g.LidarType.kLidarFront, "lidar_rear": g.LidarType.kLidarBack}
        self.clock = StampClock(now)
        self.grippers = gripper_joints(_robot().P) if grippers else {}

    def joints(self) -> Dict[str, float]:
        js = {s["name"]: float(s["position"]) for s in self.robot.get_joint_states()["states"]}
        if self.grippers:
            js.update(read_grippers(self.robot, self.grippers))
        return js

    def head_depth(self) -> Optional[Tuple[float, np.ndarray]]:
        if self.cam is None:
            return None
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


def gripper_joints(profile) -> Dict[str, str]:
    """{GDK end-state key: the model's driver joint} for each parallel gripper (real_g2.end_effector_state's mapping:
    the tool's side names the end state; its reading is in driver joint units, linkage included -- sim.mirror)."""
    from roplay.embodiment.profile import ParallelGripperSpec

    return {f"{n.split('_')[0]}_end_state": e.joint for n, e in profile.end_effectors.items()
            if isinstance(e, ParallelGripperSpec)}


def read_grippers(gdk_robot, keys: Dict[str, str]) -> Dict[str, float]:
    """The grippers' driver joint readings; a gripper whose reading fails, carries an error or names another joint is
    left out (the self filter then sweeps its range: the old, slower, still-correct way)."""
    out: Dict[str, float] = {}
    try:
        st = gdk_robot.get_end_state()
    except Exception:  # noqa: BLE001 -- no reading: the sweep
        return out
    for key, joint in keys.items():
        try:
            e = st[key]
            names = list(e.get("names") or [])
            if names and names[0] != joint:
                continue
            s0 = e["end_states"][0]
            if s0.get("err_code"):
                continue
            out[joint] = float(s0["position"])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return out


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
        # 12-17 (pp9): {joint: rad} the head depth is rendered this far off the joints read (a head kinematic / mount
        # error the model doesn't know): fits from different head poses then disagree, as on robot 1
        self.head_bias: Dict[str, float] = {}

    def joints(self) -> Dict[str, float]:
        return dict(zip(self._names, self.twin.robot.joint_positions(self._names)))

    def _paddle(self):
        return getattr(self.twin, "blade", None), getattr(self.twin, "blade_R", None)

    def head_depth(self):
        p, R = self._paddle()
        j = self.joints()
        j = {k: v + self.head_bias.get(k, 0.0) for k, v in j.items()}
        self.r.set_view(self.twin.table, j)  # 12-13: the head may have moved (the setup's looks)
        return self.twin.robot.now(), self.r.render(self.person_xy, ball=self.twin.scene.ball_pos(), paddle=p, paddle_R=R)

    def lidar(self, name: str):
        return self.twin.robot.now(), self.r.lidar(self.twin.table, name, self.person_xy)


# --- table ------------------------------------------------------------------------------------------
TABLE_LOOKS = 9  # head depth looks per table calibration (12-16: fused, 0.65 cm / 0.60 deg repeat on real looks;
# ~0.1 s of frames at the head depth's rate, plus one fit per look)


def calibrate_table(sensors, frames: int = TABLE_LOOKS, wait: Callable[[float], None] = time.sleep
                    ) -> Tuple[Optional[TableFit], List]:
    """The table from `frames` head depth looks: each look's own fit, fused (head_depth.fuse_fits: the per-corner
    median as a rigid table; 12-16, replaces the fit of the per-pixel median depth, which repeated 3x worse on the
    12-15 real looks). Returns (fused fit, [per-look fits, None where a look didn't fit])."""
    from roplay.rally.head_depth import fuse_fits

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
    return fuse_fits(singles), singles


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


def paddle_at(kin, table: TableFrame):
    """joints -> (blade centre, blade rotation) in the table frame, or (None, None) without the arm's joints."""
    def f(j: Dict[str, float]):
        try:
            p, R = kin.fk({n: j[n] for n in kin.joints})
        except KeyError:
            return None, None
        return table.to_table(p), table.rot_to_table(R)
    return f


def blade_from(kin, table: TableFrame, joints_fn: Callable[[], Dict[str, float]]):
    """() -> (blade centre, blade rotation) in the table frame from the joints now, or (None, None)."""
    at = paddle_at(kin, table)
    return lambda: at(joints_fn())


SENSE_IDLE_S = 0.01  # SenseLoop's sleep when a pass found no new frame (watch_timing.POLL_S)
CAPTURE_S = 5.0  # the empty-scene capture: 150 head depth frames, 50 scans per LiDAR (16 windows of 3)
JOINT_KEEP_S = 1.0  # joint record history: past the LiDAR's worst stamp -> processing age (~0.35 s)


class JointRecord:
    """Joint readings with their robot-clock times, so a frame is placed with the joints at its capture (the
    self-filter and the paddle boxes; watch_timing rule 3) rather than the joints when it was processed."""

    def __init__(self, keep_s: float = JOINT_KEEP_S):
        self.keep_s = keep_s
        self.t: List[float] = []
        self.q: List[Dict[str, float]] = []

    def note(self, t: float, q: Dict[str, float]) -> None:
        if self.t and t <= self.t[-1]:
            return
        self.t.append(float(t))
        self.q.append(q)
        while self.t and self.t[0] < t - self.keep_s:
            self.t.pop(0)
            self.q.pop(0)

    def at(self, t: float) -> Optional[Dict[str, float]]:
        """The reading nearest t (None: no record)."""
        if not self.t:
            return None
        i = int(np.searchsorted(self.t, t))
        if i <= 0:
            return self.q[0]
        if i >= len(self.t):
            return self.q[-1]
        return self.q[i] if self.t[i] - t < t - self.t[i - 1] else self.q[i - 1]

    def window(self, t0: float, t1: float) -> List[Dict[str, float]]:
        """Every reading in [t0, t1], plus the nearest at each end (a LiDAR scan's span)."""
        if not self.t:
            return []
        i0, i1 = int(np.searchsorted(self.t, t0)), int(np.searchsorted(self.t, t1, side="right"))
        out = [self.at(t0)] + self.q[i0:i1] + [self.at(t1)]
        uniq, seen = [], set()
        for q in out:
            if id(q) not in seen:
                seen.add(id(q))
                uniq.append(q)
        return uniq

    def gap_s(self) -> float:
        """The record's worst spacing (s): how far a frame's joints can be from its capture."""
        return float(np.max(np.diff(self.t))) if len(self.t) > 1 else float("inf")


class SenseLoop:
    """A thread feeding PersonWatch: head depth (as fast as it comes) and each LiDAR sweep, each frame once (the
    getters repeat a frame until the next lands; stamps within DUP_STAMP_S are the same frame).
    `paddle()` -> (blade centre, blade rotation) in the table frame, or (None, None); `paddle_at(joints)`: the same at
    given joints (used with the frame's own joints when there is a joint record). `now`: the robot clock (default:
    the sensors' StampClock's) -- with it the joints are recorded with their times and each frame is placed with the
    joints at its capture; `age` collects each frame's stamp -> processed age per source (the watch_age line)."""

    def __init__(self, sensors, watch: PersonWatch, paddle: Callable[[], Tuple], lidars=LIDARS,
                 paddle_at: Optional[Callable[[Dict[str, float]], Tuple]] = None,
                 now: Optional[Callable[[], float]] = None, head: bool = True):
        from roplay.rally.watch_timing import SOURCE_TIMING

        self.sensors, self.watch, self.paddle, self.lidars = sensors, watch, paddle, lidars
        self.head = head  # read head depth (a LiDAR-only watch process doesn't)
        self.paddle_at = paddle_at
        clock = getattr(sensors, "clock", None)
        self.now = now if now is not None else getattr(clock, "now", None)
        self.record = JointRecord()
        self.span = {k: v.span_s for k, v in SOURCE_TIMING.items()}
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None
        self.errors: List[str] = []
        self.nearest: List[Tuple[float, float]] = []  # (stamp, nearest person point to the shoulder)
        self.age: Dict[str, List[float]] = {}
        self._last: Dict[str, float] = {}

    def _new(self, name: str, stamp: float) -> bool:
        from roplay.rally.watch_timing import DUP_STAMP_S

        last = self._last.get(name)
        if last is not None and abs(stamp - last) < DUP_STAMP_S:
            return False
        self._last[name] = stamp
        return True

    def _place(self, name: str, stamp: float, joints: Dict[str, float]):
        """(joints at the capture, joints across its span or None, blade, blade R)."""
        q, win = joints, None
        if self.now is not None:
            q = self.record.at(stamp) or joints
            sp = self.span.get(name, 0.0)
            if sp > 0:
                win = self.record.window(stamp, stamp + sp) or None
        if self.paddle_at is not None:  # at the capture's joints (a scan: at its stamp; the paddle box has a 4 cm pad)
            p, R = self.paddle_at(q)
        else:
            p, R = self.paddle()
        return q, win, p, R

    def step(self) -> bool:
        """One pass over the sources; True if any frame was new."""
        joints = self.sensors.joints()
        t_now = self.now() if self.now is not None else None
        if t_now is not None:
            self.record.note(t_now, joints)
        got = False
        r = self.sensors.head_depth() if self.head else None
        if r is not None and self._new("head_depth", r[0]):
            q, _, p, R = self._place("head_depth", r[0], joints)
            pts = self.watch.update(r[0], r[1], q, p, R)
            self._done("head_depth", r[0], pts)
            got = True
        for name in self.lidars:
            r = self.sensors.lidar(name)
            if r is not None and self._new(name, r[0]):
                q, win, p, R = self._place(name, r[0], joints)
                pts = self.watch.update_points(name, r[0], r[1], q, p, R, joints_window=win)
                self._done(name, r[0], pts)
                got = True
        return got

    def _done(self, name, stamp, pts):
        if self.now is not None:
            self.age.setdefault(name, []).append(self.now() - stamp)
        if pts:
            d = min(float(np.linalg.norm(q.pos_table_m - self.watch.shoulder)) for q in pts)
            self.nearest.append((stamp, d))

    def _note(self, stamp, pts):  # kept for callers of the old name
        self._done("?", stamp, pts)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                if not self.step():
                    time.sleep(SENSE_IDLE_S)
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


def capture_frames(sensors, secs: float, now: Callable[[], float], wait: Callable[[float], None],
                   lidars=LIDARS, min_frames: Optional[Dict[str, int]] = None, head: bool = True) -> list:
    """Unique frames (watch_replay.Frame) of the head depth and the LiDARs for secs of robot clock (and at least
    min_frames per source, up to 3 x secs), each with the joints read when it arrived."""
    from roplay.rally.watch_replay import Frame
    from roplay.rally.watch_timing import DUP_STAMP_S

    frames: list = []
    last: Dict[str, float] = {}
    n: Dict[str, int] = {}
    t0, w0 = now(), time.monotonic()
    need = min_frames or {}
    limit = 3 * max(secs, 1.0)  # also on the wall clock: a stand-in robot clock may not run while we wait
    while True:
        el = max(now() - t0, time.monotonic() - w0)
        if el >= secs and all(n.get(k, 0) >= v for k, v in need.items()):
            break
        if el >= limit:
            break
        joints = sensors.joints()
        reads = ([("head_depth", sensors.head_depth())] if head else []) + [(k, sensors.lidar(k)) for k in lidars]
        for name, r in reads:
            if r is None or (name in last and abs(r[0] - last[name]) < DUP_STAMP_S):
                continue
            last[name] = r[0]
            n[name] = n.get(name, 0) + 1
            frames.append(Frame(name, float(r[0]), float(now()), r[1], dict(joints)))
        wait(SENSE_IDLE_S)
    return frames


def capture_scene_mask(sensors, watch: PersonWatch, paddle_at, now: Callable[[], float],
                       wait: Callable[[float], None], secs: float = CAPTURE_S):
    """The empty-scene step of a stage (nobody near, the arm still): capture, learn, set watch.scene_mask.
    Returns (ok, why). Refused -> the watch keeps no mask (it then reads the scene's still clutter as people: no
    motion), and the caller's pass line fails."""
    from roplay.rally.scene_mask import MIN_FRAMES, learn_from_frames

    lidars = tuple(k for k in watch.latest if k != "head_depth")
    need = {k: v for k, v in MIN_FRAMES.items() if k in watch.latest}
    frames = capture_frames(sensors, secs, now, wait, lidars=lidars, min_frames=need, head="head_depth" in watch.latest)
    mask, why = learn_from_frames(watch, frames, paddle_at)
    watch.scene_mask = mask
    return mask is not None, why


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
    # 12-17 (pp9): the body the arm hangs from is part of the swing library's cache key (swing_lib._key reads
    # stance_tag): without it a library built in another torso posture (before `stance`, or another session's) was
    # loaded for this one whenever the table and the ready pose matched to the mm. 0.01 rad: the measured joints' noise
    rally.stance_tag = "body:" + ",".join(f"{j}={frozen[j]:.2f}" for j in prof.groups["body"] + other if j in frozen)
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
