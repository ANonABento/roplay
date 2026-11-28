"""SimRobot: the Robot interface on the MuJoCo digital twin.

Same calls and the same safety checks as FakeRobot, but with physics: joints lag their targets
like the real impedance controllers, the gripper stalls on whatever is between the fingers, and
the base drives around the furniture and stops a little off target (the scene's base-stop error).

Time only moves when the robot is doing something (servo ticks, blocking moves) or when the
caller lets it pass with advance(). Pass a mujoco.viewer handle to watch it live.

    from roplay.sim.robot import SimRobot
    r = SimRobot(seed=3, venue="demo_booth")
    r.go_to_station("fries")
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile, ParallelGripperSpec, load_profile
from roplay.robot.fake import LogEntry
from roplay.robot.interface import CameraFrame, EndEffectorState, LidarScan
from roplay.robot.safety import SafetyViolation, position_violations, step_violations
from roplay.sim.g2_model import GRIP_TORQUE_NM
from roplay.sim.scene import Scene, build
from roplay.sim.venue import ROBOT_RADIUS, Pose2D, Venue
from roplay.sim.view import READY, TRAVEL

# Base driving. The G2's real nav speeds aren't measured yet: slow, safe guesses.
BASE_SPEED = 0.3  # m/s
BASE_TURN = 0.6  # rad/s
BASE_SETTLE_S = 0.5  # let the base come to rest after the last command
# Docking: the last short roll-in to a table lines up on the table edge (LiDAR on the real robot),
# so it ends much closer than navigation does. Guesses until we measure the real thing.
DOCK_SIGMA = 0.01  # m
DOCK_YAW_SIGMA = 0.008  # rad (~0.5 deg)
PATH_RES = 0.05  # m, planning grid
ARM_VEL = 0.3  # rad/s for the tuck / untuck moves
ROBOT_BODIES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")


class SimRobot:
    def __init__(self, seed: int = 0, venue=None, start: Optional[str] = None,
                 profile: EmbodimentProfile | str = "agibot_g2_omnipicker",
                 viewer: Any = None, realtime: bool = False, sensor_noise: bool = True):
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.scene: Scene
        self.scene, self.m, self.d = build(seed, venue, start, self.profile)
        self.viewer, self.realtime = viewer, realtime
        self.rng = np.random.default_rng(seed + 10_000)  # robot errors, apart from the scene's draws
        self.log: List[LogEntry] = []
        self.faults: List[str] = []
        self._last_servo_t: Optional[float] = None
        self._substeps = max(1, round(1.0 / self.profile.control.joint_servo_rate_hz / self.m.opt.timestep))

        self._act = {self.m.actuator(i).name: i for i in range(self.m.nu)}
        self._target: Dict[str, float] = {n: float(self.d.ctrl[self._act[n]]) for n in self.profile.joints}
        bad = position_violations(self.profile, self._target)
        if bad:
            raise SafetyViolation(f"start pose unsafe: {bad}")
        self._robot_body = np.array([self.m.body(b).name.startswith(ROBOT_BODIES)
                                     for b in range(self.m.nbody)])
        self.ee_cmd: Dict[str, float] = {
            n: float(self.d.ctrl[self._act[s.joint]]) for n, s in self.profile.end_effectors.items()
        }
        self.sensor_noise = sensor_noise
        self._cameras = None
        self._frames: Dict[str, CameraFrame] = {}
        self._lidars = None
        self._scans: Dict[str, LidarScan] = {}

    # --- helpers --------------------------------------------------------------
    @property
    def venue(self) -> Venue:
        return self.scene.venue

    def _record(self, kind: str, **data: Any) -> None:
        self.log.append(LogEntry(self.now(), kind, data))

    def entries(self, kind: str) -> List[LogEntry]:
        return [e for e in self.log if e.kind == kind]

    def _fail(self, msg: str) -> None:
        self.faults.append(msg)
        self._record("fault", msg=msg)
        raise SafetyViolation(msg)

    def _check_alive(self) -> None:
        if self.faults:
            raise SafetyViolation(f"robot faulted: {self.faults[0]}")

    def _q(self, name: str) -> float:
        return float(self.d.joint(name).qpos[0])

    def _step(self, n: int) -> None:
        t0 = time.perf_counter()
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        if self.viewer is not None:
            if self.realtime:
                time.sleep(max(0.0, n * self.m.opt.timestep - (time.perf_counter() - t0)))
            self.viewer.sync()

    def _tick(self) -> None:
        """One servo period of physics."""
        self._step(self._substeps)

    def _freeze_arms(self) -> None:
        """What the motor layer does on a watchdog trip: hold where the joints are now."""
        for n in self.profile.joints:
            self._target[n] = self._q(n)
            self.d.ctrl[self._act[n]] = self._target[n]

    def advance(self, dt: float) -> None:
        """Let time pass with every target held. A gap in a servo stream trips the watchdog."""
        steps = int(round(dt / self.m.opt.timestep))
        if self._last_servo_t is not None:
            limit = self._last_servo_t + self.profile.control.watchdog_gap_s
            ok = max(0, int((limit - self.now()) / self.m.opt.timestep + 1e-6))
            if steps > ok:
                self._step(ok)
                gap = self.now() + (steps - ok) * self.m.opt.timestep - self._last_servo_t
                self._last_servo_t = None
                self._freeze_arms()
                self._step(steps - ok)
                self._fail(f"servo gap {gap * 1e3:.1f} ms > watchdog "
                           f"{self.profile.control.watchdog_gap_s * 1e3:.0f} ms")
        self._step(steps)

    # --- Robot interface -------------------------------------------------------
    def now(self) -> float:
        return float(self.d.time)

    def health(self) -> List[str]:
        return list(self.faults)

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        return [float(self._target[n]) for n in names]

    def joint_positions(self, names: Sequence[str]) -> List[float]:
        return [self._q(n) for n in names]

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        self._check_alive()
        dt = 1.0 / self.profile.control.joint_servo_rate_hz
        target = dict(zip(names, positions, strict=True))
        bad = position_violations(self.profile, {**self._target, **target})
        bad += step_violations(self.profile, self._target, target, dt)
        if bad:
            self._last_servo_t = None
            self._freeze_arms()
            self._fail("servo: " + "; ".join(bad))
        for n, v in target.items():
            self._target[n] = v
            self.d.ctrl[self._act[n]] = v
        self._record("servo", q=target)
        self._tick()
        self._last_servo_t = self.now()

    def end_servo(self) -> None:
        self._last_servo_t = None
        self._record("end_servo")

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_joints while a servo stream is active")
        if not 0 < vel <= self.profile.control.max_joint_vel_rad_s + 1e-9:
            self._fail(f"move_joints vel {vel} outside (0, {self.profile.control.max_joint_vel_rad_s}]")
        target = dict(zip(names, positions, strict=True))
        bad = position_violations(self.profile, {**self._target, **target})
        if bad:
            self._fail("move_joints: " + "; ".join(bad))
        start = {n: self._target[n] for n in target}
        dist = max((abs(target[n] - start[n]) for n in target), default=0.0)
        ticks = max(1, math.ceil(dist / vel * self.profile.control.joint_servo_rate_hz))
        for k in range(1, ticks + 1):  # straight line in joint space, like the vendor's move
            a = k / ticks
            for n in target:
                self._target[n] = start[n] + a * (target[n] - start[n])
                self.d.ctrl[self._act[n]] = self._target[n]
            self._tick()
        self._record("move_joints", q=target, vel=vel)

    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        self._check_alive()
        spec = self.profile.end_effectors.get(name)
        if spec is None:
            self._fail(f"unknown end effector {name}")
        if isinstance(spec, ParallelGripperSpec):
            if len(command) != 1:
                self._fail(f"{name}: parallel gripper takes 1 value, got {len(command)}")
            lo, hi = sorted((spec.open_command, spec.closed_command))
            c = command[0]
            if math.isnan(c) or not (lo - 1e-9 <= c <= hi + 1e-9):
                self._fail(f"{name}: command {c} outside [{lo}, {hi}]")
            self.ee_cmd[name] = c
            self.d.ctrl[self._act[spec.joint]] = c  # the twin's driver joint takes the raw command
        self._record("end_effector", name=name, command=list(command))

    def end_effector_state(self, name: str) -> EndEffectorState:
        spec = self.profile.end_effectors[name]
        if isinstance(spec, ParallelGripperSpec):
            pos = self._q(spec.joint)
            torque = abs(float(self.d.actuator(spec.joint).force[0]))
            # effort in the robot's units: squeeze_effort = pushing as hard as it can
            return EndEffectorState([pos], [torque / GRIP_TORQUE_NM * (spec.squeeze_effort or 1.0)])
        raise NotImplementedError(type(spec))

    def base_pose(self) -> Tuple[float, float, float]:
        return (self._q("base_x"), self._q("base_y"), self._q("base_yaw"))

    def move_base_to(self, x: float, y: float, yaw: float) -> None:
        """Drive around the furniture to (x, y, yaw). Like real navigation it stops a little off:
        the scene's base_stop_sigma / base_yaw_sigma. Read base_pose() for where it really is."""
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_base_to while arms are streaming")
        path = plan_path(self.venue, self.base_pose()[:2], (x, y))
        if path is None:
            self._fail(f"move_base_to: no path to ({x:.2f}, {y:.2f})")
        err = self.scene.robot_errors
        gx, gy = x + self.rng.normal(0, err.base_stop_sigma), y + self.rng.normal(0, err.base_stop_sigma)
        gyaw = yaw + self.rng.normal(0, err.base_yaw_sigma)
        path[-1] = (gx, gy)
        self._drive(path, gyaw)
        self._record("move_base_to", x=x, y=y, yaw=yaw, stopped=self.base_pose())

    @property
    def cameras(self):
        """The sim cameras (made on first use: renderers need a GL context)."""
        if self._cameras is None:
            from roplay.sim.sensors import SimCameras

            self._cameras = SimCameras(self.m, self.d, self.profile,
                                       self.scene.noise if self.sensor_noise else None,
                                       np.random.default_rng(self.scene.seed + 20_000))
        return self._cameras

    def camera_frame(self, name: str) -> CameraFrame:
        """Latest frame: cameras run at their rate, so asking twice within a frame period returns
        the same frame; color and depth of the head camera share stamps."""
        spec = self.profile.cameras[name]
        stamp = math.floor(self.now() * spec.rate_hz + 1e-9) / spec.rate_hz
        f = self._frames.get(name)
        if f is None or f.stamp != stamp:
            img = self.cameras.render(name)
            f = CameraFrame(name, stamp, img, spec.intrinsics, spec.depth_scale_m,
                            joints={n: self._q(n) for n in self.profile.joints},
                            base_pose=self.base_pose())
            self._frames[name] = f
        return f

    @property
    def lidars(self):
        if self._lidars is None:
            from roplay.sim.sensors import SimLidars

            self._lidars = SimLidars(self.m, self.d, self.profile, np.random.default_rng(self.scene.seed + 30_000),
                                     noise=self.sensor_noise)
        return self._lidars

    def lidar_scan(self, name: str) -> LidarScan:
        """Latest sweep (one per 1/rate_hz)."""
        spec = self.profile.lidars[name]
        stamp = math.floor(self.now() * spec.rate_hz + 1e-9) / spec.rate_hz
        sc = self._scans.get(name)
        if sc is None or sc.stamp != stamp:
            sc = LidarScan(name, stamp, self.lidars.scan(name), self.base_pose())
            self._scans[name] = sc
        return sc

    def say(self, text: str) -> None:
        self._record("say", text=text)

    def set_led(self, rgb: Tuple[int, int, int], mode: str = "hold") -> None:
        if not all(0 <= c <= 255 for c in rgb):
            self._fail(f"led rgb {rgb} out of range")
        self._record("led", rgb=tuple(rgb), mode=mode)

    # --- extras (not in the Robot interface) -------------------------------------
    def go_to_station(self, name: str) -> None:
        """Back away from the table and tuck the arms (if they're out), drive to a spot just short
        of the station, unfold to the ready pose and dock. The arms only move where nothing is in
        front of them. Stations without a table (trash) are left with the arms tucked: the bin
        sits beside furniture and the skill that uses it moves the arm itself."""
        st = self.venue.stations[name]
        if not self.arms_tucked():
            x, y, yaw = self.base_pose()
            self._creep(-self.venue.room_behind(Pose2D(x=x, y=y, yaw=yaw)))
            self.move_joints(list(TRAVEL), list(TRAVEL.values()), ARM_VEL)
        if st.table is None:
            self.move_base_to(st.stand.x, st.stand.y, st.stand.yaw)
            return
        back = self.venue.room_behind(st.stand)
        c, s = math.cos(st.stand.yaw), math.sin(st.stand.yaw)
        self.move_base_to(st.stand.x - back * c, st.stand.y - back * s, st.stand.yaw)
        self.move_joints(list(READY), list(READY.values()), ARM_VEL)
        self._dock(st.stand)

    def shift_base(self, dx: float, dy: float, dyaw: float, max_shift: float = 0.3) -> None:
        """Small re-dock relative to where the base is now (base frame), arms left where they are:
        the stance chooser's last few cm. Docking accuracy, not navigation accuracy."""
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("shift_base while arms are streaming")
        if math.hypot(dx, dy) > max_shift or abs(dyaw) > 0.5:
            self._fail(f"base shift ({dx:.2f}, {dy:.2f}, {dyaw:.2f}) too big for a re-dock")
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        c, s = math.cos(yaw), math.sin(yaw)
        self._dock(Pose2D(x=x + c * dx - s * dy, y=y + s * dx + c * dy, yaw=yaw + dyaw))

    def arms_tucked(self, tol: float = 0.05) -> bool:
        return all(abs(self._target[n] - v) < tol for n, v in TRAVEL.items())

    def _dock(self, stand: Pose2D) -> None:
        """Short straight roll-in onto the stand spot, correcting the navigation error on the way."""
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        gx, gy = stand.x + self.rng.normal(0, DOCK_SIGMA), stand.y + self.rng.normal(0, DOCK_SIGMA)
        gyaw = yaw + _wrap(stand.yaw + self.rng.normal(0, DOCK_YAW_SIGMA) - yaw)
        self._drive([(x, y), (gx, gy)], gyaw, face=False)
        self._record("dock", stand=(stand.x, stand.y, stand.yaw), stopped=self.base_pose())

    def _creep(self, dist: float) -> None:
        """Roll straight along the current heading (negative = reverse), no turning."""
        if abs(dist) < 1e-3:
            return
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        self._drive([(x, y), (x + dist * math.cos(yaw), y + dist * math.sin(yaw))], yaw, face=False)

    def bumps(self) -> List[str]:
        """Robot parts touching anything that isn't the robot or the floor, as 'part|thing'."""
        out = []
        for c in self.d.contact[: self.d.ncon]:
            b1, b2 = self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]
            if self._robot_body[b1] == self._robot_body[b2]:
                continue
            if "floor" in (self.m.geom(c.geom1).name, self.m.geom(c.geom2).name):
                continue
            r, o = (b1, b2) if self._robot_body[b1] else (b2, b1)
            out.append(f"{self.m.body(r).name}|{self.m.body(o).name}")
        return sorted(set(out))

    def _drive(self, path: List[Tuple[float, float]], final_yaw: float, face: bool = True) -> None:
        """Turn toward each waypoint (face=True), drive to it, then turn to the final heading."""
        dt = 1.0 / self.profile.control.joint_servo_rate_hz
        ids = [self._act[n] for n in ("base_x", "base_y", "base_yaw")]
        cx, cy, cyaw = (float(self.d.ctrl[i]) for i in ids)
        hit: set = set()

        def run(x1, y1, yaw1):
            nonlocal cx, cy, cyaw
            dyaw = _wrap(yaw1 - cyaw)
            t = max(math.hypot(x1 - cx, y1 - cy) / BASE_SPEED, abs(dyaw) / BASE_TURN)
            n = max(1, math.ceil(t / dt))
            x0, y0, yaw0 = cx, cy, cyaw
            for k in range(1, n + 1):
                a = _smooth(k / n)
                self.d.ctrl[ids[0]] = x0 + a * (x1 - x0)
                self.d.ctrl[ids[1]] = y0 + a * (y1 - y0)
                self.d.ctrl[ids[2]] = yaw0 + a * dyaw
                self._tick()
                hit.update(self.bumps())
            cx, cy, cyaw = x1, y1, yaw0 + dyaw

        for px, py in path[1:]:
            if face and math.hypot(px - cx, py - cy) > 0.05:
                run(cx, cy, cyaw + _wrap(math.atan2(py - cy, px - cx) - cyaw))
            # facing: keep the heading on the leg; otherwise blend into the final heading as it goes
            run(px, py, cyaw if face else cyaw + _wrap(final_yaw - cyaw))
        run(cx, cy, cyaw + _wrap(final_yaw - cyaw))
        self._step(int(BASE_SETTLE_S / self.m.opt.timestep))
        if hit:
            self._record("bump", what=sorted(hit))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _smooth(a: float) -> float:
    """Ease in/out so the base doesn't jerk at the start and end of each leg."""
    return a * a * (3 - 2 * a)


# ----------------------------------------------------------------------------- planning --

def plan_path(venue: Venue, start: Tuple[float, float], goal: Tuple[float, float],
              radius: float = ROBOT_RADIUS) -> Optional[List[Tuple[float, float]]]:
    """Shortest route on the venue's free grid (8-connected A*), shortened to straight legs that
    keep the robot's footprint clear. Returns waypoints from start to goal, or None."""
    mask, xs, ys = venue.free_grid(radius, PATH_RES)

    def cell(p):
        return int(np.argmin(np.abs(xs - p[0]))), int(np.argmin(np.abs(ys - p[1])))

    def nearest_free(c):
        if mask[c]:
            return c
        ii, jj = np.nonzero(mask)
        if not len(ii):
            return None
        k = int(np.argmin((ii - c[0]) ** 2 + (jj - c[1]) ** 2))
        return int(ii[k]), int(jj[k])

    s, g = nearest_free(cell(start)), nearest_free(cell(goal))
    if s is None or g is None:
        return None
    came: Dict[Tuple[int, int], Tuple[int, int]] = {}
    cost = {s: 0.0}
    heap = [(0.0, s)]
    steps = [(di, dj, math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
    while heap:
        _, c = heapq.heappop(heap)
        if c == g:
            break
        for di, dj, w in steps:
            nb = (c[0] + di, c[1] + dj)
            if not (0 <= nb[0] < mask.shape[0] and 0 <= nb[1] < mask.shape[1]) or not mask[nb]:
                continue
            if di and dj and not (mask[c[0] + di, c[1]] and mask[c[0], c[1] + dj]):
                continue  # no corner cutting
            nc = cost[c] + w
            if nc < cost.get(nb, math.inf):
                cost[nb], came[nb] = nc, c
                heapq.heappush(heap, (nc + math.hypot(g[0] - nb[0], g[1] - nb[1]), nb))
    if g not in cost:
        return None
    cells = [g]
    while cells[-1] != s:
        cells.append(came[cells[-1]])
    pts = [tuple(start)] + [(float(xs[i]), float(ys[j])) for i, j in reversed(cells)] + [tuple(goal)]

    def clear(a, b):  # whole leg keeps the footprint clear (ends may sit right at the limit)
        n = max(2, int(math.dist(a, b) / (PATH_RES / 2)))
        t = np.linspace(0, 1, n)[1:-1]
        if not len(t):
            return True
        px, py = a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])
        return bool(np.all(venue.clearance(px, py) > radius - 1e-3))

    out = [pts[0]]
    i = 0
    while i < len(pts) - 1:  # greedy shortcut: furthest point still in a clear straight line
        j = len(pts) - 1
        while j > i + 1 and not clear(pts[i], pts[j]):
            j -= 1
        out.append(pts[j])
        i = j
    return out


# ---------------------------------------------------------------------------------- CLI --

def main():
    import argparse

    ap = argparse.ArgumentParser(description="Drive the twin around the booth's stations.")
    ap.add_argument("--venue", default="demo_booth", help="venue name, or 'random'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stations", default="drinks,fries,burgers,counter,trash")
    a = ap.parse_args()
    import mujoco.viewer

    venue = None if a.venue == "random" else a.venue
    r = SimRobot(a.seed, venue, start="counter" if venue else None)
    with mujoco.viewer.launch_passive(r.m, r.d) as v:
        r.viewer, r.realtime = v, True
        tool = next(iter(r.profile.end_effectors))
        spec = r.profile.end_effectors[tool]
        for st in a.stations.split(","):
            r.say(f"going to {st}")
            r.go_to_station(st)
            pose = r.base_pose()
            want = r.venue.stations[st].stand
            print(f"{st:8s} stopped {math.dist(pose[:2], (want.x, want.y)) * 100:4.1f} cm, "
                  f"{math.degrees(_wrap(pose[2] - want.yaw)):+4.1f} deg off")
            r.command_end_effector(tool, [spec.open_command])
            r.advance(0.8)
            r.command_end_effector(tool, [spec.closed_command])
            r.advance(0.8)
        while v.is_running():
            r.advance(0.05)


if __name__ == "__main__":
    main()
