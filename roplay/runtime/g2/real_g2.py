"""RealG2: the `Robot` interface on the real AgiBot G2 (runs ON the Thor, vendor GDK).

The brain's skills (`roplay.sim.skills.SimSkills`) run on it unchanged: like the twin, it carries a
MuJoCo model of the robot and its surroundings (`m`, `d`), here a *mirror*. Nothing is simulated in
it; it holds the robot's joints and fingers as last read and the scene as last measured (A1: a tape-measured
scene file; A2 on: the eyes), so the planner and the IK see what's around the arm.

What it adds on top of g2common.Servo (clamps, <= 0.3 rad/s per joint, measured start, gate check
on every tick):
- the profile's safety checks before every command (`roplay.robot.safety`);
- a PAUSE holds the arm *and the trajectory*: servo() blocks until RESUME, so the motion carries
  on from where it froze instead of catching up off its path; STOP raises MotionStopped;
- only the arms are streamed unless torso motion is switched on (`torso=True`): torso joints in a
  command must stay where they are (within 2 mrad) and are not sent at all;
- `sees_truth = False`: the skills don't pretend to check results they can't see yet (A2 adds the
  eyes); after a release the mirror puts the item where it was let go;
- the base drives only when handed a `g2base.Base` (`base=`): then go_to_station / move_base_to /
  shift_base run the same trip as the twin on odometry (roplay.runtime.navigation.real_base),
  arms and wheels never moving together. Without it every base call refuses (demo 1).

    with gdk() as g:
        robot = RealG2(g.Robot(), scene)
        # driving too: RealG2(g.Robot(), scene, base=g2base.Base(g, r, g.TF(), g.Pnc(), motion_gate, health))
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from roplay.embodiment.profile import EmbodimentProfile, ParallelGripperSpec, load_profile
from roplay.robot.fake import LogEntry
from roplay.robot.interface import CameraFrame, EndEffectorState, Interrupted, LidarScan
from roplay.robot.safety import SafetyViolation, position_violations

HERE = os.path.dirname(os.path.abspath(__file__))
TORSO_HOLD_TOL = 0.002  # rad: a torso joint in a command may differ this much from where it is
SYNC_S = 0.02  # s: the mirror re-reads the robot when its state is older than this
SETTLE_SPEED = 0.01  # rad/s: slower than this on every arm joint = settled
WATCHDOG_S = 0.015  # the HAL force-stops the arms when two servo commands are this far apart
CONTINUE_RAD = 0.02  # a new servo stream continues from the last command when the arm is this close to it
TICK_RISK_S = 0.005  # a tick this late (on top of the 10 ms period) is near that watchdog


def _g2():
    """g2common + motion_gate (standalone modules next to this file; they import the GDK)."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import g2common
    import motion_gate

    return g2common, motion_gate


class RealG2:
    sees_truth = False

    def __init__(self, gdk_robot, scene, profile: EmbodimentProfile | str = "agibot_g2_omnipicker",
                 torso: bool = False, log=print, base=None):
        from roplay.sim.scene import build_scene

        self.g2, self.gate = _g2()
        self.robot = gdk_robot
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.scene = scene
        self.torso = torso
        self.say_log = log
        self.log: List[LogEntry] = []
        self.reflex: Optional[Any] = None  # same hook as the twin: a reason holds and raises Interrupted
        self._t0 = time.monotonic()
        self._servo = None  # g2common.Servo for the joint set being streamed
        self._cmd: Dict[str, float] = {}  # last commanded position per joint
        self.late: List[float] = []  # how late each servo tick was (s), over the whole run
        self.stops: List[Dict[str, Any]] = []  # every gate hold: how late it was seen, how far the arm went
        self.checked = 0  # commands that went through the safety checks
        self.violations: List[str] = []  # every command the checks refused
        self.top_speed = 0.0  # fastest commanded joint speed (rad/s), over the whole run
        self.arm_joints = [j for a in self.profile.arms.values() for j in a.joints]
        self.torso_joints = list(self.profile.groups.get("body", []))
        self.health_before = self.health()
        if self.health_before:
            raise SafetyViolation("robot not healthy: " + "; ".join(self.health_before))
        names = list(self.profile.joints)
        now = dict(zip(names, self._read(names), strict=True))
        self.m, self._d = build_scene(scene, self.profile, joints=now)
        self._qadr = {self.m.joint(i).name: int(self.m.jnt_qposadr[i]) for i in range(self.m.njnt)}
        self._synced = -1.0
        self.drive = None
        if base is not None:
            from roplay.runtime.navigation.real_base import RealBase

            st = scene.robot_start
            self.drive = RealBase(self, base, (st.x, st.y, st.yaw))  # put down at the scene's start spot
        self.sync()
        self.base_z = float(self._d.body(self.profile.base_frame).xpos[2])

    # --- the mirror: the robot as it is now + the scene as last believed ---------------
    @property
    def d(self) -> mujoco.MjData:
        """The mirror's state, refreshed from the robot's readings (every joint and both grippers)
        when older than SYNC_S. The twin's d is its physics; this is the same thing, measured."""
        if self.now() - self._synced > SYNC_S:
            self.sync()
        return self._d

    def sync(self) -> None:
        from roplay.sim.mirror import set_robot_state

        js = {n: s["position"] for n, s in self.g2.joints(self.robot).items()}
        if getattr(self, "drive", None) is not None:
            self.drive.write_mirror(js)
        ee = {n: self.end_effector_state(n).position[0] for n in self.profile.end_effectors}
        set_robot_state(self.m, self._d, self.profile, js, ee)
        self._synced = self.now()

    # --- twin-compatible helpers ---------------------------------------------------
    @property
    def venue(self):
        return self.scene.venue

    def _record(self, kind: str, **data: Any) -> None:
        self.log.append(LogEntry(self.now(), kind, data))

    def entries(self, kind: str) -> List[LogEntry]:
        return [e for e in self.log if e.kind == kind]

    def advance(self, dt: float) -> None:
        self.wait(dt)

    def settle_time(self, speed: float = SETTLE_SPEED, limit: float = 0.6) -> float:
        """Wait until the arms stop moving (or `limit` s); returns how long that took."""
        t0 = time.monotonic()
        prev = self._read(self.arm_joints)
        while time.monotonic() - t0 < limit:
            time.sleep(0.05)
            q = self._read(self.arm_joints)
            if max(abs(a - b) for a, b in zip(q, prev, strict=True)) / 0.05 < speed:
                break
            prev = q
        return time.monotonic() - t0

    def sees_in_hand(self, arm: str, extents) -> Optional[bool]:
        """Ask the head depth camera whether something hangs in the `arm` hand (the fingers can't tell
        for a soft or barely-pinched item: they never stall). None = can't tell (the fingers' verdict
        stands). Off unless ROPLAY_IN_HAND=1: it draws the twin's robot, which needs an off-screen GL
        context on the Thor (none yet: it crashed a run, 2026-12-01). Never raises."""
        if os.environ.get("ROPLAY_IN_HAND") != "1":
            return None
        try:
            from roplay.perception.in_hand import InHand

            g = self.g2.g
            if getattr(self, "_cam", None) is None:
                self._cam, self._in_hand = g.Camera(), InHand(self.profile)
            self.wait(0.3)  # a frame from after the arm stopped
            img = self._cam.get_latest_image(g.CameraType.kHeadDepth, 2000)
            depth = np.frombuffer(bytes(img.data), np.uint16)
            if depth.size == img.height * img.width:
                depth = depth.reshape(img.height, img.width)
            else:
                import cv2

                depth = cv2.imdecode(np.frombuffer(bytes(img.data), np.uint8), cv2.IMREAD_UNCHANGED)
            js = {n: s["position"] for n, s in self.g2.joints(self.robot).items()}
            widths = {n: self.profile.end_effectors[n].width_for_command(self.end_effector_state(n).position[0])
                      for n in self.profile.end_effectors}
            res = self._in_hand.check(depth, js, arm, extents, widths=widths)
            out = os.path.join(os.environ.get("ROPLAY_DATA", "/data/roplay"), "a1",
                               time.strftime("in_hand_%Y%m%d_%H%M%S.npz"))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez_compressed(out, depth=depth, joints=json.dumps(js), widths=json.dumps(widths), arm=arm,
                                extents=np.asarray(extents, float))
            res["frame"] = out
        except Exception as e:  # noqa: BLE001 -- can't tell; never take the run down
            self._record("in_hand_check", error=f"{type(e).__name__}: {e}")
            return None
        self._record("in_hand_check", **res)
        return bool(res["held"])

    def believe_item_at(self, item: str, bottom_world, yaw: Optional[float] = None) -> None:
        """Mirror only: the item now stands with its bottom centre at this point (where it was let go,
        or where the eyes saw it again), turned to `yaw` about the vertical if given."""
        it = next(i for i in self.scene.items if i.name == item)
        h = it.dims[1] if it.shape == "cylinder" else it.dims[2]
        adr = int(self.m.jnt_qposadr[self.m.body(item).jntadr[0]])  # its free joint: x y z, then the quaternion
        self._d.qpos[adr:adr + 3] = [bottom_world[0], bottom_world[1], bottom_world[2] + h / 2]
        if yaw is not None:
            self._d.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        mujoco.mj_kinematics(self.m, self._d)

    # --- reading -------------------------------------------------------------------
    def _read(self, names: Sequence[str]) -> List[float]:
        return self.g2.positions(self.robot, list(names))

    def now(self) -> float:
        return time.monotonic() - self._t0

    def health(self) -> List[str]:
        return self.g2.health(self.robot)

    def wait(self, dt: float) -> None:
        if dt > 0:
            time.sleep(dt)

    def joint_positions(self, names: Sequence[str]) -> List[float]:
        return self._read(names)

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        missing = [n for n in names if n not in self._cmd]
        meas = dict(zip(missing, self._read(missing), strict=True)) if missing else {}
        return [self._cmd.get(n, meas.get(n)) for n in names]

    # --- arms ------------------------------------------------------------------------
    def _split(self, names: Sequence[str], positions: Sequence[float]) -> Tuple[List[str], List[float]]:
        """Drop torso joints that stay put; refuse any that would move (unless torso is on)."""
        out_n, out_q, hold = [], [], []
        for n, q in zip(names, positions, strict=True):
            if n in self.torso_joints and not self.torso:
                hold.append((n, q))
                continue
            if n not in self.arm_joints and n not in self.torso_joints:
                self._refuse(f"{n}: only arm (and torso, when on) joints are streamed")
            out_n.append(n)
            out_q.append(q)
        if hold:
            now = dict(zip([n for n, _ in hold], self._read([n for n, _ in hold]), strict=True))
            moved = [f"{n} {q - now[n]:+.3f}" for n, q in hold if abs(q - now[n]) > TORSO_HOLD_TOL]
            if moved:
                self._refuse("torso motion is off but the command moves it: " + ", ".join(moved))
        return out_n, out_q

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        names, positions = self._split(names, positions)
        if not names:
            return
        self.checked += 1
        if bad := position_violations(self.profile, dict(zip(names, positions, strict=True))):
            self._refuse("; ".join(bad))
        if self.reflex is not None and (why := self.reflex(self.now())):
            self.end_servo()
            self._record("interrupted", why=why)
            raise Interrupted(why, self.now())
        if self._servo is None or self._servo.names != list(names):
            # the motion code's trajectories already respect the profile's speed cap; Servo caps
            # again a hair above it so it never clips a legal step
            self._servo = self.g2.Servo(self.robot, names, max_vel=self.profile.control.max_joint_vel_rad_s * 1.05,
                                        rate=self.profile.control.joint_servo_rate_hz)
            prev = [self._cmd.get(n) for n in names]
            if None not in prev and max(abs(a - b) for a, b in zip(prev, self._servo.cmd, strict=True)) < CONTINUE_RAD:
                # carry on from the last command, not from the measured joints: a moving arm trails its
                # command by a few mrad, and a fresh stream from there plus a full step was a jump
                # above the speed cap (twin, 2026-12-01: 4.3 mrad in one 10 ms tick, cap 3)
                self._servo.cmd = self._servo._clamp(prev)
                self._servo.prev_cmd = list(self._servo.cmd)
        sv = self._servo
        while (st := self.gate.state()) is not None and st[0] == "pause":
            sv.send(sv.cmd)  # holds where the arm is; the trajectory waits (Servo raises on STOP)
        sv.send(list(positions))
        self.top_speed = max(self.top_speed, max(abs(a - b) for a, b in zip(sv.cmd, sv.prev_cmd, strict=True)) * sv.rate)
        self._cmd.update(zip(names, sv.cmd, strict=True))

    def end_servo(self) -> None:
        if self._servo is not None:
            self.late += self._servo.late
            self.stops += self._servo.stops
            self._servo.late, self._servo.stops = [], []  # counted once even if end_servo runs twice
        self._servo = None  # joints hold their last target

    def _refuse(self, why: str) -> None:
        self.violations.append(why)
        self._record("safety_violation", why=why)
        raise SafetyViolation(why)

    def receipt(self) -> Dict[str, Any]:
        """The run's safety receipt: what was checked, what was refused, the top speed against the
        cap, servo ticks late enough to risk the HAL watchdog, every stop, health before and after.
        ok = nothing refused, never over the cap, no tick near the watchdog, healthy at the end."""
        self.end_servo()
        cap = self.profile.control.max_joint_vel_rad_s * 1.05  # the Servo's own cap
        late = sorted(self.late)
        risky = sum(t > TICK_RISK_S for t in late)
        health = self.health()
        r = {"commands_checked": self.checked, "violations": list(self.violations),
             "top_speed_rad_s": round(self.top_speed, 3), "speed_cap_rad_s": round(cap, 3),
             "ticks": len(late), "ticks_near_watchdog": risky,
             "tick_late_p99_ms": round(late[int(0.99 * (len(late) - 1))] * 1e3, 2) if late else 0.0,
             "tick_late_max_ms": round(late[-1] * 1e3, 2) if late else 0.0,
             "stops": [{k: round(float(v), 1) if isinstance(v, float) else v for k, v in s.items()} for s in self.stops],
             "health_before": list(self.health_before), "health_after": health}
        r["ok"] = not self.violations and self.top_speed <= cap + 1e-6 and not risky and not health
        return r

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        q0 = self.commanded_positions(names)
        dist = max(abs(b - a) for a, b in zip(q0, positions, strict=True))
        vel = min(vel, self.profile.control.max_joint_vel_rad_s)
        dur = max(0.5, 1.875 * dist / vel)  # min-jerk peaks at 1.875x the mean speed
        rate = self.profile.control.joint_servo_rate_hz
        n = max(1, math.ceil(dur * rate))
        for k in range(1, n + 31):
            s = min(1.0, k / n)
            a = s * s * s * (10 - 15 * s + 6 * s * s)
            self.servo(names, [x + (y - x) * a for x, y in zip(q0, positions, strict=True)])
        self.end_servo()

    # --- grippers ----------------------------------------------------------------------
    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        spec = self.profile.end_effectors.get(name)
        if not isinstance(spec, ParallelGripperSpec) or len(command) != 1:
            raise SafetyViolation(f"{name}: unknown end effector or bad command {command}")
        lo, hi = sorted((spec.open_command, spec.closed_command))
        c = float(command[0])
        if math.isnan(c) or not lo - 1e-9 <= c <= hi + 1e-9:
            raise SafetyViolation(f"{name}: command {c} outside [{lo}, {hi}]")
        self.gate.check()  # a one-shot vendor command: the gate can only refuse to send it
        self.robot.move_end_effector_joint([c], [0.0], name)  # GDK groups are named like the profile's
        self._record("end_effector", name=name, command=[c])
        self._synced = -1.0  # the fingers are moving: read them again before anyone plans

    def end_effector_state(self, name: str) -> EndEffectorState:
        side = name.split("_")[0]
        e = self.robot.get_end_state()[f"{side}_end_state"]["end_states"][0]
        if e.get("err_code"):
            raise SafetyViolation(f"{name}: gripper error {e['err_code']}")
        return EndEffectorState([float(e["position"])], [float(e["effort"])])

    # --- base: only with a g2base.Base (runtime.navigation.real_base); demo 1 doesn't drive ------
    moves_arms_while_driving = False  # arms and wheels take turns

    def _driver(self):
        if self.drive is None:
            self._refuse("RealG2 doesn't drive here (no base given: demo 1 is stationary)")
        return self.drive

    def base_pose(self) -> Tuple[float, float, float]:
        return (0.0, 0.0, 0.0) if self.drive is None else self.drive.pose()

    def move_base_to(self, x: float, y: float, yaw: float, radius: Optional[float] = None) -> None:
        self._driver().move_base_to(x, y, yaw, radius)

    def shift_base(self, dx: float, dy: float, dyaw: float) -> None:
        self._driver().shift_base(dx, dy, dyaw)

    def creep(self, dist: float, arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        self._driver().creep(dist, arms, arms_from)

    def dock_at(self, station: str):
        return self._driver().dock_at(station)

    def planning_state(self, pose: Tuple[float, float, float]):
        return self._driver().planning_state(pose)

    def bumps(self) -> List[str]:
        return [] if self.drive is None else self.drive.bumps()

    def go_to_station(self, name: str, keep=None):
        """Leave, drive, arrive and dock: the same trip as the twin (runtime.navigation.trip)."""
        from roplay.runtime.navigation.trip import go_to_station

        self._driver()
        return go_to_station(self, name, keep=keep)

    # --- sensors: A2 -----------------------------------------------------------------------
    def camera_frame(self, name: str) -> CameraFrame:
        raise NotImplementedError("camera frames on RealG2 come with A2 (eyes)")

    def lidar_scan(self, name: str) -> LidarScan:
        raise NotImplementedError("LiDAR on RealG2 comes with demo 2")

    # --- character: the voice session owns the speaker -------------------------------------
    def say(self, text: str) -> None:
        self._record("say", text=text)
        self.say_log(f"[say] {text}")

    def set_led(self, rgb: Tuple[int, int, int], mode: str = "hold") -> None:
        self._record("led", rgb=list(rgb), mode=mode)

    def _upright_torso(self) -> Dict[str, float]:
        """Twin compatibility (carry before driving): with the torso off, it stays as it is."""
        return dict(zip(self.torso_joints, self._read(self.torso_joints), strict=True))
