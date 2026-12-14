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
from roplay.robot.interface import CameraFrame, EndEffectorState, Interrupted, LidarScan, PathBlocked
from roplay.robot.safety import SafetyViolation, position_violations, step_violations
from roplay.robot import speed_policy
from roplay.robot.speed_cap import current_cap, link_move_ticks, link_violation, vendor_step_violations
from roplay.sim.g2_model import GRIP_TORQUE_NM, DamperFeedforward
from roplay.sim.scene import VISITOR_PARK, Scene, build, build_scene
from roplay.sim.venue import ROBOT_RADIUS, Pose2D, Venue
from roplay.sim.view import TRAVEL

# Base driving. The G2's real nav speeds aren't measured yet: slow, safe guesses.
BASE_SPEED = 0.3  # m/s
BASE_TURN = 0.6  # rad/s
BASE_SETTLE_S = 0.5  # let the base come to rest after the last command
# Short precise base moves (shift_base: docking steps, stance shifts) end off by a small fixed
# error + a fraction of the move. Guesses until we measure the real base.
SHIFT_SIGMA = 0.002  # m
SHIFT_SIGMA_FRAC = 0.03  # of the move length
SHIFT_YAW_SIGMA = 0.002  # rad
SHIFT_YAW_FRAC = 0.03  # of the turn
SHIFT_MAX = 0.6  # m: longer is navigation, not a shift
BLOCK_WAIT_S = 5.0  # an obstacle in the way this long -> PathBlocked
ARRIVE_TOL = 0.05  # m: stopped this close to the leg's end for something sitting at the goal = arrived
PATH_RES = 0.05  # m, planning grid
ARM_VEL = 0.3  # rad/s for the tuck / untuck moves
HOLD_CLAMP = 0.01  # rad: a held joint read further than this past its safety margin is logged as a violation
ROBOT_BODIES = ("arm_", "gripper_", "body_", "head_", "base_link", "chassis")


class SimRobot:
    def __init__(self, seed: int = 0, venue=None, start: Optional[str] = None,
                 profile: EmbodimentProfile | str = "agibot_g2_omnipicker",
                 viewer: Any = None, realtime: bool = False, sensor_noise: bool = True,
                 obstacle_stop: bool = True, scene: Optional[Scene] = None,
                 start_joints: Optional[Dict[str, float]] = None, scene_extras: Sequence[Any] = ()):
        """scene: a given world (e.g. roplay.sim.tabletop) instead of a generated booth;
        start_joints: joint angles over the ready pose (e.g. the real robot's, to rehearse from them);
        scene_extras: callables f(spec) adding more to a given scene before it is compiled (scene_extras of
        build_scene; none by default)."""
        self.profile = load_profile(profile) if isinstance(profile, str) else profile
        self.scene: Scene
        if scene is not None:
            self.scene = scene
            self.m, self.d = build_scene(scene, self.profile, start_joints, extras=scene_extras)
        else:
            self.scene, self.m, self.d = build(seed, venue, start, self.profile)
        self.viewer, self.realtime = viewer, realtime
        self.rng = np.random.default_rng(seed + 10_000)  # robot errors, apart from the scene's draws
        self.log: List[LogEntry] = []
        self.faults: List[str] = []
        self.violations: List[str] = []  # joints found well past their margin at a hold (held on it)
        self._last_servo_t: Optional[float] = None
        self._substeps = max(1, round(1.0 / self.profile.control.joint_servo_rate_hz / self.m.opt.timestep))

        self._act = {self.m.actuator(i).name: i for i in range(self.m.nu)}
        # the servo's velocity feedforward for the passively damped joints (torso, head; roplay.sim.g2_model): each step
        self._damper_ff = DamperFeedforward(self.m, self.d, 1.0 / self.profile.control.joint_servo_rate_hz,
                                            self.profile.joints)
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
        self.obstacle_stop = obstacle_stop
        self.base_z = float(self.d.body(self.profile.base_frame).xpos[2])
        self._visitor_until: Optional[float] = None
        # reflex lane: called every control tick while the robot is moving; a reason (str) holds
        # everything where it is and raises Interrupted (the orchestrator's Reflex sets it)
        self.reflex: Optional[Any] = None
        # called after every physics step, whatever the robot is doing (servo ticks, blocking moves,
        # waits, settling): the rehearsal's clearance gate (roplay.sim.gate) hooks in here
        self.step_watch: Optional[Any] = None
        # None (default): every step is physics. A split rehearsal (roplay.sim.split.SplitRun, flag
        # ROPLAY_REHEARSAL_SPLIT) takes the free-space legs' steps kinematically instead
        self.step_mode: Optional[Any] = None
        # None (default): one speed cap, the profile's. A roplay.robot.speed_cap.SpeedGovernor (opt-in): each
        # servo step is checked against its cap for this tick, and it is updated once per control tick
        self.speed_cap: Optional[Any] = None
        # the operator-only session flag (ROPLAY_OPERATOR_ONLY=1, roplay.robot.speed_policy): no governor, only the
        # operator near -> the class speeds and the profile's operator link limit. Read once, here, as RealG2 does,
        # so a rehearsal runs at exactly the speeds its replay will
        self.operator_only: bool = speed_policy.operator_only(self.profile)
        # None (default): the caps above. {joint: rad/s} (a twin rehearsing at the speed class vendor_limits,
        # roplay.factory.bench.run.run_gesture): each joint under its own vendor limit and no link-point limit, exactly
        # as RealG2.use_vendor_limits streams the play that rehearsal is for (speed_cap.current_link_limit is None)
        self.vendor_caps: Optional[Dict[str, float]] = None
        # None (default): an arm joint's actuator takes its command at once. use_measured_arm_response() (opt-in,
        # hardware twins only): the real arm's command dead time per joint, as {actuator id: [dead_s, [(t, q)]]}
        self._delay: Optional[Dict[int, list]] = None

    def use_measured_body_response(self) -> Dict[str, Tuple[float, Optional[float]]]:
        """Opt-in, as use_measured_arm_response, for the torso and the head (g2_model.BODY_RESPONSE_MEASURED: the
        vendor's waist command delay and the 12-12 probes): each such joint's command reaches its actuator after its
        dead time (its D term as built). For a hardware twin, never the rehearsal twin. Returns {joint: (dead s, None)}."""
        from roplay.sim.g2_model import BODY_RESPONSE_MEASURED

        return self._use_response(BODY_RESPONSE_MEASURED)

    def _use_response(self, table: Dict[str, Tuple[float, Optional[float]]]) -> Dict[str, Tuple[float, Optional[float]]]:
        """Apply {joint: (dead s, kv of its position actuator, or None: as built)} to this twin's actuators (the joints
        it has), keeping any applied before."""
        applied: Dict[str, Tuple[float, Optional[float]]] = {}
        if self._delay is None:
            self._delay = {}
        for n, (dead, kv) in table.items():
            if n not in self._act:
                continue
            a = self._act[n]
            if kv is not None:
                self.m.actuator_biasprm[a, 2] = -kv
            if dead > 0:
                self._delay[a] = [dead, [(self.now(), self._target[n])], n]
            applied[n] = (dead, kv)
        return applied

    def use_measured_arm_response(self) -> Dict[str, Tuple[float, Optional[float]]]:
        """Opt-in: make this twin's arm joints answer like the real arm measured (g2_model.ARM_RESPONSE_MEASURED,
        docs/research/arm_lag_fit.md): each arm joint's command reaches its actuator after the measured dead
        time, and its controller D term drops to the value that, with that delay, replays the real arm's
        recorded response closest. The low-speed lag stays what the 11-28 fit gave (~70-90 ms); the shape
        becomes the real one (dead time + a less damped joint, 5-18 % overshoot on a step) instead of a pure
        first-order lag. For a hardware twin (a bench's stand-in for the robot), never the rehearsal twin.
        Returns {joint: (dead s, kv)} as applied. Joints without a measured entry are left as they are."""
        from roplay.sim.g2_model import ARM_RESPONSE_MEASURED

        return self._use_response(ARM_RESPONSE_MEASURED)

    def _apply_delay(self) -> None:
        """Before a physics step: each delayed actuator gets the command that was current `dead` s ago."""
        t = self.now()
        for a, rec in self._delay.items():
            dead, hist, n = rec
            q = self._target[n]
            if q != hist[-1][1]:
                hist.append((t, q))
            while len(hist) > 1 and hist[1][0] <= t - dead + 1e-9:
                hist.pop(0)
            self.d.ctrl[a] = hist[0][1]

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
        if self.step_mode is not None and self.step_mode.take(n):
            return  # a free-space leg of a split rehearsal (roplay.sim.split): no physics
        t0 = time.perf_counter()
        for _ in range(n):
            if self._visitor_until is not None and self.now() >= self._visitor_until:
                self.place_visitor(None)
            if self._delay is not None:
                self._apply_delay()
            self._damper_ff.update(self.now())
            mujoco.mj_step(self.m, self.d)
            if self.step_watch is not None:
                self.step_watch()
        if self.viewer is not None:
            if self.realtime:
                time.sleep(max(0.0, n * self.m.opt.timestep - (time.perf_counter() - t0)))
            self.viewer.sync()

    def _tick(self) -> None:
        """One servo period of physics (while something is being commanded to move)."""
        if self.reflex is not None:
            why = self.reflex(self.now())
            if why:
                self.hold(why)
        self._step(self._substeps)

    def hold(self, why: str) -> None:
        """The reflex: every joint and the base hold where they are now, the servo stream ends
        (a hold is not a watchdog gap), and Interrupted goes up to whatever was moving."""
        self._freeze_arms()
        for n in ("base_x", "base_y", "base_yaw"):
            self.d.ctrl[self._act[n]] = float(self.d.joint(n).qpos[0])
        self._last_servo_t = None
        self._record("hold", why=why)
        raise Interrupted(why, self.now())

    def settle_time(self, speed: float = 0.05, limit: float = 0.6) -> float:
        """After a hold: how long until every arm / torso joint moves slower than `speed` rad/s."""
        dofs = [self.m.jnt_dofadr[self.m.joint(n).id] for n in self.profile.joints]
        t0 = self.now()
        while self.now() - t0 < limit:
            if float(np.abs(self.d.qvel[dofs]).max()) < speed:
                break
            self._step(self._substeps)
        return self.now() - t0

    def _freeze_arms(self) -> None:
        """What the motor layer does on a watchdog trip / hold: hold where the joints are now, every
        hold target clamped into the joint's safe range, as the real Servo does (g2common: a hold
        commands the measured joints clamped into the limits). A joint read past its margin is held
        on the margin, never commanded past it. One read more than HOLD_CLAMP past is a real
        violation: logged (`violations`, a `hold_past_margin` entry), still held on the margin."""
        for n in self.profile.joints:
            q = self._q(n)
            lo, hi = self.profile.safe_range(n)
            past = max(lo - q, q - hi, 0.0)
            if past > HOLD_CLAMP:
                why = f"{n} read {q:+.4f}, {past * 1e3:.0f} mrad past its safe range [{lo:+.4f}, {hi:+.4f}]: held on the margin"
                self.violations.append(why)
                self._record("hold_past_margin", joint=n, read=round(q, 4), past_mrad=round(past * 1e3, 1))
            self._target[n] = min(max(q, lo), hi)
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

    def wait(self, dt: float) -> None:
        self.advance(dt)

    def commanded_positions(self, names: Sequence[str]) -> List[float]:
        return [float(self._target[n]) for n in names]

    def joint_positions(self, names: Sequence[str]) -> List[float]:
        return [self._q(n) for n in names]

    def joint_efforts(self, names: Sequence[str]) -> List[float]:
        """Each joint's motor torque as the real robot reports it (N*m): the actuator's force plus the
        twin's gravity compensation added back (the real arm's motors carry its weight: "arms at rest
        read the gravity torque"; same as navigation.twin_hw.joint_states). A read: changes nothing."""
        out = []
        for n in names:
            j = self.m.joint(n)
            dof = int(j.dofadr[0])
            eff = float(self.d.qfrc_actuator[dof])
            if not int(self.m.jnt_actgravcomp[j.id]):
                eff += float(self.d.qfrc_gravcomp[dof])
            out.append(eff)
        return out

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        self._check_alive()
        dt = 1.0 / self.profile.control.joint_servo_rate_hz
        target = dict(zip(names, positions, strict=True))
        # the commanded joints only, as RealG2 does: a hold elsewhere doesn't refuse unrelated joints
        bad = position_violations(self.profile, target)
        gov = self.speed_cap
        cap = current_cap(self)  # (the governor's this tick, the operator-only session's, else the NEAR cap)
        if self.vendor_caps is not None:  # (each joint under its own vendor limit, as RealG2.servo under them)
            bad += vendor_step_violations(self.vendor_caps, self._target, target, dt)
        else:
            bad += step_violations(self.profile, self._target, target, dt, cap)
        if not bad:  # the link-point speed at NEAR (speed_caps.near_link_speed_m_s), as RealG2 checks it
            names = list(target)
            why = link_violation(self, names, [self._target[n] for n in names], [target[n] for n in names], dt)
            bad += [why] if why else []
        if bad:
            self._last_servo_t = None
            self._freeze_arms()
            self._fail("servo: " + "; ".join(bad))
        for n, v in target.items():
            self._target[n] = v
            self.d.ctrl[self._act[n]] = v
        self._record("servo", q=target, **({} if gov is None else {"cap": cap}))
        self._tick()
        self._last_servo_t = self.now()
        if gov is not None:
            gov.update(self.now())  # the cap for the next tick

    def end_servo(self) -> None:
        self._last_servo_t = None
        self._record("end_servo")

    def move_joints(self, names: Sequence[str], positions: Sequence[float], vel: float) -> None:
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_joints while a servo stream is active")
        if not 0 < vel <= current_cap(self) + 1e-9:
            self._fail(f"move_joints vel {vel} outside (0, {current_cap(self)}]")
        target = dict(zip(names, positions, strict=True))
        bad = position_violations(self.profile, target)
        if bad:
            self._fail("move_joints: " + "; ".join(bad))
        start = {n: self._target[n] for n in target}
        dist = max((abs(target[n] - start[n]) for n in target), default=0.0)
        ticks = max(1, math.ceil(dist / vel * self.profile.control.joint_servo_rate_hz))
        names = list(target)  # at NEAR's link-point speed too (a longer move where a link point would be faster)
        ticks = link_move_ticks(self, names, [start[n] for n in names], [target[n] for n in names], ticks,
                                lambda a: a)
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

    def move_base_to(self, x: float, y: float, yaw: float, radius: float = ROBOT_RADIUS) -> None:
        """Drive around the furniture to (x, y, yaw). Like real navigation it stops a little off:
        the scene's base_stop_sigma / base_yaw_sigma. Read base_pose() for where it really is."""
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("move_base_to while arms are streaming")
        path = plan_path(self.venue, self.base_pose()[:2], (x, y), radius=radius)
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
            from roplay.perception.camera import image_camera

            img = self.cameras.render(name)
            # a depth camera registered to colour is rendered on the colour camera's grid (sim.sensors):
            # label its frames with that camera's intrinsics and lens, as every reader assumes
            grid = self.profile.cameras[image_camera(self.profile, name)]
            f = CameraFrame(name, stamp, img, grid.intrinsics, spec.depth_scale_m,
                            joints={n: self._q(n) for n in self.profile.joints},
                            base_pose=self.base_pose(), distortion=grid.distortion)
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
    def go_to_station(self, name: str, keep: Optional[str] = None):
        """Leave, drive, arrive and dock (runtime.navigation.trip): the arms stay out for a short
        clear trip, else come to the carry pose -- backing away only as far as that needs, folding
        while backing when that's clear -- and unfold on the last roll in before the LiDAR dock.
        `keep`: an arm that's carrying something, left where it is (the caller put it in its carry
        spot, torso upright). Returns the trip report; PathBlocked when there's no safe way."""
        from roplay.runtime.navigation.trip import go_to_station

        if keep and any(abs(self._target[j] - v) > 0.02 for j, v in self._upright_torso().items()):
            self._fail(f"go_to_station: torso still bent while the {keep} arm carries something")
        return go_to_station(self, name, keep=keep)

    # --- what trip.py needs beyond the Robot interface --------------------------------
    moves_arms_while_driving = True  # the twin can blend an arm move into a straight base roll
    # the base's drive speed (m/s, rad/s): BASE_SPEED / BASE_TURN unless a caller sets the navigation speed setting
    # (runtime.navigation.base_limits.Limits: our 0.3 m/s ceiling or the vendor's 0.7 m/s; checkpoint 2, N9)
    base_speed = BASE_SPEED
    base_turn = BASE_TURN

    def planning_state(self, pose: Tuple[float, float, float]):
        """(model, qpos) as now but with the base at `pose`: for clearance checks of arm moves
        at a spot the base isn't at yet."""
        q = self.d.qpos.copy()
        for n, v in zip(("base_x", "base_y", "base_yaw"), pose):
            q[self.m.jnt_qposadr[self.m.joint(n).id]] = v
        return self.m, q

    def creep(self, dist: float, arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        """Roll straight along the heading (negative = back). `arms`: joint targets the arms move
        to at their own speed (ARM_VEL), starting once the base is `arms_from` (0..1) of the way;
        if they aren't there when the base stops, the base waits for them. The base keeps its own
        speed. An obstacle stop holds the base; the arms carry on only where they started."""
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("creep while arms are streaming")
        if arms:
            bad = position_violations(self.profile, arms)
            if bad:
                self._fail("creep arms: " + "; ".join(bad))
        self._creep(dist, arms=arms, arms_from=arms_from)

    def _upright_torso(self) -> Dict[str, float]:
        from roplay.motion.reach import reference_torso

        body = set(self.profile.groups.get("body", []))
        out = {}
        for j, v in reference_torso(self.profile).items():
            if j in body:  # a hair inside the range: interpolating onto a limit can land just past it
                lo, hi = self.profile.safe_range(j)
                out[j] = min(max(v, lo + 1e-4), hi - 1e-4)
        return out

    def dock_at(self, station: str):
        """Roll in to the station's table by LiDAR (runtime.navigation.dock); navigation's stand
        spot only if the table face can't be seen."""
        from roplay.runtime.navigation.dock import scan_dock

        st = self.venue.stations[station]
        x, y, yaw = self.base_pose()
        c, s = math.cos(yaw), math.sin(yaw)
        ex, ey = st.stand.x - x, st.stand.y - y
        fallback = (c * ex + s * ey, -s * ex + c * ey, _wrap(st.stand.yaw - yaw))
        res = scan_dock(self, self.base_z, self.venue.standoff, face_length(self.venue.tables[st.table], st.stand.yaw),
                        fallback)
        self._record("dock", stand=(st.stand.x, st.stand.y, st.stand.yaw), stopped=self.base_pose(),
                     ok=res.ok, steps=res.steps, notes=res.notes)
        return res

    def shift_base(self, dx: float, dy: float, dyaw: float, max_shift: float = SHIFT_MAX) -> None:
        """Short precise move relative to where the base is now (base frame), arms left where they
        are: docking steps and the stance chooser's last few cm. Ends off by a few mm + a few % of
        the move, not navigation's few cm."""
        self._check_alive()
        if self._last_servo_t is not None:
            self._fail("shift_base while arms are streaming")
        if math.hypot(dx, dy) > max_shift or abs(dyaw) > 0.5:
            self._fail(f"base shift ({dx:.2f}, {dy:.2f}, {dyaw:.2f}) too big for a re-dock")
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        c, s = math.cos(yaw), math.sin(yaw)
        self._dock(Pose2D(x=x + c * dx - s * dy, y=y + s * dx + c * dy, yaw=yaw + dyaw))

    def arms_tucked(self, tol: float = 0.05, joints: Optional[Dict[str, float]] = None) -> bool:
        return all(abs(self._target[n] - v) < tol for n, v in (TRAVEL if joints is None else joints).items())

    def _dock(self, goal: Pose2D) -> None:
        """Short straight move onto `goal` with the shift error model."""
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        dist, turn = math.hypot(goal.x - x, goal.y - y), abs(_wrap(goal.yaw - yaw))
        sig = SHIFT_SIGMA + SHIFT_SIGMA_FRAC * dist
        ysig = SHIFT_YAW_SIGMA + SHIFT_YAW_FRAC * turn
        gx, gy = goal.x + self.rng.normal(0, sig), goal.y + self.rng.normal(0, sig)
        gyaw = yaw + _wrap(goal.yaw + self.rng.normal(0, ysig) - yaw)
        self._drive([(x, y), (gx, gy)], gyaw, face=False)
        self._record("shift_base", goal=(goal.x, goal.y, goal.yaw), stopped=self.base_pose())

    def place_visitor(self, xy: Optional[Tuple[float, float]], until: Optional[float] = None) -> None:
        """Put a person (0.2 m legs, 1.7 m tall) standing at xy (map frame), or send them away
        (None). `until`: sim time at which they walk off by themselves."""
        mid = self.m.body_mocapid[self.m.body("visitor").id]
        self.d.mocap_pos[mid] = list(VISITOR_PARK) if xy is None else [xy[0], xy[1], 0.0]
        self._visitor_until = until if xy is not None else None

    def _creep(self, dist: float, arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        """Roll straight along the current heading (negative = reverse), no turning; `arms`:
        joint targets blended in with the base's progress."""
        if abs(dist) < 1e-3:
            if arms:
                self.move_joints(list(arms), list(arms.values()), ARM_VEL)
            return
        x, y, yaw = (float(self.d.ctrl[self._act[n]]) for n in ("base_x", "base_y", "base_yaw"))
        self._drive([(x, y), (x + dist * math.cos(yaw), y + dist * math.sin(yaw))], yaw, face=False, arms=arms, arms_from=arms_from)
        if arms:
            self._record("move_joints", q=dict(arms), vel=ARM_VEL, with_base=True)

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

    def _drive(self, path: List[Tuple[float, float]], final_yaw: float, face: bool = True,
               arms: Optional[Dict[str, float]] = None, arms_from: float = 0.0) -> None:
        """Turn toward each waypoint (face=True), drive to it, then turn to the final heading.
        `arms` (straight one-leg drives only): joint targets the arms move to at ARM_VEL (straight
        in joint space), starting once the base is `arms_from` of the way along the leg."""
        dt = 1.0 / self.profile.control.joint_servo_rate_hz
        ids = [self._act[n] for n in ("base_x", "base_y", "base_yaw")]
        cx, cy, cyaw = (float(self.d.ctrl[i]) for i in ids)
        arm0 = {n: self._target[n] for n in arms} if arms else {}
        leg0 = (cx, cy)
        leg_len = math.dist(path[0], path[-1]) if arms else 0.0
        arm_span = max((abs(arms[n] - arm0[n]) for n in arms), default=0.0) if arms else 0.0
        arm_s = [0.0]  # how far along its joint move the arm is (0..1)

        def arms_to(px, py):
            if not arms or arm_s[0] >= 1.0:
                return
            p = min(1.0, math.dist((px, py), leg0) / leg_len) if leg_len > 1e-6 else 1.0
            if p + 1e-9 < arms_from:
                return
            arm_s[0] = 1.0 if arm_span < 1e-9 else min(1.0, arm_s[0] + ARM_VEL * dt / arm_span)
            for n, v in arms.items():
                self._target[n] = arm0[n] + arm_s[0] * (v - arm0[n])
                self.d.ctrl[self._act[n]] = self._target[n]

        hit: set = set()
        watch = None
        if self.obstacle_stop and self.profile.lidars:
            from roplay.runtime.navigation.watch import ObstacleWatch

            watch = ObstacleWatch(self.profile, self.base_z)
            period = 1.0 / max(sp.rate_hz for sp in self.profile.lidars.values())
            every = max(1, round(period / dt))

        def blocked(x1, y1, speed):
            """Check the latest sweep: (must stand still, obstacle distance, distance left)."""
            px, py, pyaw = (float(self.d.ctrl[i]) for i in ids)
            wx, wy = x1 - px, y1 - py
            rem = math.hypot(wx, wy)
            if rem < 1e-3:
                return False, None, rem
            c, s = math.cos(pyaw), math.sin(pyaw)
            direction = (c * wx + s * wy, -s * wx + c * wy)
            scans = [self.lidar_scan(nm) for nm in self.profile.lidars]
            v = watch.update(scans, direction, speed, rem)
            return v.stop, v.distance, rem

        def run(x1, y1, yaw1):
            nonlocal cx, cy, cyaw
            dyaw = _wrap(yaw1 - cyaw)
            t = max(math.hypot(x1 - cx, y1 - cy) / self.base_speed, abs(dyaw) / self.base_turn)
            n = max(1, math.ceil(t / dt))
            x0, y0, yaw0 = cx, cy, cyaw
            moving = math.hypot(x1 - x0, y1 - y0) > 1e-3
            prev = (x0, y0)
            for k in range(1, n + 1):
                a = _smooth(k / n)
                nx, ny = x0 + a * (x1 - x0), y0 + a * (y1 - y0)
                if watch is not None and moving and k % every == 0:
                    speed = math.hypot(nx - prev[0], ny - prev[1]) / dt
                    stop0, dist0, rem0 = blocked(x1, y1, speed)
                    if stop0:
                        self._record("obstacle_stop", at=self.base_pose(), goal=(x1, y1), distance=dist0, left=rem0)
                        waited = 0.0
                        while True:  # hold where the base is
                            stop, dist, rem = blocked(x1, y1, 0.0)
                            if not stop:
                                break
                            if dist is not None and 0.0 <= rem - dist < ARRIVE_TOL:
                                # it sits at the goal: drive up to it, keep the margin, call it there
                                from roplay.runtime.navigation.watch import STOP_MARGIN

                                px, py, _ = (float(self.d.ctrl[i]) for i in ids)
                                f = min(1.0, max(0.0, dist - STOP_MARGIN) / rem)
                                self._record("stopped_short", left=rem - (dist - STOP_MARGIN))
                                watch.reset()
                                cx, cy, cyaw = (float(self.d.ctrl[i]) for i in ids)
                                run(px + f * (x1 - px), py + f * (y1 - py), yaw1)
                                return
                            if waited >= BLOCK_WAIT_S:
                                self._record("blocked", at=self.base_pose())
                                raise PathBlocked(f"something stayed in the way for {BLOCK_WAIT_S:.0f} s")
                            for _ in range(every):
                                self._tick()
                            waited += every * dt
                        cx, cy, cyaw = (float(self.d.ctrl[i]) for i in ids)
                        run(x1, y1, yaw1)  # the way cleared: finish the leg from here
                        return
                prev = (nx, ny)
                self.d.ctrl[ids[0]] = nx
                self.d.ctrl[ids[1]] = ny
                self.d.ctrl[ids[2]] = yaw0 + a * dyaw
                arms_to(nx, ny)
                self._tick()
                hit.update(self.bumps())
            cx, cy, cyaw = x1, y1, yaw0 + dyaw

        for px, py in path[1:]:
            if face and math.hypot(px - cx, py - cy) > 0.05:
                run(cx, cy, cyaw + _wrap(math.atan2(py - cy, px - cx) - cyaw))
            # facing: keep the heading on the leg; otherwise blend into the final heading as it goes
            run(px, py, cyaw if face else cyaw + _wrap(final_yaw - cyaw))
        run(cx, cy, cyaw + _wrap(final_yaw - cyaw))
        if arms:  # the leg may end short (stopped at the goal): the arms finish where asked
            left = {n: v for n, v in arms.items() if abs(self._target[n] - v) > 1e-6}
            if left:
                self.move_joints(list(left), list(left.values()), ARM_VEL)
        self._step(int(BASE_SETTLE_S / self.m.opt.timestep))
        self._wrap_yaw()
        if hit:
            self._record("bump", what=sorted(hit))

    def _wrap_yaw(self) -> None:
        """Keep the base heading in (-pi, pi]: the yaw joint counts whole turns as it drives, and
        the same heading one turn on (4.7 rad for -1.6) misleads anything that compares headings."""
        q = self.m.jnt_qposadr[self.m.joint("base_yaw").id]
        k = round(float(self.d.qpos[q]) / (2 * math.pi))
        if k:
            self.d.qpos[q] -= 2 * math.pi * k
            self.d.ctrl[self._act["base_yaw"]] -= 2 * math.pi * k
            mujoco.mj_forward(self.m, self.d)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _smooth(a: float) -> float:
    """Ease in/out so the base doesn't jerk at the start and end of each leg."""
    return a * a * (3 - 2 * a)


# ----------------------------------------------------------------------------- planning --

def face_length(table, stand_yaw: float) -> float:
    """The length of the table face a robot standing at `stand_yaw` works at: the table's length when it faces along
    the table's yaw (its front or back: every venue station so far), its depth when it faces an end."""
    return float(table.size[1] if abs(math.cos(stand_yaw - table.pose.yaw)) >= math.sqrt(0.5) else table.size[0])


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
