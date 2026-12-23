"""The teleop controller: an operator's hand (PoseSample) -> joint targets for one or both arms, limited and
guarded BEFORE they are sent, through the Robot interface (the twin and the real robot take the same calls).

Per tick (one servo period), for each arm driven:
1. clutch: the arm follows the hand only while the hand's clutch is held and the stream is fresh. The moment the
   clutch goes down is the calibration: the hand's pose and the arm's commanded TCP pose are the two anchors, and
   the operator's heading (the head's yaw then, + `operator_yaw_rad`) turns hand motion into the robot's base
   frame. From there  TCP target = TCP anchor + scale x turn(hand - hand anchor)  (and the same for rotation).
   Releasing the clutch freezes the arm (it brakes at the profile's envelope rate); pressing again re-anchors, so
   the operator can reposition the hand freely in between.
2. the target is smoothed (one pole, `smoothing_s`) and kept within `max_lead_m` of where the arm is commanded now,
   so the arm never chases a hand that ran far ahead.
3. IK: the repo's streaming step (roplay.motion.ik.ArmIK.step): safe ranges, the wrist rules, collisions with the
   robot's own body and the scene except what the task lets the arm touch, at most the joint cap.
4. limits, applied to the step before it leaves: braking toward the target (arrival), acceleration (the profile's
   NEAR accel up, its envelope rate down), `cap_share` of the joint speed cap in force
   (roplay.robot.speed_cap.current_cap) and of the link-point limit in force (current_link_limit, 0.25 m/s at
   NEAR), and never above the profile's NEAR caps even when the session runs a faster speed mode (operator-only,
   a governor at CLEAR). The step keeps its direction; it only gets shorter.
5. the guard (roplay.skills.registry.GuardedRobot, the skill runner's own): only the driven arms' joints and
   grippers, finite numbers, safe ranges, the speed cap. A refusal stops the stream and latches until the clutch
   is released. Then the backend's own `servo` checks (the twin's and RealG2's: the last word).

Watchdog: a sample older than `stale_s` (or none) is a released clutch, latched: the arm brakes and stays put until
a fresh sample shows the clutch released and pressed again.

Grippers: the trigger closes the driven arm's gripper (`gripper_mode` "hold": closed while pressed; "toggle":
each press flips it), with or without the clutch.

    ctl = TeleopController(robot, [ArmOptions(arm="right")], touch=("burger_box_0",))
    rep = ctl.tick(source.read(now), now)      # one servo period: sends at most one servo command
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.robot import speed_policy
from roplay.robot.safety import project_to_safe
from roplay.robot.speed_cap import LINK_SHARE, current_cap, current_link_limit, robot_link_step
from roplay.teleop.pose import (ControllerState, Pose, PoseSample, heading, quat_angle, quat_conj, quat_mul, quat_rotate,
                                quat_slerp, quat_unit, quat_yaw)

# One radian of hand turn counts as this much hand travel when the distance to the target is measured (the
# OmniPicker's TCP is about this far from the wrist, so a turn moves the fingertips about this much).
ROT_LEVER_M = 0.10
SAFE_MARGIN_RAD = 0.001  # a command stays this far inside the safe ranges and the wrist rules (the guard refuses on them)
STOPPED_RAD_S = 1e-4  # a joint slower than this is standing (the stream may end)
MODES = ("hold", "toggle")


@dataclass(frozen=True)
class ArmOptions:
    """How one arm is driven. Speeds and accelerations left None come from the robot profile."""

    arm: str = "right"  # profile.arms key
    hand: str = "right"  # which controller drives it
    workspace_scale: float = 1.0  # TCP travel per hand travel (under 1: finer, over 1: larger reach)
    track_orientation: bool = True  # False: the TCP keeps the orientation it had at clutch time
    # the operator's facing relative to the robot's: 0 = looking the way the robot looks (standing behind or
    # beside it), pi = facing it. Added to the head's heading at clutch time.
    operator_yaw_rad: float = 0.0
    heading_from_head: bool = True  # False (or no head pose): the device frame's own x is the operator's forward
    # 0.05 s: under the arm's own lag (78 ms), so it adds less delay than the arm does; long enough to average a
    # 72-90 Hz tracker's jitter over 4 samples
    smoothing_s: float = 0.05
    # 0.10 m: at the 0.25 m/s link limit the arm stops moving at most ~0.4 s after the hand does
    max_lead_m: float = 0.10
    max_lead_rad: float = 0.5  # the same for a turn (with orientation_cost, 0.5 rad weighs like 5 cm)
    # How much 1 rad of turn error weighs against 1 m of position error in the IK step. ROT_LEVER_M: a turn error
    # counts as the fingertip travel it causes, so where the wrist cannot give both (its limits are close in the
    # demo crouch) the gripper goes where the hand points and its orientation gives way. At the planners' 1.0 the
    # gripper stalled or wandered 5-9 cm off the hand's line in the twin (12-09).
    orientation_cost: float = ROT_LEVER_M
    cap_share: Optional[float] = None  # of the joint cap; None: the planners' own share (motion_timing.yaml vel_margin)
    link_share: float = LINK_SHARE  # of the link-point limit (the planners' share; the robot refuses over 1.0 x)
    accel_rad_s2: Optional[float] = None  # speeding up; None: speed_classes.near_accel_rad_s2
    decel_rad_s2: Optional[float] = None  # braking; None: speed_caps.envelope_decel_rad_s2
    gripper_mode: str = "hold"
    trigger_close: float = 0.6  # the trigger closes above this and opens below `trigger_open` (hysteresis)
    trigger_open: float = 0.4


@dataclass
class TickReport:
    sent: bool = False  # a servo command went out this tick
    engaged: Dict[str, bool] = field(default_factory=dict)  # arm -> following the hand
    stale: bool = False  # the watchdog holds the arms
    refused: Optional[str] = None  # the guard refused this tick's command (why)
    joint_speed: float = 0.0  # rad/s, fastest commanded joint this tick
    link_speed: float = 0.0  # m/s, fastest link point of the commanded step
    lead_m: float = 0.0  # how far the (leashed) target is ahead of the commanded TCP
    clipped: bool = False  # the leash shortened the target
    compute_s: float = 0.0  # wall time from the tick's start (the sample in hand) to the command being handed to the guard
    send_s: float = 0.0  # ... and inside the guard and the backend's servo (the twin: one period of physics)


@dataclass(frozen=True)
class Anchor:
    """The calibration taken when the clutch goes down: where the hand and the TCP were, and the turn (about z)
    that takes the operator's frame to the robot's base frame."""

    hand_pos: np.ndarray
    hand_quat: np.ndarray
    tcp_pos: np.ndarray  # base frame
    tcp_quat: np.ndarray
    turn: np.ndarray  # quaternion: device frame -> robot base frame

    @classmethod
    def at(cls, hand: Pose, head: Optional[Pose], tcp_pos, tcp_quat, operator_yaw_rad: float = 0.0) -> "Anchor":
        """head: the operator's head pose then (its heading is the operator's forward), or None: the device
        frame's own x is. operator_yaw_rad: the operator's facing relative to the robot's (ArmOptions)."""
        facing = heading(head.quat) if head is not None else 0.0
        return cls(np.array(hand.pos, float), quat_unit(hand.quat), np.array(tcp_pos, float),
                   quat_unit(tcp_quat), quat_yaw(operator_yaw_rad - facing))

    def target(self, hand: Pose, scale: float = 1.0, orientation: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """The TCP pose (base frame) for the hand's pose now: the TCP moves as the hand moved since the anchor."""
        pos = self.tcp_pos + scale * quat_rotate(self.turn, np.array(hand.pos, float) - self.hand_pos)
        if not orientation:
            return pos, self.tcp_quat
        d = quat_mul(quat_unit(hand.quat), quat_conj(self.hand_quat))  # the hand's turn since the anchor, device frame
        d = quat_mul(quat_mul(self.turn, d), quat_conj(self.turn))  # ... seen in the robot's frame
        return pos, quat_unit(quat_mul(d, self.tcp_quat))


class ArmTeleop:
    """One arm's mapping, IK and limits (module doc, steps 1-4). `step` returns the joints to command, or None
    while the arm stands and is not engaged."""

    def __init__(self, robot, opt: ArmOptions, touch: Sequence[str] = (), collisions: bool = True):
        from roplay.motion.ik import ArmIK, _vel_margin

        if opt.gripper_mode not in MODES:
            raise ValueError(f"gripper_mode {opt.gripper_mode!r}: one of {MODES}")
        if not 0 < opt.trigger_open <= opt.trigger_close <= 1:
            raise ValueError("trigger thresholds: 0 < trigger_open <= trigger_close <= 1")
        P = robot.profile
        self.robot, self.opt, self.touch = robot, opt, tuple(touch)
        self.ik = ArmIK(P, robot.m, opt.arm, collisions=collisions)
        self.joints: List[str] = list(self.ik.joints)
        self.tool: str = P.arms[opt.arm].end_effector
        self.dt = 1.0 / P.control.joint_servo_rate_hz
        self.cap_share = float(opt.cap_share if opt.cap_share is not None else _vel_margin())
        self.accel = float(opt.accel_rad_s2 or P.speed_classes.near_accel_rad_s2)
        self.decel = float(opt.decel_rad_s2 or P.speed_caps.envelope_decel_rad_s2)
        self._link = robot_link_step(robot, self.joints)
        self.v = np.zeros(len(self.joints))  # the commanded joint velocity of the last tick
        self.engaged = False
        self._anchor: Optional[Anchor] = None
        self._target: Optional[Tuple[np.ndarray, np.ndarray]] = None  # smoothed (pos, quat) in the base frame
        self.lead_m, self.clipped, self.link_speed = 0.0, False, 0.0

    # --- step 1: clutch-relative mapping -------------------------------------------------------------------------
    def _commanded(self) -> np.ndarray:
        return np.asarray(self.robot.commanded_positions(self.joints), float)

    def _sync(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The IK's state = the scene as the robot's model has it now, the arm where it is COMMANDED (a stream
        continues from its last command; the measured arm trails it). Returns the commanded TCP pose (base)."""
        from roplay.robot.speed_cap import robot_qpos

        self.ik.sync(robot_qpos(self.robot))
        self.ik.set_joints(dict(zip(self.joints, map(float, q), strict=True)))
        p, quat = self.ik.fk(frame="base")
        return np.array(p, float), np.array(quat, float)

    def engage(self, hand: ControllerState, sample: PoseSample, tcp: Tuple[np.ndarray, np.ndarray]) -> None:
        """Clutch down: anchor the hand and the TCP, and fix the turn from the operator's frame to the robot's."""
        o = self.opt
        head = sample.head if o.heading_from_head else None
        self._anchor = Anchor.at(hand.pose, head, tcp[0], tcp[1], o.operator_yaw_rad)
        self._target = (tcp[0].copy(), tcp[1].copy())
        self.engaged = True

    def release(self) -> None:
        self.engaged, self._anchor, self._target = False, None, None

    def target(self, hand: ControllerState) -> Tuple[np.ndarray, np.ndarray]:
        """The TCP pose (base frame) the hand asks for now (before smoothing and the leash)."""
        return self._anchor.target(hand.pose, self.opt.workspace_scale, self.opt.track_orientation)

    def limits(self) -> Tuple[float, Optional[float]]:
        """(joint speed rad/s, link-point speed m/s or None) this arm is held to now: the caps the robot enforces
        this tick, and never above the profile's NEAR caps whatever the session's speed mode is (an operator in a
        headset is a person within reach who is not watching the arm: teleop is always NEAR)."""
        P = self.robot.profile
        cap = self.cap_share * min(current_cap(self.robot), speed_policy.near_cap(P))
        links = [x for x in (current_link_limit(self.robot), P.speed_caps.near_link_speed_m_s) if x]
        return cap, (min(links) if links else None)

    # --- steps 2-4 -------------------------------------------------------------------------------------------------
    def _leash(self, pos: np.ndarray, quat: np.ndarray, tcp: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        o = self.opt
        d = pos - tcp[0]
        dist = float(np.linalg.norm(d))
        self.clipped = False
        if dist > o.max_lead_m:
            pos, self.clipped = tcp[0] + d * (o.max_lead_m / dist), True
        ang = quat_angle(tcp[1], quat)
        if ang > o.max_lead_rad:
            quat, self.clipped = quat_slerp(tcp[1], quat, o.max_lead_rad / ang), True
        self.lead_m = min(dist, o.max_lead_m)
        return pos, quat

    def step(self, hand: Optional[ControllerState]) -> Optional[np.ndarray]:
        """This tick's joint command (module doc, steps 2-4). hand: the controller while engaged, else None."""
        q0 = self._commanded()
        want = np.zeros(len(self.joints))
        if self.engaged and hand is not None:
            tcp = self._sync(q0)
            pos, quat = self.target(hand)
            a = self.dt / (self.opt.smoothing_s + self.dt)
            sp, sq = self._target
            sp, sq = sp + a * (pos - sp), quat_slerp(sq, quat, a)
            self._target = (sp, sq)
            gp, gq = self._leash(sp, sq, tcp)
            q1 = self.ik.step(gp, gq, frame="base", dt=self.dt, ignore=self.touch,
                              orientation_cost=self.opt.orientation_cost)
            # (the QP keeps the safe ranges and the wrist rules to its tolerance; a step that ends a hair past one
            # is moved back inside, as the planners do with a path they replay)
            q1 = project_to_safe(self.robot.profile, q1, margin=SAFE_MARGIN_RAD)
            want = (np.array([q1[j] for j in self.joints], float) - q0) / self.dt
            # arrival: no faster than what can still be braked away over the joint travel that is left (estimated
            # from this step's own progress toward the target)
            p1, quat1 = self.ik.fk(frame="base")
            before = float(np.linalg.norm(gp - tcp[0])) + ROT_LEVER_M * quat_angle(tcp[1], gq)
            after = float(np.linalg.norm(gp - p1)) + ROT_LEVER_M * quat_angle(quat1, gq)
            top = float(np.abs(want).max())
            if top > 0 and before - after > 1e-9:
                left = top * self.dt * before / (before - after)
                want *= min(1.0, math.sqrt(2 * self.decel * left) / top)
        elif not float(np.abs(self.v).max()) > STOPPED_RAD_S:
            self.v[:] = 0.0
            self.link_speed = 0.0
            return None
        # acceleration: toward `want` by at most accel (speeding up) or decel (slowing down) per tick
        dv = want - self.v
        rate = self.accel if float(np.abs(want).max()) > float(np.abs(self.v).max()) else self.decel
        big = float(np.abs(dv).max())
        v = self.v + dv * min(1.0, rate * self.dt / big) if big > 0 else want
        # the joint cap in force, then the link-point limit in force (shorter step, same direction)
        top = float(np.abs(v).max())
        cap, lim = self.limits()
        if top > cap:
            v *= cap / top
        moved = self._link(q0, q0 + v * self.dt) if self._link is not None else 0.0
        if lim and self._link is not None:
            for _ in range(3):  # (a link point's travel is close to linear in the step: one rescale lands it)
                if moved <= self.opt.link_share * lim * self.dt + 1e-12:
                    break
                v *= self.opt.link_share * lim * self.dt / moved
                moved = self._link(q0, q0 + v * self.dt)
        # the safe ranges and the wrist rules have the last word over the acceleration limit: a step the limits
        # above carried past one (the arm cannot brake in one tick) ends on it instead
        q = project_to_safe(self.robot.profile, dict(zip(self.joints, map(float, q0 + v * self.dt), strict=True)),
                            margin=SAFE_MARGIN_RAD)
        q = np.array([q[j] for j in self.joints], float)
        self.v, self.link_speed = (q - q0) / self.dt, moved / self.dt
        return q


class TeleopController:
    """The arms driven in one session: one servo command per tick for all of them, through the guard; the
    watchdog; the grippers (module doc)."""

    def __init__(self, robot, arms: Sequence[ArmOptions] = (ArmOptions(),), touch: Sequence[str] = (),
                 stale_s: float = 0.15, max_stream_s: float = 300.0, collisions: bool = True):
        """touch: body-name prefixes the arms may touch (the task's item); everything else is kept clear of.
        stale_s: a sample older than this stops the arms. 0.15 s: ten missed frames of a 72 Hz headset (one or
        two is ordinary Wi-Fi jitter), and at the 0.25 m/s link limit the arm travels under 4 cm in it.
        max_stream_s: the guard's time limit for one stretch of streaming (an episode may be 90 s)."""
        from roplay.skills.manifest import Commands

        if len({a.arm for a in arms}) != len(arms) or len({a.hand for a in arms}) != len(arms):
            raise ValueError("each arm and each hand can be used once")
        self.robot, self.stale_s = robot, float(stale_s)
        self.arms: Dict[str, ArmTeleop] = {a.arm: ArmTeleop(robot, a, touch, collisions) for a in arms}
        P = robot.profile
        self.dt = 1.0 / P.control.joint_servo_rate_hz
        # what the guard lets this session command: the driven arms and their grippers, at the NEAR cap
        self._grant = SimpleNamespace(commands=Commands(
            joints=[f"arm:{a}" for a in self.arms], end_effectors=[t.tool for t in self.arms.values()],
            timeout_s=float(max_stream_s)))
        self._guard = None
        self.streaming = False
        self.latched: Optional[str] = None  # why the arms are held until the clutch is released
        self.refusals: List[str] = []
        self.gripper_command: Dict[str, float] = {}
        self._closed: Dict[str, bool] = {}
        self._pressed: Dict[str, bool] = {}
        ee_cmd = getattr(robot, "ee_cmd", {})
        for name, spec in P.end_effectors.items():
            lo, hi = sorted((spec.open_command, spec.closed_command))
            c = float(ee_cmd.get(name, robot.end_effector_state(name).position[0]))
            self.gripper_command[name] = min(max(c, lo), hi)
            self._closed[name] = abs(c - spec.closed_command) < abs(c - spec.open_command)

    def _guarded(self):
        from roplay.skills.registry import GuardedRobot

        if self._guard is None:
            self._guard = GuardedRobot(self.robot, self._grant)
        return self._guard

    def _refuse(self, why: str, rep: TickReport) -> None:
        self.refusals.append(why)
        self.latched = rep.refused = why
        for a in self.arms.values():
            a.release()
            a.v[:] = 0.0
        self._end_stream()

    def _end_stream(self) -> None:
        if self.streaming:
            self.robot.end_servo()
        self.streaming, self._guard = False, None

    def stop(self) -> None:
        """End the session's stream now (the arms hold their last command)."""
        for a in self.arms.values():
            a.release()
            a.v[:] = 0.0
        self._end_stream()

    def _grippers(self, sample: PoseSample, rep: TickReport) -> None:
        from roplay.skills.registry import MonitorRefused

        for a in self.arms.values():
            hand = sample.controllers.get(a.opt.hand)
            if hand is None:
                continue
            o, spec = a.opt, self.robot.profile.end_effectors[a.tool]
            was = self._closed[a.tool]
            if o.gripper_mode == "hold":
                now_closed = hand.trigger >= o.trigger_close or (was and hand.trigger > o.trigger_open)
            else:
                down = hand.trigger >= o.trigger_close or (self._pressed.get(a.tool, False) and hand.trigger > o.trigger_open)
                now_closed = (not was) if (down and not self._pressed.get(a.tool, False)) else was
                self._pressed[a.tool] = down
            if now_closed != was:
                cmd = spec.closed_command if now_closed else spec.open_command
                try:
                    self._guarded().command_end_effector(a.tool, [cmd])
                except MonitorRefused as e:
                    self._refuse(str(e), rep)
                    return
                self._closed[a.tool], self.gripper_command[a.tool] = now_closed, float(cmd)

    def tick(self, sample: Optional[PoseSample], now: float) -> TickReport:
        """One servo period. Sends one servo command for every arm that is moving or engaged; none when all
        stand (the caller lets the period pass with `robot.wait`)."""
        from roplay.skills.registry import MonitorRefused

        rep, t0 = TickReport(), time.perf_counter()
        fresh = sample is not None and now - sample.t <= self.stale_s
        if not fresh:
            rep.stale = True
            if any(a.engaged for a in self.arms.values()) or self.streaming:
                self.latched = self.latched or "the pose stream went stale"
            for a in self.arms.values():
                a.release()
        else:
            hands = {arm: sample.controllers.get(a.opt.hand) for arm, a in self.arms.items()}
            held = {arm: h is not None and h.clutch for arm, h in hands.items()}
            if self.latched and not any(held.values()):
                self.latched = None  # every clutch released on a fresh sample: the operator may engage again
            self._grippers(sample, rep)
            for arm, a in self.arms.items():
                if self.latched or not held[arm]:
                    a.release()
                elif not a.engaged:
                    a.engage(hands[arm], sample, a._sync(a._commanded()))
        names: List[str] = []
        q: List[float] = []
        for arm, a in self.arms.items():
            hand = sample.controllers.get(a.opt.hand) if (fresh and a.engaged) else None
            out = a.step(hand)
            if out is not None:
                names += a.joints
                q += [float(x) for x in out]
                rep.joint_speed = max(rep.joint_speed, float(np.abs(a.v).max()))
                rep.link_speed = max(rep.link_speed, a.link_speed)
                rep.lead_m, rep.clipped = max(rep.lead_m, a.lead_m), rep.clipped or a.clipped
            rep.engaged[arm] = a.engaged
        if rep.refused:
            return rep
        t1 = time.perf_counter()
        rep.compute_s = t1 - t0
        if not names:
            self._end_stream()
            return rep
        try:
            self._guarded().servo(names, q)
        except MonitorRefused as e:
            self._refuse(str(e), rep)
            return rep
        rep.send_s = time.perf_counter() - t1
        self.streaming = rep.sent = True
        return rep
