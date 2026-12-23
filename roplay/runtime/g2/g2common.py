"""Shared helpers for the AgiBot G2 bring-up tools (run ON the robot's Thor).

    source ~/app/env.sh && python3 <tool>.py ...

Everything here talks to the vendor GDK (`agibot_gdk`, GDK 4.1.5, cp312) directly. No ROS,
no RRC. Facts these helpers rely on are recorded in docs/g2_robot.md.
"""

from __future__ import annotations

import math
import os
import sys
import time
from contextlib import contextmanager

import agibot_gdk as g
import motion_gate
from motion_gate import MotionStopped  # noqa: F401  (re-exported for the tools)

from g2math import (  # noqa: F401  (re-exported for the tools)
    ARM_L, ARM_R, BODY, ELBOW_J4_MAX, GRIPPER, GRIPPER_CLOSED, GRIPPER_M_PER_RAD, GRIPPER_OPEN, HARD_CEILING,
    HEAD, LIMIT_MARGIN, NEAR_VEL, RAMP_CEILING, VENDOR_CONTACT_SENSITIVITY_MIN, WRIST_DIAMOND, check_wrist_diamond,
    contact_detection_ok, gripper_angle_for_width, gripper_width_for_angle, pct, quat_to_mat, vendor_joint_vel,
)


DISCOVERY_S = 1.5  # s the DDS discovery is waited out by default after gdk_init (reads before it came back empty)


@contextmanager
def gdk(discovery_s: float = DISCOVERY_S):
    """The GDK, initialised, and released at the end. `discovery_s`: the fixed wait after gdk_init; a caller that
    polls for its own data (capture_view.wait_ready: the joints and the head camera's frames) passes 0 -- 12-15 Thor
    probe: Robot() / Camera() themselves block ~1.06 s and the data is there 20-40 ms after, so the 1.5 s sleep was
    half of every capture's 3.0 s."""
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise RuntimeError("gdk_init failed")
    try:
        if discovery_s > 0:
            time.sleep(discovery_s)  # DDS discovery; reads before this return empty
        yield g
    finally:
        # GDK 4.1.5 sometimes aborts inside gdk_release ("corrupted double-linked list")
        # after all work is done; harmless to the robot.
        g.gdk_release()


def joints(robot) -> dict[str, dict]:
    return {s["name"]: s for s in robot.get_joint_states()["states"]}


def positions(robot, names) -> list[float]:
    d = joints(robot)
    return [d[n]["position"] for n in names]


def safe_limits(robot) -> dict[str, tuple[float, float]]:
    lim = {}
    for n, v in robot.get_joint_limits().items():
        lo, hi = v["min"] + LIMIT_MARGIN, v["max"] - LIMIT_MARGIN
        if n.endswith("_joint4") and "_arm_" in n:
            hi = min(hi, ELBOW_J4_MAX)
        lim[n] = (lo, hi)
    return lim


class HalRefused(RuntimeError):
    """The HAL refused a servo command (joint_servo_control returned non-zero): the robot said no."""


class OutOfRange(RuntimeError):
    """A joint is outside its safe range before anything was sent: a person has to look."""


class StaleJoints(MotionStopped):
    """The joint states stopped updating while the arm was commanded to move (S7, RT-21): every 'measured' pose
    since is a guess. The gate is latched to STOP (a person looks) and the stream ends."""


def health(robot) -> list[str]:
    """Empty list = healthy. Anything else is a reason to stop commanding."""
    bad = []
    m = robot.get_motion_control_status()
    if m.error_code != 0:
        bad.append(f"motion_control error {m.error_code} '{m.error_msg}'")
    w = robot.get_whole_body_status()
    for k in ("left_arm_error", "right_arm_error", "waist_error", "lift_error", "neck_error",
              "left_end_error", "right_end_error"):
        if w.get(k, 0):
            bad.append(f"{k}={w[k]}")
    for k in ("left_arm_estop", "right_arm_estop"):
        if w.get(k):
            bad.append(k)
    # any other fault field a GDK update adds (a lift / chassis e-stop, a renamed error): non-zero is unhealthy,
    # never silently fine (audit RT-22). The chassis is left to the base's own checks (it never moves the arm)
    named = {"left_arm_error", "right_arm_error", "waist_error", "lift_error", "neck_error", "left_end_error",
             "right_end_error", "left_arm_estop", "right_arm_estop", "chassis_error"}
    for k, v in (w.items() if hasattr(w, "items") else ()):
        if k not in named and (k.endswith("_error") or k.endswith("_estop")) and v:
            bad.append(f"{k}={v}")
    for n, s in joints(robot).items():
        if s["error_code"]:
            bad.append(f"{n} error_code={s['error_code']}")
    return bad


def ramp_phrase(vel: float) -> str:
    """What the operator types at the console to run the stop test's ramp at `vel` rad/s."""
    return f"RAMP {vel:.2f} EMPTY"


class Servo:
    """100 Hz joint_servo_control streamer with clamping and a per-tick step cap.

    Starts from the MEASURED position of each joint; never jumps to an assumed pose.
    enable_low_latency stays False (True bypasses the controller's protections).

    Checks the motion gate every tick (motion_gate.py). PAUSE is for "it's about to hit something":
    - freeze at once where the arm IS (measured), not at the last command: at speed the arm runs
      ~25 mrad behind its command and would keep going until it got there;
    - clock() stops while held, so a trajectory timed with it carries on from where it froze;
    - RESUME eases back in over RESUME_RAMP_S (the clock and the step cap ramp up from ~0);
      an arm pushed > REANCHOR_RAD while held restarts from where it is, > REFUSE_RAD refuses
      (latched STOP: someone moved it, the task must be looked at again);
    - STOP freezes the same way, then raises MotionStopped.
    Every hold prints how late it was seen and how far the arm went after (stops[] keeps them).

    The step cap is never above MAX_VEL (g2math.NEAR_VEL: the profile's NEAR cap; today 0.3 rad/s), whatever
    max_vel asks or `max_step` is set to: send() clamps every tick's step to the ceiling. Two exceptions:
    - the operator-only session (`allow_session_cap`, RealG2 under ROPLAY_OPERATOR_ONLY=1 with the profile's
      class speeds; roplay.robot.speed_policy): this Servo's ceiling becomes the session's top class speed, under
      HARD_CEILING (2.0 rad/s, code, never config: the fastest passing stop test recorded);
    - operator-mode gestures under the vendor's own limits (`allow_vendor_caps`, user 12-12: RealG2 when
      roplay.runtime.g2.gesture_player's interlock passed): each joint's own ceiling, at most the maker's rating for it
      (g2math.vendor_joint_vel, never above the arm firmware's), and only in the operator-only session AND while the
      vendor's contact detection reads back ON at MEDIUM or more (read here, from the robot, when it is asked): a step
      is then clamped per joint (the whole step scaled by one factor: it keeps its direction);
    - the robot-day speed ramp's stop
    test (`allow_ramp`): only `stop_test.py` (the script next to this file, run as the main program), with
    its --ramp flag and the confirmation typed at the console, may raise one Servo's ceiling, up to
    RAMP_MAX_VEL (g2math.RAMP_CEILING, the vendor's fastest rated arm joint, a constant here, never config; above
    HARD_CEILING on purpose: it measures the stops that would lift it); that Servo then also needs a fresh dead-man
    (console heartbeat, no opt-out) on every tick (HB_TIMEOUT_S of grace after a RESUME, which forgets
    the heartbeat). Every other process stays at MAX_VEL. A target further
    than one capped step scales the whole step vector (every joint by the same factor), so the command
    keeps to the straight line towards it instead of bending as the near joints arrive first;
    `clipped` counts the ticks where that happened.

    Before anything moves (the constructor): the dead-man must be fresh (motion_gate.require_deadman,
    opt-out ROPLAY_NO_DEADMAN=1) and this process takes the one-mover lock (motion_gate.own_motion).
    `on_slack(slack_s)`, if set, is called each tick right after the command went out and before the
    wait for the next tick (logging that must not delay a command: MeasuredRecorder).
    `plan`, if set by the caller (stop_test.py --lookahead: the command runs ahead of its plan), is this tick's
    planned pose: a hold then also records how far the arm was behind the PLAN (`lag_plan`; logging only, the
    hold itself is unchanged).
    """

    RESUME_RAMP_S, REANCHOR_RAD, REFUSE_RAD, PROBE_S = 0.3, 0.02, 0.10, 0.6
    RESUME_STEP_FLOOR = 0.05  # A: right after RESUME the step cap starts at this share of the cap (then ramps)
    # the control_period sent to the HAL each tick, as a multiple of the servo period (12 ms at 100 Hz). Undocumented
    # vendor semantics (the HAL's interpolation window); the ~78 ms arm lag every lead / contact model was fitted on
    # was measured with it. Not tuned: never change it without re-fitting the lag (audit RT-19)
    HAL_PERIOD_FACTOR = 1.2
    # S7 / RT-21: joint states that stop updating while the command moves are stale. Unchanged (bit for bit) for
    # STALE_S (rounded up to whole ticks at this Servo's rate) while the command travelled >= STALE_TRAVEL_RAD
    # (worst joint) since they froze: a moving real arm's readings never repeat that long (single repeats are the
    # HAL being a tick late: g2math.joint_vel_fit drops them), and 10 mrad is far above the encoder's resolution
    # and the arm's start-from-rest delay. -> gate STOP (latched) + StaleJoints. RealG2 sets both from the profile
    # (runtime_checks); these are the standalone scripts' values (tests pin them equal)
    STALE_S = 0.10
    STALE_TRAVEL_RAD = 0.01
    MAX_VEL = NEAR_VEL  # rad/s, any joint: the rule (the profile's NEAR cap, mirrored in g2math)
    HARD_CEILING = HARD_CEILING  # rad/s: nothing raises a Servo past this (code, never config)
    SESSION_ENV = "ROPLAY_OPERATOR_ONLY"  # the one session flag allow_session_cap needs
    vel_ff = os.environ.get("ROPLAY_VEL_FF", "0") not in ("", "0", "off")  # see send(); default off
    SETTLE_BAND = 0.001  # rad: a hold has settled once within this of its furthest point (the rest is creep)
    # rad/s: the ceiling of the stop test's ramp override (code, never config): the vendor's fastest rated arm joint,
    # under the firmware's limit (g2math.RAMP_CEILING). Above HARD_CEILING on purpose: the ramp measures the stops that
    # are the evidence for raising HARD_CEILING (roplay.embodiment.profile.evidence_ceiling); no other process gets it
    RAMP_MAX_VEL = RAMP_CEILING
    RAMP_SCRIPT = "stop_test.py"  # the one program that may ask for it (allow_ramp)

    def __init__(self, robot, names, max_vel=NEAR_VEL, rate=100.0):
        motion_gate.require_deadman()
        motion_gate.wait_head()  # (12-11) an eyes look's head still turning back: the arms wait for it
        self.who = os.path.basename(sys.argv[0] or "motion") or "motion"  # shown as MOVING in the console
        motion_gate.own_motion(self.who)
        self.robot, self.names, self.rate = robot, list(names), rate
        self.max_step = min(max_vel, self.MAX_VEL) / rate
        self.__ramp = None  # rad/s: the stop test's ramp ceiling (allow_ramp), else None
        self.__session = None  # rad/s: the operator-only session's ceiling (allow_session_cap), else None
        self.__vendor = None  # [rad/s per joint]: the vendor's limits (allow_vendor_caps), else None
        self.opened_t = None  # perf_counter() of the last RESUME (the ramp's dead-man grace)
        lim = safe_limits(robot)
        self.lim = [lim[n] for n in self.names]
        self.cmd = positions(robot, self.names)
        for n, q, (lo, hi) in zip(self.names, self.cmd, self.lim, strict=False):
            if not lo - 1e-3 <= q <= hi + 1e-3:
                raise OutOfRange(f"{n} starts at {q:+.4f}, outside safe range [{lo:+.4f}, {hi:+.4f}]")
        self.prev_cmd = list(self.cmd)
        self.clipped = 0  # ticks where the target was further than one capped step
        self.on_slack = None
        self.t_next = time.perf_counter()
        self.late = []  # seconds each tick was late
        self.sent_t = []  # perf_counter() as each command went out (the gaps the HAL watchdog sees)
        self.held = None  # why the gate is holding the joints, or None
        self.paused_s, self.held_since, self.resume_t = 0.0, None, None  # for clock()
        self.probe = None  # measuring the stop after a hold
        self.stops = []  # one dict per hold: how late it was seen, how far the arm went after
        self.plan = None  # the caller's planned pose this tick, when it sends ahead of it (logging only)
        self.stale_s, self.stale_travel = self.STALE_S, self.STALE_TRAVEL_RAD  # (RealG2: the profile's)
        self._frozen = None  # (joint reading, ticks it has stayed the same, the command when it froze)
        self.frozen_max = 0  # most ticks in a row the readings stayed the same while the command moved

    @classmethod
    def _ramp_process(cls) -> bool:
        """True only in the stop test: the main program is RAMP_SCRIPT, the one next to this file."""
        main = getattr(sys.modules.get("__main__"), "__file__", None) or ""
        here = os.path.dirname(os.path.realpath(__file__))
        return (os.path.basename(sys.argv[0] or "") == cls.RAMP_SCRIPT and os.path.basename(main) == cls.RAMP_SCRIPT
                and os.path.dirname(os.path.realpath(main)) == here)

    def ceiling(self) -> float:
        """The step cap's ceiling (rad/s, any joint) this tick: MAX_VEL, the operator-only session's
        (allow_session_cap, while its flag is still set), or the ramp's in the stop test (never above RAMP_MAX_VEL).
        Every other ceiling never above HARD_CEILING."""
        r = self.__ramp
        if r is not None and self._ramp_process() and r <= self.RAMP_MAX_VEL:
            return min(r, self.RAMP_MAX_VEL)
        if (vc := self.vendor_caps()) is not None:
            return max(vc)
        v = self.__session
        if v is not None and self._session_flag():
            return min(v, self.HARD_CEILING)
        return min(self.MAX_VEL, self.HARD_CEILING)

    @classmethod
    def _session_flag(cls) -> bool:
        return os.environ.get(cls.SESSION_ENV, "").strip().lower() in ("1", "on", "true", "yes")

    def allow_session_cap(self, vel: float) -> None:
        """The operator-only session (ROPLAY_OPERATOR_ONLY=1; RealG2 passes the profile's top class speed): this
        Servo's ceiling becomes `vel`. Refused (ValueError) without the flag set in this process or above
        HARD_CEILING. Loud: printed every time. The flag unset later puts the ceiling back to MAX_VEL."""
        if not self._session_flag():
            raise ValueError(f"the session cap needs {self.SESSION_ENV}=1 in this process")
        if not 0.0 < vel <= self.HARD_CEILING:
            raise ValueError(f"session cap {vel} rad/s outside (0, {self.HARD_CEILING}]")
        self.__session = float(vel)
        print(f"[servo] OPERATOR-ONLY: this stream's step cap is {vel:.2f} rad/s (rule at NEAR {self.MAX_VEL}, "
              f"ceiling {self.HARD_CEILING})", flush=True)

    def vendor_caps(self):
        """The per-joint ceilings (rad/s, one per joint of this stream) under the vendor's limits while its session flag
        is still set, else None."""
        v = self.__vendor
        return list(v) if v is not None and self._session_flag() else None

    def allow_vendor_caps(self, caps) -> None:
        """Operator-mode gestures under the vendor's own limits (class doc; RealG2.use_vendor_limits): this Servo's
        ceiling becomes `caps` (rad/s, one per joint of the stream), None takes it away. Refused (ValueError) without
        the operator-only flag in this process, for a joint the maker's files do not rate, for a cap above its rating,
        or unless the vendor's contact detection reads back ON at MEDIUM or more right now
        (Robot.get_collision_detection_config). Loud: printed every time."""
        if caps is None:
            self.__vendor = None
            return
        if not self._session_flag():
            raise ValueError(f"the vendor's limits need {self.SESSION_ENV}=1 in this process")
        caps = [float(c) for c in caps]
        if len(caps) != len(self.names):
            raise ValueError(f"{len(caps)} vendor caps for {len(self.names)} joints")
        for n, c in zip(self.names, caps, strict=True):
            rated = vendor_joint_vel(n)
            if rated is None:
                raise ValueError(f"{n}: the maker's model files rate no speed for it")
            if not 0.0 < c <= rated + 1e-9:
                raise ValueError(f"{n}: vendor cap {c} rad/s outside (0, {rated}] (its rating)")
        cfg = self.robot.get_collision_detection_config()
        if (why := contact_detection_ok(getattr(cfg, "is_enabled", False), getattr(cfg, "sensitivity", None))):
            raise ValueError(f"the vendor's limits need its contact detection: {why}")
        self.__vendor = caps
        print(f"[servo] VENDOR LIMITS: per-joint step caps {', '.join(f'{c:g}' for c in caps)} rad/s (operator-only, "
              f"contact detection on at {int(cfg.sensitivity)}; HARD_CEILING {self.HARD_CEILING} not applied)",
              flush=True)

    def allow_ramp(self, vel: float, typed: str) -> None:
        """The robot-day ramp (stop_test.py --ramp --cap <vel>): this Servo's ceiling becomes `vel`. Refused
        (ValueError) unless called by RAMP_SCRIPT itself as the main program, 0.3 < vel <= RAMP_MAX_VEL, the
        operator typed ramp_phrase(vel) at the console, and a console's dead-man is fresh (no opt-out)."""
        caller = os.path.basename(sys._getframe(1).f_code.co_filename)
        if caller != self.RAMP_SCRIPT or not self._ramp_process():
            raise ValueError(f"the ramp override is the stop test's only ({self.RAMP_SCRIPT}), not {caller}")
        if not self.MAX_VEL < vel <= self.RAMP_MAX_VEL:
            raise ValueError(f"ramp cap {vel} rad/s outside ({self.MAX_VEL}, {self.RAMP_MAX_VEL}]")
        if typed != ramp_phrase(vel):
            raise ValueError(f"the confirmation typed was {typed!r}, not {ramp_phrase(vel)!r}")
        if (why := motion_gate.deadman(strict=True)):
            raise ValueError(f"the ramp needs the console's dead-man: {why}")
        self.__ramp = float(vel)
        self.max_step = float(vel) / self.rate
        print(f"[servo] RAMP: this stop test's step cap is {vel:.2f} rad/s (ceiling {self.RAMP_MAX_VEL}); "
              f"the dead-man is checked every tick", flush=True)

    def clock(self) -> float:
        """perf_counter() that stops while the gate holds and ramps back up after RESUME: time a
        trajectory with this and it carries on from where it froze, easing in."""
        now = time.perf_counter()
        if self.held_since is not None:
            return self.held_since - self.paused_s
        if self.resume_t is not None:
            tau, ramp = now - self.resume_t, self.RESUME_RAMP_S
            if tau < ramp:  # clock rate 0 -> 1 linearly: elapsed = tau^2 / 2T
                return self.resume_t - self.paused_s + tau * tau / (2 * ramp)
            self.paused_s += ramp / 2
            self.resume_t = None
        return now - self.paused_s

    def _clamp(self, q):
        return [min(max(x, lo), hi) for x, (lo, hi) in zip(q, self.lim, strict=False)]

    def _close(self, gate, now):
        q = positions(self.robot, self.names)
        at = motion_gate.closed_at()
        seen_ms = (time.time() - at) * 1e3 if at else float("nan")
        speed = max(abs(a - b) for a, b in zip(self.cmd, self.prev_cmd, strict=False)) * self.rate
        lag = max(abs(a - b) for a, b in zip(self.cmd, q, strict=False))
        self.held_since = now
        self.cmd = self._clamp(q)
        self.probe = {"t0": now, "q0": q, "peak": 0.0, "t_peak": 0.0, "seen_ms": seen_ms, "speed": speed,
                      "lag": lag, "kind": gate[0], "trace": []}
        if self.plan is not None:  # (lookahead: the arm behind its plan, which the command runs ahead of)
            self.probe["lag_plan"] = max(abs(a - b) for a, b in zip(self.plan, q, strict=False))
        print(f"[gate] HOLD {gate[0]}: {gate[1]} -- seen {seen_ms:.0f} ms after the gate closed, commanded "
              f"{speed:.2f} rad/s, arm {lag * 1e3:.1f} mrad behind its command; holding where it is", flush=True)

    def _probe_tick(self, now):
        p = self.probe
        q = positions(self.robot, self.names)
        d = max(abs(a - b) for a, b in zip(q, p["q0"], strict=False))
        p["trace"].append((now - p["t0"], d))
        if d > p["peak"]:
            p["peak"], p["t_peak"] = d, now - p["t0"]
        if now - p["t0"] >= self.PROBE_S:
            self._finish_probe()

    def _finish_probe(self):
        p, self.probe = self.probe, None
        r = {k: p[k] for k in ("kind", "seen_ms", "speed", "lag", "lag_plan") if k in p}
        # settled: the first moment within SETTLE_BAND of the furthest point (12-08: with a payload the arm creeps
        # the last ~1-3 mrad over ~0.6 s after a standstill pause; the stop itself is the travel, kept in full)
        settle = next((t for t, d in p["trace"] if d >= p["peak"] - self.SETTLE_BAND), p["t_peak"])
        r.update(travel_mrad=p["peak"] * 1e3, settle_ms=settle * 1e3, creep_ms=p["t_peak"] * 1e3)
        self.stops.append(r)
        print(f"[gate] stopped: {r['travel_mrad']:.1f} mrad past where the hold was seen, last moving "
              f"{r['settle_ms']:.0f} ms after it (at {r['speed']:.2f} rad/s)", flush=True)

    def _open(self, now):
        q = positions(self.robot, self.names)
        moved = max(abs(a - b) for a, b in zip(q, self.cmd, strict=False))
        held_s = now - self.held_since
        self.paused_s += held_s
        if self.probe is not None:  # resumed within PROBE_S: keep what was measured
            self._finish_probe()
        self.held_since, self.resume_t, self.opened_t = None, now, now
        if moved > self.REFUSE_RAD:
            why = f"arm moved {moved * 1e3:.0f} mrad while paused: look, then RESET"
            motion_gate.stop(why)
            raise MotionStopped(why)
        if moved > self.REANCHOR_RAD:  # pushed: carry on from where it is, at the capped speed
            self.cmd = self._clamp(q)
        print(f"[gate] open again after {held_s:.1f} s ({moved * 1e3:.1f} mrad off the hold point); easing in "
              f"over {self.RESUME_RAMP_S:.1f} s", flush=True)

    def stale_ticks(self) -> int:
        """Ticks of unchanged joint readings (while the command moves) that count as a stale state topic."""
        return max(2, math.ceil(self.stale_s * self.rate - 1e-9))

    def _check_fresh(self, cmd) -> None:
        """S7: the joints as read right after this tick's command (one GDK read, ~0.03 ms). Readings identical for
        stale_ticks() in a row while the command travelled >= stale_travel since they froze: the state topic is
        stale -> the gate latched to STOP, StaleJoints. A gate hold (the command stands still) never trips it."""
        q = tuple(positions(self.robot, self.names))
        f = self._frozen
        if f is None or q != f[0] or list(cmd) == list(self.prev_cmd):  # fresh, or the command stands still (rest,
            self._frozen = (q, 0, list(cmd))                           # a hold): only moving ticks count
            return
        n = f[1] + 1
        self._frozen = (q, n, f[2])
        travel = max((abs(a - b) for a, b in zip(cmd, f[2], strict=False)), default=0.0)
        if travel < self.stale_travel:
            return
        self.frozen_max = max(self.frozen_max, n)
        if n >= self.stale_ticks():
            why = (f"joint states stale: unchanged for {n} ticks ({n / self.rate * 1e3:.0f} ms) while the command "
                   f"moved {travel * 1e3:.0f} mrad (a stalled state topic, or the arm held fast) -- the arm's real "
                   f"pose is unknown; look, then RESET")
            print(f"[servo] STOPPED: {why}", flush=True)
            motion_gate.stop(why)
            raise StaleJoints(why)

    def send(self, target):
        motion_gate.active(self.who)
        gate = motion_gate.state()
        now = time.perf_counter()
        if gate != self.held:
            if gate and self.held is None:
                self._close(gate, now)
            elif not gate:
                self._open(now)
            else:
                print(f"[gate] HOLD {gate[0]}: {gate[1]}", flush=True)
            self.held = gate
        # the ramp: a fresh dead-man on every tick (no opt-out). A RESUME (rearm) forgets the heartbeat: the
        # console's next one arrives within HB_TIMEOUT_S, while the step cap still eases in (RESUME_RAMP_S)
        grace = self.opened_t is not None and now - self.opened_t < motion_gate.HB_TIMEOUT_S
        if self.__ramp is not None and not gate and not grace and (why := motion_gate.deadman(strict=True)):
            motion_gate.stop(f"ramp: {why}")  # latched: held below like any STOP, then MotionStopped
            gate = motion_gate.state() or ("stop", f"ramp: {why}")
            self._close(gate, now)
            self.held = gate
        if gate:
            target = self.cmd
        step = min(self.max_step, self.ceiling() / self.rate)  # (max_step set from outside: never above it)
        if self.resume_t is not None and not gate:
            step *= max(self.RESUME_STEP_FLOOR, min(1.0, (now - self.resume_t) / self.RESUME_RAMP_S))
        d = [min(max(t, lo), hi) - c for c, t, (lo, hi) in zip(self.cmd, target, self.lim, strict=False)]
        big = max((abs(x) for x in d), default=0.0)
        k = 1.0 if big <= step else step / big  # one factor for every joint: the step keeps its direction
        if (vc := self.vendor_caps()) is not None:  # (the vendor's limits: each joint under its own, same one factor)
            f = step / (self.ceiling() / self.rate)  # (the ease-in after a RESUME and max_step, as a share)
            k = min([k] + [f * v / self.rate / abs(x) for x, v in zip(d, vc, strict=False) if abs(x) > 1e-12])
        if k < 1.0 and not gate:
            self.clipped += 1
        out = [c + x * k for c, x in zip(self.cmd, d, strict=False)]
        # velocity feed-forward (ROPLAY_VEL_FF=1, default off): the commanded step as the joint's target speed.
        # Unset, the joint PD damps toward zero speed and trails by ~kv/kp (30/400 = 75 ms, 12-08). On a hold the
        # step is zero (the command was reset to the arm), so the sent speed is zero there.
        vel = [(o - c) * self.rate for o, c in zip(out, self.cmd, strict=False)] if (self.vel_ff and not gate) else None
        self.prev_cmd, self.cmd = self.cmd, out
        req = g.JointServoControlReq()
        req.control_period = self.HAL_PERIOD_FACTOR / self.rate
        req.joint_names = self.names
        req.joint_positions = out
        if vel is not None:
            req.joint_velocities = vel
        if self.robot.joint_servo_control(req) != 0:
            why = "joint_servo_control returned non-zero (the HAL refused the command)"
            print(f"[servo] STOPPED: {why}", flush=True)  # S8: why the arm stopped
            raise HalRefused(why)
        self.sent_t.append(time.perf_counter())
        self._check_fresh(out)
        if self.probe is not None:
            self._probe_tick(now)
        self.t_next += 1.0 / self.rate
        if self.on_slack is not None:  # seconds left before the next tick is due
            self.on_slack(self.t_next - time.perf_counter())
        now = time.perf_counter()
        self.late.append(max(0.0, now - self.t_next))
        if self.t_next > now:
            time.sleep(self.t_next - now)
        else:
            self.t_next = now  # fell behind; don't try to catch up with a burst
        if gate and gate[0] != "pause":  # stop, or start (nothing should be running)
            if self.probe is not None:  # finish measuring the stop before the script ends
                while self.probe is not None:
                    self.robot.joint_servo_control(req)
                    time.sleep(1.0 / self.rate)
                    self._probe_tick(time.perf_counter())
            raise MotionStopped(gate[1])
