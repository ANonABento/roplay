"""Two-level joint speed cap: NEAR (a person is, or may be, within reach) and CLEAR (a person watch
positively sees nobody within the arm's reach plus a protective separation distance).

Opt-in and conservative (docs/research/two_cap_speed.md):
- no governor attached to a robot (every robot today) = the profile's one cap, exactly as before;
- the profile's two caps default to the same value (`control.max_joint_vel_clear_rad_s` unset = the
  near cap `control.max_joint_vel_rad_s`), so a governor changes nothing until robot-day numbers set them;
- NEAR whenever the watch is absent, unhealthy, stale, can't see far enough, or sees anything inside the
  clear radius; CLEAR only after the area has read positively clear for `clear_hold_s`;
- the cap the robot enforces each tick (`SpeedGovernor.limit`, the envelope) starts falling on the first
  control tick after the watch reports someone and falls at the measured braking rate to NEAR, so a
  move that follows it never brakes harder than the arm can;
- a path planned at the CLEAR cap is slowed onto the envelope by `Retimer`: the same path, later, never a
  jump or a short cut (a rehearsal's tube is a path tube, so it still holds).

The separation (ISO/TS 15066 speed and separation monitoring; v_h from ISO 13855):

    S_p = v_h (T_r + T_s) + v_r T_r + S_s + C + Z_d + Z_r

T_r: watch latency + one control tick; T_s, S_s: stop time / distance at the CLEAR cap (`StopModel`, the
worst link point); v_r: the worst link-point speed at the CLEAR cap; C: how far a hand or arm reaches past
the point the watch sees; Z_d, Z_r: detection and robot position uncertainty. CLEAR needs the nearest
person point further than `arm_reach_m + S_p` from the arm's shoulder, and the watch must see that far.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class StopModel:
    """How far and how long the arm takes to stop from a joint speed cap v (rad/s), at its worst link
    point. Model: the arm runs on for its tracking lag, then brakes at the measured rate; robot-day
    stops (`measured`) override it wherever they are worse."""

    brake_accel_rad_s2: float  # worst joint's braking (twin cases: 5 and 25; robot day measures it)
    tracking_lag_s: float  # the arm trails its command by this at speed, and runs on that long
    lever_m_per_rad: float  # worst link-point speed (m/s) per joint rad/s, every arm joint at the cap
    measured: Tuple[Tuple[float, float, float], ...] = ()  # (cap rad/s, stop distance m, stop time s)

    def _measured_at(self, v: float, k: int) -> float:
        """An upper bound from the measured stops: the next measured cap at or above v, else the
        fastest one scaled by (v / v_max)^2 (both stop terms grow no faster than that above v_max)."""
        if not self.measured:
            return 0.0
        above = [m for m in self.measured if m[0] >= v - 1e-9]
        if above:
            return min(above, key=lambda m: m[0])[k]
        top = max(self.measured, key=lambda m: m[0])
        return top[k] * (v / top[0]) ** 2

    def stop_time_s(self, v: float) -> float:
        return max(self.tracking_lag_s + v / self.brake_accel_rad_s2, self._measured_at(v, 2))

    def stop_distance_m(self, v: float) -> float:
        rad = v * self.tracking_lag_s + v * v / (2.0 * self.brake_accel_rad_s2)
        return max(self.lever_m_per_rad * rad, self._measured_at(v, 1))


@dataclass(frozen=True)
class Separation:
    """The SSM terms that aren't the robot's stop (see the module doc)."""

    person_speed_m_s: float = 1.6  # v_h, ISO 13855 when the person's speed isn't measured
    watch_latency_s: float = 0.10  # person appears -> the watch reports it (frame + processing)
    intrusion_m: float = 0.20  # C
    detect_unc_m: float = 0.10  # Z_d
    robot_unc_m: float = 0.05  # Z_r
    arm_reach_m: float = 1.10  # the arm (tool, paddle) reaches this far from its shoulder


def separation_m(stop: StopModel, sep: Separation, v: float, tick_s: float) -> float:
    """S_p for a joint speed cap v (rad/s)."""
    t_r = sep.watch_latency_s + tick_s
    return (sep.person_speed_m_s * (t_r + stop.stop_time_s(v)) + stop.lever_m_per_rad * v * t_r
            + stop.stop_distance_m(v) + sep.intrusion_m + sep.detect_unc_m + sep.robot_unc_m)


def clear_radius_m(stop: StopModel, sep: Separation, v: float, tick_s: float) -> float:
    """No person point closer than this to the shoulder for the cap v: the arm's reach + S_p."""
    return sep.arm_reach_m + separation_m(stop, sep, v, tick_s)


@dataclass(frozen=True)
class WatchReading:
    """One look of a person watch, distances from the arm's shoulder."""

    stamp: float  # when the sensors saw it (robot clock)
    nearest_m: float  # nearest person (any unexplained clump) point; inf = nobody seen
    covers_m: float  # the watch sees all round out to this distance (nobody beyond it is *seen*)
    healthy: bool = True
    detail: str = ""


Watch = Callable[[float], Optional[WatchReading]]


@dataclass
class SpeedGovernor:
    """The per-tick speed cap (rad/s, any joint). The robot checks every servo step against `limit`
    and calls `update(now)` once per control tick, after the command went out; planners read
    `limit_at(now)` (or `limit`) for the step they are about to ask for. Never above `clear`, never
    below `near`; `clear == near` (the default) keeps it at `near` whatever the watch says."""

    near: float
    clear: float
    stop: StopModel
    sep: Separation = field(default_factory=Separation)
    rate_hz: float = 100.0
    hold_s: float = 2.0  # near -> clear only after this long positively clear
    stale_s: float = 0.2  # a reading older than this is no reading
    watch: Optional[Watch] = None

    def __post_init__(self):
        if not 0 < self.near <= self.clear:
            raise ValueError(f"speed caps: need 0 < near ({self.near}) <= clear ({self.clear})")
        self.tick_s = 1.0 / self.rate_hz
        self.radius_m = clear_radius_m(self.stop, self.sep, self.clear, self.tick_s)
        self.decel = self.stop.brake_accel_rad_s2  # the envelope falls (and rises) no faster than this
        self.limit = self.near
        self.target, self.why = "near", "starting"
        self._t: Optional[float] = None
        self._clear_since: Optional[float] = None
        self.switches: List[Tuple[float, str, str]] = []  # (time, "near" | "clear", why)

    @classmethod
    def from_profile(cls, profile, watch: Optional[Watch] = None, clear: Optional[float] = None,
                     brake_accel: Optional[float] = None) -> "SpeedGovernor":
        """The profile's caps and stop numbers. `clear` / `brake_accel`: twin-only overrides (a faster
        simulated arm, the 5 / 25 rad/s^2 cases); the profile file is never written."""
        c, s = profile.control, profile.speed_caps
        stop = StopModel(brake_accel or s.brake_accel_rad_s2, s.tracking_lag_s, s.lever_m_per_rad,
                         tuple(tuple(m) for m in s.measured_stops))
        sep = Separation(s.person_speed_m_s, s.watch_latency_s, s.intrusion_m, s.detect_unc_m,
                         s.robot_unc_m, s.arm_reach_m)
        return cls(c.max_joint_vel_rad_s, clear if clear is not None else c.clear_cap(), stop, sep,
                   c.joint_servo_rate_hz, s.clear_hold_s, s.watch_stale_s, watch)

    def why_near(self, now: float) -> Optional[str]:
        """None when the watch positively sees the area clear right now; else why not."""
        if self.clear <= self.near:
            return "one cap (clear = near)"
        if self.watch is None:
            return "no person watch"
        try:
            r = self.watch(now)
        except Exception as e:  # a broken watch is no watch
            return f"person watch failed: {e}"
        if r is None:
            return "no reading from the person watch"
        if not r.healthy:
            return f"person watch unhealthy: {r.detail}"
        if not (math.isfinite(r.stamp) and 0.0 <= now - r.stamp <= self.stale_s):
            return f"person watch reading stale ({now - r.stamp:.2f} s)"
        if r.covers_m < self.radius_m:
            return f"the watch sees {r.covers_m:.2f} m, the clear radius is {self.radius_m:.2f} m"
        if not r.nearest_m > self.radius_m:
            return f"someone {r.nearest_m:.2f} m from the arm (clear radius {self.radius_m:.2f} m)"
        return None

    def update(self, now: float, elapsed: Optional[float] = None) -> float:
        """One control tick: read the watch, move the envelope one tick's worth of `decel` towards
        the target cap. `elapsed`: a longer step (an idle refresh, `limit_at`)."""
        why = self.why_near(now)
        if why is None:
            self._clear_since = now if self._clear_since is None else self._clear_since
            held = now - self._clear_since
            target = "clear" if held >= self.hold_s else "near"
            why = "clear" if target == "clear" else f"clear for {held:.1f} of {self.hold_s:.1f} s"
        else:
            self._clear_since, target = None, "near"
        if target != self.target:
            self.switches.append((now, target, why))
        self.target, self.why = target, why
        dv = self.decel * (self.tick_s if elapsed is None else elapsed)
        if target == "near":
            self.limit = max(self.near, self.limit - dv)
        else:
            self.limit = min(self.clear, self.limit + dv)
        self._t = now
        return self.limit

    def limit_at(self, now: float) -> float:
        """The cap for a step asked for now: the current envelope, refreshed first if no control tick
        updated it lately (an idle robot about to start)."""
        if self._t is None or now - self._t > 1.5 * self.tick_s:
            self.update(now, elapsed=max(self.tick_s, now - (self._t if self._t is not None else now)))
        return self.limit


def current_cap(robot) -> float:
    """The joint speed cap (rad/s) a robot enforces right now: its governor's envelope, or the
    profile's one cap when it has none (every robot unless a caller opts in)."""
    gov = getattr(robot, "speed_cap", None)
    return gov.limit_at(robot.now()) if gov is not None else robot.profile.control.max_joint_vel_rad_s


class Retimer:
    """Plays a planned joint path (one sample per control tick, planned at up to the CLEAR cap) at
    whatever the cap allows each tick: the same path, never faster than planned, slower when the
    cap drops. Speeds up again at most at `accel` (rad/s^2, worst joint).

        rt = Retimer(samples, rate_hz, accel=gov.decel)    # samples[0] = the command now
        while not rt.done:
            robot.servo(names, rt.next(current_cap(robot)))

    `link_step(q0, q1)` (optional, m): the largest link-point displacement between two poses; with
    `link_limit_m_s` the step is also slowed to keep every link point under that speed."""

    def __init__(self, path: Sequence[Sequence[float]], rate_hz: float, accel: float,
                 link_step: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
                 link_limit_m_s: Optional[float] = None):
        self.P = np.asarray(path, float)
        self.dt, self.accel = 1.0 / rate_hz, accel
        self.link_step, self.link_limit = link_step, link_limit_m_s
        self.s = 0.0  # where on the path (sample index, fractional)
        self.r = 0.0  # path samples per tick (1 = as planned)
        self.q = self.P[0].copy()
        self.n = len(self.P) - 1

    @property
    def done(self) -> bool:
        return self.s >= self.n - 1e-9

    def _at(self, s: float) -> np.ndarray:
        i = min(int(s), self.n - 1)
        return self.P[i] + (s - i) * (self.P[i + 1] - self.P[i])

    def _too_fast(self, q: np.ndarray, cap_step: float) -> float:
        """How many times too long the step to q is (<= 1: fine)."""
        over = float(np.max(np.abs(q - self.q))) / cap_step
        if self.link_step is not None and self.link_limit:
            over = max(over, self.link_step(self.q, q) / (self.link_limit * self.dt))
        return over

    def next(self, cap_rad_s: float) -> np.ndarray:
        if self.done:
            return self.P[-1].copy()
        cap_step = cap_rad_s * self.dt
        i = min(int(self.s), self.n - 1)
        w = float(np.max(np.abs(self.P[min(i + 1, self.n)] - self.P[i])))
        w = max(w, float(np.max(np.abs(self.P[min(i + 2, self.n)] - self.P[min(i + 1, self.n)]))), 1e-12)
        r = min(1.0, self.r + self.accel * self.dt * self.dt / w, self.n - self.s)
        q = self._at(self.s + r)
        if self._too_fast(q, cap_step) > 1.0 - 1e-9:  # over the cap: the longest step that fits, exactly
            lo, hi = 0.0, r                          # (so the speed rides the envelope down, no harder)
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if self._too_fast(self._at(self.s + mid), cap_step) <= 1.0 - 1e-9 else (lo, mid)
            r, q = lo, self._at(self.s + lo)
        self.s, self.r, self.q = self.s + r, r, q
        return q.copy()


def path_distance(path: np.ndarray, q: np.ndarray) -> float:
    """Worst-joint distance (rad) of q from the nearest sample of a path: RealG2's tube measure."""
    return float(np.min(np.max(np.abs(np.asarray(path) - np.asarray(q)), axis=1)))


def link_step_fn(model, joint_names: Sequence[str], body_prefixes: Sequence[str]):
    """link_step(q0, q1) for a MuJoCo model of the robot: the largest displacement (m) of any body
    origin / centre of mass named with one of the prefixes, between the two poses (forward kinematics
    on a private MjData; every other joint at the model's rest pose)."""
    import mujoco

    d = mujoco.MjData(model)
    adr = [int(model.jnt_qposadr[model.joint(j).id]) for j in joint_names]
    bodies = [b for b in range(model.nbody) if model.body(b).name.startswith(tuple(body_prefixes))]

    def points(q):
        d.qpos[adr] = q
        mujoco.mj_kinematics(model, d)
        return np.vstack([d.xpos[bodies], d.xipos[bodies]])

    def step(q0, q1) -> float:
        return float(np.max(np.linalg.norm(points(q1) - points(q0), axis=1)))

    return step
