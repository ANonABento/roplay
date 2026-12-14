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
worst link point: the larger of lag + braking and an even deceleration over the whole stop, from the measured
stops); v_r: the worst link-point speed at the CLEAR cap; C: how far a hand or arm reaches past the point the
watch sees; Z_d, Z_r: detection and robot position uncertainty. CLEAR needs the nearest
person point further than `arm_reach_m + S_p` from the arm's shoulder, and the watch must see that far.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from roplay.embodiment.profile import speed_ceiling


@dataclass(frozen=True)
class StopModel:
    """How far and how long the arm takes to stop from a joint speed cap v (rad/s), at its worst link
    point -- what the separation distance assumes, NOT what the governor commands (that is
    `SpeedGovernor.decel`, the envelope's slow-down rate). The larger of two models:
    - lag + braking: the arm runs on for its tracking lag, then brakes at `brake_accel_rad_s2`;
    - an even deceleration `even_decel_rad_s2` over the whole stop (None: not used): the real stops averaged
      0.9-2.5 rad/s^2 over the stop (docs/research/arm_lag_fit.md), less than the lag + peak braking says.
    Robot-day stops (`measured`) override both wherever they are worse."""

    brake_accel_rad_s2: float  # braking after the lag (twin what-ifs: 5 and 25; the profile: the measured peaks)
    tracking_lag_s: float  # the arm trails its command by this at speed, and runs on that long
    lever_m_per_rad: float  # worst link-point speed (m/s) per joint rad/s, every arm joint at the cap
    measured: Tuple[Tuple[float, float, float], ...] = ()  # (cap rad/s, stop distance m, stop time s)
    even_decel_rad_s2: Optional[float] = None  # an even decel over the whole stop (the profile: 1.0)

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
        t = self.tracking_lag_s + v / self.brake_accel_rad_s2
        if self.even_decel_rad_s2:
            t = max(t, v / self.even_decel_rad_s2)
        return max(t, self._measured_at(v, 2))

    def stop_angle_rad(self, v: float) -> float:
        """The worst joint's travel after a stop from v (the model, without the measured rows)."""
        rad = v * self.tracking_lag_s + v * v / (2.0 * self.brake_accel_rad_s2)
        if self.even_decel_rad_s2:
            rad = max(rad, v * v / (2.0 * self.even_decel_rad_s2))
        return rad

    def stop_distance_m(self, v: float) -> float:
        return max(self.lever_m_per_rad * self.stop_angle_rad(v), self._measured_at(v, 1))


@dataclass(frozen=True)
class Separation:
    """The SSM terms that aren't the robot's stop (see the module doc)."""

    person_speed_m_s: float = 1.6  # v_h, ISO 13855 when the person's speed isn't measured
    watch_latency_s: float = 0.10  # person appears -> the watch reports it (frame + processing)
    intrusion_m: float = 0.20  # C. ASSUMED until robot day
    detect_unc_m: float = 0.10  # Z_d. ASSUMED until robot day
    robot_unc_m: float = 0.05  # Z_r. ASSUMED until robot day
    arm_reach_m: float = 1.10  # the arm (tool, paddle) reaches this far from its shoulder. ASSUMED until robot day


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


LINK_START = 1.25  # x lever x near: where the falling link limit starts (lever is a 300-pose worst case)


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
    hold_s: float = 2.0  # near -> clear only after this long positively clear. ASSUMED until robot day
    stale_s: float = 0.2  # a reading older than this is no reading. ASSUMED until robot day
    watch: Optional[Watch] = None
    # link-point speed limit at NEAR (m/s, `speed_caps.near_link_speed_m_s`; None: joint caps only). At NEAR
    # every link point stays under it; at CLEAR there is none. In between it follows the envelope (below)
    near_link: Optional[float] = None
    # the envelope's slow-down (and speed-up) rate, rad/s^2: what the governor COMMANDS, so it must stay within
    # what the arm can follow (`speed_caps.envelope_decel_rad_s2`). None: the stop model's braking (twin tests)
    envelope_decel: Optional[float] = None

    def __post_init__(self):
        if not 0 < self.near <= self.clear:
            raise ValueError(f"speed caps: need 0 < near ({self.near}) <= clear ({self.clear})")
        self.tick_s = 1.0 / self.rate_hz
        self.radius_m = clear_radius_m(self.stop, self.sep, self.clear, self.tick_s)
        # the envelope falls (and rises) no faster than this: commanded, kept apart from the stop model's numbers
        self.decel = self.envelope_decel if self.envelope_decel is not None else self.stop.brake_accel_rad_s2
        self.lever = self.stop.lever_m_per_rad
        # The link-point limit (near_link set): `_link` m/s, None above NEAR. On the way down it takes over once
        # the joint envelope is at NEAR, starting from LINK_START x lever x near (above any link speed the NEAR
        # joint cap allows: no step), and falls by decel x L / near per second to near_link. Where it binds a
        # link point moves faster than L / near per joint rad/s, so the joint speed it leaves falls no faster
        # than decel: the arm never brakes harder than the joint envelope would make it. Up: the reverse.
        self._link_top = LINK_START * self.lever * self.near
        self._link: Optional[float] = self.near_link
        self.limit = self.near
        self.target, self.why = "near", "starting"
        self._t: Optional[float] = None
        self._clear_since: Optional[float] = None
        self.switches: List[Tuple[float, str, str]] = []  # (time, "near" | "clear", why)

    @classmethod
    def from_profile(cls, profile, watch: Optional[Watch] = None, clear: Optional[float] = None,
                     brake_accel: Optional[float] = None) -> "SpeedGovernor":
        """The profile's caps and stop numbers. `clear` / `brake_accel`: twin-only overrides (a faster
        simulated arm, the 5 / 25 rad/s^2 cases: it brakes and slows down at that rate, the real arm's
        even-decel stop doesn't apply to it); the profile file is never written."""
        c, s = profile.control, profile.speed_caps
        measured = tuple(tuple(m) for m in s.measured_stops)
        if brake_accel:
            stop, envelope = StopModel(brake_accel, s.tracking_lag_s, s.lever_m_per_rad, measured), brake_accel
        else:
            stop = StopModel(s.stop_brake_rad_s2, s.tracking_lag_s, s.lever_m_per_rad, measured,
                             s.stop_even_decel_rad_s2)
            envelope = s.envelope_decel_rad_s2
        sep = Separation(s.person_speed_m_s, s.watch_latency_s, s.intrusion_m, s.detect_unc_m,
                         s.robot_unc_m, s.arm_reach_m)
        return cls(c.max_joint_vel_rad_s, clear if clear is not None else c.clear_cap(), stop, sep,
                   c.joint_servo_rate_hz, s.clear_hold_s, s.watch_stale_s, watch, s.near_link_speed_m_s, envelope)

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
        dt = self.tick_s if elapsed is None else elapsed
        dv = self.decel * dt
        # the link limit's rate: decel x L / near. The exponent capped (12-12): after an idle spell > ~42 s
        # (`limit_at`'s catch-up step) exp() overflowed and the next glide raised; the link envelope is clipped to
        # [near_link, _link_top] either way, so any k past their ratio gives the same envelope
        k = math.exp(min(self.decel * dt / self.near, 50.0))
        if target == "near":
            if self.limit > self.near:
                self.limit = max(self.near, self.limit - dv)
            elif self.near_link:
                self._link = max(self.near_link, (self._link_top if self._link is None else self._link) / k)
        else:
            if self.near_link and self._link is not None and self._link < self._link_top:
                self._link = min(self._link_top, self._link * k)  # (the joint envelope waits at NEAR)
            else:
                self._link = None
                self.limit = min(self.clear, self.limit + dv)
        self._t = now
        return self.limit

    @property
    def link_limit(self) -> Optional[float]:
        """The link-point speed limit (m/s) this tick: near_link at NEAR, none above it (the joint envelope
        is the limit there), the ramp in between (see __post_init__). None without near_link."""
        return self._link if self.near_link else None

    def limit_at(self, now: float) -> float:
        """The cap for a step asked for now: the current envelope, refreshed first if no control tick
        updated it lately (an idle robot about to start)."""
        if self._t is None or now - self._t > 1.5 * self.tick_s:
            self.update(now, elapsed=max(self.tick_s, now - (self._t if self._t is not None else now)))
        return self.limit


def current_cap(robot) -> float:
    """The joint speed cap (rad/s, any joint) a robot enforces right now: its governor's envelope; without one, the
    session's top class speed under the operator-only flag (`robot.operator_only`, roplay.robot.speed_policy), else
    the profile's NEAR cap (every robot unless a caller opts in). Never above the code's hard ceiling."""
    from roplay.robot import speed_policy

    gov = getattr(robot, "speed_cap", None)
    if gov is not None:
        return min(gov.limit_at(robot.now()), speed_ceiling(robot.profile))
    if getattr(robot, "operator_only", False):
        return speed_policy.session_top(robot.profile)
    return speed_policy.near_cap(robot.profile)


def current_link_limit(robot) -> Optional[float]:
    """The link-point speed limit (m/s) a robot enforces right now, None for none: its governor's (NEAR:
    `near_link`, CLEAR: none), or the profile's `speed_caps.near_link_speed_m_s` without a governor (every
    robot is at NEAR then: demo 1). None while the robot plays under the vendor's own limits (`robot.vendor_caps`
    set: RealG2.use_vendor_limits, an operator-mode gesture with the vendor's contact detection on, user 12-12)."""
    if getattr(robot, "vendor_caps", None) is not None:
        return None
    gov = getattr(robot, "speed_cap", None)
    if gov is not None:
        gov.limit_at(robot.now())
        return gov.link_limit
    if getattr(robot, "operator_only", False):  # (the operator-only session flag: its own, profile-set limit)
        return robot.profile.speed_caps.operator_link_speed_m_s
    return robot.profile.speed_caps.near_link_speed_m_s


class Retimer:
    """Plays a planned joint path (one sample per control tick, planned at up to the CLEAR cap) at
    whatever the cap allows each tick: the same path, never faster than planned, slower when the
    cap drops. Speeds up again at most at `accel` (rad/s^2, worst joint).

        rt = Retimer(samples, rate_hz, accel=gov.decel,    # samples[0] = the command now
                     link_step=robot_link_step(robot, names))
        while not rt.done:
            robot.servo(names, rt.next(current_cap(robot), current_link_limit(robot)))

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

    def next(self, cap_rad_s: float, link_limit_m_s="as set") -> np.ndarray:
        """The next command. `link_limit_m_s`: this tick's link-point limit (m/s; None: none), in place of
        the one given at construction (a governor's, which falls and rises with its envelope)."""
        if link_limit_m_s != "as set":
            self.link_limit = link_limit_m_s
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


def arm_joint_sets(profile) -> Tuple[Tuple[str, ...], ...]:
    """Each arm's own joints (the profile's arms), for LinkSpeed's measure of an arm carried by a moving torso."""
    arms = getattr(profile, "arms", None) or {}
    return tuple(tuple(a.joints) for a in arms.values())


class LinkSpeed:
    """Link-point displacement (m) between poses, by forward kinematics on a private MjData of the
    robot's MuJoCo model (the twin's, or RealG2's mirror). The points: every body moved by the commanded
    joints (the bodies below them in the tree: links, flange, gripper and fingers), each body's origin,
    centre of mass and geom centres. Joints not in the command stand where `qpos` has them (a body above
    the commanded joints only turns the whole chain, which changes no distance).

    THE one measure of link-point speed (robot 12-12: the talk session's `thinking` was timed at 0.92 m/s and refused
    by the player's check at 1.153 m/s, against 1.0): the timing (roplay.factory.gesture, roplay.motion.timing via
    link_planner) and every check (the gesture player's check_plan, the robot's per-tick link_violation) use this
    class, made by `link_speed_for` / `for_profile` with the robot's arms. A step's displacement is the larger of
    - every commanded joint moving together, in the world (a torso that bends carries the hands with it: a bow);
    - each arm's own joints alone, when a commanded joint carries that arm (a torso): the hand's motion relative to
      the torso. The torso and the arms are separate drives that can lag each other; a torso that happens to move
      the other way on the plan must not hide an arm that is fast on its own (thinking: 0.92 in the world, 1.153
      relative to the torso, at the same tick).
    With no arms given (`LinkSpeed(model)`) the first alone.

        ls = LinkSpeed.for_profile(robot.m, robot.profile)
        ls.step(names, q0, q1, robot.d.qpos)        # m, the largest displacement of any point
        ls.path_steps(names, Q, robot.d.qpos)       # m per consecutive pair of rows of Q
    """

    def __init__(self, model, arms: Sequence[Sequence[str]] = ()):
        import mujoco

        self._mj = mujoco
        self.m = model
        self.d = mujoco.MjData(model)
        self.arms = tuple(tuple(a) for a in arms)
        self._sets: dict = {}
        self._parts: dict = {}
        self._last: dict = {}  # {names: (q, points)}: the last step's end, reused by step()

    @classmethod
    def for_profile(cls, model, profile) -> "LinkSpeed":
        """The measure with the profile's arms (the class doc)."""
        return cls(model, arm_joint_sets(profile))

    def parts(self, names: Sequence[str]) -> List[Tuple[Tuple[str, ...], np.ndarray]]:
        """The (joints, their columns in `names`) the measure takes the larger of (class doc): all of `names`; then
        each arm's own columns when another commanded joint lies above that arm in the tree (it carries it)."""
        key = tuple(names)
        if key not in self._parts:
            m = self.m
            out = [(key, np.arange(len(key)))]
            for arm in self.arms:
                cols = [k for k, n in enumerate(key) if n in arm]
                if not cols or len(cols) == len(key):
                    continue
                root = min((int(m.jnt_bodyid[m.joint(key[k]).id]) for k in cols))

                def above(b: int, root=root) -> bool:  # b is root or one of its ancestors
                    x = root
                    while True:
                        if x == b:
                            return True
                        if x == 0:
                            return False
                        x = int(m.body_parentid[x])

                if any(above(int(m.jnt_bodyid[m.joint(n).id])) for k, n in enumerate(key) if k not in cols):
                    out.append((tuple(key[k] for k in cols), np.array(cols, int)))
            self._parts[key] = out
        return self._parts[key]

    def _set(self, names: Sequence[str]):
        key = tuple(names)
        if key not in self._sets:
            m = self.m
            ids = [m.joint(n).id for n in names]
            adr = np.array([int(m.jnt_qposadr[i]) for i in ids], int)
            roots = {int(m.jnt_bodyid[i]) for i in ids}

            def moved(b: int) -> bool:
                while True:
                    if b in roots:
                        return True
                    if b == 0:
                        return False
                    b = int(m.body_parentid[b])

            bodies = np.array([b for b in range(m.nbody) if moved(b)], int)
            geoms = np.array([g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in set(bodies.tolist())], int)
            self._sets[key] = (adr, bodies, geoms)
        return self._sets[key]

    def _points(self, adr, bodies, geoms, q) -> np.ndarray:
        self.d.qpos[adr] = q
        self._mj.mj_kinematics(self.m, self.d)
        return np.vstack([self.d.xpos[bodies], self.d.xipos[bodies], self.d.geom_xpos[geoms]])

    def step(self, names: Sequence[str], q0, q1, qpos=None) -> float:
        """The largest displacement (m) of any moved point from pose q0 to q1 (the joints `names`; the class doc's
        measure)."""
        if qpos is not None:
            self.d.qpos[:] = qpos
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        worst = 0.0
        for key, cols in self.parts(names):
            adr, bodies, geoms = self._set(key)
            a, b = q0[cols], q1[cols]
            last = self._last.get(key)
            if qpos is None and last is not None and np.array_equal(last[0], a):
                p0 = last[1]  # (the stream's previous step ended here: one FK per tick)
            else:
                p0 = self._points(adr, bodies, geoms, a)
            p1 = self._points(adr, bodies, geoms, b)
            self._last[key] = (b.copy(), p1)
            if len(p1):
                worst = max(worst, float(np.max(np.linalg.norm(p1 - p0, axis=1))))
        return worst

    def path_steps(self, names: Sequence[str], Q, qpos=None) -> np.ndarray:
        """step() between each consecutive pair of rows of Q ((K, J)): (K-1,) metres."""
        if qpos is not None:
            self.d.qpos[:] = qpos
        Q = np.asarray(Q, float)
        self._last = {}
        out = np.zeros(max(0, len(Q) - 1))
        if len(Q) < 2:
            return out
        for key, cols in self.parts(names):
            adr, bodies, geoms = self._set(key)
            if not len(bodies):
                continue
            P = np.array([self._points(adr, bodies, geoms, q) for q in Q[:, cols]])
            out = np.maximum(out, np.max(np.linalg.norm(np.diff(P, axis=0), axis=2), axis=1))
        return out


def link_speed_for(robot) -> Optional[LinkSpeed]:
    """The robot's LinkSpeed (made once, kept on the robot), or None for a robot without a MuJoCo model
    (FakeRobot): no link-point check there."""
    m = getattr(robot, "m", None)
    if m is None:
        return None
    ls = robot.__dict__.get("_link_speed")
    if ls is None or ls.m is not m:
        ls = LinkSpeed.for_profile(m, getattr(robot, "profile", None))
        robot.__dict__["_link_speed"] = ls
    return ls


def link_planner(robot, names: Sequence[str]):
    """For a planner timing a move of `names` on `robot` now: (steps(Q) -> metres per row pair, limit m/s),
    or None when no link limit applies (CLEAR, or none set) or the robot has no model. The other joints
    stand where the robot has them now -- but a moved arm's gripper may open or close while the move runs (the
    grab's reach opens the fingers as it goes, a separate command): each step is the largest of the gripper as it is
    now and at GRIP_SAMPLES openings from shut to fully open (the linkage moves the fingertips along and across: the
    worst opening for a move can be anywhere in between.
    Twin 12-13 shelf pick: a reach timed with the fingers as they were at 0.243 m/s was checked with them open at
    0.251, over the 0.25 limit)."""
    lim = current_link_limit(robot)
    ls = link_speed_for(robot) if lim else None
    if ls is None:
        return None
    qpos = np.array(robot_qpos(robot), float)
    names = list(names)
    poses = [qpos] + _gripper_ends(robot, names, qpos)
    if len(poses) == 1:
        return (lambda Q: ls.path_steps(names, Q, qpos)), float(lim)

    def steps(Q):
        return np.max([ls.path_steps(names, Q, q) for q in poses], axis=0)
    return steps, float(lim)


GRIP_SAMPLES = 5  # openings (shut .. fully open, evenly) a moved arm's gripper is counted at by link_planner


def _gripper_ends(robot, names: Sequence[str], qpos: np.ndarray) -> List[np.ndarray]:
    """qpos with the parallel gripper of every arm that has a joint in `names` at each of GRIP_SAMPLES openings, shut
    to fully open (shared.max_opening): those that differ from qpos ([] for no such arm or gripper)."""
    profile, m = getattr(robot, "profile", None), getattr(robot, "m", None)
    arms = getattr(profile, "arms", None) or {}
    if m is None or not arms:
        return []
    from roplay.motion.shared import max_opening
    from roplay.motion.stance import set_gripper

    out = []
    for f in np.linspace(0.0, 1.0, GRIP_SAMPLES):
        q = qpos.copy()
        for arm in arms.values():
            ee = getattr(arm, "end_effector", None)
            if ee not in getattr(profile, "end_effectors", {}) or not set(arm.joints) & set(names):
                continue
            try:
                set_gripper(m, q, profile, ee, float(f) * max_opening(profile, ee))
            except Exception:  # noqa: BLE001 -- not a parallel gripper the model can set: as it is
                continue
        if not np.allclose(q, qpos):
            out.append(q)
    return out


def robot_qpos(robot):
    """The robot's joint state in its model (the twin's live state; RealG2's mirror, not re-read)."""
    d = getattr(robot, "_d", None)
    if d is None:
        d = robot.d
    return d.qpos


def link_violation(robot, names: Sequence[str], prev: Sequence[float], target: Sequence[float], dt: float,
                   tol: float = 0.0) -> Optional[str]:
    """The robot's own per-tick link-point check (SimRobot, RealG2): why the step prev -> target is too fast
    for the link limit in force (current_link_limit), or None. A robot without a model or a limit: None."""
    lim = current_link_limit(robot)
    if not lim:
        return None
    ls = link_speed_for(robot)
    if ls is None:
        return None
    d = ls.step(names, prev, target, robot_qpos(robot))
    if d > lim * dt * (1.0 + tol) + 1e-9:
        return (f"a link point moves {d * 1e3:.2f} mm in {dt * 1e3:.0f} ms ({d / dt:.3f} m/s): exceeds the "
                f"{lim:g} m/s link speed")
    return None


LINK_SHARE = 0.98  # of the link limit: a planned tick steps no more (the robot's check refuses > 1.0 x)


def vendor_step_violations(caps, current, target, dt: float) -> List[str]:
    """The per-joint step rule under the vendor's own limits (RealG2.use_vendor_limits): joints of `target` that move
    faster than their own cap in `caps` ({joint: rad/s}) over dt seconds; a joint without a cap may not move at all."""
    out = []
    for n in target:
        c = caps.get(n)
        d = float(target[n]) - float(current[n])
        lim = (0.0 if c is None else float(c)) * dt + 1e-9
        if abs(d) > lim:
            out.append(f"{n} step {d:+.4f} rad in {dt * 1e3:.0f} ms exceeds {lim:.4f}"
                       + ("" if c is not None else " (no vendor limit for it)"))
    return out


def link_move_ticks(robot, names: Sequence[str], q0: Sequence[float], q1: Sequence[float], ticks: int,
                    shape: Callable[[float], float]) -> int:
    """For a blocking straight joint move q0 -> q1 in `ticks` servo ticks, command k at q0 + shape(k / ticks)
    (q1 - q0): the tick count that keeps every link point under LINK_SHARE of the link limit in force
    (`ticks` itself when none applies or it already does)."""
    plan = link_planner(robot, names)
    if plan is None or ticks < 1:
        return ticks
    steps_of, lim = plan
    a0, a1 = np.asarray(q0, float), np.asarray(q1, float)
    for _ in range(4):  # (the move's shape is fixed: one rescale lands it; a few for rounding)
        u = np.array([shape(min(1.0, k / ticks)) for k in range(ticks + 1)])
        worst = float(np.max(steps_of(a0 + u[:, None] * (a1 - a0)))) * robot.profile.control.joint_servo_rate_hz
        if worst <= LINK_SHARE * lim + 1e-12:
            break
        ticks = int(math.ceil(ticks * worst / (LINK_SHARE * lim) * 1.001))
    return ticks


def robot_link_step(robot, names: Sequence[str]):
    """Retimer's `link_step` for a move of `names` on `robot`: link_step(q0, q1) in metres, the other joints
    where the robot has them when it is called; None for a robot without a model."""
    ls = link_speed_for(robot)
    if ls is None:
        return None
    names = list(names)
    return lambda q0, q1: ls.step(names, q0, q1, robot_qpos(robot))
