"""The skill registry: manifests from a folder -> decider tools -> a guarded run (Track E).

    from roplay.skills.registry import SkillRegistry
    reg = SkillRegistry.load()                       # configs/skill_manifests/*.yaml (pick_rldx: an example)
    reg.names()                                      # ["stack_cups", ...]
    reg.tool_specs()                                 # {name: roplay.orchestrator.tools.ToolSpec} for a ToolBox
    reg.schemas()                                    # the same function-calling dicts ToolBox.schemas() makes
    r = reg.run("stack_cups", robot, {"item": obj}, {"item": "cup_0"})   # -> Receipt

Loading reads YAML only: a skill's code (and a policy's weights) is imported the first time it runs
(roplay.models.registry.Lazy, the model slots' pattern). `run` never raises for a skill's own trouble:
- a reflex hold (`Interrupted`) comes back as a `stopped` receipt, the arm holding where it is;
- a command the guard refuses (over the speed cap, outside the safe ranges or the manifest's joints, past the
  time limit, a robot that isn't healthy) ends the run as `failed`, stage "monitor": refused, never slowed;
- any other exception is a `failed` receipt, stage "error".
A safety stop (`SafetyViolation`) and an operator stop (`MotionStopped` ...) still go up: they mean "stop".

The guard (`GuardedRobot`) is the first line only. The backend's own checks stay as they are and stay the
last word: the twin's and RealG2's `servo` (safe ranges, the 0.3 rad/s rule, on the robot the motion gate,
dead-man, link speed and one-mover lock). What the guard cannot promise is in docs/research/skill_factory.md.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import yaml

from roplay.embodiment.profile import ParallelGripperSpec
from roplay.models.registry import Lazy, resolve_target
from roplay.orchestrator.tools import TOOLS, Arg, ToolSpec
from roplay.robot.interface import Interrupted, Robot
from roplay.robot.safety import position_violations, step_violations
from roplay.skills.manifest import (ActionChunk, ManifestError, Observation, Policy, SkillContext, SkillManifest,
                                    parse_manifest)
from roplay.storage.schemas import PerceivedObject, Receipt

MANIFEST_DIR = Path(__file__).resolve().parents[2] / "configs" / "skill_manifests"
BUILTIN = frozenset(t.name for t in TOOLS)  # the toolbox's own tools: a skill may not take their names
# stops that are not the skill's to report (by name, as RealG2.NO_RECOVER: their modules need the GDK)
STOPS = frozenset({"SafetyViolation", "MotionStopped", "MotionOwned", "HalRefused", "OutOfRange"})
HEALTH_EVERY = 10  # servo ticks between health checks (10 Hz at the G2's 100 Hz)
Watch = Callable[[Sequence[str], Sequence[float]], Optional[str]]  # (joints, targets) -> why not, or None


class MonitorRefused(RuntimeError):
    """The guard refused a command: nothing was sent for it and the run ends (failed, stage "monitor")."""


def _is_stop(e: BaseException) -> bool:
    return bool({c.__name__ for c in type(e).__mro__} & STOPS)


is_stop = _is_stop  # public name (the factory gate uses it)


class GuardedRobot:
    """The robot a skill is handed. Reads pass through. Commands: `servo`, `end_servo`, `command_end_effector`,
    `wait` (+ say / set_led). Every servo tick is checked BEFORE it is sent (see `servo`); a refusal raises
    MonitorRefused and that tick is not sent. Blocking moves and the base are not a skill's to command."""

    _READS = ("now", "health", "joint_positions", "commanded_positions", "end_effector_state", "base_pose",
              "camera_frame", "lidar_scan", "say", "set_led",
              "vendor_caps")  # (a read: the per-joint vendor limits the robot runs under, or None -- SimRobot, RealG2)

    def __init__(self, robot: Robot, manifest: SkillManifest, watches: Sequence[Watch] = ()):
        P = robot.profile
        self._r, self._m, self._watches = robot, manifest, tuple(watches)
        self.profile = P
        c = manifest.commands
        joints: List[str] = []
        for j in c.joints:
            joints += list(P.arms[j[4:]].joints) if j.startswith("arm:") else [j]
        self.joints = joints
        self.cap = min(c.max_joint_vel_rad_s or P.control.max_joint_vel_rad_s, P.control.max_joint_vel_rad_s)
        self.dt = 1.0 / P.control.joint_servo_rate_hz
        self._allowed, self._ees = set(joints), set(c.end_effectors)
        self._last: Dict[str, float] = {}  # the last target asked per joint in this stream
        self.ticks, self.waited, self.top_speed = 0, 0.0, 0.0
        self.refused: Optional[str] = None

    def __getattr__(self, name: str):
        if name in GuardedRobot._READS:
            return getattr(self._r, name)
        raise AttributeError(f"a skill can't use robot.{name}: it reads the robot and commands only through "
                             f"servo / command_end_effector")

    # --- not a skill's to command ---------------------------------------------------------------------------
    def _no(self, what: str):
        self._refuse(f"{what} is not allowed in a skill: it commands only through servo / command_end_effector")

    def move_joints(self, *a, **k):
        self._no("move_joints")

    def move_base_to(self, *a, **k):
        self._no("move_base_to")

    def shift_base(self, *a, **k):
        self._no("shift_base")

    # --- the guard ------------------------------------------------------------------------------------------
    def _refuse(self, why: str) -> None:
        self.refused = why
        raise MonitorRefused(why)

    def elapsed(self) -> float:
        """Time the skill has spent commanding or waiting (a PAUSE's hold inside the backend doesn't count)."""
        return self.ticks * self.dt + self.waited

    def _time(self) -> None:
        if self.elapsed() > self._m.commands.timeout_s:
            self._refuse(f"ran past its time limit ({self._m.commands.timeout_s:g} s)")

    def servo(self, names: Sequence[str], positions: Sequence[float]) -> None:
        """One tick. Checked before it is sent, in this order: the time limit; the robot's health (every
        HEALTH_EVERY ticks); only the manifest's joints; finite numbers; the profile's safe ranges and coupled
        limits; the step against the speed cap (from the last target asked, or the standing command for a new
        stream); the caller's watches. Then the backend's own `servo` (its checks, the gate, the reflex)."""
        names, q = list(names), [float(x) for x in positions]
        self._time()
        if self.ticks % HEALTH_EVERY == 0 and (bad := self._r.health()):
            self._refuse("the robot is not healthy: " + "; ".join(map(str, bad)))
        if len(names) != len(q):
            self._refuse(f"{len(names)} joints but {len(q)} targets")
        if extra := [n for n in names if n not in self._allowed]:
            self._refuse(f"joints not in the manifest's commands: {', '.join(extra)}")
        if not all(math.isfinite(x) for x in q):
            self._refuse("a target is not a finite number")
        if new := [n for n in names if n not in self._last]:
            self._last.update(zip(new, self._r.commanded_positions(new), strict=True))
        target = dict(zip(names, q, strict=True))
        if bad := position_violations(self.profile, {**self._last, **target}):
            self._refuse("; ".join(bad))
        if bad := step_violations(self.profile, self._last, target, self.dt, self.cap):
            self._refuse(f"asked for more than {self.cap:g} rad/s: " + "; ".join(bad))
        for w in self._watches:
            if why := w(names, q):
                self._refuse(str(why))
        self.top_speed = max(self.top_speed, max(abs(target[n] - self._last[n]) for n in names) / self.dt)
        self._r.servo(names, q)
        self._last.update(target)
        self.ticks += 1

    def end_servo(self) -> None:
        self._r.end_servo()
        self._last = {}

    def wait(self, dt: float) -> None:
        self._time()
        self._r.wait(dt)
        self.waited += max(0.0, float(dt))

    def command_end_effector(self, name: str, command: Sequence[float]) -> None:
        self._time()
        cmd = [float(x) for x in command]
        if name not in self._ees:
            self._refuse(f"end effector {name!r} is not in the manifest's commands")
        if not all(math.isfinite(x) for x in cmd):
            self._refuse(f"{name}: a command is not a finite number")
        spec = self.profile.end_effectors.get(name)
        if isinstance(spec, ParallelGripperSpec):
            lo, hi = sorted((spec.open_command, spec.closed_command))
            if len(cmd) != 1 or not lo - 1e-9 <= cmd[0] <= hi + 1e-9:
                self._refuse(f"{name}: command {cmd} outside [{lo}, {hi}]")
        self._r.command_end_effector(name, cmd)

    def summary(self) -> Dict[str, Any]:
        return {"ticks": self.ticks, "top_speed_rad_s": round(self.top_speed, 4), "cap_rad_s": self.cap,
                "refused": self.refused}


class PolicyLate(RuntimeError):
    """The policy's next chunk did not come in time: the last target was held past the manifest's timeout (or the
    first chunk never came). The run ends (failed, stage "latency"); `timing` is the runner's record."""

    def __init__(self, why: str, timing: Mapping[str, Any]):
        super().__init__(why)
        self.timing = dict(timing)


EPS = 1e-9


def _tick_at(t: float, dt: float) -> int:
    """The servo tick boundary nearest time t (ties up), as the recorder takes the physics step nearest k / fps."""
    return int(math.floor(t / dt + 0.5 + 1e-9))


def interp_knots(times: np.ndarray, values: np.ndarray, t: float) -> np.ndarray:
    """Piecewise-linear value at time t through knots (times ascending, values (n, joints)); held before the first
    knot and after the last."""
    if t <= times[0] + EPS:
        return values[0].copy()
    if t >= times[-1] - EPS:
        return values[-1].copy()
    i = int(np.searchsorted(times, t, side="right")) - 1
    a = (t - times[i]) / (times[i + 1] - times[i])
    return values[i] + a * (values[i + 1] - values[i])


class _Track:
    """Joint targets over policy time for one chunk: knots through which the stream runs in straight lines."""

    def __init__(self, names: Sequence[str], times, values):
        self.names = list(names)
        self.times = np.asarray(times, float)
        self.values = np.asarray(values, float).reshape(len(self.times), len(self.names))

    @property
    def end(self) -> float:
        return float(self.times[-1])

    def at(self, t: float) -> np.ndarray:
        return interp_knots(self.times, self.values, t)


class _Blend:
    """Cross-fade from `old` to `new` over [t0, t1] (the same joints); `new` from t1 on."""

    def __init__(self, old: _Track, new: _Track, t0: float, t1: float, end: float):
        self.names, self.old, self.new, self.t0, self.t1, self._end = new.names, old, new, t0, t1, end

    @property
    def end(self) -> float:
        return self._end

    def at(self, t: float) -> np.ndarray:
        if t >= self.t1:
            return self.new.at(t)
        w = max(0.0, (t - self.t0) / (self.t1 - self.t0))
        a = self.old.at(t)
        return a + w * (self.new.at(t) - a)


def run_policy(policy: Policy, ctx: SkillContext, *, latency_mode: Optional[str] = None) -> Receipt:
    """The closed loop: observation in, a chunk of joint targets out, streamed at the servo rate, again.

    Time. Policy time starts (0) at the servo tick where the first chunk starts to play. A chunk asked for at policy
    step n (time n / rate_hz) holds targets for steps n+1 .. n+K: q[k] at (n + k + 1) / rate_hz. Each servo tick
    sends the straight-line value between those knots at the tick's end time, so any rate up to the servo rate
    works (30 Hz on 100 Hz: knots 3.33 ticks apart); for a rate that divides the servo rate this is the old
    "spread each step over its ticks". An observation is taken at the tick boundary nearest its step's time
    (within half a tick), and `Observation.t` is its policy time. An end-effector command of step k is sent after
    the tick that reaches step k's time.

    Synchronous (the manifest's defaults: no latency): the next chunk is asked for when `execute` steps of the
    current one have played, and replaces it there. Asynchronous (manifest `policy`: latency_s / latency_mode;
    rule in PolicySpec): asked for `lead` steps early, while the current chunk plays on; it takes over at the
    execute boundary or on arrival if later: its steps already in the past are dropped, and the stream goes in a
    straight line from the current target to its next step (or cross-fades over `blend_steps`). An end-effector
    command in a dropped step is sent at the switch if it differs from the last one sent. Chunks are asked for
    every `execute` steps (the first chunk's turn starts at 0, the others' at anchor + lead), whatever a reply's
    lateness. With nothing left to play the last target is held (sent every tick: no gap) and policy time stands
    still, so the chunk that ends the hold goes on from where the arm is (no catch-up jump); held longer than
    `hold_timeout_s`, the run fails (PolicyLate). Latency: "declared" = latency_s of sim time per call (the call runs synchronously: the twin stays
    deterministic), "measured" = the call's wall time as sim time, "real" = the call runs on a worker thread while
    the stream goes on (`registry.run(real=True)` always uses it). Every tick is checked by the guard as before.
    `slew_frac` > 0 (manifest `policy`): a tick's step is cut to slew_frac x the guard's speed cap per joint, so a
    target the policy puts too far ahead is followed at that speed instead of refused (a learned policy's absolute
    targets are never exactly on the arm), and to slew_frac x the link-point speed limit in force where the robot
    has one; the caps and the guard's own check are unchanged. Default 0: off.
    The receipt's `data.policy_timing` holds what happened (calls, latencies, late replies, holds, the largest
    step between two ticks)."""
    import time as _time

    r, m = ctx.robot, ctx.manifest
    spec, joints = m.policy, list(r.joints)
    mode = latency_mode or spec.latency_mode
    dt = 1.0 / r.profile.control.joint_servo_rate_hz
    h = 1.0 / spec.rate_hz
    lead = spec.lead_steps()
    timing: Dict[str, Any] = {"mode": mode, "rate_hz": spec.rate_hz, "lead_steps": lead, "latency_s": spec.latency_s,
                              "calls": 0, "act_wall_s": [], "latency_ticks": [], "late": 0, "max_late_s": 0.0,
                              "hold_ticks": 0, "max_hold_s": 0.0, "switches": 0, "ticks": 0, "first_wait_s": 0.0,
                              "max_step_rad": 0.0, "max_servo_gap_ms": 0.0}
    slew_step = None
    if spec.slew_frac > 0:
        cap = float(getattr(r, "cap", r.profile.control.max_joint_vel_rad_s))
        slew_step = spec.slew_frac * cap * dt
        timing.update(slew_frac=spec.slew_frac, slew_ticks=0, max_slew_lag_rad=0.0)
        from roplay.robot.speed_cap import current_link_limit, robot_link_step

        inner = getattr(r, "_r", r)
        link_steps: Dict[tuple, Any] = {}
    policy.reset(ctx)
    ctx.doing("policy")
    last = dict(zip(joints, r.commanded_positions(joints), strict=True))  # the target in force per joint
    sent_ee: Dict[str, List[float]] = {}
    observe = getattr(policy, "observe", None)
    pool = None
    if mode == "real":
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(1, thread_name_prefix=f"policy-{m.name}")

    def summary() -> Dict[str, Any]:
        out = dict(timing)
        w = out.pop("act_wall_s")
        lt = out.pop("latency_ticks")
        out["act_wall_s"] = ({"min": round(min(w), 4), "median": round(float(np.median(w)), 4), "max": round(max(w), 4)}
                             if w else None)
        out["latency_s_seen"] = ({"min": round(min(lt) * dt, 4), "max": round(max(lt) * dt, 4)} if lt else None)
        out["max_step_rad"] = round(out["max_step_rad"], 6)
        out["max_servo_gap_ms"] = round(out["max_servo_gap_ms"], 2)
        for k in ("first_wait_s", "max_late_s", "max_hold_s"):
            out[k] = round(out[k], 4)
        return out

    def ask(tau: float, j: int) -> Dict[str, Any]:
        """Observe now (tick boundary j, policy time tau) and ask for a chunk; when it arrives depends on the mode."""
        obs = Observation(
            t=tau, joints=dict(zip(joints, r.joint_positions(joints), strict=True)), commanded=dict(last),
            end_effectors={e: r.end_effector_state(e) for e in m.commands.end_effectors},
            frames={c: r.camera_frame(c) for c in m.needs.cameras}, objects=dict(ctx.objects), args=dict(ctx.args),
            ee_commanded={e: list(v) for e, v in sent_ee.items()})
        x = observe(obs) if observe is not None else obs
        timing["calls"] += 1

        def call():
            w0 = _time.perf_counter()
            c = policy.act(x)
            return c, _time.perf_counter() - w0

        if pool is not None:
            return {"fut": pool.submit(call), "req": j}
        chunk, wall = call()
        timing["act_wall_s"].append(wall)
        lat = spec.latency_s if mode == "declared" else wall
        return {"chunk": chunk, "req": j, "arrive": j + max(0, math.ceil(lat / dt - 1e-6))}

    def arrived(p: Dict[str, Any], j: int) -> bool:
        if "fut" in p:
            if not p["fut"].done():
                return False
            chunk, wall = p.pop("fut").result()  # (an exception in act goes up here)
            timing["act_wall_s"].append(wall)
            p["chunk"], p["arrive"] = chunk, j
        return j >= p["arrive"]

    state: Dict[str, Any] = {"track": None, "done": False, "ok": True, "chunk": None, "ee": [], "next": None}

    def install(p: Dict[str, Any], anchor: int, j: int, first: bool = False) -> None:
        """Chunk p (asked for at policy step `anchor`) takes over at tick boundary j. Its nominal turn is the
        `execute` steps from its boundary (anchor + lead; the first chunk: 0), so the next one is asked for at
        anchor + execute (first: execute - lead): a request every `execute` steps, whatever this one's lateness."""
        chunk = p["chunk"]
        if not isinstance(chunk, ActionChunk):
            raise MonitorRefused(f"the policy returned {type(chunk).__name__}, not an ActionChunk")
        names = list(chunk.joints)
        q = np.asarray(chunk.q, float).reshape(-1, len(names)) if len(names) else np.zeros((0, 0))
        if len(q) > spec.horizon:
            raise MonitorRefused(f"a chunk of {len(q)} steps, over the manifest's horizon ({spec.horizon})")
        if not len(q) and not chunk.done:
            raise MonitorRefused("the policy returned an empty chunk without saying it is done")
        timing["latency_ticks"].append(p["arrive"] - p["req"])
        s = j * dt
        tk = (anchor + 1 + np.arange(len(q))) * h
        keep = tk > s + 1e-6
        here = np.asarray([last.get(n, y) for n, y in zip(names, q[0], strict=True)] if len(q) else [], float)
        # (a joint outside the manifest: the guard refuses it on the first tick)
        new = _Track(names, np.r_[s, tk[keep]], np.vstack([here[None], q[keep]]) if len(q) else np.zeros((1, 0)))
        old = state["track"]
        if spec.blend_steps and old is not None and old.names == names and keep.any():
            raw = _Track(names, np.r_[anchor * h, tk], np.vstack([here[None], q]))
            new = _Blend(old, raw, s, s + spec.blend_steps * h, end=float(tk[-1]))
        if old is not None:
            timing["switches"] += 1
        # end-effector commands: a dropped step's command now (if it changes anything), the rest at their steps
        events = []
        for e, cmds in chunk.ee.items():
            dropped = None
            for k, c in enumerate(cmds[: len(q)]):
                if c is None:
                    continue
                if keep[k]:
                    events.append((float(tk[k]), e, [float(x) for x in c]))
                else:
                    dropped = [float(x) for x in c]
            if dropped is not None and sent_ee.get(e) != dropped:
                r.command_end_effector(e, dropped)
                sent_ee[e] = dropped
        state.update(track=new, done=bool(chunk.done), chunk=chunk, ee=sorted(events, key=lambda x: x[0]))
        if not chunk.done:
            e_steps = min(spec.execute, len(q))
            state["next"] = max(anchor + (0 if first else lead) + e_steps - lead, math.ceil(s / h - 1e-6))
        else:
            state["next"] = None

    w_last = None
    try:
        # the first chunk: nothing moves until it arrives (no stream yet: wait, don't hold)
        p = ask(0.0, 0)
        waited = 0
        while not arrived(p, waited):
            if waited * dt > spec.first_timeout_s:
                raise PolicyLate(f"the policy's first chunk didn't come within {spec.first_timeout_s:g} s",
                                 summary())
            r.wait(dt)
            waited += 1
        timing["first_wait_s"] = waited * dt
        p["req"], p["arrive"] = -waited, 0  # policy time 0 = here, where the first chunk starts to play
        install(p, 0, 0, first=True)
        pend: Optional[Dict[str, Any]] = None
        # j: policy ticks (policy time = j dt; it stands still while the last target is held, so a chunk that
        # arrives after a hold goes on from where the arm is); k: servo ticks (latency is counted in these)
        j, k, hold0 = 0, 0, None
        while True:
            tau = j * dt
            nxt = state["next"]
            # at the end of what there is to play (policy time stands still there): whatever is due now is due
            stuck = (j + 1) * dt > state["track"].end + 1e-6 and not state["done"]
            if pend is None and nxt is not None and (j >= _tick_at(nxt * h, dt) or stuck):
                pend = ask(tau, k)
                pend["anchor"] = nxt
                state["next"] = None
            if pend is not None and arrived(pend, k) and (j >= _tick_at((pend["anchor"] + lead) * h, dt) or stuck):
                late = j * dt - (pend["anchor"] + lead) * h
                if late > dt / 2 + 1e-9:
                    timing["late"] += 1
                    timing["max_late_s"] = max(timing["max_late_s"], late)
                install(pend, pend["anchor"], j)
                pend, hold0 = None, None
            track = state["track"]
            if state["done"] and tau >= track.end - 1e-6:
                break
            t_end = (j + 1) * dt
            holding = t_end > track.end + 1e-6 and not state["done"]
            if holding:  # nothing left to play: hold the last target (sent every tick: the stream goes on)
                hold0 = k if hold0 is None else hold0
                held = (k + 1 - hold0) * dt
                timing["hold_ticks"] += 1
                timing["max_hold_s"] = max(timing["max_hold_s"], held)
                if held > spec.hold_timeout_s + 1e-9:
                    raise PolicyLate(f"the policy's next chunk was late: held the last target {held:.2f} s "
                                     f"(limit {spec.hold_timeout_s:g} s)", summary())
            q = track.at(t_end)
            names = track.names
            prev = np.asarray([last.get(n, x) for n, x in zip(names, q, strict=True)], float)
            if len(q):
                timing["max_step_rad"] = max(timing["max_step_rad"], float(np.abs(q - prev).max()))
                if slew_step is not None:  # follow the policy's target no faster than slew_frac x the cap
                    d = q - prev
                    over = float(np.abs(d).max())
                    if over > slew_step:
                        timing["slew_ticks"] += 1
                        timing["max_slew_lag_rad"] = max(timing["max_slew_lag_rad"], over - slew_step)
                        q = prev + np.clip(d, -slew_step, slew_step)
                    lim = current_link_limit(inner)
                    step_m = link_steps.get(tuple(names)) if lim else None
                    if lim and step_m is None and tuple(names) not in link_steps:
                        step_m = link_steps[tuple(names)] = robot_link_step(inner, names)
                    if step_m is not None:  # and no link point faster than the link limit in force (the robot's own check)
                        moved = float(step_m(prev, q))
                        room = spec.slew_frac * lim * dt
                        if moved > room:
                            timing["slew_ticks"] += over <= slew_step
                            q = prev + (q - prev) * (room / moved)
                w = _time.perf_counter()
                if w_last is not None:
                    timing["max_servo_gap_ms"] = max(timing["max_servo_gap_ms"], (w - w_last) * 1e3)
                r.servo(names, [float(x) for x in q])
                w_last = _time.perf_counter()
                last.update(zip(names, (float(x) for x in q), strict=True))
            else:
                r.wait(dt)
            timing["ticks"] += 1
            while state["ee"] and state["ee"][0][0] <= t_end + 1e-6:
                _, e, c = state["ee"].pop(0)
                r.command_end_effector(e, c)
                sent_ee[e] = c
            k += 1
            j += 0 if holding else 1
    finally:
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
    chunk = state["chunk"]
    r.end_servo()
    return ctx.receipt("done" if chunk.ok else "failed", chunk.say or f"{m.name}: finished.",
                       None if chunk.ok else "policy", **{**chunk.data, "policy_timing": summary()})


class SkillRegistry:
    def __init__(self, manifests: Sequence[SkillManifest] = ()):
        self._m: Dict[str, SkillManifest] = {}
        self._impl: Dict[str, Lazy] = {}
        for m in manifests:
            self.register(m)

    # --- loading --------------------------------------------------------------------------------------------
    @classmethod
    def load(cls, directory: str | Path = MANIFEST_DIR) -> "SkillRegistry":
        """Every *.yaml in `directory` (files starting with "_" are skipped; a missing folder is an empty
        registry). A bad manifest raises ManifestError naming the file and the field."""
        reg, d = cls(), Path(directory)
        for p in sorted(d.glob("*.yaml")) if d.is_dir() else []:
            if p.name.startswith("_"):
                continue
            try:
                data = yaml.safe_load(p.read_text())
            except yaml.YAMLError as e:
                raise ManifestError(f"{p}: not valid YAML ({e})") from None
            m = parse_manifest(data, str(p))
            if m.name != p.stem:
                raise ManifestError(f"{p}: name {m.name!r} != file name {p.stem!r}")
            reg.register(m, where=str(p))
        return reg

    def register(self, m: SkillManifest, impl: Any = None, where: str = "manifest") -> None:
        """Add a skill. `impl` (tests, hand wiring): the Skill / Policy itself instead of the manifest's entry."""
        if m.name in BUILTIN:
            raise ManifestError(f"{where}: name {m.name!r} is one of the toolbox's own tools ({', '.join(sorted(BUILTIN))})")
        if m.name in self._m:
            raise ManifestError(f"{where}: duplicate skill name {m.name!r}")
        if m.safety.guards:  # the action library's guard names, each valid for this mode
            from roplay.library import load_guards

            guards = load_guards()
            if bad := [g for g in m.safety.guards if g not in guards or m.safety.mode not in guards[g].modes]:
                raise ManifestError(f"{where}: safety.guards {bad} unknown or not for mode {m.safety.mode} "
                                    f"(configs/library/actions/_guards.yaml)")
        self._m[m.name] = m
        self._impl[m.name] = Lazy((lambda: impl) if impl is not None else (lambda: self._make(m)), m.name)

    @staticmethod
    def _make(m: SkillManifest):
        """The manifest's entry, imported now: a Skill / Policy instance, or a class / factory called with the
        manifest (so a policy finds its weights)."""
        obj = resolve_target(m.entry)
        if isinstance(obj, type) or not hasattr(obj, "act" if m.kind == "policy" else "run"):
            obj = obj(m)
        return obj

    make = _make  # public name (the factory gate uses it)

    # --- listing --------------------------------------------------------------------------------------------
    def names(self) -> List[str]:
        return sorted(self._m)

    def __contains__(self, name: str) -> bool:
        return name in self._m

    def __len__(self) -> int:
        return len(self._m)

    def manifest(self, name: str) -> SkillManifest:
        return self._m[name]

    def loaded(self, name: str) -> bool:
        """Has the skill's code been imported yet (it is on the first run)?"""
        return self._impl[name].loaded

    def tool_specs(self, embodiment_id: Optional[str] = None) -> Dict[str, ToolSpec]:
        """What a ToolBox adds to its `specs`: one ToolSpec per skill (only those verified on `embodiment_id`,
        when given: the decider is not offered a skill this robot can't run)."""
        return {n: ToolSpec(n, m.summary, tuple(Arg(a.name, a.kind, a.desc) for a in m.args))
                for n, m in sorted(self._m.items()) if embodiment_id is None or embodiment_id in m.verified_embodiments}

    def schemas(self, choices: Optional[Callable[[str], Optional[List[str]]]] = None,
                embodiment_id: Optional[str] = None) -> List[dict]:
        """Function-calling schemas in ToolBox.schemas()'s shape. `choices(kind)`: the toolbox's enum for an
        argument kind (ToolBox.choices); as there, items stay free text."""
        out = []
        for t in self.tool_specs(embodiment_id).values():
            props, req = {}, []
            for a in t.args:
                p: Dict[str, Any] = {"type": "string", "description": a.desc}
                ch = choices(a.kind) if choices is not None else None
                if ch and a.kind != "item":
                    p["enum"] = ch
                props[a.name] = p
                req.append(a.name)
            out.append({"type": "function", "function": {"name": t.name, "description": t.desc, "parameters": {
                "type": "object", "properties": props, "required": req}}})
        return out

    # --- running --------------------------------------------------------------------------------------------
    def check(self, name: str, robot: Robot, objects: Mapping[str, PerceivedObject], args: Mapping[str, str], *,
              real: bool = False, rehearsal: Optional[Mapping[str, Any]] = None,
              holding: Optional[str] = None, scene: Any = None) -> Optional[str]:
        """Why `name` may not start on `robot` now (None: it may). Nothing moves and nothing is imported."""
        if name not in self._m:
            return f"No skill {name!r}. Skills: {', '.join(self.names()) or 'none'}."
        m, P = self._m[name], robot.profile
        for a in m.args:
            if a.name not in args:
                return f"{name} needs {a.name!r}."
            if a.kind == "item" and not isinstance(objects.get(a.name), PerceivedObject):
                return f"{name} needs the object for {a.name!r} ({args[a.name]}): look first."
        ver = m.verified_on(P.embodiment_id)
        if ver is None:
            return (f"{name} is not verified on {P.embodiment_id} (only on "
                    f"{', '.join(sorted(m.verified_embodiments))}).")
        if miss := [c for c in m.needs.cameras if c not in P.cameras]:
            return f"{name} needs cameras this robot doesn't have: {', '.join(miss)}."
        if m.needs.scene and scene is None:
            return f"{name} plans on the scene (the table, the bin, the items) and was given none: look first."
        if m.needs.hand == "empty" and holding:
            return f"{name} needs an empty hand; holding {holding}."
        if m.needs.hand == "holding" and not holding:
            return f"{name} needs something in the hand; it is empty."
        c = m.commands
        if bad := [j for j in c.joints if (j[4:] not in P.arms if j.startswith("arm:") else j not in P.joints)]:
            return f"{name}'s manifest names joints this robot doesn't have: {', '.join(bad)}."
        if bad := [e for e in c.end_effectors if e not in P.end_effectors]:
            return f"{name}'s manifest names end effectors this robot doesn't have: {', '.join(bad)}."
        cap = P.control.max_joint_vel_rad_s
        if c.max_joint_vel_rad_s is not None and c.max_joint_vel_rad_s > cap + 1e-9:
            return f"{name}'s manifest asks for {c.max_joint_vel_rad_s:g} rad/s, over this robot's {cap:g} rad/s cap."
        if m.policy is not None and m.policy.rate_hz > P.control.joint_servo_rate_hz + 1e-9:
            # (any slower rate runs: chunk steps are placed on the servo ticks by time, run_policy)
            return (f"{name}'s policy rate ({m.policy.rate_hz:g} Hz) is faster than the servo rate "
                    f"({P.control.joint_servo_rate_hz:g} Hz).")
        if real and m.safety.mode == "rehearse" and not (rehearsal and rehearsal.get("ok")):
            return f"{name} must pass a twin rehearsal before it runs on the robot (safety mode rehearse)."
        if real and m.safety.mode == "monitor" and not ver.real_ok:
            return f"{name} is not cleared for the real robot yet (monitor mode: verified_embodiments.real_ok)."
        if bad := robot.health():
            return "The robot is not healthy: " + "; ".join(map(str, bad)) + "."
        return None

    def run(self, name: str, robot: Robot, objects: Optional[Mapping[str, PerceivedObject]] = None,
            args: Optional[Mapping[str, str]] = None, *, real: bool = False,
            rehearsal: Optional[Mapping[str, Any]] = None, holding: Optional[str] = None,
            watches: Sequence[Watch] = (), doing: Optional[Callable[[str], None]] = None,
            scene: Any = None) -> Receipt:
        """Run skill `name` on `robot` and return its receipt.

        objects: item argument name -> PerceivedObject (the caller resolved the decider's word).
        real: the robot is the real one. Then a `rehearse` skill needs `rehearsal` (a passed twin rehearsal's
          record, {"ok": True, ...}; the caller sets the tube from it), and a `monitor` skill needs
          `real_ok` in its manifest for this embodiment.
        holding: what is in the hand now (needs.hand). watches: extra per-tick checks (joints, targets) ->
          why not, e.g. a clearance check on the mirror. doing: told "name:stage:item" as the skill goes
          (SimSkills._doing), and "" at the end.
        scene: the scene the caller believes in now (a TabletopMeas of a fresh look, or a Scene), for a skill whose
          manifest says needs.scene (a planner); it reaches the skill as ctx.scene, and only such a skill gets it.
        """
        objects, args = dict(objects or {}), {k: str(v) for k, v in (args or {}).items()}
        t0 = robot.now()

        def rc(status: str, say: str, stage: Optional[str] = None, **data: Any) -> Receipt:
            return Receipt(tool=name, args=args, status=status, say=say, stage=stage, data=data, t_start=t0,
                           t_end=robot.now())

        if why := self.check(name, robot, objects, args, real=real, rehearsal=rehearsal, holding=holding, scene=scene):
            return rc("refused", why)
        m = self._m[name]
        try:
            impl = self._impl[name]()
        except Exception as e:  # noqa: BLE001 -- code or weights that don't load: nothing moved
            return rc("failed", f"Couldn't load {name} ({type(e).__name__}: {e}). Nothing moved.", "load",
                      error=f"{type(e).__name__}: {e}"[:300])
        g = GuardedRobot(robot, m, watches)
        item = next((o.object_id for o in objects.values()), "")
        state = {"doing": ""}

        def _doing(stage: str) -> None:
            state["doing"] = f"{name}:{stage}:{item}" if stage else ""
            if doing is not None:
                doing(state["doing"])

        ctx = SkillContext(robot=g, manifest=m, objects=objects, args=args, doing=_doing,
                           scene=scene if m.needs.scene else None, real=real)
        hand = f"holding {holding}" if holding else "hand empty"
        try:
            # on the real robot a policy call never blocks the stream: it runs aside (latency_mode "real")
            r = run_policy(impl, ctx, latency_mode="real" if real else None) if m.kind == "policy" else impl.run(ctx)
            if not isinstance(r, Receipt):
                raise TypeError(f"{name} returned {type(r).__name__}, not a Receipt")
            r.tool, r.args = name, r.args or args
        except Interrupted as e:  # the reflex held the robot: report where, as SimSkills._stopped does
            self._end(robot)
            stage = state["doing"].split(":")[1] if state["doing"].count(":") >= 2 else "start"
            settle = robot.settle_time() if hasattr(robot, "settle_time") else 0.0
            r = rc("stopped", f"Stopped {name} at {stage}: {hand}, holding still. ({e.reason})", stage,
                   held_at=round(e.at, 3), settled_s=round(settle, 3), stopped_during=state["doing"], holding=holding)
        except MonitorRefused as e:
            self._end(robot)
            r = rc("failed", f"{name} stopped by the monitor: {e}; {hand}, holding still.", "monitor", holding=holding)
        except PolicyLate as e:
            self._end(robot)
            r = rc("failed", f"{name} stopped: {e}; {hand}, holding still.", "latency", holding=holding,
                   policy_timing=e.timing)
        except Exception as e:  # noqa: BLE001 -- a skill never crashes the caller (SimSkills._receipt_on_error)
            if _is_stop(e):
                raise
            self._end(robot)
            r = rc("failed", f"Couldn't finish {name} ({type(e).__name__}: {e}); {hand}, holding still.", "error",
                   error=f"{type(e).__name__}: {e}"[:300], holding=holding)
        finally:
            _doing("")
        r.t_start, r.t_end = r.t_start or t0, robot.now()
        r.data = dict(r.data or {}, skill={"name": m.name, "version": m.version, "kind": m.kind,
                                             "safety_mode": m.safety.mode, "job": m.provenance.job},
                      monitor=g.summary())
        return r

    @staticmethod
    def _end(robot: Robot) -> None:
        try:
            robot.end_servo()
        except Exception as e:  # noqa: BLE001
            if _is_stop(e):
                raise

