"""One place that times every planned arm move: time-optimal along the given joint path, then
jerk-limited, sampled at the servo rate.

Before 2026-12-05 every move was one smoothstep over its whole length (a 22 s reach spent ~10 s
speeding up, mean speed ~40 % of the cap). Here the path keeps its geometry exactly (the joint
waypoints the planner checked, straight joint-space segments between them, as before) and only the
timing changes:

1. TOPP-RA (MIT, `pip install toppra`; pure CPU, ms per path) finds the fastest s(t) along the path
   with every joint |qdot| <= vel_margin x the profile's cap x speed_scale and |qddot| <= accel x
   speed_scale^2 (configs/motion_timing.yaml: ONE accel knob and ONE global speed scale), and any
   extra cap on ds/dt the caller gives per path segment (a TCP speed near an item, a wrist turn rate).
   The path velocity is measured as the largest joint change (inf-norm), so ds/dt is the lead
   joint's speed.
2. The path speed is smoothed with a moving average of jerk_time_s: the acceleration ramps in
   instead of stepping (jerk <= accel / jerk_time_s), ends included; it never raises a speed or an
   acceleration above what step 1 found.
3. Every tick's step is checked against the profile cap (the same rule robot.servo enforces): if
   smoothing ever pushed a tick above SAFE_SHARE of it, the whole move is slowed uniformly until no
   tick is. The servo's own check stays the backstop and is unchanged.
4. At NEAR, every link point's speed too (`link`: the profile's `speed_caps.near_link_speed_m_s`, 0.25 m/s,
   with forward kinematics of the robot's model, roplay.robot.speed_cap.link_planner): a ds/dt cap at each
   grid point from the link points' travel per unit of path there, and the same uniform slow-down if a
   smoothed tick still steps a link point more than SAFE_SHARE of it. The robot refuses a step above it.
   `stream` (and `link_for`) take it from the robot; only the stretches where a link point would be too
   fast get slower.

Without toppra (a machine where it isn't installed yet) a plain forward/backward pass over the same
grid gives the same kind of profile (velocity and acceleration caps, corner slow-downs), a little
more conservatively; `BACKEND` says which one runs.

    lim = limits(robot.profile)
    for q in time_path(Q, lim): robot.servo(names, q)        # Q: (N, J) joint waypoints, start first
    stream(robot, names, Q)                                  # the same, + end_servo
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "motion_timing.yaml"
SAFE_SHARE = 0.98  # of the profile cap: no planned tick steps more (the servo refuses > 1.0 x)
GRID_STEP = 0.01  # rad of lead-joint travel between TOPP grid points
GRID_MAX = 1500
DEDUP = 1e-7  # rad: consecutive waypoints closer than this are one
SHAPE_WINDOW = 0.05  # rad of path: the timing reads curvature over this much (see _shape)

try:  # noqa: SIM105
    import toppra as _ta
    import toppra.algorithm as _talgo
    import toppra.constraint as _tcon

    _ta.setup_logging("WARNING") if hasattr(_ta, "setup_logging") else None
    BACKEND = "toppra"
except Exception:  # noqa: BLE001 -- not installed: the fallback pass below
    _ta = None
    BACKEND = "numpy"


@dataclass(frozen=True)
class Limits:
    vel: float  # rad/s per joint, what the plan runs at most
    acc: float  # rad/s^2 per joint
    jerk_time: float  # s: acceleration ramp (moving average)
    dt: float  # s: servo period
    cap: float  # rad/s: the profile's cap (what robot.servo enforces)
    scale: float  # the global speed scale it was made with (also scales callers' TCP speeds)


def _config() -> dict:
    import yaml

    try:
        cfg = yaml.safe_load(CONFIG.read_text()) or {}
    except OSError:
        cfg = {}
    for k in ("speed_scale", "accel_rad_s2", "vel_margin", "jerk_time_s"):
        env = os.environ.get("ROPLAY_" + k.upper())
        if env:
            cfg[k] = float(env)
    return cfg


def limits(profile, scale: Optional[float] = None) -> Limits:
    """The limits every move is timed with: the profile's cap (unchanged) x vel_margin x speed_scale,
    accel_rad_s2 x speed_scale^2, from configs/motion_timing.yaml (env overrides)."""
    cfg = _config()
    s = float(cfg.get("speed_scale", 1.0) if scale is None else scale)
    if not 0.0 < s <= 1.0:
        raise ValueError(f"speed_scale {s} outside (0, 1]: the plan never runs past the profile's cap")
    cap = float(profile.control.max_joint_vel_rad_s)
    margin = min(float(cfg.get("vel_margin", 0.95)), 0.97)
    return Limits(vel=cap * margin * s, acc=float(cfg.get("accel_rad_s2", 0.5)) * s * s,
                  jerk_time=float(cfg.get("jerk_time_s", 0.25)), dt=1.0 / float(profile.control.joint_servo_rate_hz),
                  cap=cap, scale=s)


def _dedup(Q: np.ndarray, sd: Optional[np.ndarray]):
    keep = [0]
    for k in range(1, len(Q)):
        if float(np.abs(Q[k] - Q[keep[-1]]).max()) > DEDUP:
            keep.append(k)
    if len(keep) > 1 and keep[-1] != len(Q) - 1:
        keep[-1] = len(Q) - 1  # end exactly on the last waypoint
    # segment caps: the tightest of the merged segments
    if sd is not None:
        segs = []
        for a, b in zip(keep, keep[1:]):
            segs.append(float(np.min(sd[a:b])) if b > a else float(sd[min(a, len(sd) - 1)]))
        sd = np.array(segs, float)
    return Q[keep], sd


def _grid_caps(ss: np.ndarray, grid: np.ndarray, sd_seg: Optional[np.ndarray], lim: "Limits") -> np.ndarray:
    """ds/dt cap at each grid point: the joint cap, and the caller's segment caps (the tighter of the two
    segments a grid point sits between)."""
    cap = np.full(len(grid), lim.vel)
    if sd_seg is not None and len(sd_seg):
        i = np.clip(np.searchsorted(ss, grid, side="right") - 1, 0, len(sd_seg) - 1)
        j = np.clip(np.searchsorted(ss, grid, side="left") - 1, 0, len(sd_seg) - 1)
        cap = np.minimum(cap, np.minimum(sd_seg[i], sd_seg[j]))
    return np.maximum(cap, 1e-4)


def _shape(Q: np.ndarray, ss: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """The path as the joints will actually trace it, at the grid points, for the timing's curvature
    terms: the polyline, averaged over SHAPE_WINDOW of path (the per-tick moving average rounds corners
    and irons out the IK's mrad jitter over at least that much at speed; the ends stay put). Only the
    timing uses it: what is streamed is the polyline itself (then the moving average)."""
    G = _at(Q, ss, grid)
    h = float(grid[1] - grid[0]) if len(grid) > 1 else 1.0
    w = int(max(1, round(SHAPE_WINDOW / max(h, 1e-9))))
    if w <= 1 or len(G) < 3:
        return G
    w = min(w, len(G) - 1)
    # mirrored through each end (a straight stretch stays straight up to its ends)
    pad = np.vstack([2 * G[0] - G[w:0:-1], G, 2 * G[-1] - G[-2:-w - 2:-1]])
    c = np.cumsum(np.vstack([np.zeros((1, G.shape[1])), pad]), axis=0)
    out = (c[2 * w + 1:] - c[:-2 * w - 1]) / (2 * w + 1)
    out[0], out[-1] = G[0], G[-1]
    return out


def _turn_caps(Q: np.ndarray, ss: np.ndarray, grid: np.ndarray, lim: "Limits") -> np.ndarray:
    """At a sharp turn of the polyline (du: the inf-norm change of its unit direction across
    SHAPE_WINDOW), the per-tick moving average turns the joints' velocity over jerk_time:
    v <= acc * jerk_time / du keeps that inside the acceleration limit."""
    cap = np.full(len(grid), np.inf)
    if len(Q) < 3:
        return cap
    u = np.diff(Q, axis=0) / np.maximum(np.diff(ss), 1e-12)[:, None]
    # the segment the path is in a window before and after each grid point
    lo = np.clip(np.searchsorted(ss, grid - SHAPE_WINDOW, side="right") - 1, 0, len(u) - 1)
    hi = np.clip(np.searchsorted(ss, grid + SHAPE_WINDOW, side="right") - 1, 0, len(u) - 1)
    du = np.abs(u[hi] - u[lo]).max(axis=1)
    sharp = du > 0.05
    cap[sharp] = lim.acc * max(lim.jerk_time, lim.dt) / du[sharp]
    return cap


def _profile_toppra(G, grid, caps, lim):
    """Max path speed at the grid points (TOPP-RA over a spline through G), or None if it failed."""
    try:
        path = _ta.SplineInterpolator(grid, G)
        J = G.shape[1]
        cap_at = dict(zip(grid.tolist(), caps.tolist()))

        def vlim(s):
            c = cap_at.get(float(s))
            if c is None:
                c = float(np.interp(s, grid, caps))
            return np.tile([-c, c], (J, 1))

        pc_v = _tcon.JointVelocityConstraintVarying(vlim)
        pc_a = _tcon.JointAccelerationConstraint(np.tile([-lim.acc, lim.acc], (J, 1)),
                                                 discretization_scheme=_tcon.DiscretizationType.Interpolation)
        algo = _talgo.TOPPRA([pc_v, pc_a], path, gridpoints=grid, solver_wrapper="seidel")
        _, sd, _ = algo.compute_parameterization(0.0, 0.0)
        if sd is None or not np.all(np.isfinite(sd)):
            return None
        return np.maximum(np.asarray(sd, float), 0.0)
    except Exception:  # noqa: BLE001 -- a degenerate path: the plain pass handles it
        return None


def _profile_plain(G, grid, caps, lim):
    """Forward/backward pass: ds/dt <= caps, |d2s/dt2| <= acc (the path is parameterised by its lead
    joint, so that is each joint's acceleration on a straight stretch), and where G turns by du per grid
    step h, v <= sqrt(acc h / du) (the centripetal term)."""
    v = caps.copy()
    h = np.diff(grid)
    u = np.diff(G, axis=0) / np.maximum(h, 1e-12)[:, None]
    for k in range(1, len(u)):
        du = float(np.abs(u[k] - u[k - 1]).max())
        if du > 1e-9:
            v[k] = min(v[k], math.sqrt(lim.acc * float(h[k]) / du))
    v[0] = v[-1] = 0.0
    ds = h
    for i in range(len(ds)):
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * lim.acc * ds[i]))
    for i in range(len(ds) - 1, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * lim.acc * ds[i]))
    return v


def _s_of_t(grid: np.ndarray, sd: np.ndarray, dt: float) -> np.ndarray:
    """Sample s(t) every dt from the grid speeds (constant acceleration between grid points)."""
    ds = np.diff(grid)
    vbar = np.maximum(sd[:-1] + sd[1:], 1e-9)
    seg_t = 2 * ds / vbar
    t_end = np.concatenate([[0.0], np.cumsum(seg_t)])
    n = max(1, int(math.ceil(t_end[-1] / dt - 1e-9)))
    ts = np.arange(1, n + 1) * dt
    i = np.clip(np.searchsorted(t_end, ts, side="right") - 1, 0, len(ds) - 1)
    tau = np.minimum(ts - t_end[i], seg_t[i])
    acc = (sd[i + 1] ** 2 - sd[i] ** 2) / (2 * np.maximum(ds[i], 1e-12))
    s = grid[i] + sd[i] * tau + 0.5 * acc * tau * tau
    s = np.minimum(s, grid[-1])
    s[-1] = grid[-1]
    return s


def _smooth(q: np.ndarray, q0: np.ndarray, window: int) -> np.ndarray:
    """Moving average of the joint samples over `window` ticks, from rest at q0 to rest at the end (the
    move gets window-1 ticks longer). Along a straight segment it only reshapes the speed (each
    acceleration step becomes a ramp: jerk-limited); at a corner it rounds it within the waypoints
    around it. It never makes a step or a speed bigger (an average of them)."""
    if window <= 1 or len(q) < 1:
        return q
    pad = np.vstack([np.repeat(q0[None], window - 1, axis=0), q, np.repeat(q[-1:], window - 1, axis=0)])
    c = np.cumsum(np.vstack([np.zeros((1, q.shape[1])), pad]), axis=0)
    out = (c[window:] - c[:-window]) / window
    return out[: len(q) + window - 1]


def _at(Q: np.ndarray, ss: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The polyline through the waypoints at path positions s (the geometry the planner checked)."""
    i = np.clip(np.searchsorted(ss, s, side="right") - 1, 0, len(ss) - 2)
    f = np.clip((s - ss[i]) / np.maximum(ss[i + 1] - ss[i], 1e-12), 0.0, 1.0)
    return Q[i] + f[:, None] * (Q[i + 1] - Q[i])


def _stretch(s: np.ndarray, factor: float) -> np.ndarray:
    """The same s(t) played `factor` times slower, resampled per tick."""
    n = len(s)
    t_old = np.arange(1, n + 1, dtype=float)
    m = int(math.ceil(n * factor))
    t_new = np.arange(1, m + 1, dtype=float) / factor
    out = np.interp(t_new, np.concatenate([[0.0], t_old]), np.concatenate([[0.0], s]))
    out[-1] = s[-1]
    return out


def link_for(robot, names: Sequence[str]):
    """time_path's `link` for a move of `names` on `robot` now: (steps(Q) -> m per row pair, limit m/s), or
    None (no link limit in force, or a robot without a model)."""
    from roplay.robot.speed_cap import link_planner

    return link_planner(robot, names)


def _link_caps(Q, ss, grid, link) -> np.ndarray:
    """ds/dt cap at each grid point from the link limit: SAFE_SHARE x limit / (link-point travel per rad of
    path) on the grid intervals either side (the polyline the joints follow)."""
    steps_of, lv = link
    cap = np.full(len(grid), np.inf)
    if len(grid) < 2:
        return cap
    d = np.asarray(steps_of(_at(Q, ss, grid)), float)  # m per grid interval
    per = d / np.maximum(np.diff(grid), 1e-12)
    seg = SAFE_SHARE * lv / np.maximum(per, 1e-9)
    cap[:-1] = np.minimum(cap[:-1], seg)
    cap[1:] = np.minimum(cap[1:], seg)
    return cap


def time_path(path, lim: Limits, sd_max: Optional[Sequence[float]] = None, smooth: bool = True,
              at: Optional[Sequence[int]] = None, link=None):
    """The samples (one per servo tick, (K, J), the start itself left out, the last exactly the path's end)
    that move along `path` ((N, J) joint waypoints, start first; straight joint-space segments between
    them) from rest to rest as fast as `lim` allows. `sd_max`: optional cap on ds/dt for each of the N-1
    segments (rad/s of lead-joint travel), e.g. from a TCP speed limit. Empty if the path doesn't move.
    `at`: waypoint indices -> also returns, for each, the tick at which the move passes it. `link`: the link-
    point limit (link_for(robot, names)), or None for joint limits only."""
    Q = np.asarray(path, float)
    marks_s = None
    if at is not None and Q.ndim == 2 and len(Q) >= 2:
        cum = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(Q, axis=0)).max(axis=1))])
        marks_s = [float(cum[min(max(int(i), 0), len(Q) - 1)]) for i in at]
    out = _time_path(Q, lim, sd_max, smooth, marks_s, link)
    return out if at is not None else out[0]


def _time_path(Q, lim, sd_max, smooth, marks_s, link=None):
    if Q.ndim != 2 or len(Q) < 2:
        return np.zeros((0, Q.shape[-1] if Q.ndim == 2 else 0)), [0] * len(marks_s or [])
    sd_seg = None if sd_max is None else np.asarray(sd_max, float) * lim.scale
    Q, sd_seg = _dedup(Q, sd_seg)
    if len(Q) < 2:
        return np.zeros((0, Q.shape[1])), [0] * len(marks_s or [])
    seg = np.abs(np.diff(Q, axis=0)).max(axis=1)
    ss = np.concatenate([[0.0], np.cumsum(seg)])
    S = float(ss[-1])
    n_grid = int(min(GRID_MAX, max(20, math.ceil(S / GRID_STEP) + 1)))
    grid = np.linspace(0.0, S, n_grid)
    caps = _grid_caps(ss, grid, sd_seg, lim)
    G = _shape(Q, ss, grid)
    caps = np.minimum(caps, _turn_caps(Q, ss, grid, lim))
    if link is not None:
        caps = np.maximum(np.minimum(caps, _link_caps(Q, ss, grid, link)), 1e-4)
    sd = _profile_toppra(G, grid, caps, lim) if _ta is not None else None
    if sd is None:
        sd = _profile_plain(G, grid, caps, lim)
    sd = np.minimum(sd, caps)
    sd[0] = sd[-1] = 0.0
    if not np.all(sd[1:-1] > 0):  # a zero inside (a numerically stuck point): keep moving, slowly
        sd[1:-1] = np.maximum(sd[1:-1], 1e-3)
    s = _s_of_t(grid, sd, lim.dt)
    window = max(1, int(round(lim.jerk_time / lim.dt))) if smooth else 1
    out = _smooth(_at(Q, ss, s), Q[0], window)
    limit = SAFE_SHARE * lim.cap * lim.dt
    for _ in range(6):  # the backstop: no tick above SAFE_SHARE of the cap (and of the link limit), ever
        over = np.abs(np.diff(np.vstack([Q[:1], out]), axis=0)).max() / limit
        if link is not None:
            over = max(over, float(np.max(link[0](np.vstack([Q[:1], out])), initial=0.0)) / (SAFE_SHARE * link[1] * lim.dt))
        if over <= 1.0:
            break
        s = _stretch(s, float(over) * 1.001)
        out = _smooth(_at(Q, ss, s), Q[0], window)
    out[-1] = Q[-1]
    # where the (smoothed) move passes each mark: the raw profile's tick, plus the average's half window
    ticks = [0 if m <= 1e-12 else min(len(out) - 1, int(np.searchsorted(s, m - 1e-9)) + (window - 1) // 2)
             for m in (marks_s or [])]
    return out, ticks


def tcp_caps(poses, speed: Optional[float] = None, turn: Optional[float] = None, Q=None) -> np.ndarray:
    """Per-segment ds/dt caps (for time_path's sd_max) from TCP limits: the hand moves at most `speed`
    m/s and turns at most `turn` rad/s. poses: [(pos, wxyz)] at each waypoint; Q: the waypoints."""
    import mink

    Q = np.asarray(Q, float)
    seg = np.maximum(np.abs(np.diff(Q, axis=0)).max(axis=1), 1e-12)
    caps = np.full(len(seg), np.inf)
    for k, ((pa, qa), (pb, qb)) in enumerate(zip(poses, poses[1:])):
        if speed:
            d = float(np.linalg.norm(np.asarray(pb) - np.asarray(pa)))
            if d > 1e-9:
                caps[k] = min(caps[k], speed * seg[k] / d)
        if turn:
            a = float(np.linalg.norm((mink.SO3(np.asarray(qa)).inverse() @ mink.SO3(np.asarray(qb))).log()))
            if a > 1e-9:
                caps[k] = min(caps[k], turn * seg[k] / a)
    return caps


def stream(robot, names: Sequence[str], path, sd_max=None, lim: Optional[Limits] = None, clip: bool = True,
           end: bool = True, marks: Optional[Mapping[int, Callable[[], None]]] = None) -> int:
    """Time `path` ((N, J) or a list of {joint: rad} with `names`) and servo every sample, then end the
    stream. Commands are clipped a hair inside each joint's safe range (a start read a hair past a margin
    must not become a command the safety check refuses; clipping never makes a step bigger). `marks`:
    {waypoint index: fn()}, each called just before the tick at which the move passes that waypoint (a
    stage name changing mid-motion). Returns the number of ticks sent."""
    names = list(names)
    if not isinstance(path, np.ndarray) and len(path) and isinstance(path[0], Mapping):
        Q = np.array([[p[n] for n in names] for p in path], float)
    else:
        Q = np.asarray(path, float)
    lim = lim or limits(robot.profile)
    keys = sorted(marks or {})
    samples, ticks = time_path(Q, lim, sd_max, at=keys, link=link_for(robot, names))
    due: dict = {}
    for k, tk in zip(keys, ticks):
        due.setdefault(tk, []).append(marks[k])
    if clip:
        lo = np.array([robot.profile.safe_range(n)[0] + 1e-4 for n in names])
        hi = np.array([robot.profile.safe_range(n)[1] - 1e-4 for n in names])
        samples = np.minimum(np.maximum(samples, lo), hi)
    adv = lookahead(robot, names, samples, lim)  # None unless the robot has ROPLAY_LOOKAHEAD on (RealG2)
    if adv is None:
        for k, q in enumerate(samples):
            for fn in due.get(k, ()):
                fn()
            robot.servo(names, [float(v) for v in q])
    else:  # the commands run ahead of the plan (the marks go by the plan); the robot checks both (RealG2.servo)
        C, P, off = adv
        for i in range(len(C)):
            for fn in due.get(i - off, ()):
                fn()
            robot.servo(names, [float(v) for v in C[i]], plan=[float(v) for v in P[i]])
    if not len(samples):
        for fns in due.values():
            for fn in fns:
                fn()
    if end:
        robot.end_servo()
    return len(samples)


def lookahead(robot, names: Sequence[str], samples, lim: Limits):
    """(C, P, off) for planned `samples` ((K, J), one per tick, the start left out) on a robot with command
    lookahead switched on (`robot.lookahead`: RealG2 under ROPLAY_LOOKAHEAD; roplay/runtime/g2/arm_lookahead.py):
    send C[i] with plan P[i]; sample k of the plan is tick k + off (a pre-roll). None (stream the samples as
    planned) when it is off -- every robot by default, the twin always -- or when no lead passes the checks
    (the cap, the accel limit and the link limit in force, from the command the robot stands at now). Logged as
    "lookahead"."""
    mode = getattr(robot, "lookahead", None)
    if not mode or len(samples) < 2:
        return None
    from roplay.robot.speed_cap import current_cap
    from roplay.runtime.g2 import arm_lookahead

    names = list(names)
    tau = arm_lookahead.taus(names, mode)
    if tau is None:
        return None
    S = np.asarray(samples, float)
    Q = np.vstack([np.array(robot.commanded_positions(names), float)[None, :], S])  # from where it stands
    C, P, info = arm_lookahead.advance(Q, lim.dt, tau, cap_step=current_cap(robot) * lim.dt,
                                       acc_step=lim.acc * lim.dt * lim.dt, link=link_for(robot, names))
    rec = getattr(robot, "_record", None)
    if rec is not None:
        rec("lookahead", ticks=len(S), mode=info["mode"], ramp_s=info["ramp_s"], preroll=info["preroll"],
            lead_ticks=info["lead_ticks"], why=info["why"])
    return None if info["mode"] is None else (C[1:], P[1:], int(info["preroll"]))


def summary(samples: np.ndarray, dt: float) -> dict:
    """Peak speed and acceleration of a sampled move (for tests and the before/after numbers)."""
    if len(samples) < 3:
        return {"ticks": len(samples), "peak_vel": 0.0, "peak_acc": 0.0}
    v = np.diff(samples, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    return {"ticks": len(samples), "s": len(samples) * dt, "peak_vel": float(np.abs(v).max()),
            "peak_acc": float(np.abs(a).max())}
