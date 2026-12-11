"""One place that times every planned arm move: time-optimal along the given joint path, then
jerk-limited, sampled at the servo rate.

Before 2026-12-05 every move was one smoothstep over its whole length (a 22 s reach spent ~10 s
speeding up, mean speed ~40 % of the cap). Here the path keeps its geometry exactly (the joint
waypoints the planner checked, straight joint-space segments between them, as before) and only the
timing changes:

1. TOPP-RA (MIT, `pip install toppra`; pure CPU, ms per path) finds the fastest s(t) along the path
   with every joint |qdot| <= vel_margin x its segment's class speed x speed_scale and |qddot| <= the class's
   accel x speed_scale^2 (the profile's `speed_classes`, roplay.robot.speed_policy: transit / approach /
   contact, each under the cap the robot enforces now -- at NEAR the NEAR cap and near_accel_rad_s2;
   configs/motion_timing.yaml: ONE global speed scale), and any extra cap on ds/dt the caller gives per path
   segment (a TCP speed near an item, a wrist turn rate: written for the NEAR cap, they scale with the
   segment's class speed / the NEAR cap, so at NEAR they are exactly as written).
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

import copy
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Tuple

import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "motion_timing.yaml"
SAFE_SHARE = 0.98  # of the profile cap: no planned tick steps more (the servo refuses > 1.0 x)
GRID_STEP = 0.01  # rad of lead-joint travel between TOPP grid points
GRID_MAX = 1500
DEDUP = 1e-7  # rad: consecutive waypoints closer than this are one
SHAPE_WINDOW = 0.05  # rad of path: the timing reads curvature over this much (see _shape)
CLIP_HAIR = 1e-4  # rad: stream() clips commands this far inside each joint's safe range (a rehearsed replay too)
CLASS_TOL = 0.02  # a planned tick may be this share over its class's speed / accel (a documented hair; never the cap)
CLASS_FIT_ITERS = 4  # times a stretch over its class gets its path speed lowered and the profile solved again
TRACE: Optional[list] = None  # analysis only (scripts/analysis/dynamic_speed_twin.py): a list = every stream noted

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
    vel: float  # rad/s per joint, what the plan runs at most (the default class's; a segment's: its class's)
    acc: float  # rad/s^2 per joint (likewise)
    jerk_time: float  # s: acceleration ramp (moving average)
    dt: float  # s: servo period
    cap: float  # rad/s: the cap the robot enforces (speed_cap.current_cap; no robot given: the NEAR cap)
    scale: float  # the global speed scale it was made with (also scales callers' TCP speeds)
    # ((class, vel, acc, tcp ratio), ...): vel / acc already x margin x scale (x scale^2); the ratio scales a
    # caller's TCP caps (class speed / NEAR cap). Empty: every segment at vel / acc, ratio 1 (a Limits made by hand)
    classes: Tuple[Tuple[str, float, float, float], ...] = ()
    default: str = "approach"  # the class of a segment nobody classed

    def of(self, name: Optional[str]) -> Tuple[float, float, float]:
        """(vel, acc, tcp ratio) of a class (None: the default)."""
        name = name or self.default
        for n, v, a, r in self.classes:
            if n == name:  # (the default class: vel / acc themselves, so a caller's replace(lim, vel=...) holds)
                return (self.vel, self.acc, r) if n == self.default else (v, a, r)
        if self.classes:
            raise ValueError(f"unknown speed class {name!r}")
        return self.vel, self.acc, 1.0


_CONFIG_CACHE: dict = {}  # (path, mtime_ns, size) -> the parsed file (read once per change, not every move)


def _config() -> dict:
    import yaml

    try:
        st = CONFIG.stat()
        key = (str(CONFIG), st.st_mtime_ns, st.st_size)
        got = _CONFIG_CACHE.get(key)
        if got is None:
            got = yaml.safe_load(CONFIG.read_text()) or {}
            _CONFIG_CACHE.clear()
            _CONFIG_CACHE[key] = got
        cfg = copy.deepcopy(got)  # (a caller's edits never reach the cache)
    except OSError:
        cfg = {}
    for k in ("speed_scale", "vel_margin", "jerk_time_s", "hand_speed_scale"):
        env = os.environ.get("ROPLAY_" + k.upper())
        if env:
            cfg[k] = float(env)
    return cfg


def limits(profile, scale: Optional[float] = None, robot=None, cls: Optional[str] = None) -> Limits:
    """The limits every move is timed with, all from the profile (roplay.robot.speed_policy): each speed class's
    vel x vel_margin x speed_scale and accel x speed_scale^2, under the cap `robot` enforces now
    (speed_cap.current_cap: NEAR unless a governor sees clear or the operator-only flag is on; no robot: NEAR).
    `cls`: the class of a segment nobody classed (default: the profile's speed_classes.default); vel / acc
    are that class's. configs/motion_timing.yaml: vel_margin, speed_scale, jerk_time_s (env overrides)."""
    from roplay.robot import speed_policy

    cfg = _config()
    s = float(cfg.get("speed_scale", 1.0) if scale is None else scale)
    if not 0.0 < s <= 1.0:
        raise ValueError(f"speed_scale {s} outside (0, 1]: the plan never runs past the profile's cap")
    if robot is not None:
        from roplay.robot.speed_cap import current_cap

        cap = float(current_cap(robot))
    else:
        cap = speed_policy.near_cap(profile)
    margin = min(float(cfg.get("vel_margin", 0.95)), 0.97)
    near = speed_policy.near_cap(profile)
    table = tuple((n, v * margin * s, a * s * s, v / near)
                  for n, (v, a) in speed_policy.class_limits(profile, cap).items())
    default = cls or speed_policy.default_class(profile)
    vel, acc = next((v, a) for n, v, a, _ in table if n == default)
    return Limits(vel=vel, acc=acc, jerk_time=float(cfg.get("jerk_time_s", 0.25)),
                  dt=1.0 / float(profile.control.joint_servo_rate_hz), cap=cap, scale=s, classes=table, default=default)


def limits_for(robot, cls: Optional[str] = None, scale: Optional[float] = None) -> Limits:
    """limits() for a move on `robot` now (the cap it enforces: NEAR, CLEAR or operator-only)."""
    return limits(robot.profile, scale=scale, robot=robot, cls=cls)


def tail_classes(poses, dist: float, head: str = "transit", tail: str = "approach"):
    """Per-segment classes for a move whose hand ends at poses[-1]: `tail` for every segment that starts within
    `dist` (m) of the end position (a reach's homing-in), `head` before. poses: [(pos, wxyz)] per waypoint. A long
    last segment stays `head` (the planner's waypoints are a cm apart on hand lines, sparse on joint paths): the
    timing still slows it into whatever follows, and a stream ends at rest."""
    P = np.array([np.asarray(p, float) for p, _ in poses], float)
    if len(P) < 2:
        return []
    d = np.linalg.norm(P[:-1] - P[-1], axis=1)
    return [tail if di <= dist + 1e-12 else head for di in d]


def reach_classes(profile, ik, waypoints, head: str = "transit"):
    """tail_classes for a joint path an arm's hand follows (waypoints: {joint: rad} dicts, the IK's model
    joints): `head` until the hand is within the profile's speed_classes.approach_dist_m of where it ends, then
    "approach" (a person's homing-in). The IK's state is left as it was. A profile without classes: all `head`."""
    from roplay.robot import speed_policy

    d = speed_policy.approach_dist(profile)
    saved = ik.cfg.q.copy()
    try:
        poses = [ik.fk(dict(w), frame="world") for w in waypoints]
    finally:
        ik.cfg.update(saved)
    return tail_classes(poses, d, head=head) if d > 0 else [head] * max(0, len(waypoints) - 1)


def class_arrays(lim: Limits, n_seg: int, classes=None):
    """(vel, acc, ratio) per segment, each (n_seg,), for `classes` (one name, a list, or None: the default)."""
    if classes is None or isinstance(classes, str):
        v, a, r = lim.of(classes)
        return np.full(n_seg, v), np.full(n_seg, a), np.full(n_seg, r)
    if len(classes) != n_seg:
        raise ValueError(f"{len(classes)} classes for {n_seg} segments")
    rows = [lim.of(c) for c in classes]
    return tuple(np.array([row[k] for row in rows], float) for k in range(3))


def _dedup(Q: np.ndarray, sd: Optional[np.ndarray], *more: np.ndarray):
    keep = [0]
    for k in range(1, len(Q)):
        if float(np.abs(Q[k] - Q[keep[-1]]).max()) > DEDUP:
            keep.append(k)
    if len(keep) > 1 and keep[-1] != len(Q) - 1:
        keep[-1] = len(Q) - 1  # end exactly on the last waypoint

    def merge(x):  # segment caps: the tightest of the merged segments
        if x is None:
            return None
        segs = []
        for a, b in zip(keep, keep[1:]):
            segs.append(float(np.min(x[a:b])) if b > a else float(x[min(a, len(x) - 1)]))
        return np.array(segs, float)

    if not more:
        return Q[keep], merge(sd)
    return (Q[keep], merge(sd)) + tuple(merge(x) for x in more)


def _on_grid(ss: np.ndarray, grid: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """A per-segment value at each grid point: the smaller of the two segments it sits between."""
    i = np.clip(np.searchsorted(ss, grid, side="right") - 1, 0, len(seg) - 1)
    j = np.clip(np.searchsorted(ss, grid, side="left") - 1, 0, len(seg) - 1)
    return np.minimum(seg[i], seg[j])


def _grid_caps(ss: np.ndarray, grid: np.ndarray, sd_seg: Optional[np.ndarray], lim: "Limits",
               vel_seg: Optional[np.ndarray] = None, reach: Optional[np.ndarray] = None) -> np.ndarray:
    """ds/dt cap at each grid point: the joint cap (each segment's class speed; with `reach`, a slower class's
    reaching that far past its segments: _class_on_grid), and the caller's segment caps (the tighter of the two
    segments a grid point sits between)."""
    if vel_seg is None or not len(vel_seg):
        cap = np.full(len(grid), lim.vel)
    else:
        cap = _on_grid(ss, grid, vel_seg) if reach is None else _class_on_grid(ss, grid, vel_seg, reach)
    if sd_seg is not None and len(sd_seg):
        cap = np.minimum(cap, _on_grid(ss, grid, sd_seg))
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


def _turn_caps(Q: np.ndarray, ss: np.ndarray, grid: np.ndarray, lim: "Limits", acc=None) -> np.ndarray:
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
    acc = np.full(len(grid), lim.acc) if acc is None else np.asarray(acc, float)
    cap[sharp] = acc[sharp] * max(lim.jerk_time, lim.dt) / du[sharp]
    return cap


def _accel_constraint(J: int, grid: np.ndarray, acc: np.ndarray):
    """TOPP-RA's joint acceleration limit, varying along the path: |q' u + q'' x| <= acc(s) is the constant
    limit max(acc) on (q' u + q'' x) / k(s), k = acc(s) / max(acc) (the path's derivatives scaled per grid
    point). A constant acc: toppra's own constraint, exactly as before."""
    top = float(np.max(acc))
    base = np.tile([-top, top], (J, 1))
    if float(np.min(acc)) >= top - 1e-12:
        return _tcon.JointAccelerationConstraint(base, discretization_scheme=_tcon.DiscretizationType.Interpolation)
    from toppra.constraint.linear_constraint import canlinear_colloc_to_interpolate

    kk = np.maximum(np.asarray(acc, float) / top, 1e-6)

    class _Varying(_tcon.JointAccelerationConstraint):
        def compute_constraint_params(self, path, gridpoints, *args, **kwargs):
            k = np.interp(gridpoints, grid, kk)
            ps = path(gridpoints, order=1).reshape((-1, path.dof)) / k[:, None]
            pss = path(gridpoints, order=2).reshape((-1, path.dof)) / k[:, None]
            F = np.vstack([np.eye(J), -np.eye(J)])
            g = np.concatenate([base[:, 1], -base[:, 0]])
            return canlinear_colloc_to_interpolate(ps, pss, np.zeros_like(ps), F, g, None, None, gridpoints,
                                                   identical=True)

    return _Varying(base, discretization_scheme=_tcon.DiscretizationType.Interpolation)


def _profile_toppra(G, grid, caps, lim, acc=None):
    """Max path speed at the grid points (TOPP-RA over a spline through G), or None if it failed. `acc`: the
    acceleration limit at each grid point (None: lim.acc everywhere)."""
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
        pc_a = _accel_constraint(J, grid, np.full(len(grid), lim.acc) if acc is None else np.asarray(acc, float))
        algo = _talgo.TOPPRA([pc_v, pc_a], path, gridpoints=grid, solver_wrapper="seidel")
        _, sd, _ = algo.compute_parameterization(0.0, 0.0)
        if sd is None or not np.all(np.isfinite(sd)):
            return None
        return np.maximum(np.asarray(sd, float), 0.0)
    except Exception:  # noqa: BLE001 -- a degenerate path: the plain pass handles it
        return None


def _profile_plain(G, grid, caps, lim, acc=None):
    """Forward/backward pass: ds/dt <= caps, |d2s/dt2| <= acc (the path is parameterised by its lead
    joint, so that is each joint's acceleration on a straight stretch), and where G turns by du per grid
    step h, v <= sqrt(acc h / du) (the centripetal term). `acc`: per grid point (None: lim.acc)."""
    a = np.full(len(grid), lim.acc) if acc is None else np.asarray(acc, float)
    v = caps.copy()
    h = np.diff(grid)
    u = np.diff(G, axis=0) / np.maximum(h, 1e-12)[:, None]
    for k in range(1, len(u)):
        du = float(np.abs(u[k] - u[k - 1]).max())
        if du > 1e-9:
            v[k] = min(v[k], math.sqrt(float(a[k]) * float(h[k]) / du))
    v[0] = v[-1] = 0.0
    ds = h
    for i in range(len(ds)):
        v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * min(float(a[i]), float(a[i + 1])) * ds[i]))
    for i in range(len(ds) - 1, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * min(float(a[i]), float(a[i + 1])) * ds[i]))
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


def _class_on_grid(ss: np.ndarray, grid: np.ndarray, seg: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """A per-segment class value (speed or accel) at each grid point: the smallest of every segment whose span,
    widened by its `reach` (path rad) on both sides, covers the point. Every reach 0: _on_grid."""
    out = _on_grid(ss, grid, seg)
    vals = np.unique(seg)
    if len(vals) < 2:
        return out
    for v in vals[:-1]:  # (the largest value covers nothing the others don't)
        i = np.flatnonzero(seg == v)
        a, b = np.sort(ss[i] - reach[i]), np.sort(ss[i + 1] + reach[i])
        inside = np.searchsorted(a, grid, side="right") - np.searchsorted(b, grid, side="left") > 0
        out[inside] = np.minimum(out[inside], v)
    return out


def _class_excess(Q, out, s, window, ss, vel_seg, acc_seg, dt, split=False):
    """Each tick's speed and acceleration (worst joint, from rest at Q[0] to rest at the end) over its class's
    (the segment its averaged path position is in): (max of the two ratios per tick, the ticks' path positions),
    or with `split` ((speed ratios, accel ratios), positions)."""
    s_sm = _smooth(s[:, None], np.zeros(1), window)[:, 0]
    k = np.clip(np.searchsorted(ss, s_sm, side="right") - 1, 0, len(vel_seg) - 1)
    full = np.vstack([Q[:1], Q[:1], out, out[-1:]])
    V = np.diff(full, axis=0) / dt  # V[i]: the step into row i (V[0] = 0: at rest before the start)
    rv = np.abs(V[1:-1]).max(axis=1) / vel_seg[k]
    A = np.abs(np.diff(V, axis=0)).max(axis=1) / dt  # A[i]: the change of step into tick i (A[K]: into rest)
    ra = np.maximum(A[:-1], A[1:]) / acc_seg[k]  # (each tick: the change into it and out of it)
    if split:
        return (rv, ra), s_sm
    return np.maximum(rv, ra), s_sm


def time_path(path, lim: Limits, sd_max: Optional[Sequence[float]] = None, smooth: bool = True,
              at: Optional[Sequence[int]] = None, link=None, classes=None, info: Optional[dict] = None):
    """The samples (one per servo tick, (K, J), the start itself left out, the last exactly the path's end)
    that move along `path` ((N, J) joint waypoints, start first; straight joint-space segments between
    them) from rest to rest as fast as `lim` allows. `sd_max`: optional cap on ds/dt for each of the N-1
    segments (rad/s of lead-joint travel), e.g. from a TCP speed limit. Empty if the path doesn't move.
    `at`: waypoint indices -> also returns, for each, the tick at which the move passes it. `link`: the link-
    point limit (link_for(robot, names)), or None for joint limits only. `classes`: the speed class of each of the
    N-1 segments (or one class name for all; None: lim's default class): each segment is timed under its class's
    speed and acceleration, and its sd_max (a TCP cap written for the NEAR cap) x the class's ratio.
    `info` (a dict, optional): filled with each tick's class and its limits (tick_vel / tick_acc, rad/s and
    rad/s^2: the class of the segment the tick's path position is in), for checks and analysis."""
    Q = np.asarray(path, float)
    marks_s = None
    if at is not None and Q.ndim == 2 and len(Q) >= 2:
        cum = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(Q, axis=0)).max(axis=1))])
        marks_s = [float(cum[min(max(int(i), 0), len(Q) - 1)]) for i in at]
    out = _time_path(Q, lim, sd_max, smooth, marks_s, link, classes, info)
    return out if at is not None else out[0]


def _time_path(Q, lim, sd_max, smooth, marks_s, link=None, classes=None, info=None):
    if Q.ndim != 2 or len(Q) < 2:
        return np.zeros((0, Q.shape[-1] if Q.ndim == 2 else 0)), [0] * len(marks_s or [])
    vel_seg, acc_seg, ratio = class_arrays(lim, len(Q) - 1, classes)
    sd_seg = None if sd_max is None else np.asarray(sd_max, float) * lim.scale * ratio
    names = [n for n, _, _, _ in lim.classes] or [lim.default]
    cls_seg = np.array([names.index(c) if c in names else -1 for c in
                        ([classes or lim.default] * (len(Q) - 1) if classes is None or isinstance(classes, str) else classes)],
                       float)
    Q, sd_seg, vel_seg, acc_seg, cls_seg = _dedup(Q, sd_seg, vel_seg, acc_seg, cls_seg)
    if len(Q) < 2:
        return np.zeros((0, Q.shape[1])), [0] * len(marks_s or [])
    seg = np.abs(np.diff(Q, axis=0)).max(axis=1)
    ss = np.concatenate([[0.0], np.cumsum(seg)])
    S = float(ss[-1])
    n_grid = int(min(GRID_MAX, max(20, math.ceil(S / GRID_STEP) + 1)))
    grid = np.linspace(0.0, S, n_grid)
    window = max(1, int(round(lim.jerk_time / lim.dt))) if smooth else 1
    # each class's speed and accel reach past its own segments by the path the moving average spans at that
    # class's speed (both sides): a tick whose position is in a slower class then averages only samples that
    # were already at (or under) that class's speed and accel (before: ~0.12 s of the faster class leaked in)
    reach = window * lim.dt * vel_seg
    caps = _grid_caps(ss, grid, sd_seg, lim, vel_seg, reach)
    acc = _class_on_grid(ss, grid, acc_seg, reach)
    G = _shape(Q, ss, grid)
    caps = np.minimum(caps, _turn_caps(Q, ss, grid, lim, acc))
    if link is not None:
        caps = np.maximum(np.minimum(caps, _link_caps(Q, ss, grid, link)), 1e-4)
    for fit in range(CLASS_FIT_ITERS + 1):
        sd = _profile_toppra(G, grid, caps, lim, acc) if _ta is not None else None
        if sd is None:
            sd = _profile_plain(G, grid, caps, lim, acc)
        sd = np.minimum(sd, caps)
        sd[0] = sd[-1] = 0.0
        if not np.all(sd[1:-1] > 0):  # a zero inside (a numerically stuck point): keep moving, slowly
            sd[1:-1] = np.maximum(sd[1:-1], 1e-3)
        s = _s_of_t(grid, sd, lim.dt)
        out = _smooth(_at(Q, ss, s), Q[0], window)
        if window <= 1:
            break
        # every tick against its class (the profile's speed and accel of the segment its position is in): the
        # averaged polyline turns its corners and joins its classes a little differently from the profile the
        # timing solved for (twin 12-08: up to 1.7x the approach accel, 1.2x at transit, at corners and class
        # joins). Where a tick is over, the path speed around it (the stretch its average spans) comes down by that
        # share (accel: its square root), and the profile is solved again
        (rv, ra), s_sm = _class_excess(Q, out, s, window, ss, vel_seg, acc_seg, lim.dt, split=True)
        r = np.maximum(rv, np.sqrt(ra))
        if max(rv.max(), ra.max()) <= 1.0 + CLASS_TOL or fit == CLASS_FIT_ITERS:
            break
        f = np.ones(len(grid))
        for k in np.flatnonzero(r > 1.0):
            d = reach[min(int(np.searchsorted(ss, s_sm[k], side="right")) - 1, len(reach) - 1)]
            near = (grid >= s_sm[k] - d) & (grid <= s_sm[k] + d)
            f[near] = np.minimum(f[near], 1.0 / float(r[k]))
        caps = np.where(f < 1.0, np.maximum(np.minimum(caps, sd * f), 1e-4), caps)
    limit = SAFE_SHARE * lim.cap * lim.dt
    for _ in range(8):  # the backstop: no tick above SAFE_SHARE of the cap (and of the link limit), ever -- and none
        # above its class's speed / accel (+ CLASS_TOL): slowed uniformly until none is
        over = np.abs(np.diff(np.vstack([Q[:1], out]), axis=0)).max() / limit
        if link is not None:
            over = max(over, float(np.max(link[0](np.vstack([Q[:1], out])), initial=0.0)) / (SAFE_SHARE * link[1] * lim.dt))
        if window > 1:
            r, _ = _class_excess(Q, out, s, window, ss, vel_seg, acc_seg, lim.dt, split=True)
            over = max(over, float(r[0].max()) / (1.0 + CLASS_TOL), math.sqrt(float(r[1].max()) / (1.0 + CLASS_TOL)))
        if over <= 1.0:
            break
        s = _stretch(s, float(over) * 1.001)
        out = _smooth(_at(Q, ss, s), Q[0], window)
    out[-1] = Q[-1]
    if info is not None:
        s_sm = _smooth(s[:, None], np.zeros(1), window)[:, 0]  # each tick's path position (the same average)
        k = np.clip(np.searchsorted(ss, s_sm, side="right") - 1, 0, len(vel_seg) - 1)
        info.update(s=s_sm, seg=k, tick_vel=vel_seg[k], tick_acc=acc_seg[k], dt=lim.dt,
                    tick_class=[names[int(c)] if c >= 0 else "?" for c in cls_seg[k]])
    # where the (smoothed) move passes each mark: the raw profile's tick, plus the average's half window
    ticks = [0 if m <= 1e-12 else min(len(out) - 1, int(np.searchsorted(s, m - 1e-9)) + (window - 1) // 2)
             for m in (marks_s or [])]
    return out, ticks


HAND_SCALE_MAX = 4.0  # the hand-line speed scale never goes above this (a typo must not make the lines ballistic)


def hand_speed_scale() -> float:
    """configs/motion_timing.yaml `hand_speed_scale` (env ROPLAY_HAND_SPEED_SCALE): every hand-line speed limit
    (the grasp lines, the lift, the carry: the m/s numbers in grab / skills / cartesian, "slow until the real arm's
    tracking is measured") x this, clamped to (0, HAND_SCALE_MAX]. 1.0 = as before. Safety review 12-10, D5: the
    tracking is measured now (7-16 mrad at 1.0-1.5 rad/s), and these lines are most of the motion time. The joint
    and link-point limits still apply on every tick; the rehearsal and the real run read the same value."""
    v = _config().get("hand_speed_scale", 1.0)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return 1.0
    return min(max(v, 1e-3), HAND_SCALE_MAX) if v > 0 else 1.0


def tcp_caps(poses, speed: Optional[float] = None, turn: Optional[float] = None, Q=None) -> np.ndarray:
    """Per-segment ds/dt caps (for time_path's sd_max) from TCP limits: the hand moves at most `speed`
    m/s (x hand_speed_scale()) and turns at most `turn` rad/s. poses: [(pos, wxyz)] at each waypoint; Q: the
    waypoints."""
    import mink

    if speed:
        speed = float(speed) * hand_speed_scale()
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
           end: bool = True, marks: Optional[Mapping[int, Callable[[], None]]] = None, classes=None) -> int:
    """Time `path` ((N, J) or a list of {joint: rad} with `names`) and servo every sample, then end the
    stream. Commands are clipped a hair inside each joint's safe range (a start read a hair past a margin
    must not become a command the safety check refuses; clipping never makes a step bigger). `marks`:
    {waypoint index: fn()}, each called just before the tick at which the move passes that waypoint (a
    stage name changing mid-motion). `classes`: each segment's speed class (time_path; None: the default class).
    Returns the number of ticks sent."""
    names = list(names)
    if not isinstance(path, np.ndarray) and len(path) and isinstance(path[0], Mapping):
        Q = np.array([[p[n] for n in names] for p in path], float)
    else:
        Q = np.asarray(path, float)
    lim = lim or limits_for(robot)
    keys = sorted(marks or {})
    tag = getattr(robot, "tag_stream", None)  # RealG2: which class runs when, for the console (status only)
    bounds: list = []
    if tag is not None:
        from roplay.runtime.g2.arm_status import class_bounds

        bounds = class_bounds(classes)
    # (`at` only reports where the move passes those waypoints: the samples are the same with or without bounds)
    tinfo: Optional[dict] = {} if TRACE is not None else None
    samples, ticks = time_path(Q, lim, sd_max, at=keys + bounds, link=link_for(robot, names), classes=classes,
                               info=tinfo)
    ticks, bound_ticks = ticks[:len(keys)], ticks[len(keys):]
    if TRACE is not None and len(samples):  # (analysis only: what each class ran at; the robot's log is untouched)
        TRACE.append({"names": list(names), "Q": Q.copy(), "samples": np.asarray(samples).copy(), "dt": lim.dt,
                      "tick_vel": tinfo.get("tick_vel"), "tick_acc": tinfo.get("tick_acc"),
                      "tick_class": tinfo.get("tick_class"),
                      "classes": _class_runs(classes, len(Q) - 1, lim.default), "cap": lim.cap,
                      "seg_classes": list(classes) if classes is not None and not isinstance(classes, str)
                      else [classes or lim.default] * (len(Q) - 1), "t": float(robot.now())})
    due: dict = {}
    for k, tk in zip(keys, ticks):
        due.setdefault(tk, []).append(marks[k])
    if clip:
        lo = np.array([robot.profile.safe_range(n)[0] + CLIP_HAIR for n in names])
        hi = np.array([robot.profile.safe_range(n)[1] - CLIP_HAIR for n in names])
        samples = np.minimum(np.maximum(samples, lo), hi)
    adv = lookahead(robot, names, samples, lim)  # None unless the robot has ROPLAY_LOOKAHEAD on (RealG2)
    if tag is not None and len(samples):
        try:
            from roplay.runtime.g2.arm_status import class_starts

            off = 0 if adv is None else int(adv[2])
            tag(class_starts(classes, bound_ticks, bounds, lim.default, off), len(samples) if adv is None else len(adv[0]))
        except Exception:  # noqa: BLE001 -- a status tag is never a reason not to move
            pass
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
    (the cap and the link limit in force, and no tick accelerating harder than its stretch of the plan or the
    slowest class's accel, from the command the robot stands at now). Logged as "lookahead"."""
    mode = getattr(robot, "lookahead", None)
    if not mode or len(samples) < 2:
        return None
    from roplay.robot.speed_cap import current_cap
    from roplay.runtime.g2 import arm_lookahead

    names = list(names)
    S = np.asarray(samples, float)
    est = getattr(robot, "lead", None)  # RealG2's lead_adapt.LeadEstimator (profile values, adapted online)
    if est is not None and mode in ("uniform", "joint"):
        v = float(np.abs(np.diff(S, axis=0)).max()) / lim.dt if len(S) > 1 else 0.0
        tau = est.taus(names, v, uniform=mode == "uniform")
    else:  # a fixed lead in seconds (ROPLAY_LOOKAHEAD=0.06), or a robot without an estimator: the profile's lead
        tau = arm_lookahead.taus(names, mode, lead=robot.profile.lookahead.lead_s)
    if tau is None:
        return None
    Q = np.vstack([np.array(robot.commanded_positions(names), float)[None, :], S])  # from where it stands
    C, P, info = arm_lookahead.advance(Q, lim.dt, tau, cap_step=current_cap(robot) * lim.dt,
                                       acc_step=min([a for _, _, a, _ in lim.classes] or [lim.acc]) * lim.dt * lim.dt,
                                       link=link_for(robot, names))
    rec = getattr(robot, "_record", None)
    if rec is not None:
        rec("lookahead", ticks=len(S), mode=info["mode"], ramp_s=info["ramp_s"], preroll=info["preroll"],
            lead_ticks=info["lead_ticks"], why=info["why"])
    return None if info["mode"] is None else (C[1:], P[1:], int(info["preroll"]))


def _class_runs(classes, n_seg: int, default: str):
    """A stream's classes, compactly: [[class, segments], ...] in order."""
    if classes is None or isinstance(classes, str):
        return [[classes or default, n_seg]]
    out: list = []
    for c in classes:
        if out and out[-1][0] == c:
            out[-1][1] += 1
        else:
            out.append([c, 1])
    return out


def summary(samples: np.ndarray, dt: float) -> dict:
    """Peak speed and acceleration of a sampled move (for tests and the before/after numbers)."""
    if len(samples) < 3:
        return {"ticks": len(samples), "peak_vel": 0.0, "peak_acc": 0.0}
    v = np.diff(samples, axis=0) / dt
    a = np.diff(v, axis=0) / dt
    return {"ticks": len(samples), "s": len(samples) * dt, "peak_vel": float(np.abs(v).max()),
            "peak_acc": float(np.abs(a).max())}
