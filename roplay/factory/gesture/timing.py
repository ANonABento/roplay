"""A gesture's clock on the robot, its tape, and the measures of how well the motion survived.

**One time scale.** The retargeted key frames are on the source's clock. The robot's caps (the profile's: joint
speed and acceleration through roplay.motion.timing.limits, the link-point speed) are met by playing the WHOLE
gesture `s` times slower, s >= 1: every speed drops by s, every acceleration by s^2, the path and the rhythm's
shape stay. s is the largest of the three ratios (speed, sqrt of acceleration, link speed), found on the spline
through the key frames and confirmed on the servo ticks that will be sent (`build_tape`); `binding` names the cap
that set it. Nothing here names a number of the robot: a higher cap in the profile gives a smaller s when the job
is re-run.

**The tape.** What the skill plays: joint knots at TAPE_HZ on the robot's clock, kept as 0.1 mrad integers, and a
clamped cubic spline through them sampled at the servo rate (`servo_samples`). The same function makes the samples
for the caps check, the gate and the run, so what was checked is what is sent. Scaling a tape about its first row
(the neutral pose) by a share <= 1 makes every excursion, speed and acceleration that share: the smaller gesture
the skill falls back to in a tight space (`scaled`).

**Measures** (`motion_measures`): per part the gesture uses, the share of the person's motion the robot reproduces
(`fidelity`, below), the log dimensionless jerk of the robot's hand path beside the person's (roplay.rally.natural.
ldlj: time-scale free, so a uniformly slower copy scores the same), and how the speed profiles agree (rhythm).

    fidelity of an arm    1 - sum |r - h|^2 / sum |h - hang|^2    r, h: the robot's / the person's wrist from
                          the shoulder in chest axes, each over its own arm length; hang: the arm hanging. Summed
                          over the frames in which the arm is wholly in the gesture (ArmMotion.weight x the ends'
                          envelope >= FULL_WEIGHT): the person's hanging arm is not retargeted (the robot rests
                          in its own neutral), nor is the way between the two
    fidelity of torso / head   the same with rotation vectors from rest (degrees), weighted by the envelope
"""

from __future__ import annotations

import base64
import zlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TAPE_HZ = 20.0  # knots per second on the robot's clock
KNOT_RAD = 1e-4  # a knot is kept as an int16 of this many rad (+-3.27 rad: wider than any G2 joint range)
S_BUMP = 1.03  # the time scale grows by this while the servo ticks still step over a cap (spline round-off)
S_TRIES = 40
FINE = 8  # the spline is examined at this many points per key frame
MIN_KNOTS = 4
FULL_WEIGHT = 0.95  # an arm counts as wholly in the gesture from this weight


def _still_deg() -> Dict[str, float]:
    from roplay.factory.gesture.body import HEAD_USE_DEG, TORSO_USE_DEG

    return {"head": HEAD_USE_DEG, "torso": TORSO_USE_DEG}


# deg: a torso / head that turns no more than this over what the fidelity compares is still there (the clip's own
# rule for which parts move: roplay.factory.gesture.body, a still person's sway with a margin)
STILL_DEG = _still_deg()


@dataclass
class Caps:
    vel: Any  # rad/s: one number for every joint, or one per column of the tape (the plan's share of the cap)
    acc: Any  # rad/s^2: one number for every joint, or one per column of the tape (None: no limit)
    link: Optional[float]  # m/s per link point (None: no limit)
    cap: float  # rad/s: what the robot refuses above
    dt: float  # s, servo period


def acc_of(caps: Caps) -> Optional[np.ndarray]:
    """The caps' acceleration limit as an array (a number, or one per column; broadcast against the joints), None
    for no limit (None, or a number not above zero)."""
    if caps.acc is None:
        return None
    a = np.asarray(caps.acc, float)
    return None if a.ndim == 0 and not float(a) > 0 else a


def acc_ratio(A: np.ndarray, caps: Caps) -> np.ndarray:
    """Per row of accelerations A (rows, joints): the largest |a| / its joint's limit (zeros: no limit)."""
    a = acc_of(caps)
    A = np.atleast_2d(np.abs(np.asarray(A, float)))
    return np.zeros(len(A)) if a is None else (A / a).max(axis=1)


def caps_of(profile) -> Caps:
    """The caps a gesture is timed under, all from the profile: the default speed class at the NEAR cap
    (roplay.motion.timing.limits) and the NEAR link-point speed x the planners' share of it."""
    from roplay.motion import timing as mt
    from roplay.robot.speed_cap import LINK_SHARE

    lim = mt.limits(profile)
    link = profile.speed_caps.near_link_speed_m_s
    return Caps(min(lim.vel, lim.cap), lim.acc, None if not link else LINK_SHARE * float(link), lim.cap, lim.dt)


def way_samples(path: np.ndarray, caps: Caps, jerk_time_s: float, link=None,
                fallback_acc: Optional[float] = None) -> np.ndarray:
    """Servo targets (K, J) along a gesture's way in or out -- `path` (N, J) joint waypoints, start first, straight
    joint lines between them -- from rest to rest under the gesture's OWN caps (the class its clip is timed under:
    per-joint speed and acceleration, roplay.factory.gesture.speeds), not the planners' default class. Character
    controller plan 12-12, decision 2: "the envelope applies to every phase, transitions included"; before, a way ran
    at the `approach` class (0.38 rad/s) even beside an envelope clip, and the ways were 5.3 of a nod's 8.0 s.

    Timed by the one routine that times every planned arm move (roplay.motion.timing.time_path: time-optimal, then the
    acceleration ramped in over `jerk_time_s`, so the speed rises and falls as a bell, never steps), in joint
    coordinates divided by each joint's speed cap: there one speed limit of 1 holds every joint at its own cap (the
    routine knows one speed for all). The acceleration limit there is the tightest acc / vel of the joints that move,
    so no joint exceeds its own acceleration (a torso that moves with the arms holds the arms to the torso's ratio).
    `link`: (steps(Q) -> m per row pair, limit m/s) as roplay.motion.timing.link_for, on real joint rows. `fallback_acc`:
    the acceleration when the caps rate none (the vendor class). The last row is exactly the path's end."""
    from roplay.motion import timing as mt

    P = np.asarray(path, float)
    if P.ndim != 2 or len(P) < 2:
        return np.zeros((0, P.shape[-1] if P.ndim == 2 else 0))
    vel = np.broadcast_to(np.asarray(caps.vel, float), (P.shape[1],)).astype(float)
    acc = acc_of(caps)
    moves = np.abs(P - P[0]).max(axis=0) > 0.0
    if not moves.any():
        return np.zeros((0, P.shape[1]))
    if acc is None:
        if fallback_acc is None:
            raise ValueError("the caps rate no acceleration and no fallback was given")
        acc = np.full(P.shape[1], float(fallback_acc))
    acc = np.broadcast_to(acc, (P.shape[1],)).astype(float)
    a_norm = float(np.min(acc[moves] / vel[moves]))
    # (cap = 1 / SAFE_SHARE: time_path's backstop keeps every tick under SAFE_SHARE x cap = 1, i.e. each joint under its
    # own speed cap -- which already holds the planners' share of the class speed)
    lim = mt.Limits(vel=1.0, acc=a_norm, jerk_time=float(jerk_time_s), dt=float(caps.dt), cap=1.0 / mt.SAFE_SHARE,
                    scale=1.0, default="gesture")
    norm_link = None if link is None else (lambda U, _s=link[0]: _s(np.asarray(U, float) * vel), link[1])
    out = mt.time_path(P / vel, lim, link=norm_link) * vel
    if len(out):
        out[-1] = P[-1]
    return out


def caps_json(caps: Caps) -> Dict[str, Any]:
    """The caps as a report writes them (per-joint values as lists)."""
    a = acc_of(caps)
    return {"joint_speed_rad_s": np.round(caps.vel, 4).tolist(),
            "joint_acc_rad_s2": None if a is None else np.round(a, 4).tolist(), "link_speed_m_s": caps.link,
            "refused_above_rad_s": caps.cap}


def _spline(Q: np.ndarray, t: np.ndarray):
    from scipy.interpolate import CubicSpline

    return CubicSpline(t, Q, axis=0, bc_type="clamped")


def encode(knots: np.ndarray, unit: float = KNOT_RAD) -> Dict[str, Any]:
    """Knots (K, J) rad as text: int16 of `unit`, differenced along time, deflated, base64. (Any slowly varying
    series can go the same way: a step between two rows must fit an int16 of `unit`.)"""
    q = np.round(np.asarray(knots, float) / unit).astype(np.int64)
    d = np.vstack([q[:1], np.diff(q, axis=0)]) if len(q) else q
    if np.abs(d).max(initial=0) > np.iinfo(np.int16).max:
        raise ValueError("a knot (or a step between two) is outside what the tape's integers hold")
    return {"shape": list(q.shape), "unit_rad": unit,
            "data": base64.b64encode(zlib.compress(d.astype("<i2").tobytes(), 9)).decode("ascii")}


def decode(enc: Dict[str, Any]) -> np.ndarray:
    shape = tuple(int(x) for x in enc["shape"])
    d = np.frombuffer(zlib.decompress(base64.b64decode(enc["data"])), dtype="<i2").reshape(shape)
    return np.cumsum(d.astype(np.int64), axis=0) * float(enc["unit_rad"])


def servo_samples(knots: np.ndarray, tape_hz: float, dt: float) -> np.ndarray:
    """The servo targets a tape gives: (N, J), one per tick, the first one tick after the tape's start, the last
    exactly its last knot. A clamped cubic spline through the knots (at rest at both ends)."""
    knots = np.asarray(knots, float)
    T = (len(knots) - 1) / tape_hz
    n = max(1, int(np.ceil(T / dt - 1e-9)))
    t = np.minimum(np.arange(1, n + 1) * dt, T)
    out = _spline(knots, np.arange(len(knots)) / tape_hz)(t)
    out[-1] = knots[-1]
    return out


# --- a part of a tape, played from rest to rest ------------------------------------------------------------------
# The fastest change of the time rate in an ease: smoothstep 3x^2 - 2x^3 rises with slope at most 3/2 (at x = 1/2), so
# a joint moving at v when the rate eases from 0 to 1 over w seconds gains at most 3/2 v / w of acceleration
EASE_SLOPE = 1.5
EASE_REST_RAD_S = 1e-4  # rad/s: a cut where every joint is this slow is at rest already (no ease)
EASE_TRIES = 40  # the ease is lengthened by S_BUMP at most this many times until it is no sharper than the tape


def _eased_clock(L: float, w_in: float, w_out: float, ta: float, tb: float, tau: np.ndarray) -> np.ndarray:
    """The tape time shown at time tau of an eased part (`ease_part`) of length L: the rate eases from 0 to 1 over
    w_in (smoothstep), runs at 1, eases back to 0 over w_out; t(0) = ta, t(L) = tb. (The integral of smoothstep over
    [0, x] is x^3 - x^4 / 2: an ease covers half its length of the tape.)"""
    tau = np.clip(np.asarray(tau, float), 0.0, L)
    out = ta + (tau - 0.5 * w_in)
    if w_in > 0:
        x = np.clip(tau / w_in, 0.0, 1.0)
        out = np.where(tau < w_in, ta + w_in * (x ** 3 - x ** 4 / 2), out)
    if w_out > 0:
        y = np.clip((L - tau) / w_out, 0.0, 1.0)
        out = np.where(tau > L - w_out, tb - w_out * (y ** 3 - y ** 4 / 2), out)
    return out


def ease_part(knots: np.ndarray, tape_hz: float, a: int, b: int) -> Tuple[np.ndarray, float]:
    """(knots at tape_hz of the tape between knot a and knot b, played from rest to rest; the tape time of the
    result's first knot, so that tape time = it + result time in its middle). A tape is at rest only at its two
    ends: cut anywhere else, a part played on its own (servo_samples: a clamped spline, at rest at both ends) would
    stop a moving joint within one knot, an acceleration far over anything the tape was timed for. Instead the part
    runs along the tape's own path (the clamped spline through all its knots, what servo_samples plays of the whole)
    with its clock eased from rest at each cut that moves (smoothstep of the time rate, `_eased_clock`), over a
    window that asks no more acceleration than the tape itself reaches inside the part (EASE_SLOPE x the speed at
    the cut / that peak, lengthened by S_BUMP until the played samples confirm it). A cut at rest is not eased:
    the whole tape (a = 0, b = last) comes back as it is."""
    knots = np.asarray(knots, float)
    k = len(knots) - 1
    a, b = int(np.clip(a, 0, k)), int(np.clip(b, 0, k))
    if b <= a:
        return knots[a:b + 1].copy(), a / tape_hz
    sp = _spline(knots, np.arange(len(knots)) / tape_hz)
    ta, tb = a / tape_hz, b / tape_hz
    peak = float(np.abs(sp(np.linspace(ta, tb, (b - a) * FINE + 1), 2)).max())
    v_in, v_out = float(np.abs(sp(ta, 1)).max()), float(np.abs(sp(tb, 1)).max())
    if v_in <= EASE_REST_RAD_S and v_out <= EASE_REST_RAD_S or peak <= 0.0:
        return knots[a:b + 1].copy(), ta
    w_in = EASE_SLOPE * v_in / peak if v_in > EASE_REST_RAD_S else 0.0
    w_out = EASE_SLOPE * v_out / peak if v_out > EASE_REST_RAD_S else 0.0
    span = tb - ta
    # (the eases asked for, lengthened by S_BUMP each try; the knots' rounding is taken up afresh each try from these,
    # never compounded into them: compounded, the way out's ease grew a whole knot a try until the part no longer held
    # two eases and was played as cut -- the sharpest stop of all; the vendor wave's 0.55 s stroke, 12-12)
    new, t_first = None, ta
    for _ in range(EASE_TRIES):
        wi, wo = w_in, w_out
        if (wi + wo) / 2 > span:  # (a short part: the eases share it)
            f = 2 * span / (wi + wo)
            wi, wo = wi * f, wo * f
        n = max(MIN_KNOTS, int(np.ceil((span + (wi + wo) / 2) * tape_hz - 1e-9)))
        L = n / tape_hz
        if wo > 0:  # (the knots are on the tape's clock: the way out's ease takes up what is left of the last knot)
            wo = 2 * (L - span) - wi
        else:
            wi = 2 * (L - span)
        if wi + wo > L:  # (a part too short for two eases: at most MIN_KNOTS knots of the tape)
            if new is None:  # (played as cut)
                return knots[a:b + 1].copy(), ta
            break  # (the last try that held them)
        new = sp(_eased_clock(L, wi, wo, ta, tb, np.arange(n + 1) / tape_hz))
        new[0], new[-1] = sp(ta), sp(tb)
        t_first = ta - 0.5 * wi
        got = float(np.abs(np.diff(servo_samples(new, tape_hz, 1.0 / (tape_hz * FINE)), n=2, axis=0)).max()) * (tape_hz * FINE) ** 2
        if got <= peak * S_BUMP or (wi + wo) / 2 >= span:
            break
        w_in, w_out = w_in * S_BUMP, w_out * S_BUMP
    return new, t_first


def scaled(knots: np.ndarray, share: float, about: Optional[np.ndarray] = None) -> np.ndarray:
    """The tape made smaller about the pose `about` (default its first row, the neutral pose): every excursion from
    it x share."""
    knots = np.asarray(knots, float)
    o = knots[:1] if about is None else np.asarray(about, float)[None]
    return o + share * (knots - o)


def check_caps(Q: np.ndarray, start: np.ndarray, caps: Caps, link_steps=None) -> Dict[str, float]:
    """The servo targets Q (from `start`) against the caps, as ratios (<= 1: held): speed, acc, link."""
    full = np.vstack([np.asarray(start, float)[None], Q])
    V = np.diff(full, axis=0) / caps.dt
    A = np.diff(np.vstack([np.zeros((1, V.shape[1])), V, np.zeros((1, V.shape[1]))]), axis=0) / caps.dt
    out = {"speed": float((np.abs(V) / caps.vel).max()), "acc": float(acc_ratio(A, caps).max()),
           "top_speed_rad_s": float(np.abs(V).max()), "top_acc_rad_s2": float(np.abs(A).max())}
    top_link = float(np.max(link_steps(full)) / caps.dt) if link_steps is not None else None
    out["link"] = top_link / caps.link if top_link is not None and caps.link else 0.0
    if top_link is not None:
        out["top_link_m_s"] = top_link
    return out


@dataclass
class Tape:
    names: List[str]
    knots: np.ndarray  # (K, J) rad at tape_hz, first and last row the neutral pose
    tape_hz: float
    time_scale: float
    binding: str  # which cap set the time scale: "none", "speed", "acc" or "link"
    source_s: float  # the gesture's length on the source's clock
    info: Dict[str, Any] = field(default_factory=dict)
    # (K,) s: the moment of the person's clip each knot shows (None: knot k is the source at k / tape_hz / time_scale)
    clock: Optional[np.ndarray] = None

    @property
    def duration_s(self) -> float:
        return (len(self.knots) - 1) / self.tape_hz

    def source_time(self, t_robot) -> np.ndarray:
        """The person's clip time shown at robot time(s) t_robot (s since the tape's start)."""
        t = np.asarray(t_robot, float)
        if self.clock is None:
            return t / self.time_scale
        return np.interp(t, np.arange(len(self.clock)) / self.tape_hz, self.clock)


def build_tape(names: Sequence[str], Q_key: np.ndarray, fps: float, caps: Caps, link_steps=None,
               what_if: Optional[Dict[str, float]] = None) -> Tape:
    """The tape of key frames `Q_key` (on the source's clock at `fps`) under `caps` (module doc). link_steps(Q) ->
    metres per row pair (roplay.robot.speed_cap.LinkSpeed.path_steps), or None. what_if: {label: joint speed
    rad/s} -> the time scale that speed alone would ask for (reported, nothing is built for it)."""
    Q_key = np.asarray(Q_key, float)
    T = (len(Q_key) - 1) / fps
    sp = _spline(Q_key, np.arange(len(Q_key)) / fps)
    tau = np.linspace(0.0, T, (len(Q_key) - 1) * FINE + 1)
    v_src = float(np.abs(sp(tau, 1)).max())
    a_src = float(np.abs(sp(tau, 2)).max())
    l_src = float(np.max(link_steps(sp(tau))) / (tau[1] - tau[0])) if link_steps is not None else 0.0
    ratios = {"speed": float((np.abs(sp(tau, 1)) / caps.vel).max()),
              "acc": float(np.sqrt(acc_ratio(sp(tau, 2), caps).max())),
              "link": l_src / caps.link if caps.link else 0.0}
    binding = max(ratios, key=ratios.get)
    s = max(1.0, ratios[binding])
    if s == 1.0:
        binding = "none"
    for _ in range(S_TRIES):
        n = max(MIN_KNOTS, int(np.ceil(s * T * TAPE_HZ)))
        t = np.arange(n + 1) / TAPE_HZ
        knots = sp(np.minimum(t / s, T))
        knots[0], knots[-1] = Q_key[0], Q_key[-1]
        knots = decode(encode(knots))
        chk = check_caps(servo_samples(knots, TAPE_HZ, caps.dt), knots[0], caps, link_steps)
        worst = max(chk["speed"], chk["acc"], chk["link"])
        if worst <= 1.0:
            break
        s *= max(S_BUMP, worst if chk["speed"] >= worst or chk["link"] >= worst else float(np.sqrt(worst)))
    else:
        raise RuntimeError(f"no time scale up to {s:.0f} brings the tape under the caps ({chk})")
    info = {"source_peak": {"joint_speed_rad_s": round(v_src, 3), "joint_acc_rad_s2": round(a_src, 2),
                            "link_speed_m_s": round(l_src, 3)},
            "ratios": {k: round(v, 3) for k, v in ratios.items()},
            "caps": caps_json(caps),
            "tape_check": {k: round(v, 4) for k, v in chk.items()},
            "what_if": {k: round(max(1.0, v_src / v), 2) for k, v in (what_if or {}).items()}}
    return Tape(list(names), knots, TAPE_HZ, float(s), binding, T, info)


# --- one clock per phase ----------------------------------------------------------------------------------------
@dataclass
class Segment:
    """A stretch of a composed track (frames a..b inclusive) with its own clock: at least `floor` times slower
    than the person (the tempo asked for: 1 / tempo), more where the caps need it. `even`: one slowness over the
    whole stretch (a rhythm keeps its shape: the cycles); else each moment as slow as the caps need there and no
    slower (a pause stays a pause, a quick move is slowed: a lead-in, a lead-out, one stroke)."""
    a: int
    b: int
    kind: str  # "lead_in", "cycles", "lead_out", "gesture"
    floor: float = 1.0
    even: bool = False


# s on the source's clock: the window over which a moment's own need is taken (its largest) and then smoothed, so the
# clock changes gently; at a join of two segments the same smoothing makes the change of pace smooth
LOCAL_WINDOW_S = 0.2


def _ratios(sp, u: np.ndarray, caps: Caps, link_steps) -> Dict[str, np.ndarray]:
    """Per time in u (frame times of the spline sp): the slowness each cap alone asks for there."""
    v, a = np.abs(sp(u, 1)), np.abs(sp(u, 2))
    out = {"speed": (v / caps.vel).max(axis=1), "acc": np.sqrt(acc_ratio(a, caps)), "link": np.zeros(len(u))}
    if link_steps is not None and caps.link and len(u) > 1:
        st = np.asarray(link_steps(sp(u)), float) / (u[1] - u[0]) / caps.link
        out["link"] = np.maximum(np.append(st, st[-1]), np.insert(st, 0, st[0]))
    return out


def _segment_ratios(sp, u: np.ndarray, caps: Caps, link_steps) -> Dict[str, float]:
    """The slowness each cap alone asks for over the frame times u of the spline sp (the largest over u)."""
    return {k: float(v.max()) if len(v) else 0.0 for k, v in _ratios(sp, u, caps, link_steps).items()}


def _smooth_need(x: np.ndarray, w: int) -> np.ndarray:
    """A per-frame need made gentle without going under it anywhere: the largest over a window, then the mean over
    the same window (each mean is over values that are all at least the frame's own)."""
    from scipy.ndimage import maximum_filter1d, uniform_filter1d

    if w <= 1:
        return x
    return uniform_filter1d(maximum_filter1d(x, size=w, mode="nearest"), size=w, mode="nearest")


def build_warped_tape(names: Sequence[str], Q_key: np.ndarray, fps: float, caps: Caps, segments: Sequence[Segment],
                      src_t: Optional[np.ndarray] = None, link_steps=None, window_s: float = LOCAL_WINDOW_S) -> Tape:
    """The tape of a composed track `Q_key` (frames at `fps`) where each segment has its own clock (`Segment`):
    an `even` one the smallest single slowness that keeps it under `caps`, any other one the need of each moment
    (smoothed over window_s); either at least its `floor`. Confirmed on the servo ticks: a segment that still
    steps over a cap is made slower (and only that one) until none does. src_t: (len(Q_key),) the person's clip
    time of each frame (default frame / fps), kept per knot in `Tape.clock`."""
    Q_key = np.asarray(Q_key, float)
    n = len(Q_key)
    u_all = np.arange(n) / fps
    src_t = u_all if src_t is None else np.asarray(src_t, float)
    sp = _spline(Q_key, u_all)
    segs = list(segments)
    if segs[0].a != 0 or segs[-1].b != n - 1 or any(x.b != y.a for x, y in zip(segs[:-1], segs[1:])):
        raise ValueError("the segments must cover the track end to end, each starting where the one before ends")
    # the need of every frame: the largest of the caps' ratios over the spline between it and the next frame
    u = np.linspace(0.0, u_all[-1], (n - 1) * FINE + 1)
    rr = _ratios(sp, u, caps, link_steps)
    per = np.maximum.reduce([rr["speed"], rr["acc"], rr["link"]])
    frame_need = np.array([per[k * FINE:(k + 1) * FINE + 1].max() for k in range(n - 1)] + [per[-1]])
    w = max(1, int(round(window_s * fps)))
    need, binds, base = [], [], np.empty(n)
    for g in segs:
        sl = slice(g.a * FINE, g.b * FINE + 1)
        r = {k: float(v[sl].max()) for k, v in rr.items()}
        k = max(r, key=r.get)
        need.append(max(1.0, r[k]))
        binds.append(k if r[k] > 1.0 else "none")
        base[g.a:g.b + 1] = need[-1] if g.even else np.maximum(1.0, frame_need[g.a:g.b + 1])
    mult = [1.0] * len(segs)
    for _ in range(S_TRIES):
        raw = np.empty(n)
        for g, m_ in zip(segs, mult):
            raw[g.a:g.b + 1] = np.maximum(base[g.a:g.b + 1] * m_, g.floor)
        sl = _smooth_need(raw, w)
        for g, m_ in zip(segs, mult):  # (an even stretch keeps one pace inside; the smoothing only eases its ends)
            if g.even:
                inner = slice(min(g.b, g.a + w), max(g.a, g.b - w) + 1)
                sl[inner] = np.maximum(base[g.a] * m_, g.floor)
        t = np.concatenate([[0.0], np.cumsum(0.5 * (sl[1:] + sl[:-1]))]) / fps  # robot time of each frame
        K = max(MIN_KNOTS, int(np.ceil(t[-1] * TAPE_HZ)))
        tk = np.minimum(np.arange(K + 1) / TAPE_HZ, t[-1])
        uk = np.interp(tk, t, u_all)
        knots = sp(uk)
        knots[0], knots[-1] = Q_key[0], Q_key[-1]
        knots = decode(encode(knots))
        S = servo_samples(knots, TAPE_HZ, caps.dt)
        full = np.vstack([knots[:1], S])
        V = np.diff(full, axis=0) / caps.dt
        A = np.diff(np.vstack([np.zeros((1, V.shape[1])), V, np.zeros((1, V.shape[1]))]), axis=0) / caps.dt
        r_v = (np.abs(V) / caps.vel).max(axis=1)
        r_a = np.sqrt(acc_ratio(A, caps)[1:])
        r_l = (np.asarray(link_steps(full)) / caps.dt / caps.link) if link_steps is not None and caps.link else np.zeros(len(V))
        worst = np.maximum(np.maximum(r_v, r_a ** 2), r_l)  # (acceleration as its own ratio: <= 1 is held)
        if float(worst.max()) <= 1.0:
            break
        # the frames whose ticks step over: their segments, slower by what they miss (speed and link by the ratio,
        # acceleration by its square root) and at least S_BUMP
        t_s = np.arange(1, len(S) + 1) * caps.dt
        frame = np.interp(t_s, t, np.arange(n))
        for k, g in enumerate(segs):
            # (the smoothing's frames either side of a join are slow through both segments: both are looked at)
            inside = (frame >= g.a - w) & (frame <= g.b + w)
            if inside.any() and float(worst[inside].max()) > 1.0:
                f = max(float(r_v[inside].max()), float(r_l[inside].max()), float(r_a[inside].max()))
                mult[k] *= max(S_BUMP, f)
    else:
        raise RuntimeError(f"no slowness up to {max(mult):.0f}x the caps' own brings the tape under them")
    chk = check_caps(S, knots[0], caps, link_steps)
    dur_src = (n - 1) / fps
    clock = np.interp(uk, u_all, src_t)
    rows = []
    for g, nd, b in zip(segs, need, binds):
        robot_s, src_s = float(t[g.b] - t[g.a]), (g.b - g.a) / fps
        rows.append({"kind": g.kind, "frames": [g.a, g.b], "source_s": round(src_s, 3), "robot_s": round(robot_s, 2),
                     "slowness": round(robot_s / src_s, 3) if src_s > 0 else 1.0, "even": g.even,
                     "needed": round(float(nd), 3), "floor": round(float(g.floor), 3),
                     # what set it: the tempo asked for (slower than the caps need), else the cap that binds
                     "binding": "tempo" if g.floor > nd else b})
    longest = int(np.argmax([x["robot_s"] for x in rows]))
    info = {"segments": rows,
            "caps": caps_json(caps),
            "tape_check": {k: round(v, 4) for k, v in chk.items()}}
    seg_bind = rows[longest]["binding"]
    return Tape(list(names), knots, TAPE_HZ, float(t[-1] / dur_src) if dur_src > 0 else 1.0, seg_bind, dur_src, info, clock)


# --- measures ---------------------------------------------------------------------------------------------------
def _r2(err: np.ndarray, ref: np.ndarray, w: np.ndarray) -> Optional[float]:
    den = float(np.sum(w * np.sum(ref * ref, axis=1)))
    if den <= 1e-12:
        return None
    return float(max(0.0, 1.0 - float(np.sum(w * np.sum(err * err, axis=1))) / den))


def _corr(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def reference(motion, env: np.ndarray, rest: int) -> Dict[str, np.ndarray]:
    """What the measures compare the robot with: the person's motion as plain arrays on the source's clock (key
    frames): per arm the wrist over the arm's length and its weight, the torso's and head's rotation vectors from
    rest (degrees), the envelope."""
    from scipy.spatial.transform import Rotation

    out: Dict[str, np.ndarray] = {"env": np.asarray(env, float), "fps": np.array(motion.fps), "rest": np.array(rest)}
    out["torso"] = np.degrees(Rotation.from_matrix(motion.torso).as_rotvec())
    if motion.head is not None:
        out["head"] = np.degrees(Rotation.from_matrix(motion.head).as_rotvec())
    for s, a in motion.arms.items():  # (the sides the source shows)
        out[f"{s}_arm"] = a.wrist / a.length_m
        out[f"{s}_arm_w"] = a.weight * out["env"]
    return out


def robot_series(body, names: Sequence[str], Q: np.ndarray, neutral: Dict[str, float], parts: Sequence[str]) -> Dict[str, np.ndarray]:
    """The robot's side of the same arrays for joint rows Q (of `names`; the other joints at neutral), by forward
    kinematics on a roplay.factory.gesture.retarget.RobotBody: torso / head rotation vectors from neutral
    (degrees), each used arm's wrist from its shoulder in the chest's anatomical axes over the arm's length."""
    from scipy.spatial.transform import Rotation

    body.set(neutral)
    chest_n, head_n = body.rot(body.chest), body.head_in_chest()
    A = body.anat_to_chest()
    out: Dict[str, List[np.ndarray]] = {p: [] for p in parts}
    for row in np.asarray(Q, float):
        body.set(dict(zip(names, row)))
        d = body.d
        Rc, pc = d.xmat[body.chest].reshape(3, 3), d.xpos[body.chest]
        for p in parts:
            if p == "torso":
                out[p].append(np.degrees(Rotation.from_matrix(body.rot(body.chest) @ chest_n.T).as_rotvec()))
            elif p == "head":
                out[p].append(np.degrees(Rotation.from_matrix(body.head_in_chest() @ head_n.T).as_rotvec()))
            else:
                a = body.arms[p[0]]
                out[p].append(A.T @ (Rc.T @ (d.xpos[a.wrist] - pc) - a.shoulder_in_chest) / a.length_m)
    body.set(neutral)
    return {p: np.array(v) for p, v in out.items()}


def motion_measures(ref: Dict[str, np.ndarray], robot: Dict[str, np.ndarray], t_robot: np.ndarray, time_scale: float,
                    parts: Sequence[str], tau: Optional[np.ndarray] = None,
                    person: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
    """Fidelity, rhythm and jerk per part (module doc). robot[part]: (N, 3) at times t_robot (s since the tape
    started, the robot's clock); the person's arrays are read at `tau` (the moment of the person's clip each robot
    sample shows: Tape.source_time), by default t_robot / time_scale. A tape that plays fewer cycles than the person
    is compared with the cycles it plays. person: the person's own arrays, when `ref` is them made smaller (the size
    the tape plays): whether a part moves at all over what is compared is the person's (default: ref)."""
    from roplay.rally.natural import ldlj

    fps = float(ref["fps"])
    tau = np.asarray(t_robot, float) / time_scale if tau is None else np.asarray(tau, float)
    grid = np.arange(len(ref["env"])) / fps
    at = lambda x: np.stack([np.interp(tau, grid, x[:, k]) for k in range(x.shape[1])], 1)  # noqa: E731
    env = np.interp(tau, grid, ref["env"])
    hang = np.array([0.0, 0.0, -1.0])
    out: Dict[str, Any] = {}
    for p in parts:
        if p not in ref or p not in robot:
            continue
        h, r = at(ref[p]), robot[p]
        if p.endswith("_arm"):
            # (only where the arm is wholly in the gesture: nearer to hanging the robot's arm is, by the retarget's
            # own rule, part-way to its neutral arm and not meant to be where the person's is)
            w = (np.interp(tau, grid, ref[f"{p}_w"]) >= FULL_WEIGHT).astype(float)
            fid = _r2(r - h, h - hang, w)
        else:
            rest = int(ref["rest"])
            w = env
            # (the robot's copy may sit shifted in its joint range: compare each side's change from its own rest; a
            # part of the clip that does not hold the person's rest moment (a main phase) from each side's own mean
            # over it, weighted as the comparison is)
            if tau.min() <= grid[rest] <= tau.max():
                k = int(np.argmin(np.abs(tau - grid[rest])))
                r0, h0 = r[k], h[k]
            else:
                ww = w / w.sum() if w.sum() > 0 else np.full(len(w), 1.0 / max(1, len(w)))
                r0, h0 = ww @ r, ww @ h
            fid = _r2((r - r0) - (h - h0), h - h0, w)
            # (a part the person hardly turns over what is compared -- its range no more than a still person's sway,
            # the threshold the clip's parts were found with -- has no shape to reproduce there: not measured)
            own = at((person or ref)[p])
            if float(np.linalg.norm(np.ptp(own, axis=0))) <= STILL_DEG.get(p, 0.0):
                fid = None
        on = w > 0.5
        vh = np.linalg.norm(np.gradient(h, tau, axis=0), axis=1) if len(tau) > 2 else np.zeros(len(tau))
        vr = np.linalg.norm(np.gradient(r, tau, axis=0), axis=1) if len(tau) > 2 else np.zeros(len(tau))
        m: Dict[str, Any] = {"fidelity": None if fid is None else round(fid, 3),
                             "rhythm_corr": (lambda c: None if c is None else round(c, 3))(_corr(vh[on], vr[on]) if on.sum() > 3 else None)}
        if on.sum() >= 8:
            # (jerk on the robot's own clock for the robot, the source's for the person: the measure is time-scale free)
            m["ldlj_robot"] = round(float(ldlj(np.asarray(t_robot, float)[on], r[on])), 2)
            m["ldlj_person"] = round(float(ldlj(tau[on], h[on])), 2)
        out[p] = m
    return out


def joint_jerk(Q: np.ndarray, dt: float) -> float:
    """RMS joint jerk of servo targets, rad/s^3."""
    if len(Q) < 4:
        return 0.0
    return float(np.sqrt(np.mean((np.diff(Q, n=3, axis=0) / dt ** 3) ** 2)))
