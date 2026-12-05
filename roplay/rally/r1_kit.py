"""Stage R1 measurement kit: the fits behind scripts/rally_r1_kit.py (docs/research/ping_pong_r1_protocol.md).

Pure analysis (no robot, no twin) plus the twin stand-ins the dry-runs use:

- table bounce / rubber: `roplay.rally.ball_calib` (bounce_events + fit_table, surface_events + fit_rubber);
  `aim_ball` / `toss_plan` / `rubber_tosses` make the twin's tosses;
- eyes: `static_noise` (a ball on a stand at several ranges: per-hold scatter, detection rate) against the
  twin's assumed stereo noise (`twin_sigma`);
- arm: `fit_lag` (command -> measured joints, per joint and pooled, from velocities so a static sag
  doesn't matter), `push_metrics` (the measured blade through the planned contact plane: timing error,
  speed along the face), `fit_time_offset` (a ball fixed on the blade, seen by the eyes vs the blade from
  the measured joints: the camera stamp's offset from the joint clock -- the eyes' true latency part);
  `DelayedRobot` (twin only: a known command delay, to show the lag fit recovers it).
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import ball_physics as bp

TWIN_SIGMA0, TWIN_SIGMA_K = 0.004, 0.003  # the twin tracker's per-axis noise: s0 + k range^2 (roplay.rally.tracker)
RANGE_BINS = ((0.0, 1.5, "<1.5 m"), (1.5, 2.5, "1.5-2.5 m"), (2.5, 9.0, ">2.5 m"))


def range_bin(r: float) -> str:
    return next(lbl for lo, hi, lbl in RANGE_BINS if lo <= r < hi)


def twin_sigma(r: float) -> float:
    """3-D noise (m) the twin's eyes assume at range r: sqrt(3) x the per-axis sigma."""
    return float(np.sqrt(3) * (TWIN_SIGMA0 + TWIN_SIGMA_K * r * r))


# --- tosses for the twin ---------------------------------------------------------------------------
def aim_ball(start, target, T: float, w=None, prm: Optional[bp.BallParams] = None, iters: int = 6) -> np.ndarray:
    """Launch velocity that flies a ball (spin w, no contacts) from start to target in T s (shooting)."""
    prm = prm or bp.BallParams()
    start, target = np.asarray(start, float), np.asarray(target, float)
    w = np.zeros(3) if w is None else np.asarray(w, float)
    v = (target - start) / T + np.array([0.0, 0.0, 0.5 * bp.G * T])
    for _ in range(iters):
        P, V = start.copy(), v.copy()
        h = T / 200
        for _ in range(200):
            V = V + bp.accel(V[None], w[None], prm)[0] * h
            P = P + V * h
        v = v - (P - target) / T
    return v


def toss_plan(rng: np.random.Generator, kind: str) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """A hand toss that bounces once on the robot's half (x < 0) within ~2.5 m of the head: (start,
    bounce point, flight time, spin kind). kind: "flat" / "top" / "back"."""
    side = rng.random() < 0.4  # from the side of the table, else from beyond the net
    start = (np.array([rng.uniform(-0.6, -0.2), rng.choice([-1, 1]) * rng.uniform(0.85, 1.0), rng.uniform(0.25, 0.55)]) if side
             else np.array([rng.uniform(0.2, 0.6), rng.uniform(-0.5, 0.6), rng.uniform(0.25, 0.55)]))
    bounce = np.array([rng.uniform(-1.15, -0.5), rng.uniform(-0.45, 0.6), bp.BallParams().radius])
    return start, bounce, float(rng.uniform(0.3, 0.7)), kind


def spin_vec(kind: str, v: np.ndarray, mag: float) -> np.ndarray:
    if kind == "flat":
        return np.zeros(3)
    ax = bp.topspin_axis(v)
    return (1.0 if kind == "top" else -1.0) * mag * ax


def rubber_tosses(rng: np.random.Generator, centre: np.ndarray, n_face: np.ndarray, R: np.ndarray, count: int,
                  prm: Optional[bp.BallParams] = None, speeds=(1.5, 4.5)):
    """Tosses at a still blade (centre, face normal n_face, rotation R; table frame): from 0.6-1.0 m in front
    of the face, up to ~45 deg off its normal (a tangential part to measure the grip), hitting within 4 cm
    of the centre, 1.5-4.5 m/s, light random spin. Yields (start, velocity, spin)."""
    prm = prm or bp.BallParams()
    off = prm.radius + 0.006
    out = []
    for _ in range(count):
        tgt = centre + n_face * off + R[:, 0] * rng.uniform(-0.04, 0.04) + R[:, 1] * rng.uniform(-0.04, 0.04)
        a, b = np.radians(rng.uniform(-45, 45)), np.radians(rng.uniform(-15, 20))  # across, upward
        d = n_face * np.cos(a) + R[:, 0] * np.sin(a)
        d = d * np.cos(b) + np.array([0.0, 0.0, 1.0]) * np.sin(b)
        d /= np.linalg.norm(d)
        dist = rng.uniform(0.6, 1.0)
        start = tgt + d * dist
        start[2] = max(start[2], 0.10)  # over the table top
        spd = rng.uniform(*speeds)
        w = rng.normal(0, 30.0, 3)
        out.append((start, aim_ball(start, tgt, dist / spd, w, prm), w))
    return out


def scene_tracks(scene, launches, rate_hz: float, noise: Callable[[np.ndarray], float], rng: np.random.Generator,
                 t_max: float = 1.0, keep=lambda p: p[2] > -0.05):
    """Fly each (start, v, w) in a PingPongScene (paddle wherever the caller set it) and observe it at
    rate_hz with per-axis noise sigma noise(p): [(stamps, positions, sigmas)] (fast path for tests)."""
    tracks = []
    for start, v, w in launches:
        scene.launch(start, v, w)
        scene.clear_touches()
        t0 = scene.now()
        scene.step(rng.uniform(0, 1.0 / rate_hz))
        ts, ps = [], []
        while scene.now() - t0 < t_max:
            p = scene.ball_pos()
            if not keep(p):
                break
            ts.append(scene.now() - t0)
            ps.append(p)
            scene.step(1.0 / rate_hz)
        if len(ts) < 6:
            continue
        ps = np.array(ps)
        sg = np.array([noise(p) for p in ps])
        tracks.append((np.array(ts), ps + rng.normal(0, 1, ps.shape) * sg[:, None], sg))
    return tracks


# --- eyes ------------------------------------------------------------------------------------------
def static_noise(seen: Sequence, holds: Sequence[Tuple[float, float, str]], head: np.ndarray,
                 settle_s: float = 0.3) -> List[Dict]:
    """Per hold (t0, t1, label) of a ball on a stand: frames in [t0 + settle, t1], the share with the ball,
    its range from the head, and the scatter (std of the best 95%) -- 3-D, along the ray
    (stereo depth, the weak axis) and across it -- vs the twin's assumption at that range."""
    head = np.asarray(head, float)
    out = []
    for t0, t1, label in holds:
        rows = [(t, o) for t, o in seen if t0 + settle_s <= t <= t1]
        P = np.array([o.pos_table_m for _, o in rows if o is not None])
        rec = {"hold": label, "frames": len(rows), "found": int(len(P)), "found_frac": round(len(P) / max(1, len(rows)), 3)}
        if len(P) >= 5:
            med = np.median(P, 0)
            r = float(np.linalg.norm(med - head))
            ray = (med - head) / r
            D = P - med
            keep = np.linalg.norm(D, axis=1) <= np.percentile(np.linalg.norm(D, axis=1), 95) + 1e-12  # drop the worst 5%
            D = D[keep] - D[keep].mean(0)
            sd = D.std(0)  # std, not MAD: a still ball's depth jumps between a few disparity steps
            along = D @ ray
            across = D - np.outer(along, ray)
            s_al = float(along.std())
            s_ac = float(np.sqrt(np.mean(np.sum(across * across, 1)) / 2))  # per axis
            mad = sd
            rec.update(range_m=round(r, 3), bin=range_bin(r), sigma3d_mm=round(1e3 * float(np.linalg.norm(mad)), 2),
                       sigma_depth_mm=round(1e3 * s_al, 2), sigma_across_mm=round(1e3 * s_ac, 2),
                       twin_sigma3d_mm=round(1e3 * twin_sigma(r), 1), position=np.round(med, 4).tolist())
        out.append(rec)
    return out


def noise_by_bin(holds: Sequence[Dict]) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for lo, hi, lbl in RANGE_BINS:
        hs = [h for h in holds if h.get("bin") == lbl]
        if hs:
            out[lbl] = {"holds": len(hs), "sigma3d_mm": round(float(np.median([h["sigma3d_mm"] for h in hs])), 2),
                        "twin_sigma3d_mm": round(float(np.median([h["twin_sigma3d_mm"] for h in hs])), 1),
                        "ratio_to_twin": round(float(np.median([h["sigma3d_mm"] / h["twin_sigma3d_mm"] for h in hs])), 2)}
    return out


# --- arm -----------------------------------------------------------------------------------------
def _vel(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.gradient(q, t, axis=0)


def fit_lag(t: np.ndarray, cmd: np.ndarray, meas: np.ndarray, names: Sequence[str], max_lag: float = 0.25,
            step: float = 0.001, min_vel: float = 0.03) -> Dict:
    """Command -> motion lag: the delay tau that best maps the commanded joint velocity onto the measured
    one (meas_dot(t) ~ cmd_dot(t - tau)), per joint (joints that moved faster than min_vel rad/s) and
    pooled. Velocities, not positions: a joint's static offset (gravity sag under an impedance
    controller) doesn't bias it. Also the gain (measured / commanded speed at the best tau)."""
    t = np.asarray(t, float)
    cmd, meas = np.asarray(cmd, float), np.asarray(meas, float)
    vc, vm = _vel(t, cmd), _vel(t, meas)
    taus = np.arange(0.0, max_lag + 1e-12, step)
    per, pooled = {}, np.zeros(len(taus))
    used = []
    for j, name in enumerate(names):
        moving = np.abs(vc[:, j]) > min_vel
        if moving.sum() < 10:
            continue
        cost = np.array([np.mean((vm[:, j] - np.interp(t - tau, t, vc[:, j])) ** 2) for tau in taus])
        k = int(np.argmin(cost))
        tau = _parabola(taus, cost, k)
        sh = np.interp(t - tau, t, vc[:, j])
        m = np.abs(sh) > min_vel
        gain = float(np.sum(vm[m, j] * sh[m]) / max(np.sum(sh[m] ** 2), 1e-12))
        per[name] = {"lag_ms": round(1e3 * tau, 1), "gain": round(gain, 3),
                     "rms_rad_s": round(float(np.sqrt(cost[k])), 4), "peak_cmd_rad_s": round(float(np.abs(vc[:, j]).max()), 3)}
        pooled += cost / max(np.var(vc[moving, j]), 1e-9)
        used.append(name)
    if not used:
        return {"joints": {}, "lag_ms": None}
    k = int(np.argmin(pooled))
    return {"joints": per, "lag_ms": round(1e3 * _parabola(taus, pooled, k), 1), "joints_used": used,
            "lag_spread_ms": round(float(np.std([per[n]["lag_ms"] for n in used])), 1)}


def _parabola(x, y, k) -> float:
    if 0 < k < len(x) - 1:
        a, b, c = y[k - 1], y[k], y[k + 1]
        den = a - 2 * b + c
        if den > 1e-15:
            return float(x[k] + 0.5 * (a - c) / den * (x[1] - x[0]))
    return float(x[k])


def push_metrics(t: np.ndarray, blade: np.ndarray, p_hit: np.ndarray, n: np.ndarray, t_contact: float,
                 push_planned: float) -> Optional[Dict]:
    """The measured blade (table frame, per tick) through the planned contact: when its centre crosses the
    contact plane (through p_hit, normal n) vs the plan, its speed along n there, its peak speed along n,
    and how far off the planned point it crossed (across the face)."""
    t, blade = np.asarray(t, float), np.asarray(blade, float)
    s = (blade - p_hit) @ n
    vs = np.gradient(s, t)
    cr = [i for i in range(1, len(s)) if s[i - 1] < 0 <= s[i]]
    if not cr:
        return {"crossed": False, "s_max_mm": round(1e3 * float(s.max()), 1), "push_planned": round(push_planned, 3),
                "peak_speed": round(float(vs.max()), 3)}
    i = min(cr, key=lambda i: abs(t[i] - t_contact))
    a = -s[i - 1] / (s[i] - s[i - 1])
    tc = t[i - 1] + a * (t[i] - t[i - 1])
    pc = blade[i - 1] + a * (blade[i] - blade[i - 1])
    v_at = vs[i - 1] + a * (vs[i] - vs[i - 1])
    off = (pc - p_hit) - ((pc - p_hit) @ n) * n
    return {"crossed": True, "timing_err_ms": round(1e3 * (tc - t_contact), 1), "speed_at_contact": round(float(v_at), 3),
            "push_planned": round(push_planned, 3), "peak_speed": round(float(vs.max()), 3),
            "miss_across_mm": round(1e3 * float(np.linalg.norm(off)), 1)}


def fit_time_offset(cam_t: np.ndarray, cam_p: np.ndarray, ref_t: np.ndarray, ref_p: np.ndarray, ref_R: np.ndarray,
                    max_off: float = 0.2, step: float = 0.001, outlier_m: float = 0.03) -> Dict:
    """A ball fixed on the blade: camera sightings (cam_t stamps, cam_p table frame) vs the blade from the
    measured joints (ref_t, centre ref_p (n, 3), rotation ref_R (n, 3, 3)). Model cam_p(t) = ref_p(t - tau)
    + ref_R(t - tau) o, o the ball's (unknown, fitted) place on the blade. tau > 0: the camera's stamps
    are tau later than when the frame really saw the ball (relative to the joint clock) -- add it to the
    eyes' latency. Two passes: sightings over `outlier_m` (or 5x the median) off the first fit -- stray
    detections, another ball -- are dropped. Returns tau, the offset o, the residual and how many were dropped."""
    cam_t, cam_p = np.asarray(cam_t, float), np.asarray(cam_p, float)
    ref_t, ref_p, ref_R = np.asarray(ref_t, float), np.asarray(ref_p, float), np.asarray(ref_R, float)
    taus = np.arange(-max_off, max_off + 1e-12, step)
    Rf = ref_R.reshape(len(ref_t), 9)
    inside = (cam_t - max_off >= ref_t[0]) & (cam_t + max_off <= ref_t[-1])  # the same sightings at every tau
    keep = inside.copy()

    def model(tau, idx):
        tq = cam_t[idx] - tau
        P = np.column_stack([np.interp(tq, ref_t, ref_p[:, k]) for k in range(3)])
        Rm = np.column_stack([np.interp(tq, ref_t, Rf[:, k]) for k in range(9)]).reshape(-1, 3, 3)
        return P, Rm

    def scan(idx):
        costs, offs = [], []
        for tau in taus:
            P, Rm = model(tau, idx)
            A = Rm.reshape(-1, 3)
            bb = (cam_p[idx] - P).reshape(-1)
            o = np.linalg.lstsq(A, bb, rcond=None)[0]
            r = bb - A @ o
            costs.append(float(np.mean(r * r) * 3))
            offs.append(o)
        return np.array(costs), offs

    if keep.sum() < 10:
        return {"stamp_late_ms": None, "resid_mm": None, "sightings": int(keep.sum())}
    for _ in range(2):
        costs, offs = scan(keep)
        k = int(np.argmin(costs))
        P, Rm = model(taus[k], inside)
        res = np.linalg.norm(cam_p[inside] - P - Rm @ offs[k], axis=1)
        lim = max(outlier_m, 5 * float(np.median(res)))
        keep = inside.copy()
        keep[np.flatnonzero(inside)[res > lim]] = False
    costs, offs = scan(keep)
    k = int(np.argmin(costs))
    tau = _parabola(taus, costs, k)
    # how sharp the minimum is: the residual a +20 ms error would leave (a still blade can't time anything)
    k20 = min(len(taus) - 1, k + int(round(0.02 / step)))
    return {"stamp_late_ms": round(1e3 * tau, 1), "ball_on_blade_mm": np.round(1e3 * offs[k], 1).tolist(),
            "resid_mm": round(1e3 * float(np.sqrt(costs[k])), 2), "resid_at_plus20ms_mm": round(1e3 * float(np.sqrt(costs[k20])), 2),
            "sightings": int(inside.sum()), "dropped": int(inside.sum() - keep.sum())}


class DelayedRobot:
    """Twin only: a Robot whose servo commands take effect `delay` s late (a known transport lag, to show
    the lag fit finds it). Everything else passes through; every command still goes through the wrapped
    robot's own servo() and its safety checks."""

    def __init__(self, robot, delay: float):
        self._r = robot
        self._k = int(round(delay * robot.profile.control.joint_servo_rate_hz))
        self._q: List[Tuple[Sequence[str], Sequence[float]]] = []
        self._sent: Optional[Dict[str, float]] = None

    def __getattr__(self, name):
        return getattr(self._r, name)

    def servo(self, names, positions) -> None:
        self._q.append((list(names), list(positions)))
        if len(self._q) > self._k:
            n, p = self._q.pop(0)
        else:  # the first ticks: the stream starts from where the arm was told to be
            n = list(names)
            p = self._r.commanded_positions(n)
        self._r.servo(n, p)

    def end_servo(self) -> None:
        while self._q:  # the stream's tail still arrives, then it ends
            n, p = self._q.pop(0)
            self._r.servo(n, p)
        self._r.end_servo()

    def commanded_positions(self, names):
        """What the rally last told the arm (not yet what reached it): the rally plans from its own commands."""
        last = {}
        for n, p in self._q:
            last.update(zip(n, p))
        cur = dict(zip(names, self._r.commanded_positions(names)))
        cur.update({k: v for k, v in last.items() if k in cur})
        return [cur[k] for k in names]
