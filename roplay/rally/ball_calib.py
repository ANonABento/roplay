"""Calibration hook: fit the ball / air / table parameters of roplay.rally.ball_physics to recorded
ball tracks (the robot's stereo recordings replayed through StereoTracker, or twin flights), and save
them for the predictor (`BallParams.load`).

Each track is one flight that bounces once on the table (a toss or a person's shot): pre-bounce frames
fix the air (drag; Magnus needs spin, which each track's own fit estimates), the turn at the bounce fixes
the table (restitution e0 / slope, friction mu). Per-track states (p0, v0, spin) are refit inside every
evaluation, so only the shared parameters are searched (scipy least_squares).

    tracks = split_tracks(replay(record_dir, tracker))     # [(stamps, positions, sigmas)]
    prm, rep = calibrate(tracks, fields=("table_e0", "table_mu", "cd"))
    prm.save("out/ping_pong/ball_params_robot.json")

What to record on Robot day (docs/research/ping_pong_rally.md section 6): ~20 tosses with no spin and
~20 with some top / back spin, bouncing once on the robot's half, inside 2.5 m of the head (stereo noise
grows with range^2); a ball launcher with known spin would let cm0 be fitted too.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.spin_fit import _positions, _spin_basis, fit_track

Track = Tuple[np.ndarray, np.ndarray, np.ndarray]  # stamps (n,), positions (n, 3), sigma per frame (n,)
BOUNDS = {"table_e0": (0.7, 1.05), "table_e_slope": (0.0, 0.06), "table_mu": (0.02, 0.6), "cd": (0.3, 0.8),
          "cm0": (0.0, 0.8), "paddle_e0": (0.6, 1.0), "paddle_et0": (0.0, 1.0)}


def split_tracks(stamped_obs: Sequence, gap_s: float = 0.12, min_frames: int = 8,
                 split_reversal: bool = True) -> List[Track]:
    """[(stamp, BallObservation or None)] -> flights: split where the ball is lost for gap_s or reverses
    along x (someone hit it; split_reversal=False keeps a paddle bounce inside one track, for the rubber
    fit `surface_events`)."""
    tracks, cur = [], []

    def close():
        if len(cur) >= min_frames:
            tracks.append((np.array([c[0] for c in cur]), np.array([c[1] for c in cur]), np.array([c[2] for c in cur])))

    for stamp, o in stamped_obs:
        if o is None:
            continue
        p = np.asarray(o.pos_table_m, float)
        s = float(np.sqrt(np.trace(np.asarray(o.cov_m2, float)) / 3))
        if cur:
            gap = stamp - cur[-1][0]
            rev = len(cur) >= 2 and (p[0] - cur[-1][1][0]) * (cur[-1][1][0] - cur[-2][1][0]) < 0 and \
                abs(p[0] - cur[-1][1][0]) / max(gap, 1e-3) > 1.0
            if gap > gap_s or (rev and split_reversal):
                close()
                cur = []
        cur.append((float(stamp), p, s))
    close()
    return tracks


def residuals(prm: bp.BallParams, tracks: Sequence[Track], spin_sigma: float = 150.0) -> np.ndarray:
    """Weighted residuals of every frame after refitting each track's state under prm."""
    out = []
    for ts, zs, sg in tracks:
        x, _ = fit_track(ts, zs, sg, prm, spin_sigma, iters=8)
        P = _positions(x[None], ts - ts[0], prm)[0]
        out.append(((P - zs) / sg[:, None]).ravel())
    return np.concatenate(out)


def bounce_events(tracks: Sequence[Track], prm: bp.BallParams, spin_sigma: float = 150.0) -> List[Dict]:
    """The table bounce of each track, measured: the frames before it and after it are fitted separately
    (smooth flights, no contact in either), the incoming one flown down to the table and the outgoing one
    flown back to that instant -> (v_in, spin_in, v_out) at the bounce."""
    out = []
    for ts, zs, sg in tracks:
        lows = [i for i in range(1, len(ts) - 1) if zs[i, 2] <= zs[i - 1, 2] and zs[i, 2] < zs[i + 1, 2] and zs[i, 2] < 0.10]
        if not lows:
            continue
        b = lows[0]
        # the outgoing flight ends before a second bounce or once the ball is below the top (off the table:
        # falling to the floor), which the one-bounce fit can't follow
        end = len(ts)
        for i in range(b + 2, len(ts)):
            if zs[i, 2] < -0.02 or (i < len(ts) - 1 and zs[i, 2] <= zs[i - 1, 2] and zs[i, 2] < zs[i + 1, 2] and zs[i, 2] < 0.10):
                end = i
                break
        pre = slice(0, b)
        post = slice(b + 1, end)
        if b < 5 or end - b - 1 < 4:
            continue
        x_in, rms_in = fit_track(ts[pre], zs[pre], sg[pre], prm, spin_sigma, iters=10)
        w_in = x_in[6:8] @ _spin_basis(x_in[3:6])
        # fly the incoming ball down to the table (no bounce: stop just before it)
        P, V, W = x_in[None, :3].copy(), x_in[None, 3:6].copy(), w_in[None].copy()
        t = float(ts[0])
        for _ in range(2000):
            V2 = V + bp.accel(V, W, prm) * 0.0005
            P2 = P + V2 * 0.0005
            if P2[0, 2] <= prm.radius:
                break
            P, V, t = P2, V2, t + 0.0005
        t_b = t
        x_out, rms_out = fit_track(ts[post], zs[post], sg[post], prm, spin_sigma, iters=10)
        w_out = x_out[6:8] @ _spin_basis(x_out[3:6])
        # the outgoing state back to the bounce instant (a few ms: one Euler step backwards per 0.5 ms)
        Vo, Wo = x_out[None, 3:6].copy(), w_out[None]
        tt = float(ts[post][0])
        while tt > t_b + 1e-9:
            h = min(0.0005, tt - t_b)
            Vo = Vo - bp.accel(Vo, Wo, prm) * h
            tt -= h
        out.append({"t": t_b, "v_in": V[0], "w_in": w_in, "v_out": Vo[0], "vn": float(-V[0, 2]),
                    "e": float(-Vo[0, 2] / V[0, 2]) if V[0, 2] < -0.1 else np.nan,
                    "p": P[0].copy(), "rms_in": float(rms_in), "rms_out": float(rms_out),
                    "frames": (b, end - b - 1)})
    return out


def fit_table(events: Sequence[Dict], prm: bp.BallParams, fit_slope: bool = None, max_slope_sd: float = 0.015) -> Dict:
    """Table restitution e = e0 - slope |v_n| (slope kept unless the events span >= 1 m/s of v_n, and kept
    too when the fitted slope's bootstrap sd is over max_slope_sd: e over the speeds seen is what matters,
    a badly known slope only spoils it elsewhere) and friction mu (grid search on the outgoing tangential
    velocity, given each ball's measured spin)."""
    ev = [e for e in events if np.isfinite(e["e"]) and 0.3 < e["e"] < 1.2]
    if not ev:
        return {}
    vn = np.array([e["vn"] for e in ev])
    ee = np.array([e["e"] for e in ev])
    if fit_slope is None:
        fit_slope = float(vn.max() - vn.min()) >= 1.0
    slope_sd = None
    if fit_slope:
        A = np.column_stack([np.ones(len(vn)), -vn])
        e0, slope = np.linalg.lstsq(A, ee, rcond=None)[0]
        slope = float(np.clip(slope, 0.0, 0.08))
        rng = np.random.default_rng(0)
        bs = [np.linalg.lstsq(A[i], ee[i], rcond=None)[0][1] for i in (rng.integers(0, len(ee), len(ee)) for _ in range(100))]
        slope_sd = float(np.std(bs))
        if slope_sd > max_slope_sd:
            fit_slope = False
    if not fit_slope:
        slope = prm.table_e_slope
        e0 = float(np.median(ee + slope * vn))
    mus = np.linspace(0.02, 0.6, 59)
    cost = []
    for mu in mus:
        q = prm.replace(table_mu=float(mu), table_e0=float(e0), table_e_slope=slope)
        c = 0.0
        for e in ev:
            v2, _ = bp.table_bounce(e["v_in"], e["w_in"], q)
            c += float(np.sum((v2[:2] - e["v_out"][:2]) ** 2))
        cost.append(c)
    mu = float(mus[int(np.argmin(cost))])
    q = prm.replace(table_mu=mu, table_e0=float(e0), table_e_slope=slope)
    vt_res = [float(np.linalg.norm(bp.table_bounce(e["v_in"], e["w_in"], q)[0][:2] - e["v_out"][:2])) for e in ev]
    rms = [r for e in ev for r in (e.get("rms_in"), e.get("rms_out")) if r is not None]
    return {"table_e0": round(float(e0), 4), "table_e_slope": round(slope, 4), "table_mu": round(mu, 3),
            "events": len(ev), "e_measured_median": round(float(np.median(ee)), 3),
            "vn_range": [round(float(vn.min()), 2), round(float(vn.max()), 2)], "slope_fitted": bool(fit_slope),
            "slope_sd": None if slope_sd is None else round(slope_sd, 4),
            "e_resid_std": round(float(np.std(ee - (e0 - slope * vn))), 4),
            "vt_resid_rms_ms": round(float(np.sqrt(np.mean(np.square(vt_res)))), 3),
            "flight_fit_rms_mm_median": round(1e3 * float(np.median(rms)), 1) if rms else None}


def calibrate_table(tracks: Sequence[Track], start: bp.BallParams = None) -> Tuple[bp.BallParams, Dict]:
    """The table from its bounces (bounce_events + fit_table); twice, the second pass with the first's numbers."""
    prm = start or bp.BallParams()
    rep = {}
    for _ in range(2):
        rep = fit_table(bounce_events(tracks, prm), prm)
        if not rep:
            break
        prm = prm.replace(table_e0=rep["table_e0"], table_e_slope=rep["table_e_slope"], table_mu=rep["table_mu"])
    return prm, rep


def _fly_to(P, V, W, t, prm, until, back: bool = False, h: float = 0.0005, t_max: float = 1.0):
    """Integrate one ball (no contacts) forward (or backward) from time t until until(p, t) is true."""
    P, V = P.copy(), V.copy()
    s = -1.0 if back else 1.0
    for _ in range(int(t_max / h)):
        if until(P, t):
            break
        A = bp.accel(V[None], W[None], prm)[0]
        if back:
            P = P - V * h
            V = V - A * h
        else:
            V = V + A * h
            P = P + V * h
        t += s * h
    return P, V, t


def surface_events(tracks: Sequence[Track], centre: np.ndarray, R: np.ndarray, prm: bp.BallParams,
                   half_t: float = 0.006, blade_half: Tuple[float, float] = (0.0775, 0.0775),
                   spin_in: float = 30.0, spin_out: float = 200.0, min_pre: int = 4, min_post: int = 4,
                   near_m: float = 0.04, rejects: Optional[Dict[str, int]] = None) -> List[Dict]:
    """Balls bouncing off a still surface -- the held paddle's face: a plane through `centre` (blade centre,
    table frame) with normal R[:, 2] (either face; R = blade rotation: columns across, handle axis, normal),
    `half_t` the blade's half thickness. Per track (split on gaps only: `split_tracks(..., split_reversal=
    False)`): the frame nearest the face is dropped (contact / the ball hidden by the blade), the frames
    before and after are fitted separately (spin-aware, no contact; frames within near_m of the face are
    dropped too: the ball's blob merges with the blade's edge there, 2-6 cm off in the twin's render), the incoming one flown forward to the
    face, the outgoing one back to that instant -> (v_in, spin_in, v_out) at the impact, measured e, where
    on the blade it hit, and the face check: where the two fitted paths meet vs the modelled face (a wrong
    paddle model / mount shows here). Spin priors (rad/s): `spin_in` for the incoming ball (a hand toss or
    drop carries little; a short flight can't tell 30 rad/s from noise, and a spurious spin biases the
    grip fit), `spin_out` for the outgoing one (the rubber's grip spins it up, ~100 rad/s at 3 m/s).
    rejects: a dict counting why tracks gave no impact (for the run's summary)."""
    rejects = {} if rejects is None else rejects

    def no(why):
        rejects[why] = rejects.get(why, 0) + 1

    c = np.asarray(centre, float)
    R = np.asarray(R, float)
    off = prm.radius + half_t
    out = []
    for ts, zs, sg in tracks:
        n0 = R[:, 2]
        side = 1.0 if float(np.median((zs[: max(2, len(zs) // 4)] - c) @ n0)) >= 0 else -1.0
        n = side * n0
        d = (zs - c) @ n - off
        behind = d < -0.03  # sightings past the face: a ball beside the blade, or a blob merged with the blade
        if behind.sum() > 2:  # (a miss keeps going; a merged blob is a frame or two)
            no("passed through the face plane (beside the blade)")
            continue
        if behind.any():
            ts, zs, sg, d = ts[~behind], zs[~behind], sg[~behind], d[~behind]
        k = int(np.argmin(d))
        if d[k] > 0.10:
            no("never near the face")
            continue
        k0 = k
        while k0 > 0 and d[k0 - 1] < near_m:
            k0 -= 1
        k1 = k
        while k1 + 1 < len(ts) and d[k1 + 1] < near_m:
            k1 += 1
        pre = slice(0, k0)
        # the outgoing flight may bounce once on the table (the fit's model has the table: run the table step
        # first); it ends at a second bounce or under the table top
        end, lows = len(ts), 0
        for i in range(k1 + 2, len(ts) - 1):
            if zs[i, 2] < -0.05:
                end = i
                break
            if zs[i, 2] <= zs[i - 1, 2] and zs[i, 2] < zs[i + 1, 2] and zs[i, 2] < 0.10:
                lows += 1
                if lows == 2:
                    end = i
                    break
        post = slice(k1 + 1, end)
        if k0 < min_pre:
            no(f"< {min_pre} frames before the impact")
            continue
        if end - k1 - 1 < min_post:
            no(f"< {min_post} frames after the impact")
            continue
        if np.any(np.diff(d[pre]) > 0.02) or np.any(np.diff(d[post]) < -0.02):
            no("not one approach and one departure")
            continue
        x_in, rms_in = fit_track(ts[pre], zs[pre], sg[pre], prm, spin_in, iters=10)
        x_out, rms_out = fit_track(ts[post], zs[post], sg[post], prm, spin_out, iters=10)
        w_in = x_in[6:8] @ _spin_basis(x_in[3:6])
        w_out = x_out[6:8] @ _spin_basis(x_out[3:6])
        # the incoming fit's state at its last frame (a bounce on the table on the way is in the model), then on
        # to the face
        t_last = float(ts[k0 - 1])
        _, ps_, vs_, _, _ = bp.fly(x_in[:3], x_in[3:6], w_in, t_last - float(ts[0]), prm, dt=0.0005, max_bounces=2)
        P, V, t_b = _fly_to(ps_[-1], vs_[-1], w_in, t_last, prm, lambda p, t: (p - c) @ n - off <= 0.0)
        if (P - c) @ n - off > 0.005:
            no("incoming fit never reaches the face")
            continue
        Po, Vo, _ = _fly_to(x_out[:3], x_out[3:6], w_out, float(ts[post][0]), prm, lambda p, t: t <= t_b + 1e-9, back=True)
        vn_in = float(V @ n)
        if vn_in > -0.1:
            no("grazing (< 0.1 m/s into the face)")
            continue
        # where the paths meet (closest approach over +-30 ms around the impact) vs the modelled face
        tt = np.linspace(t_b - 0.03, t_b + 0.03, 61)
        a = [_fly_to(P, V, w_in, t_b, prm, lambda p, t, x=x: (t >= x - 1e-9) if x >= t_b else (t <= x + 1e-9), back=x < t_b)[0] for x in tt]
        b = [_fly_to(Po, Vo, w_out, t_b, prm, lambda p, t, x=x: (t >= x - 1e-9) if x >= t_b else (t <= x + 1e-9), back=x < t_b)[0] for x in tt]
        gaps = [float(np.linalg.norm(pa - pb)) for pa, pb in zip(a, b)]
        j = int(np.argmin(gaps))
        meet = 0.5 * (a[j] + b[j])
        local = R.T @ (P - c)
        out.append({"t": t_b, "p": P, "n": n, "v_in": V, "w_in": w_in, "v_out": Vo, "vn": -vn_in,
                    "e": float(Vo @ n) / -vn_in,
                    "slip": float(np.linalg.norm((V - vn_in * n) + np.cross(w_in, -prm.radius * n))),
                    "on_blade": bool(abs(local[0]) <= blade_half[0] and abs(local[1]) <= blade_half[1]),
                    "local_mm": np.round(1e3 * local[:2], 1).tolist(), "face_offset": float((meet - c) @ n - off),
                    "paths_gap": gaps[j], "rms_in": float(rms_in), "rms_out": float(rms_out), "frames": (k0, end - k1 - 1)})
    return out


def fit_rubber(events: Sequence[Dict], prm: bp.BallParams, fit_slope: bool = None, boot: int = 60,
               seed: int = 0, face_tol: float = 0.015, max_slope_sd: float = 0.015) -> Dict:
    """Rubber restitution e = e0 - slope |v_n| (slope kept at prm's unless the impacts span >= 1 m/s of
    v_n) and its tangential grip e_t0 (Sony's elastic model: the contact point's slip comes back reversed
    x e_t; slope kept), from surface_events on the blade. Spreads by bootstrap over the impacts."""
    ev = [e for e in events if e["on_blade"] and np.isfinite(e["e"]) and 0.3 < e["e"] < 1.2]
    if not ev:
        return {}
    # inconsistent impacts: the fitted paths meet far off the face where the others meet (a bad frame by the
    # blade's edge bends one of the fits); the median offset itself is the paddle-model check
    med = float(np.median([e["face_offset"] for e in ev]))
    out_ = [e for e in ev if abs(e["face_offset"] - med) > face_tol]
    ev = [e for e in ev if abs(e["face_offset"] - med) <= face_tol]
    if not ev:
        return {}
    vn = np.array([e["vn"] for e in ev])
    ee = np.array([e["e"] for e in ev])
    if fit_slope is None:
        fit_slope = float(vn.max() - vn.min()) >= 1.0
    slope_sd = None
    if fit_slope:  # as the table: a slope known worse than max_slope_sd is replaced by prm's
        A = np.column_stack([np.ones(len(vn)), -vn])
        r0 = np.random.default_rng(seed)
        slope_sd = float(np.std([np.linalg.lstsq(A[i], ee[i], rcond=None)[0][1]
                                 for i in (r0.integers(0, len(ee), len(ee)) for _ in range(100))]))
        fit_slope = slope_sd <= max_slope_sd
    V = np.array([e["v_in"] for e in ev])
    W = np.array([e["w_in"] for e in ev])
    N = np.array([e["n"] for e in ev])
    Vo = np.array([e["v_out"] for e in ev])
    ets = np.linspace(0.0, 1.0, 101)

    def solve(idx):
        if fit_slope:
            A = np.column_stack([np.ones(len(idx)), -vn[idx]])
            e0, slope = np.linalg.lstsq(A, ee[idx], rcond=None)[0]
            slope = float(np.clip(slope, 0.0, 0.08))
        else:
            slope = prm.paddle_e_slope
            e0 = float(np.median(ee[idx] + slope * vn[idx]))
        cost = []
        for et in ets:
            v2, _ = bp.impact(V[idx], W[idx], N[idx], float(e0), slope, prm, et0=float(et), et_slope=prm.paddle_et_slope)
            dv = v2 - Vo[idx]
            dv -= np.sum(dv * N[idx], 1, keepdims=True) * N[idx]  # tangential part only
            cost.append(float(np.sum(dv * dv)))
        return float(e0), slope, float(ets[int(np.argmin(cost))])

    allidx = np.arange(len(ev))
    e0, slope, et0 = solve(allidx)
    rng = np.random.default_rng(seed)
    bs = np.array([solve(rng.integers(0, len(ev), len(ev))) for _ in range(boot)]) if boot and len(ev) >= 4 else None
    v2, _ = bp.impact(V, W, N, e0, slope, prm, et0=et0, et_slope=prm.paddle_et_slope)
    dv = v2 - Vo
    dv -= np.sum(dv * N, 1, keepdims=True) * N
    return {"paddle_e0": round(e0, 4), "paddle_e_slope": round(slope, 4), "paddle_et0": round(et0, 3),
            "events": len(ev), "events_total": len(events), "inconsistent": len(out_), "slope_fitted": bool(fit_slope),
            "slope_sd": None if slope_sd is None else round(slope_sd, 4),
            "vn_range": [round(float(vn.min()), 2), round(float(vn.max()), 2)],
            "slip_range": [round(float(min(e["slip"] for e in ev)), 2), round(float(max(e["slip"] for e in ev)), 2)],
            "e_measured_median": round(float(np.median(ee)), 3),
            "e_resid_std": round(float(np.std(ee - (e0 - slope * vn))), 4),
            "vt_resid_rms_ms": round(float(np.sqrt(np.mean(np.sum(dv * dv, 1)))), 3),
            "e0_sd": round(float(bs[:, 0].std()), 4) if bs is not None else None,
            "et0_sd": round(float(bs[:, 2].std()), 3) if bs is not None else None,
            "face_offset_mm_median": round(1e3 * float(np.median([e["face_offset"] for e in ev])), 1),
            "flight_fit_rms_mm_median": round(1e3 * float(np.median([r for e in ev for r in (e["rms_in"], e["rms_out"])])), 1)}


def calibrate(tracks: Sequence[Track], fields: Sequence[str] = ("table_e0", "table_mu", "cd"),
              start: bp.BallParams = None, spin_sigma: float = 150.0, max_nfev: int = 60) -> Tuple[bp.BallParams, Dict]:
    """Fit `fields` of BallParams to the tracks. Returns (params, report: per-frame RMS before / after)."""
    from scipy.optimize import least_squares

    start = start or bp.BallParams()
    x0 = np.array([getattr(start, f) for f in fields], float)
    lo = np.array([BOUNDS.get(f, (-np.inf, np.inf))[0] for f in fields])
    hi = np.array([BOUNDS.get(f, (-np.inf, np.inf))[1] for f in fields])

    def fun(x):
        return residuals(start.replace(**dict(zip(fields, x.tolist()))), tracks, spin_sigma)

    def rms_m(prm):
        errs = []
        for ts, zs, sg in tracks:
            x, r = fit_track(ts, zs, sg, prm, spin_sigma, iters=8)
            errs.append(r)
        return float(np.sqrt(np.mean(np.square(errs))))

    before = rms_m(start)
    sol = least_squares(fun, np.clip(x0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), diff_step=5e-2, max_nfev=max_nfev, x_scale="jac")
    prm = start.replace(**dict(zip(fields, sol.x.tolist())))
    return prm, {"fields": list(fields), "values": dict(zip(fields, np.round(sol.x, 4).tolist())),
                 "rms_before_m": round(before, 4), "rms_after_m": round(rms_m(prm), 4), "tracks": len(tracks),
                 "frames": int(sum(len(t[0]) for t in tracks)), "nfev": int(sol.nfev)}


def twin_tracks(contact: str, n: int, seed: int = 0, noise: float = 0.3) -> List[Track]:
    """Self-test data: n flights of the twin person's shots (no / top / back spin in turn) in the ball scene
    (`contact`), seen at 30 Hz with the tracker's range noise x `noise` -- what a Robot-day capture gives."""
    from roplay.rally.sim_launcher import aim
    from roplay.sim.ping_pong_scene import PingPongScene

    rng = np.random.default_rng(seed)
    sc = PingPongScene(contact=contact)
    tracks = []
    head = np.array([-1.95, 0.30, 0.75])
    while len(tracks) < n:
        spin_kind = [None, "top", "back"][len(tracks) % 3]
        tgt = np.array([-1.42 + rng.uniform(0, 0.25), 0.3 + rng.uniform(-0.3, 0.3), 0.30])
        s = aim(tgt, rng, (4.5, 6.5), spin_kind=spin_kind, spin_mag=rng.uniform(40, 150))
        if s is None:
            continue
        sc.launch(s.start, s.vel, s.spin)
        sc.clear_touches()
        t0 = sc.now()
        ts, ps = [], []
        t = rng.uniform(0, 1 / 30)
        sc.step(t)
        while sc.now() - t0 < 1.2:
            p = sc.ball_pos()
            if p[2] < 0.0 or p[0] < -2.2:
                break
            ts.append(sc.now() - t0)
            ps.append(p)
            sc.step(1 / 30)
        if sum(g == "table_top" for _, g in sc.touches) < 1 or len(ts) < 10:
            continue
        ps = np.array(ps)
        sg = np.array([0.002 + 0.003 * noise * float(np.linalg.norm(p - head)) ** 2 for p in ps])
        tracks.append((np.array(ts), ps + rng.normal(0, 1, ps.shape) * sg[:, None], sg))
    return tracks
