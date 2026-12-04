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

from typing import Dict, List, Sequence, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.spin_fit import _positions, _spin_basis, fit_track

Track = Tuple[np.ndarray, np.ndarray, np.ndarray]  # stamps (n,), positions (n, 3), sigma per frame (n,)
BOUNDS = {"table_e0": (0.7, 1.05), "table_e_slope": (0.0, 0.06), "table_mu": (0.02, 0.6), "cd": (0.3, 0.8),
          "cm0": (0.0, 0.8), "paddle_e0": (0.6, 1.0), "paddle_et0": (0.0, 1.0)}


def split_tracks(stamped_obs: Sequence, gap_s: float = 0.12, min_frames: int = 8) -> List[Track]:
    """[(stamp, BallObservation or None)] -> flights: split where the ball is lost for gap_s or reverses
    along x (someone hit it)."""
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
            if gap > gap_s or rev:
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
        pre = slice(0, b)
        post = slice(b + 1, len(ts))
        if b < 5 or len(ts) - b - 1 < 4:
            continue
        x_in, _ = fit_track(ts[pre], zs[pre], sg[pre], prm, spin_sigma, iters=10)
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
        x_out, _ = fit_track(ts[post], zs[post], sg[post], prm, spin_sigma, iters=10)
        w_out = x_out[6:8] @ _spin_basis(x_out[3:6])
        # the outgoing state back to the bounce instant (a few ms: one Euler step backwards per 0.5 ms)
        Vo, Wo = x_out[None, 3:6].copy(), w_out[None]
        tt = float(ts[post][0])
        while tt > t_b + 1e-9:
            h = min(0.0005, tt - t_b)
            Vo = Vo - bp.accel(Vo, Wo, prm) * h
            tt -= h
        out.append({"t": t_b, "v_in": V[0], "w_in": w_in, "v_out": Vo[0], "vn": float(-V[0, 2]),
                    "e": float(-Vo[0, 2] / V[0, 2]) if V[0, 2] < -0.1 else np.nan})
    return out


def fit_table(events: Sequence[Dict], prm: bp.BallParams, fit_slope: bool = None) -> Dict:
    """Table restitution e = e0 - slope |v_n| (slope kept unless the events span >= 1 m/s of v_n) and
    friction mu (grid search on the outgoing tangential velocity, given each ball's measured spin)."""
    ev = [e for e in events if np.isfinite(e["e"]) and 0.3 < e["e"] < 1.2]
    if not ev:
        return {}
    vn = np.array([e["vn"] for e in ev])
    ee = np.array([e["e"] for e in ev])
    if fit_slope is None:
        fit_slope = float(vn.max() - vn.min()) >= 1.0
    if fit_slope:
        A = np.column_stack([np.ones(len(vn)), -vn])
        e0, slope = np.linalg.lstsq(A, ee, rcond=None)[0]
        slope = float(np.clip(slope, 0.0, 0.08))
    else:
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
    return {"table_e0": round(float(e0), 4), "table_e_slope": round(slope, 4), "table_mu": round(mu, 3),
            "events": len(ev), "e_measured_median": round(float(np.median(ee)), 3),
            "vn_range": [round(float(vn.min()), 2), round(float(vn.max()), 2)]}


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
