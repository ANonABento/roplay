"""Twin opponent experiment: what a launch cue (hit time + where the ball leaves the paddle, + paddle velocity) buys
the ball predictor's FIRST frames, with realistic cue noise (12-22, pp-predict).

No rendering: flights are sampled from the robot's own fitted physics (flight_prior.RealPrior: BallParams + spin
prior), launched from the opponent's side toward the robot's half; the head stereo sees them at 30 Hz (random phase)
from the real left camera's pose (a pp_1215 run's), with today's detector's noise (stereo_sim model 3: disparity 1.5 px,
lateral 1.7 px, 1 % of sightings 8-15 px off) and its in-play recall by range. Every flight is predicted by the online
predictor (SpinAwareEKF, the robot's covariance) after k sightings, with and without the cue, and the paddle-plane
crossing (x = -1.30) is scored against the true one. Paired per flight.

Cue = a pseudo-sighting at the cue's hit time (cue_t_ms noise) at the cue's launch point: across the camera ray
cue_lat_m noise (pose / paddle keypoint, the blade's offset from the hand), along the ray cue_ray_m (the person's depth
from the head depth / LiDAR; stereo keypoints at 3.5 m are ~1.5 m off along the ray), its covariance as given; and
optionally a velocity cue (paddle velocity x the paddle's restitution) as a second pseudo-sighting 50 ms later.

    PYTHONPATH=. python scripts/pp_launch_prior_sim.py --prior <real_prior_all.json> --cam <flights.json> --n 400
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

F_PX, B_M = 1014.0, 0.0604
PLANE_X = -1.30
RECALL = ((1.5, 0.987), (2.5, 0.992), (3.5, 0.968), (99.0, 0.917))  # detect4 in-play recall by range (pp_detect_truth)
CUES = {  # name -> (t ms, across-ray m, along-ray m, velocity sigma m/s or None)
    "none": None,
    "time_only": (10.0, 1.0, 3.0, None),
    "hit_pose": (10.0, 0.10, 0.30, None),  # wrist keypoint + body depth: blade offset ~10 cm
    "hit_paddle": (10.0, 0.04, 0.20, None),  # a paddle detector's blade centre
    "hit_paddle_vel": (10.0, 0.04, 0.20, 1.5),  # + paddle velocity -> ball velocity, 1.5 m/s per axis
    "ideal": (2.0, 0.01, 0.05, 0.3),  # an upper bound
}


def sample_flight(rng, prm, spin_prior: dict) -> Optional[tuple]:
    from roplay.rally import ball_physics as bp

    p0 = np.array([rng.uniform(1.45, 2.0), rng.uniform(-0.5, 0.5), rng.uniform(0.10, 0.45)])
    sp = rng.uniform(3.0, 9.0)
    tgt = np.array([rng.uniform(-1.2, -0.3), rng.uniform(-0.6, 0.6)])
    h = tgt - p0[:2]
    vh = sp * h / np.linalg.norm(h)
    vz = rng.uniform(-1.5, 3.0)
    top = rng.normal(spin_prior.get("a", 40.0) + spin_prior.get("b", 0.0) * sp, spin_prior.get("s_top", 50.0))
    side = rng.normal(0.0, spin_prior.get("s_side", 30.0))
    v0 = np.array([vh[0], vh[1], vz])
    ax = np.array([-vh[1], vh[0], 0.0]) / sp
    w0 = np.clip(top, -150, 150) * ax + np.clip(side, -100, 100) * np.array([0, 0, 1.0])
    ts, ps, vs, ws, b = bp.fly(p0, v0, w0, 2.0, prm, dt=0.002, max_bounces=2)
    if not b or ps[b[0]][0] > 0 or ps[b[0]][0] < -1.37:  # first bounce on the robot's half
        return None
    j = np.flatnonzero((ps[:-1, 0] > 0) & (ps[1:, 0] <= 0))
    if not len(j) or ps[j[0], 2] < 0.1525 + 0.02:  # over the net
        return None
    k = np.flatnonzero((ps[:-1, 0] > PLANE_X) & (ps[1:, 0] <= PLANE_X))
    if not len(k) or k[0] < b[0] or ps[k[0], 2] < 0.05:
        return None
    a = (ps[k[0], 0] - PLANE_X) / (ps[k[0], 0] - ps[k[0] + 1, 0])
    t_c = ts[k[0]] + a * (ts[k[0] + 1] - ts[k[0]])
    P_c = ps[k[0]] + a * (ps[k[0] + 1] - ps[k[0]])
    return ts, ps, float(t_c), P_c, v0


def tracker_cov(P: np.ndarray, cam: np.ndarray) -> np.ndarray:
    """The covariance the live tracker hands out (12-17 formula: 0.3 px lateral, 0.42 px disparity)."""
    d = P - cam
    r = float(np.linalg.norm(d))
    u = d / r
    s_lat, s_ray = r / F_PX * 0.3, r * r / (F_PX * B_M) * 0.3 * np.sqrt(2)
    return s_lat ** 2 * np.eye(3) + (s_ray ** 2 - s_lat ** 2) * np.outer(u, u)


def noisy(P: np.ndarray, cam: np.ndarray, rng) -> np.ndarray:
    from roplay.rally import stereo_sim as ss

    d = P - cam
    r = float(np.linalg.norm(d))
    u = d / r
    n = rng.normal(size=3)
    lat = n - (n @ u) * u
    disp = rng.normal() * ss.D3_PX
    if rng.random() < ss.OUTLIER3_P:
        disp = rng.choice([-1.0, 1.0]) * rng.uniform(*ss.OUTLIER3_PX)
    return P + lat * r / F_PX * ss.L3_PX + u * disp * r * r / (F_PX * B_M)


def sightings(ts, ps, cam, rng, rate: float = 30.0):
    t = rng.uniform(0.0, 1.0 / rate)
    out = []
    while t < ts[-1]:
        i = min(int(round(t / 0.002)), len(ps) - 1)
        P = ps[i]
        r = float(np.linalg.norm(P - cam))
        rec = next(p for up, p in RECALL if r <= up)
        if rng.random() < rec:
            out.append((t, noisy(P, cam, rng)))
        t += 1.0 / rate
    return out


def cue_obs(cue, p_launch, v0, cam, rng) -> List[tuple]:
    """Pseudo-sightings (t, P, C) from a cue (CUES)."""
    if cue is None:
        return []
    t_ms, s_lat, s_ray, s_v = cue
    d = p_launch - cam
    u = d / np.linalg.norm(d)
    C = s_lat ** 2 * np.eye(3) + (s_ray ** 2 - s_lat ** 2) * np.outer(u, u)
    th = rng.normal() * t_ms / 1e3
    P = p_launch + np.linalg.cholesky(C) @ rng.normal(size=3)
    out = [(th, P, C)]
    if s_v is not None:
        dt = 0.05
        vn = v0 + rng.normal(size=3) * s_v
        P2 = P + vn * dt + np.array([0, 0, -0.5 * 9.81 * dt * dt])
        out.append((th + dt, P2, C + (s_v * dt) ** 2 * np.eye(3)))
    return out


def predict(obs_seq, prm, prior_kind: str, aniso: bool, segment: bool = False):
    from roplay.rally.schemas import BallObservation
    from roplay.rally.spin_fit import SpinAwareEKF

    f = SpinAwareEKF(prm, prior=prior_kind, aniso=aniso, segment=bool(segment), reverse_noise=segment == "rev")
    res = []
    for t, P, C, real in obs_seq:
        f.update(BallObservation(stamp_s=float(t), pos_table_m=P, cov_m2=C, confidence=0.9, source="stereo"))
        if real:
            res.append(_crossing(f))
    return res


def _crossing(f):
    from roplay.rally import ball_physics as bp
    from roplay.rally import ballistics as bl

    if f.n_updates < 2:
        return None
    fit = f.fit
    if fit is not None:
        p, v, w, _ = f._fly(fit, f.t)
        ts, ps, _, _, _ = bp.fly(p, v, w, 1.6, f.prm, dt=0.002, max_bounces=3)
    else:
        ts, ps, _, _ = bl.fly(f.x[:3], f.x[3:], 1.6, max_bounces=3)
    j = np.flatnonzero((ps[:-1, 0] > PLANE_X) & (ps[1:, 0] <= PLANE_X))
    if not len(j):
        return None
    j = int(j[0])
    a = (ps[j, 0] - PLANE_X) / (ps[j, 0] - ps[j + 1, 0])
    return float(f.t + ts[j] + a * (ts[j + 1] - ts[j])), ps[j] + a * (ps[j + 1] - ps[j])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prior", required=True, help="flight_prior.RealPrior json")
    ap.add_argument("--cam", required=True, help="pp_detect_score --export-flights json (the head camera's pose)")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--k", type=int, default=8, help="score after 1..k sightings")
    ap.add_argument("--aniso", action="store_true", help="the spin fit weighs full covariances (ROPLAY_BALL_HONEST_COV)")
    ap.add_argument("--seg", nargs="?", const="1", default=None, choices=["1", "rev"],
                    help="the predictor with ROPLAY_BALL_SEGMENT's launch cut (rev: + the noise-aware reversal)")
    ap.add_argument("--cues", default=",".join(CUES))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from roplay.rally.flight_prior import RealPrior

    rp = RealPrior.load(a.prior)
    prm, kind = rp.ball_params(), rp.prior_kind()
    cam = np.mean([np.asarray(r["T_cam"], float)[:3, 3] for r in json.loads(Path(a.cam).read_text())["runs"]], axis=0)
    rng = np.random.default_rng(a.seed)
    names = a.cues.split(",")
    err = {c: [[] for _ in range(a.k)] for c in names}
    lead = [[] for _ in range(a.k)]
    n = 0
    while n < a.n:
        fl = sample_flight(rng, prm, rp.spin)
        if fl is None:
            continue
        ts, ps, t_c, P_c, v0 = fl
        sg = sightings(ts, ps, cam, rng)[: a.k]
        if len(sg) < a.k:
            continue
        n += 1
        for i, (t, _) in enumerate(sg):
            lead[i].append(t_c - t)
        for c in names:
            crng = np.random.default_rng(a.seed * 100003 + n)  # the same cue noise draws for a flight across runs
            seq = [(t, P, C, False) for t, P, C in cue_obs(CUES[c], ps[0], v0, cam, crng)]
            seq += [(t, P, tracker_cov(P, cam), True) for t, P in sg]
            seq.sort(key=lambda x: x[0])
            for i, pc in enumerate(predict(seq, prm, kind, a.aniso, a.seg)):
                err[c][i].append(0.5 if pc is None else min(0.5, float(np.linalg.norm(pc[1] - P_c))))
    out = {"n": n, "aniso": a.aniso, "seg": a.seg, "lead_p50_s": [round(float(np.median(x)), 3) for x in lead], "cues": {}}
    base = np.array(err["none"]) if "none" in err else None
    for c in names:
        E = np.array(err[c])
        row = {"p50_cm": [round(100 * float(np.median(e)), 1) for e in E],
               "mean_cm": [round(100 * float(np.mean(e)), 1) for e in E]}
        if base is not None and c != "none":
            d = E - base
            row["paired_mean_cm"] = [round(100 * float(x.mean()), 2) for x in d]
            row["paired_se_cm"] = [round(100 * float(x.std(ddof=1) / np.sqrt(len(x))), 2) for x in d]
        out["cues"][c] = row
        print(c, json.dumps(row))
    print("lead p50 s by sightings seen:", out["lead_p50_s"])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
