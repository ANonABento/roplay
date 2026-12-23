"""Ball flight parameters learned from the robot's own recorded flights (12-22, pp-predict).

Each recorded flight toward the robot (the live sightings from the opponent's launch to the paddle plane) is fitted
offline with the spin predictor's physics (roplay.rally.ball_physics: drag, Magnus, the spin-aware table bounce):
per flight its launch state and spin, shared by all flights the air and table parameters (drag cd, Magnus cm0, table
restitution e0 and friction mu). The sightings are weighed with the stereo's measured noise (stereo.honest_cov_cam's
shape: ~2 px of disparity along the camera ray, ~1.7 px across it) and a robust loss (a wrong right blob is 8-15 px off).

What comes out (`RealPrior`, a JSON next to BallParams' own):
- the shared BallParams fields (for the online predictor: `BallParams.load` reads them);
- a spin prior for the online fit: topspin = a + b |v_h| rad/s with its spread, sidespin 0 +- its spread -- the same
  form as spin_fit's "dm" prior (DeepMind's amateur data), refitted to the robot's own opponents
  (spin_fit.prior_for kind "lin:a,b,s_top,s_side").

    flights = [FlightObs(ts, zs, cam) ...]        # cam: the left camera's origin, table frame
    rp = fit_real_prior(flights)                  # shared params by coordinate descent, then the spin prior
    rp.save("real_prior.json"); RealPrior.load(...).predictor()
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import ball_physics as bp

F_PX, B_M = 1014.0, 0.0604  # robot 1's head stereo (pp_detect_truth_calib.json)
DISP_PX, LAT_PX = 2.2, 1.7  # the detect4 sightings' noise vs truth pass 2 (stereo_sim.D3_PX / L3_PX)
MODEL_M = 0.01  # m: model error floor added to every sighting's sigma (blur, exposure offsets, the bounce's contact)
SPIN_SIGMA = 250.0  # rad/s: the offline fit's spin prior (wide: the full flight pins the spin)
HUBER_SIGMAS = 3.0  # residuals past this many sigmas count linearly (scipy soft_l1)
SHARED = {  # BallParams field -> the grid coordinate descent tries around its current value
    "cd": (0.30, 0.40, 0.50, 0.60, 0.70),
    "cm0": (0.15, 0.25, 0.37, 0.50),
    "table_e0": (0.86, 0.90, 0.94, 0.98, 1.02),
    "table_mu": (0.10, 0.18, 0.25, 0.35, 0.50),
}


@dataclass
class FlightObs:
    ts: np.ndarray  # (n,) s
    zs: np.ndarray  # (n, 3) table frame
    cam: np.ndarray  # (3,) the left camera's origin, table frame
    name: str = ""
    group: str = ""  # cross-validation group (the run)

    def whiten(self) -> np.ndarray:
        """(n, 3, 3) W with W C W^T = I, C = the honest stereo covariance + MODEL_M^2 (along / across the ray)."""
        d = self.zs - self.cam
        r = np.linalg.norm(d, axis=1, keepdims=True)
        u = d / np.maximum(r, 1e-6)
        r = r[:, 0]
        s_lat = r / F_PX * LAT_PX
        s_ray = r * r / (F_PX * B_M) * DISP_PX  # z ~ r for a ball in front of the head
        out = np.empty((len(r), 3, 3))
        for i in range(len(r)):
            C = (s_lat[i] ** 2 + MODEL_M ** 2) * np.eye(3) + (s_ray[i] ** 2 - s_lat[i] ** 2) * np.outer(u[i], u[i])
            out[i] = np.linalg.inv(np.linalg.cholesky(C))
        return out


def _spin_basis(v: np.ndarray) -> np.ndarray:
    h = np.array([v[0], v[1], 0.0])
    h /= max(float(np.linalg.norm(h)), 1e-9)
    return np.array([[-h[1], h[0], 0.0], [0.0, 0.0, 1.0]])


def _pos(x: np.ndarray, ts: np.ndarray, prm: bp.BallParams) -> np.ndarray:
    w = x[6:8] @ _spin_basis(x[3:6])
    return bp.fly_batch(x[None, :3], x[None, 3:6], w[None], ts, prm, dt=0.002)[0]


def fit_flight(fo: FlightObs, prm: bp.BallParams, x0: Optional[np.ndarray] = None) -> dict:
    """The flight's launch state + spin: x = [p0 (3), v0 (3), s_top, s_side] at fo.ts[0]; robust least squares over
    the whitened residuals. -> {x, cost (robust, per frame), rms_lat (m), n}."""
    from scipy.optimize import least_squares

    ts = fo.ts - fo.ts[0]
    W = fo.whiten()
    if x0 is None:
        k = min(len(ts), 6)
        A = np.column_stack([np.ones(k), ts[:k]])
        coef = np.linalg.lstsq(A, fo.zs[:k] + 0.5 * bp.G * np.outer(ts[:k] ** 2, [0, 0, 1]), rcond=None)[0]
        x0 = np.concatenate([coef[0], coef[1], [30.0, 0.0]])

    def fun(x):
        r = np.einsum("nij,nj->ni", W, _pos(x, ts, prm) - fo.zs).ravel()
        return np.concatenate([r, x[6:8] / SPIN_SIGMA])

    res = least_squares(fun, x0, loss="soft_l1", f_scale=HUBER_SIGMAS, x_scale=[0.1] * 3 + [1.0] * 3 + [50.0] * 2,
                        max_nfev=60)
    d = _pos(res.x, ts, prm) - fo.zs
    u = (fo.zs - fo.cam) / np.linalg.norm(fo.zs - fo.cam, axis=1, keepdims=True)
    lat = d - np.sum(d * u, axis=1, keepdims=True) * u
    return {"x": res.x, "cost": float(2 * res.cost / len(ts)), "rms_lat": float(np.sqrt(np.mean(np.sum(lat ** 2, 1)))),
            "n": len(ts)}


def trim_launch(fo: FlightObs, prm: Optional[bp.BallParams] = None, head: int = 4, tol_m: float = 0.03,
                min_n: int = 8) -> Optional[FlightObs]:
    """The window from the first start whose head frames the whole window's robust fit explains across the camera ray
    within tol_m (a toss's falling frames, a ball before the hit, are not this flight); None if none leaves min_n."""
    prm = prm or bp.BallParams()
    n = len(fo.ts)
    for s in range(0, max(0, n - min_n) + 1):
        sub = FlightObs(fo.ts[s:], fo.zs[s:], fo.cam, fo.name, fo.group)
        f = fit_flight(sub, prm)
        d = _pos(f["x"], sub.ts - sub.ts[0], prm)[:head] - sub.zs[:head]
        u = (sub.zs[:head] - sub.cam) / np.linalg.norm(sub.zs[:head] - sub.cam, axis=1, keepdims=True)
        lat = np.linalg.norm(d - np.sum(d * u, axis=1, keepdims=True) * u, axis=1)
        if lat.max() <= tol_m:
            return sub
    return None


def total_cost(flights: Sequence[FlightObs], prm: bp.BallParams, warm: Optional[Dict[str, np.ndarray]] = None) -> tuple:
    fits = {}
    for fo in flights:
        fits[fo.name] = fit_flight(fo, prm, None if warm is None else warm.get(fo.name))
    return float(np.mean([f["cost"] for f in fits.values()])), fits


def fit_shared(flights: Sequence[FlightObs], prm: Optional[bp.BallParams] = None, rounds: int = 2,
               grid: Dict[str, tuple] = None, log=print) -> Tuple[bp.BallParams, dict, List[dict]]:
    """Coordinate descent over the SHARED BallParams fields (each on its grid, the others held), per-flight fits
    inside. -> (params, per-flight fits, trace)."""
    prm = prm or bp.BallParams()
    grid = grid or SHARED
    best, fits = total_cost(flights, prm)
    warm = {k: f["x"] for k, f in fits.items()}
    trace = [{"params": {k: getattr(prm, k) for k in grid}, "cost": best}]
    for _ in range(rounds):
        moved = False
        for name, vals in grid.items():
            for v in vals:
                if abs(getattr(prm, name) - v) < 1e-12:
                    continue
                q = prm.replace(**{name: float(v)})
                c, f = total_cost(flights, q, warm)
                if c < best - 1e-4:
                    prm, best, fits, moved = q, c, f, True
                    warm = {k: x["x"] for k, x in f.items()}
            trace.append({"params": {k: getattr(prm, k) for k in grid}, "cost": best})
            log(f"  {name}: {getattr(prm, name)} cost {best:.3f}")
        if not moved:
            break
    return prm, fits, trace


SLOPE_MIN_SPAN = 4.0  # m/s: the launch speeds must span this much before topspin's slope with speed is fitted


def spin_prior(fits: Dict[str, dict], min_sigma: Tuple[float, float] = (25.0, 20.0)) -> dict:
    """topspin = a + b |v_h| (least squares over the flights' launch speed; b = 0 while the speeds span less than
    SLOPE_MIN_SPAN -- 12-16's serves were all 2-4.5 m/s, and a slope from them says nothing about a 8 m/s drive), the
    residual spread; sidespin's spread."""
    X = np.array([f["x"] for f in fits.values()])
    if len(X) < 3:
        return {"a": 0.0, "b": 0.0, "s_top": 120.0, "s_side": 120.0, "n": len(X)}
    sp = np.hypot(X[:, 3], X[:, 4])
    if np.percentile(sp, 90) - np.percentile(sp, 10) >= SLOPE_MIN_SPAN:
        A = np.column_stack([np.ones(len(sp)), sp])
        (a, b), *_ = np.linalg.lstsq(A, X[:, 6], rcond=None)
    else:
        A = np.column_stack([np.ones(len(sp)), np.zeros(len(sp))])
        a, b = float(np.mean(X[:, 6])), 0.0
    s_top = float(np.sqrt(np.mean((X[:, 6] - A @ [a, b]) ** 2)))
    s_side = float(np.sqrt(np.mean(X[:, 7] ** 2)))
    return {"a": float(a), "b": float(b), "s_top": max(s_top, min_sigma[0]), "s_side": max(s_side, min_sigma[1]),
            "n": len(X), "top_p50": float(np.median(X[:, 6])), "side_p50": float(np.median(X[:, 7])),
            "speed_p50": float(np.median(sp))}


@dataclass
class RealPrior:
    params: Dict[str, float] = field(default_factory=dict)  # BallParams fields that differ from the defaults
    spin: Dict[str, float] = field(default_factory=dict)  # spin_prior()
    note: str = ""

    def ball_params(self) -> bp.BallParams:
        return bp.BallParams().replace(**self.params)

    def prior_kind(self) -> str:
        s = self.spin
        return f"lin:{s['a']:.2f},{s['b']:.3f},{s['s_top']:.1f},{s['s_side']:.1f}" if s else "dm"

    def predictor(self, prm: Optional[bp.BallParams] = None, **kw):
        from roplay.rally.spin_fit import SpinAwareEKF

        return SpinAwareEKF(prm or self.ball_params(), prior=self.prior_kind(), **kw)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path) -> "RealPrior":
        d = json.loads(Path(path).read_text())
        return cls(params=d.get("params", {}), spin=d.get("spin", {}), note=d.get("note", ""))


DEFAULT_FILE = Path(__file__).resolve().parents[2] / "results" / "pp_1222" / "pp-predict" / "real_prior_1216.json"


def from_env() -> Optional[RealPrior]:
    """ROPLAY_BALL_REAL_PRIOR: unset / "0" -> None (the published defaults + the "dm" spin prior: today's robot);
    "1" -> DEFAULT_FILE (fitted to the 12-16 recordings); else a RealPrior json path. A missing file -> None."""
    import os

    v = os.environ.get("ROPLAY_BALL_REAL_PRIOR", "")
    if v in ("", "0", "false"):
        return None
    p = DEFAULT_FILE if v == "1" else Path(v)
    return RealPrior.load(p) if p.exists() else None


def apply(rally, rp: RealPrior) -> str:
    """The prior into a rally: its BallParams fields set in place on rally.ball_prm (the bounce learner holds that
    object) and its spin prior as rally.spin_prior_kind (rally_play.make_predictor)."""
    for k, v in rp.params.items():
        setattr(rally.ball_prm, k, float(v))
    rally.spin_prior_kind = rp.prior_kind()
    return f"real-flight prior: {rp.params} spin {rally.spin_prior_kind} ({rp.note})"


def fit_real_prior(flights: Sequence[FlightObs], fields_: Sequence[str] = tuple(SHARED), rounds: int = 2,
                   log=print) -> Tuple[RealPrior, dict]:
    prm, fits, trace = fit_shared(flights, bp.BallParams(), rounds, {k: SHARED[k] for k in fields_}, log)
    d = bp.BallParams()
    params = {k: getattr(prm, k) for k in fields_ if getattr(prm, k) != getattr(d, k)}
    rp = RealPrior(params=params, spin=spin_prior(fits), note=f"{len(flights)} flights")
    return rp, {"trace": trace, "fits": {k: {"x": f["x"].tolist(), "cost": f["cost"], "rms_lat": f["rms_lat"],
                                              "n": f["n"]} for k, f in fits.items()}}
