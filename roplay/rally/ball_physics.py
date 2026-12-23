"""Spin-aware ball physics with published parameters: flight (gravity, drag, Magnus, spin decay), and
impacts on the table and the paddle (normal restitution + Coulomb friction that slides or reaches
rolling, which is what turns spin into a kick and a kick into spin).

`roplay.rally.ballistics` (no spin, fixed Kz / Kxy) stays the EKF's model; this one is for the
spin-aware predictor (`roplay.rally.spin_fit`), the speed-cap analysis (`roplay.rally.cap_analysis`)
and the calibration hook (`roplay.rally.ball_calib`). Sources and ranges for every number:
docs/research/ping_pong_rally.md section 3.

Table frame (roplay.rally.geometry). Everything is batched: p, v, w are (n, 3) or (3,).

    prm = BallParams()                       # published defaults
    prm = BallParams.load("cal.json")        # or the robot's own, from ball_calib
    ts, ps, vs, ws, bounces = fly(p, v, w, 1.0, prm)
    v2, w2 = table_bounce(v, w, prm)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List, Tuple

import numpy as np

G = 9.81
TABLE_X, TABLE_Y, NET_H = 1.37, 0.7625, 0.1525


@dataclass
class BallParams:
    """Ball + air + surfaces. Defaults: published values (doc section 3); `ball_calib` fits the
    robot's own ball / table / paddle and saves them (JSON) for `load`."""
    mass: float = 0.0027  # kg, ITTF law 2.3.2
    radius: float = 0.020  # m, ITTF law 2.3.1 (40 mm)
    rho_air: float = 1.20  # kg/m^3 (20 C, sea level)
    cd: float = 0.50  # drag coefficient: Sony 2026 (arXiv 2606.28805) fits 0.55 at 2.5 m/s, 0.37-0.45 at 17.5 m/s
    cm0: float = 0.37  # Magnus: F = C_M rho V (w x v) (V = ball volume), C_M = cm0 + cm_slope |w| (Sony 2026,
    cm_slope: float = -8.0e-4  # v_eff 7.5 m/s: s = 0.37, m1 = -8.0e-4 per rad/s), clipped >= 0
    spin_decay: float = 0.0  # 1/s, dw/dt = -spin_decay w: no published value (Sony / Gossard keep spin constant)
    table_e0: float = 0.98  # ball-table normal restitution e = e0 - slope |v_n| (Sony 2026): 0.94 at 2 m/s,
    table_e_slope: float = 0.02  # 0.88 at 5; ITTF drop 30.5 -> ~23 cm (law 2.1.3) is e ~0.88 at 2.4 m/s
    table_mu: float = 0.25  # ball-table Coulomb friction (Sony 2026; Gossard 2026 serve paper: 0.3)
    paddle_e0: float = 0.878  # ball-rubber (inverted) normal restitution e = e0 - slope |v_n| (Sony 2026 Table IV):
    paddle_e_slope: float = 0.020  # 0.84 at 2 m/s, 0.78 at 5, 0.68 at 10
    paddle_et0: float = 0.819  # rubber's tangential restitution (elastic grip: the contact point's slip comes
    paddle_et_slope: float = 0.010  # back reversed by e_t = et0 - slope |slip|; Sony 2026)
    inertia_k: float = 2.0 / 3.0  # I = k m r^2 (thin hollow shell)
    # run 7 (12-08): table-only knobs, for fitting the bounce to a surface the rigid-ball model doesn't capture (the
    # twin's soft table contact lasts a few ms). Defaults = the rigid model exactly (bit for bit).
    table_k: float = 2.0 / 3.0  # the inertia factor the table's friction impulse sees (spin <-> kick coupling)
    table_dz: float = 0.0  # m: the bounce happens when the centre is this far under radius (a soft contact's sink)

    @property
    def area(self) -> float:
        return math.pi * self.radius**2

    @property
    def volume(self) -> float:
        return 4.0 / 3.0 * math.pi * self.radius**3

    @property
    def kd(self) -> float:
        """a_drag = -kd |v| v (1/m)."""
        return 0.5 * self.rho_air * self.cd * self.area / self.mass

    @property
    def km(self) -> float:
        """a_magnus = km (w x v) at small spin (C_M = cm0)."""
        return self.cm0 * self.rho_air * self.volume / self.mass

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path) -> "BallParams":
        d = json.loads(Path(path).read_text())
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def replace(self, **kw) -> "BallParams":
        d = asdict(self)
        d.update(kw)
        return BallParams(**d)


def _rows(x) -> Tuple[np.ndarray, bool]:
    a = np.asarray(x, float)
    return (a[None], True) if a.ndim == 1 else (a, False)


def accel(V: np.ndarray, W: np.ndarray, prm: BallParams) -> np.ndarray:
    """(n, 3) acceleration: gravity, drag, Magnus with C_M = max(0, cm0 + cm_slope |w|)."""
    sp = np.linalg.norm(V, axis=1, keepdims=True)
    A = -prm.kd * sp * V
    A[:, 2] -= G
    wn = np.linalg.norm(W, axis=1, keepdims=True)
    cm = np.maximum(0.0, prm.cm0 + prm.cm_slope * wn)
    return A + cm * (prm.rho_air * prm.volume / prm.mass) * np.cross(W, V)


def impact(v, w, n, e0: float, e_slope: float, prm: BallParams, surface_v=None, mu: float = None,
           et0: float = None, et_slope: float = 0.0):
    """A rigid ball hitting a surface with normal n (out of the surface, toward the ball) moving at
    surface_v. Normal: v_n' = -e v_n, e = e0 - e_slope |v_n|. Tangential, one of:
    - Coulomb (mu given; the table): friction impulse mu (1 + e) |v_n|, capped where the contact point
      stops slipping (rolling) -- the Nakashima / Sony slide-or-roll switch;
    - elastic grip (et0 given; inverted rubber): the contact point's slip comes back reversed, times
      e_t = et0 - et_slope |slip| (Sony 2026's racket model).
    For a ball of inertia k m r^2. Returns (v', w'), batched."""
    V, one = _rows(v)
    W, _ = _rows(w)
    N = np.broadcast_to(np.asarray(n, float), V.shape)
    N = N / np.linalg.norm(N, axis=1, keepdims=True)
    U = np.zeros_like(V) if surface_v is None else np.broadcast_to(np.asarray(surface_v, float), V.shape)
    Vr = V - U
    vn = np.sum(Vr * N, axis=1, keepdims=True)  # < 0: approaching
    e_eff = np.clip(e0 - e_slope * np.abs(vn), 0.3, 1.0)
    vt = Vr - vn * N
    slip = vt + np.cross(W, -prm.radius * N)  # contact point's tangential velocity
    slip_n = np.linalg.norm(slip, axis=1, keepdims=True)
    k = prm.inertia_k
    roll_frac = k / (1.0 + k)  # share of the slip one impulse removes to reach rolling (2/5 for a shell)
    if et0 is not None:
        et = np.clip(et0 - et_slope * slip_n, 0.0, 1.0)
        jt = (1.0 + et) * roll_frac * slip_n
    else:
        jt = np.minimum(mu * (1.0 + e_eff) * np.abs(vn), roll_frac * slip_n)  # tangential speed change (m/s)
    dvt = -jt * slip / np.maximum(slip_n, 1e-9)
    Vr2 = vt + dvt - e_eff * vn * N
    # angular impulse r x J, r = -R n: dw = m R (-n x dvt) / (k m R^2)
    W2 = W + np.cross(-N, dvt) / (k * prm.radius)
    hit = vn[:, 0] < 0
    V2 = np.where(hit[:, None], Vr2 + U, V)
    W2 = np.where(hit[:, None], W2, W)
    return (V2[0], W2[0]) if one else (V2, W2)


def table_bounce(v, w, prm: BallParams):
    if prm.table_k != prm.inertia_k:  # run 7: a fitted table coupling (the paddle keeps the ball's own inertia)
        prm = prm.replace(inertia_k=prm.table_k)
    return impact(v, w, [0.0, 0.0, 1.0], prm.table_e0, prm.table_e_slope, prm, mu=prm.table_mu)


def paddle_hit(v, w, n, push: float, prm: BallParams):
    """The ball off a paddle face with normal n moving at `push` m/s along n (a flat stroke)."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return impact(v, w, n, prm.paddle_e0, prm.paddle_e_slope, prm, surface_v=push * n,
                  et0=prm.paddle_et0, et_slope=prm.paddle_et_slope)


def paddle_hit_moving(v, w, n, u, prm: BallParams):
    """The ball off a paddle face with normal n whose surface moves at velocity u (3-vector) there."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    return impact(v, w, n, prm.paddle_e0, prm.paddle_e_slope, prm, surface_v=np.asarray(u, float),
                  et0=prm.paddle_et0, et_slope=prm.paddle_et_slope)


def over_table(P: np.ndarray) -> np.ndarray:
    return (np.abs(P[..., 0]) <= TABLE_X) & (np.abs(P[..., 1]) <= TABLE_Y)


def step(P, V, W, dt: float, prm: BallParams):
    """One semi-implicit Euler step, batched; returns (P, V, W, bounced mask)."""
    V = V + accel(V, W, prm) * dt
    W = W * (1.0 - prm.spin_decay * dt)
    Pn = P + V * dt
    down = (Pn[:, 2] < prm.radius - prm.table_dz) & (V[:, 2] < 0) & over_table(Pn)
    if down.any():
        Vb, Wb = table_bounce(V[down], W[down], prm)
        V, W = V.copy(), W.copy()
        V[down], W[down] = Vb, Wb
        Pn[down, 2] = prm.radius - prm.table_dz
    return Pn, V, W, down


def _jit():
    """roplay.rally.flight_jit when numba is there (and ROPLAY_NO_JIT unset), else None."""
    global _JIT
    if not USE_JIT:
        return None
    if _JIT is None:
        try:
            from roplay.rally import flight_jit

            _JIT = flight_jit if flight_jit.AVAILABLE else False
        except Exception:  # pragma: no cover
            _JIT = False
    return _JIT or None


USE_JIT = True  # False: the numpy reference (equality checks, benchmarks)
_FIELDS = fields(BallParams)
_JIT = None
_PACK: dict = {}


def _packed(prm: BallParams) -> np.ndarray:
    key = tuple(getattr(prm, f.name) for f in _FIELDS)
    c = _PACK.get(key)
    if c is None:
        c = _PACK[key] = _jit().pack(prm)
    return c


def fly(p, v, w, t_end: float, prm: BallParams = None, dt: float = 0.002, max_bounces: int = 2):
    """One ball from (p, v, w) for up to t_end s: (times, positions, velocities, spins, bounce indices).
    Stops 0.3 m under the table top or after max_bounces bounces (same contract as ballistics.fly).
    Compiled (roplay.rally.flight_jit) when numba is available; `fly_np` is the reference."""
    prm = prm or BallParams()
    J = _jit()
    if J is not None and max_bounces >= 1:
        ts, ps, vs, ws, b = J.fly(np.asarray(p, float).reshape(3).copy(), np.asarray(v, float).reshape(3).copy(),
                                  (np.zeros(3) if w is None else np.asarray(w, float).reshape(3).copy()),
                                  float(t_end), _packed(prm), float(dt), int(max_bounces))
        return ts, ps, vs, ws, [int(i) for i in b]
    return fly_np(p, v, w, t_end, prm, dt, max_bounces)


def fly_np(p, v, w, t_end: float, prm: BallParams = None, dt: float = 0.002, max_bounces: int = 2):
    """numpy reference of `fly`."""
    prm = prm or BallParams()
    P, V, W = (np.asarray(x, float)[None].copy() for x in (p, v, w if w is not None else np.zeros(3)))
    ts, ps, vs, ws, bounces = [0.0], [P[0].copy()], [V[0].copy()], [W[0].copy()], []
    t = 0.0
    while t < t_end - 1e-12:
        P, V, W, b = step(P, V, W, dt, prm)
        t += dt
        ts.append(t)
        ps.append(P[0].copy())
        vs.append(V[0].copy())
        ws.append(W[0].copy())
        if b[0]:
            bounces.append(len(ts) - 1)
            if len(bounces) >= max_bounces:
                break
        if P[0, 2] < -0.3:
            break
    return np.array(ts), np.array(ps), np.array(vs), np.array(ws), bounces


def fly_batch(P, V, W, times: np.ndarray, prm: BallParams, dt: float = 0.002) -> np.ndarray:
    """Positions (n, len(times), 3) of n balls at the given times (s, >= 0, sorted), table bounces
    included. For least-squares fits: every ball integrates the same steps. Compiled when numba is
    available; `fly_batch_np` is the reference."""
    J = _jit()
    if J is not None:
        P, V, W = (np.ascontiguousarray(np.array(x, float).reshape(-1, 3)) for x in (P, V, W))
        return J.fly_batch(P, V, W, np.ascontiguousarray(np.asarray(times, float).reshape(-1)), _packed(prm), float(dt))
    return fly_batch_np(P, V, W, times, prm, dt)


def fly_batch_np(P, V, W, times: np.ndarray, prm: BallParams, dt: float = 0.002) -> np.ndarray:
    """numpy reference of `fly_batch`."""
    P, V, W = (np.array(x, float) for x in (P, V, W))
    out = np.empty((len(P), len(times), 3))
    t, i = 0.0, 0
    times = np.asarray(times, float)
    while i < len(times) and times[i] <= 1e-12:
        out[:, i] = P
        i += 1
    while i < len(times):
        h = min(dt, times[i] - t)
        Pn, V, W, _ = step(P, V, W, h, prm)
        P = Pn
        t += h
        while i < len(times) and times[i] <= t + 1e-12:
            out[:, i] = P
            i += 1
    return out


def topspin_axis(v) -> np.ndarray:
    """Unit axis of topspin for a ball flying along v (horizontal part): z x v_h."""
    h = np.array([v[0], v[1], 0.0])
    h /= max(np.linalg.norm(h), 1e-9)
    return np.cross([0.0, 0.0, 1.0], h)


def landing(P, V, W, prm: BallParams, dt: float = 0.005, net_margin: float = 0.0,
            t_end: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Batched return check for balls leaving the robot's paddle toward +x: (lands in, landing xy).
    In = crosses the net plane `net_margin` over the net top, then first touches down on the person's half."""
    P, V, W = (np.array(x, float) for x in (P, V, W))
    n = len(P)
    J = _jit()
    if J is not None and n:  # compiled: the same loop per ball (roplay.rally.flight_jit.landing)
        cleared, land = J.landing(np.ascontiguousarray(P), np.ascontiguousarray(V), np.ascontiguousarray(W),
                                  _packed(prm), float(dt), int(t_end / dt), float(NET_H + prm.radius + net_margin))
        ok = cleared & ~np.isnan(land[:, 0]) & (land[:, 0] > 0) & (land[:, 0] <= TABLE_X) & (np.abs(land[:, 1]) <= TABLE_Y)
        return ok, land
    return landing_np(P, V, W, prm, dt, net_margin, t_end)


def landing_np(P, V, W, prm: BallParams, dt: float = 0.005, net_margin: float = 0.0,
               t_end: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """`landing`'s numpy reference."""
    P, V, W = (np.array(x, float) for x in (P, V, W))
    n = len(P)
    cleared, alive = np.zeros(n, bool), np.ones(n, bool)
    land = np.full((n, 2), np.nan)
    for _ in range(int(t_end / dt)):
        V = V + accel(V, W, prm) * dt
        Pn = P + V * dt
        cross = alive & (P[:, 0] < 0) & (Pn[:, 0] >= 0)
        good = Pn[:, 2] >= NET_H + prm.radius + net_margin
        cleared |= cross & good
        alive &= ~(cross & ~good)
        down = alive & (Pn[:, 2] <= prm.radius)
        land[down] = Pn[down, :2]
        alive &= ~down
        P = Pn
        if not alive.any():
            break
    ok = cleared & ~np.isnan(land[:, 0]) & (land[:, 0] > 0) & (land[:, 0] <= TABLE_X) & (np.abs(land[:, 1]) <= TABLE_Y)
    return ok, land


def describe(prm: BallParams) -> List[str]:
    return [f"kd {prm.kd:.4f} 1/m", f"km {prm.km:.2e}", f"table e {prm.table_e0}-{prm.table_e_slope}|vn| mu {prm.table_mu}",
            f"paddle e {prm.paddle_e0}-{prm.paddle_e_slope}|vn| e_t {prm.paddle_et0}"]
