"""Swing reading (run 3, sim v2, stage 4): the hitter's body in the last ~0.3 s before contact, as the robot's head
camera sees it, -> where the ball will go, before the ball is tracked.

* **The robot's view** (`RobotView`): the head colour camera (snap_1205 intrinsics: 640 x 400, fx 305; the
  factory kHeadRGBDToHeadLink3 extrinsic, the convention the stereo mounts use) at the twin's rally stand, or
  the head stereo's left camera at full resolution (assumed lens, fx 1100) as a what-if.
* **Keypoints as the robot would get them** (`KeypointNoise`): the 3-D joints projected, sampled at the camera
  rate with a random frame phase, plus pixel noise (body / hands), motion blur on fast points (the exposure
  is unknown: `blur_s`) and dropouts. The noise is measured for RTMW at the person's size in the robot's image
  (scripts/pose/kp_noise.py); a person ~4 m away is ~130 px tall in the head colour camera.
* **Features**: K frames (default 9 = 0.3 s at 30 Hz) up to the decision frame, 2-D keypoints relative to the
  last frame's mid-hip, scaled by the torso's pixel length; plus that mid-hip's image position and the torso
  length (where the person is, how far).
* **Targets** (`targets`): time from the last frame to contact, the contact point (table frame), the launch
  velocity, the spin class (none / top / back / side), and the landing point on the robot's half (the ball
  flown with roplay.rally.ball_physics).
* **Model** (`SwingReader`): an MLP (torch) on standardised features; regression heads + a spin-class head.
* **In play** (`Prior`, `PriorFlight`): the reader's output as a predicted flight with the EKF's contract
  (path / state_at / path_spin / bounces): rally_play hands it to the planner before the ball is tracked (the
  low-cap stroke's long run-up); once the real track settles, the planner's own re-plan takes over.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from roplay.rally import ball_physics as bp
from roplay.rally.human import JOINTS, J, Clip

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / "data/pingpong/snap_1205"
SPIN_CLASSES = ("none", "top", "back", "side")
K_FRAMES = 9
FAST_PTS = [J[n] for n in ("l_wri", "r_wri", "l_index", "l_middle", "l_pinky", "r_index", "r_middle", "r_pinky")]
DEFAULT_WEIGHTS = ROOT / "models/swing_read/reader_v1.pt"


# --- the robot's view ---------------------------------------------------------------------------
@dataclass
class RobotView:
    K: np.ndarray  # 3x3
    T_cam_table: np.ndarray  # camera pose in the table frame (p_table = T @ p_cam)
    size: Tuple[int, int]
    name: str = "head_color"

    def project(self, X: np.ndarray) -> np.ndarray:
        T = np.linalg.inv(self.T_cam_table)
        Xc = X @ T[:3, :3].T + T[:3, 3]
        uv = Xc @ self.K.T
        return uv[..., :2] / np.maximum(uv[..., 2:3], 1e-6)

    def depth(self, X: np.ndarray) -> np.ndarray:
        T = np.linalg.inv(self.T_cam_table)
        return (X @ T[:3, :3].T + T[:3, 3])[..., 2]

    def to_json(self) -> Dict:
        return {"K": self.K.tolist(), "T_cam_table": self.T_cam_table.tolist(), "size": list(self.size), "name": self.name}

    @staticmethod
    def from_json(d: Dict) -> "RobotView":
        return RobotView(np.array(d["K"]), np.array(d["T_cam_table"]), tuple(d["size"]), d.get("name", ""))


def pitched(view: RobotView, up_rad: float) -> RobotView:
    """The same camera pitched up by up_rad (about its own x axis: a head-pitch what-if)."""
    c, s = math.cos(up_rad), math.sin(up_rad)
    Rx = np.eye(4)
    Rx[1:3, 1:3] = [[c, -s], [s, c]]
    return RobotView(view.K, view.T_cam_table @ Rx, view.size, f"{view.name}_up{math.degrees(up_rad):.0f}")


def robot_view(T_head_table: np.ndarray, which: str = "head_color") -> RobotView:
    """The head colour camera (snap_1205) or the left head stereo camera ("stereo", assumed lens) in the table
    frame, from head_link3's pose in the table frame (RallyTwin.head_pose_table())."""
    from roplay.rally.stereo import pose, quat_xyzw_to_R

    ext = json.loads((SNAP / "sensor_extrinsics.json").read_text())
    if which == "head_color":
        intr = json.loads((SNAP / "camera_intrinsics.json").read_text())["CameraType.kHeadColor"]["intrinsic"]
        m = ext["kHeadRGBDToHeadLink3"]
        size = (640, 400)
    else:
        from roplay.rally.stereo_sim import SIM_K

        intr = SIM_K["intrinsic"]
        m = ext["kHeadLeftStereoToHeadLink3"]
        size = tuple(SIM_K["size"])
    fx, fy, cx, cy = intr[:4]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    T_head = pose(quat_xyzw_to_R(m["q_xyzw"]), m["t"])
    return RobotView(K, np.asarray(T_head_table, float) @ T_head, size, which)


VIEW_CACHE = ROOT / "models/swing_read/views.json"


def default_view(which: str = "head_color") -> RobotView:
    """The view at the twin's rally stand (cached: building a RallyTwin takes seconds)."""
    if VIEW_CACHE.exists():
        d = json.loads(VIEW_CACHE.read_text())
        if which in d:
            return RobotView.from_json(d[which])
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, stand_name="rally_stand", contact="published")
    d = json.loads(VIEW_CACHE.read_text()) if VIEW_CACHE.exists() else {}
    for w in ("head_color", "stereo"):
        d[w] = robot_view(tw.head_pose_table(), w).to_json()
    VIEW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    VIEW_CACHE.write_text(json.dumps(d, indent=1))
    return RobotView.from_json(d[which])


# --- keypoints as the robot gets them -------------------------------------------------------------
@dataclass
class KeypointNoise:
    """Pixel noise of a 2-D pose model at the person's size in the robot's image (sd, px at that camera)."""
    body_px: float = 1.6
    hand_px: float = 2.4
    blur_s: float = 0.006  # exposure: a fast point smears this long; sd added = BLUR_K x smear length
    blur_k: float = 0.3
    drop: float = 0.03  # share of keypoints missing (replaced by the previous frame's)
    rate_hz: float = 30.0
    latency_s: float = 0.05  # frame -> reader output (the pose model + the reader)

    def scaled(self, k: float) -> "KeypointNoise":
        return KeypointNoise(self.body_px * k, self.hand_px * k, self.blur_s, self.blur_k, self.drop, self.rate_hz, self.latency_s)


def observe(clip: Clip, view: RobotView, t_last: float, noise: KeypointNoise, rng: np.random.Generator,
            k: int = K_FRAMES) -> np.ndarray:
    """(k, J, 2) keypoints (px) at t_last - (k-1-i)/rate, i = 0..k-1 (relative to contact), with noise."""
    dt = 1.0 / noise.rate_hz
    ts = t_last - dt * np.arange(k - 1, -1, -1)
    X = np.stack([clip.at(t) for t in ts])
    uv = view.project(X)
    # motion blur: a point's image speed x exposure
    Xn = np.stack([clip.at(t + noise.blur_s) for t in ts])
    smear = np.linalg.norm(view.project(Xn) - uv, axis=-1)
    sd = np.full(uv.shape[:2], noise.body_px)
    sd[:, FAST_PTS] = noise.hand_px
    sd = np.sqrt(sd ** 2 + (noise.blur_k * smear) ** 2)
    uv = uv + rng.normal(0, 1, uv.shape) * sd[..., None]
    drop = rng.random(uv.shape[:2]) < noise.drop
    for i in range(1, k):
        uv[i][drop[i]] = uv[i - 1][drop[i]]
    # outside the image (the head's pitch decides how much of the hitter is in view; 8 px margin): not seen
    w, h = view.size
    out = (uv[..., 0] < 8) | (uv[..., 0] > w - 8) | (uv[..., 1] < 8) | (uv[..., 1] > h - 8) | (view.depth(X) <= 0.1)
    out |= hidden_by_table(view.T_cam_table[:3, 3], X)
    uv[out] = np.nan
    return uv


def hidden_by_table(cam: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Points whose sight line from the camera crosses the table top (z = 0 inside the table) or the net."""
    from roplay.rally import ballistics as bl

    d = X - cam
    hid = np.zeros(X.shape[:-1], bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -cam[2] / d[..., 2]  # where the line meets z = 0
        P = cam + d * s[..., None]
        hid |= (s > 0) & (s < 1) & (np.abs(P[..., 0]) <= bl.TABLE_X) & (np.abs(P[..., 1]) <= bl.TABLE_Y)
        s2 = -cam[0] / d[..., 0]  # the net plane x = 0
        P2 = cam + d * s2[..., None]
        hid |= (s2 > 0) & (s2 < 1) & (np.abs(P2[..., 1]) <= bl.TABLE_Y + 0.1525) & (P2[..., 2] >= 0) & (P2[..., 2] <= bl.NET_H)
    return hid


def features(uv: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """(k, J, 2) px (NaN = not seen) -> a flat feature vector: pose relative to the last frame's mid-hip (in
    units of a tenth of the image height: the legs are behind the table, no body length to scale by), visibility
    flags, frame-to-frame motion, and where the hips are in the image (with the camera's height, v says how far)."""
    seen = np.isfinite(uv[..., 0])
    hipi = [J["l_hip"], J["r_hip"]]
    last = uv[-1]
    if not seen[-1][hipi].any():
        hip = np.nanmean(uv[:, hipi].reshape(-1, 2), 0) if seen[:, hipi].any() else np.array([size[0] / 2, size[1] / 2])
    else:
        hip = np.nanmean(last[hipi], 0)
    scale = size[1] * 0.1
    rel = (uv - hip) / scale
    vel = rel[1:] - rel[:-1]
    rel = np.where(np.isfinite(rel), rel, 0.0)
    vel = np.where(np.isfinite(vel), vel, 0.0)
    where = np.array([hip[0] / size[0] - 0.5, hip[1] / size[1] - 0.5, scale / size[1]])
    return np.concatenate([rel.ravel(), vel.ravel(), seen.ravel().astype(float), where]).astype(np.float32)


# --- targets -------------------------------------------------------------------------------------
def spin_class(vel: np.ndarray, spin: np.ndarray) -> int:
    if spin is None or np.linalg.norm(spin) < 20:
        return 0
    hz = np.array([vel[0], vel[1], 0.0])
    hz /= max(np.linalg.norm(hz), 1e-9)
    top = float(np.asarray(spin) @ np.cross([0.0, 0.0, 1.0], hz))
    side = float(spin[2])
    if abs(side) > abs(top):
        return 3
    return 1 if top > 0 else 2


def landing(p: np.ndarray, v: np.ndarray, w: np.ndarray, prm: bp.BallParams) -> Optional[np.ndarray]:
    """First bounce on the robot's half (x < 0), or None."""
    ts, ps, vs, ws, b = bp.fly(np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), 1.6, prm, dt=0.004, max_bounces=1)
    for i in b:
        if ps[i][0] < 0:
            return ps[i][:2].copy()
    return None


def targets(clip: Clip, t_last: float, prm: bp.BallParams) -> Dict:
    o = clip.outcome
    v, w, p = np.array(o["vel"]), np.array(o["spin"]), np.array(o["contact"])
    return {"tau": -t_last, "contact": p, "vel": v, "spin_cls": spin_class(v, w), "land": o.get("land")}


# --- synthetic data -------------------------------------------------------------------------------
SHOT_MIX = {"gentle": 0.3, "topspin_drive": 0.25, "backspin_push": 0.2, "sidespin": 0.15, "fast_drive": 0.1}


def synth_shots(n: int, rng: np.random.Generator, prm: bp.BallParams, dm_rows=None, x_range=(1.42, 2.4), z_range=(0.08, 0.5)):
    """Shots from the hitter's end at targets on the robot's half: the twin person's repertoire over a wider
    stance range (and DeepMind human hits' speed / spin, CC-BY 4.0, if given). Yields (start, vel, spin, kind)."""
    from roplay.rally.sim_launcher import SHOT_TYPES, _spin_vec, _cross

    kinds = list(SHOT_MIX)
    p = np.array([SHOT_MIX[k] for k in kinds])
    out = []
    tries = 0
    while len(out) < n and tries < n * 20:
        tries += 1
        target = np.array([rng.uniform(-1.3, -0.15), rng.uniform(-0.68, 0.68), 0.0])
        start = np.array([rng.uniform(*x_range), rng.uniform(-0.75, 0.75), rng.uniform(*z_range)])
        if dm_rows is not None and rng.random() < 0.35:
            from roplay.rally.shot_data import local_spin, spin_class as dm_cls

            sh = dm_rows[int(rng.integers(len(dm_rows)))]
            sp = float(np.linalg.norm(sh.vel))
            kind, mag, sk = "dm_" + dm_cls(local_spin(sh)), tuple(local_spin(sh)), "local"
            speeds = (sp - 0.3, sp + 0.3)
        else:
            kind = kinds[int(rng.choice(len(kinds), p=p / p.sum()))]
            speeds, sk, mags, _ = SHOT_TYPES[kind]
            mag = float(rng.uniform(*mags)) if sk else 0.0
            sp_lo, sp_hi = speeds
            far = (start[0] - 1.45) * 1.6  # further back: harder
            speeds = (sp_lo + far, sp_hi + far)
        d = target[:2] - start[:2]
        w = _spin_vec(sk, mag, d, rng)
        w = np.zeros(3) if w is None else np.asarray(w, float)
        # aim: a grid of elevations x speeds x small yaws, the one landing nearest the target
        yaw0 = math.atan2(d[1], d[0])
        S, E, Y = np.meshgrid(np.linspace(*speeds, 7), np.radians(np.linspace(-15, 35, 26)), yaw0 + np.radians([-8, -4, 0, 4, 8]))
        S, E, Y = S.ravel(), E.ravel(), Y.ravel()
        V = np.column_stack([S * np.cos(E) * np.cos(Y), S * np.cos(E) * np.sin(Y), S * np.sin(E)])
        ok, land = landing_robot_half(start, V, w, prm)
        err = np.where(ok, np.linalg.norm(land - target[:2], axis=1), np.inf)
        i = int(np.argmin(err))
        if not np.isfinite(err[i]) or err[i] > 0.15:
            continue
        out.append((start, V[i], w, kind))
    return out


def landing_robot_half(start, V, w, prm: bp.BallParams, dt: float = 0.005, t_end: float = 1.6):
    """Batch: does a ball from the hitter's end clear the net and bounce first on the robot's half, and where."""
    from roplay.rally import ballistics as bl

    n = len(V)
    P = np.repeat(np.asarray(start, float)[None], n, 0)
    V = np.array(V, float)
    W = np.repeat(np.asarray(w, float)[None], n, 0)
    bad = np.zeros(n, bool)
    land = np.full((n, 2), np.nan)
    done = np.zeros(n, bool)
    for _ in range(int(t_end / dt)):
        Pn, V, W, down = bp.step(P, V, W, dt, prm)
        live = ~done
        bad |= live & (P[:, 0] > 0) & (Pn[:, 0] <= 0) & (Pn[:, 2] < bl.NET_H + bl.BALL_R + 0.02)
        first = live & down
        bad |= first & (Pn[:, 0] > 0)
        good = first & (Pn[:, 0] <= 0)
        land[good] = Pn[good, :2]
        done |= first | (Pn[:, 2] < -0.3)
        P = Pn
        if done.all():
            break
    ok = ~bad & ~np.isnan(land[:, 0]) & (np.abs(land[:, 0]) <= bl.TABLE_X) & (np.abs(land[:, 1]) <= bl.TABLE_Y)
    return ok, land


# --- the model -----------------------------------------------------------------------------------
def _mlp(n_in: int, n_out: int, width: int = 384, depth: int = 3, p_drop: float = 0.1):
    import torch.nn as nn

    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(p_drop)]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


REG = ("tau", "cx", "cy", "cz", "vx", "vy", "vz", "lx", "ly")


class SwingReader:
    """features -> (tau, contact xyz, launch velocity xyz, landing xy) + spin-class logits."""

    def __init__(self, n_in: int, mu=None, sd=None, ymu=None, ysd=None, meta=None):
        import torch

        self.net = _mlp(n_in, len(REG) + len(SPIN_CLASSES))
        self.mu = np.zeros(n_in, np.float32) if mu is None else np.asarray(mu, np.float32)
        self.sd = np.ones(n_in, np.float32) if sd is None else np.asarray(sd, np.float32)
        self.ymu = np.zeros(len(REG), np.float32) if ymu is None else np.asarray(ymu, np.float32)
        self.ysd = np.ones(len(REG), np.float32) if ysd is None else np.asarray(ysd, np.float32)
        self.meta = meta or {}
        self.torch = torch

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.torch.save({"state": self.net.state_dict(), "n_in": len(self.mu), "mu": self.mu, "sd": self.sd, "ymu": self.ymu,
                         "ysd": self.ysd, "meta": self.meta}, path)

    @staticmethod
    def load(path: Path = DEFAULT_WEIGHTS) -> "SwingReader":
        import torch

        d = torch.load(path, map_location="cpu", weights_only=False)
        r = SwingReader(d["n_in"], d["mu"], d["sd"], d["ymu"], d["ysd"], d["meta"])
        r.net.load_state_dict(d["state"])
        r.net.eval()
        return r

    def predict(self, F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(n, len(REG)) regression outputs in their units, (n, 4) spin-class probabilities."""
        torch = self.torch
        x = torch.from_numpy(((np.atleast_2d(F) - self.mu) / self.sd).astype(np.float32))
        with torch.no_grad():
            y = self.net(x).numpy()
        reg = y[:, :len(REG)] * self.ysd + self.ymu
        lg = y[:, len(REG):]
        p = np.exp(lg - lg.max(1, keepdims=True))
        return reg, p / p.sum(1, keepdims=True)


# --- in play ----------------------------------------------------------------------------------
TYPICAL_SPIN = {0: (0.0, 0.0), 1: (110.0, 0.0), 2: (-90.0, 0.0), 3: (0.0, 90.0)}  # (topspin, sidespin) rad/s


@dataclass
class Prior:
    t_contact: float  # robot clock
    p: np.ndarray  # contact point (table frame)
    v: np.ndarray  # launch velocity
    spin_cls: int
    spin_p: np.ndarray
    made_at: float  # robot clock when the reader's output was ready
    w_known: Optional[np.ndarray] = None  # the oracle's true spin

    def spin(self) -> np.ndarray:
        if self.w_known is not None:
            return np.asarray(self.w_known, float)
        top, side = TYPICAL_SPIN[int(self.spin_cls)]
        hz = np.array([self.v[0], self.v[1], 0.0])
        hz /= max(np.linalg.norm(hz), 1e-9)
        return top * np.cross([0.0, 0.0, 1.0], hz) + side * np.array([0.0, 0.0, 1.0])


class PriorFlight:
    """A predicted flight with the EKF's planning contract (live, t, path, state_at, path_spin, bounces,
    last_bounce_x, n_updates, vel_sigma) -- what the planner reads -- from the swing reader's output."""

    def __init__(self, prior: Prior, prm: bp.BallParams, now: float):
        self.prior, self.prm = prior, prm
        self.t = max(now, prior.t_contact)
        p, v, w, b = self._fly(self.t)
        self.x = np.concatenate([p, v])
        self.bounces, self.last_bounce_x, self.n_updates = 0, None, 0
        self.path_spin = None

    @property
    def live(self) -> bool:
        return True

    def vel_sigma(self) -> float:
        return 0.0

    def _fly(self, t: float):
        pr = self.prior
        dt = max(0.0, t - pr.t_contact)
        ts, ps, vs, ws, b = bp.fly(pr.p, pr.v, pr.spin(), dt, self.prm, dt=0.002, max_bounces=1)
        return ps[-1], vs[-1], ws[-1], b

    def state_at(self, t: float):
        p, v, _, _ = self._fly(t)
        return p, v

    def path(self, horizon: float):
        p, v, w, _ = self._fly(self.t)
        ts, ps, vs, ws, b = bp.fly(p, v, w, horizon, self.prm, dt=0.002, max_bounces=2)
        self.path_spin = ws
        return ts, ps, vs, b


class TwinSwingRead:
    """The twin's stand-in for the robot's swing reading: on each of the person's hits, the procedural hitter's
    stroke for that very shot (one `Style` per session: the same person all along), seen by `view` with
    `noise` up to a frame t_read after (or before) contact, read by `reader`; `mode="oracle"` hands the planner
    the true launch state instead (the lever's upper bound). Installs `rally.swing_read`."""

    def __init__(self, tw, reader: Optional["SwingReader"], view: RobotView, noise: KeypointNoise, style, rng,
                 t_read: Tuple[float, float] = (0.0, 1.0 / 30), mode: str = "model"):
        from roplay.rally.human import synth_stroke

        self.tw, self.reader, self.view, self.noise, self.style, self.rng = tw, reader, view, noise, style, rng
        self.t_read, self.mode = t_read, mode
        self.prior: Optional[Prior] = None
        self.log: List[Dict] = []
        self._synth = synth_stroke
        hit0 = tw._hit

        def hit(zone_target, _hit=hit0):
            _hit(zone_target)
            self._on_hit()

        tw._hit = hit
        tw.rally.swing_read = self

    def _on_hit(self):
        tw = self.tw
        shot = tw.truths[-1].shot
        t_c = tw.rally.robot.now()
        w = np.zeros(3) if shot.spin is None else np.asarray(shot.spin, float)
        t_last = float(self.rng.uniform(*self.t_read))
        cls = spin_class(shot.vel, w)
        if self.mode == "oracle":
            pr = Prior(t_c, np.asarray(shot.start, float), np.asarray(shot.vel, float), cls, np.eye(4)[cls],
                       t_c + max(t_last, 0.0) + self.noise.latency_s, w_known=w)
        else:
            clip = self._synth(shot.start, shot.vel, w, self.style, self.rng)
            uv = observe(clip, self.view, t_last, self.noise, self.rng)
            reg, p = self.reader.predict(features(uv, self.view.size))
            r = dict(zip(REG, reg[0]))
            pr = Prior(t_c + t_last + float(r["tau"]), np.array([r["cx"], r["cy"], r["cz"]]),
                       np.array([r["vx"], r["vy"], r["vz"]]), int(p[0].argmax()), p[0], t_c + max(t_last, 0.0) + self.noise.latency_s)
        self.prior = pr
        self.log.append({"t_c_err_ms": round((pr.t_contact - t_c) * 1e3, 1),
                         "contact_err_cm": round(float(np.linalg.norm(pr.p - shot.start)) * 100, 1),
                         "vel_err_ms": round(float(np.linalg.norm(pr.v - shot.vel)), 2), "spin_ok": bool(pr.spin_cls == cls)})

    def __call__(self, now: float) -> Optional[Prior]:
        return self.prior if self.prior is not None and now >= self.prior.made_at else None
