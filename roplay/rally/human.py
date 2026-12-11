"""The hitter (sim v2, run 3): a human skeleton, stroke clips, a capsule body for MuJoCo, and a procedural
stroke generator.

* **Skeleton** -- the 17 COCO body keypoints + three knuckles per hand (index / middle / pinky MCP, from the
  COCO-WholeBody hand keypoints 5 / 9 / 17): what a 2-D whole-body pose model (RTMW / RTMPose) gives, lifted
  to 3-D (scripts/pose/), and enough to place a racket in the hand.
* **Clip** -- one stroke: joints (T, J, 3) in the table frame (roplay.rally.geometry: +x from the robot toward
  the person, +y the robot's left, z up from the playing surface), fps, the contact frame, the racket hand,
  the ball outcome where the source has it, and the source + licence (research-only sources are tagged
  `eval_only` and never feed a trained artifact: `Clip.trainable`).
* **Racket from the hand** -- shakehand grip: the forehand face's normal ~ the palm normal, the handle along
  wrist -> middle knuckle, the blade centre RACKET_C m out from the wrist. Approximate (the grip varies by
  player): the swing reader does not need the racket, the capsule body draws it.
* **Capsule body** -- static MJCF geoms for one frame (a render rebuilds its scene per view, as
  roplay.rally.ball_synth does).
* **Procedural strokes** (`synth_stroke`) -- a licence-clean synthetic hitter: given the twin person's shot
  (contact point = the ball's launch point, its velocity and spin) a full-body stroke whose racket meets the
  ball at the launch time: ready -> backswing -> forward swing (racket path angle from the spin: low-to-high for
  topspin, high-to-low for a push; racket speed from the ball speed) -> follow-through, with the trunk's
  rotation, weight shift, a per-player style (height, stance, backswing size, tempo) and a late wrist turn
  ("disguise", last DISGUISE_S before contact) that the body before it does not show. The mapping body ->
  ball is a *model* (stated in the run-3 report), shaped from coaching / biomechanics descriptions of the
  strokes, not fitted to any dataset.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

COCO17 = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_sho", "r_sho", "l_elb", "r_elb", "l_wri", "r_wri",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ank", "r_ank"]
HAND_PTS = ["index", "middle", "pinky"]  # MCP knuckles: COCO-WholeBody hand keypoints 5, 9, 17
JOINTS = COCO17 + [f"{s}_{p}" for s in ("l", "r") for p in HAND_PTS]
J = {n: i for i, n in enumerate(JOINTS)}
# COCO-WholeBody indices (133 keypoints): body 0-16, feet 17-22, face 23-90, left hand 91-111, right 112-132
WHOLEBODY_IDX = list(range(17)) + [91 + 5, 91 + 9, 91 + 17, 112 + 5, 112 + 9, 112 + 17]
BONES = [("l_sho", "r_sho"), ("l_hip", "r_hip"), ("l_sho", "l_elb"), ("l_elb", "l_wri"), ("r_sho", "r_elb"),
         ("r_elb", "r_wri"), ("l_hip", "l_knee"), ("l_knee", "l_ank"), ("r_hip", "r_knee"), ("r_knee", "r_ank"),
         ("l_sho", "l_hip"), ("r_sho", "r_hip"), ("l_wri", "l_middle"), ("r_wri", "r_middle")]
RACKET_C = 0.19  # m from the wrist to the blade centre along the handle (handle ~10 cm + half the blade)
BLADE_R = 0.078  # m: the blade's half size (ITTF: no size rule; a typical blade is ~15.7 x 15 cm)
DISGUISE_S = 0.04  # s: the late wrist turn happens in this window before contact
FLOOR_Z = -0.76  # the floor in the table frame


# --- clips --------------------------------------------------------------------------------------
@dataclass
class Clip:
    joints: np.ndarray  # (T, J, 3) table frame, m (NaN = not seen)
    fps: float
    contact: int  # frame index of the ball contact
    hand: str = "r"  # racket hand
    outcome: Dict = field(default_factory=dict)  # ball after contact: vel, spin, land (x, y), kind, speed ...
    source: str = ""
    licence: str = ""
    eval_only: bool = False  # research-only source: evaluation only, never in a trained artifact
    meta: Dict = field(default_factory=dict)

    @property
    def trainable(self) -> bool:
        return not self.eval_only

    def t(self) -> np.ndarray:
        """Frame times relative to contact (s)."""
        return (np.arange(len(self.joints)) - self.contact) / self.fps

    def at(self, t: float) -> np.ndarray:
        """Joints (J, 3) at time t relative to contact (linear interpolation)."""
        x = (t * self.fps) + self.contact
        i = int(np.clip(math.floor(x), 0, len(self.joints) - 2))
        a = float(np.clip(x - i, 0.0, 1.0))
        return (1 - a) * self.joints[i] + a * self.joints[i + 1]

    def racket(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """(blade centre, forehand-face normal) at frame k from the racket hand's knuckles."""
        return racket_from_hand(self.joints[k], self.hand)


def save_clips(path: str, clips: Sequence[Clip]) -> None:
    """One .npz (joints) + a .json sidecar (everything else)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p.with_suffix(".npz"), **{f"c{i}": c.joints.astype(np.float32) for i, c in enumerate(clips)})
    meta = [{"fps": c.fps, "contact": c.contact, "hand": c.hand, "outcome": c.outcome, "source": c.source,
             "licence": c.licence, "eval_only": c.eval_only, "meta": c.meta} for c in clips]
    p.with_suffix(".json").write_text(json.dumps({"joints": JOINTS, "clips": meta}, default=_jsonable))


def load_clips(path: str) -> List[Clip]:
    p = Path(path)
    z = np.load(p.with_suffix(".npz"))
    meta = json.loads(p.with_suffix(".json").read_text())
    assert meta["joints"] == JOINTS, "clip file has a different skeleton"
    return [Clip(z[f"c{i}"].astype(float), **m) for i, m in enumerate(meta["clips"])]


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    raise TypeError(type(x))


# --- racket from the hand -----------------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def hand_points(w: np.ndarray, h: np.ndarray, p: np.ndarray, side: float, scale: float = 1.0) -> np.ndarray:
    """(index, middle, pinky) knuckles for a wrist w, handle / knuckle direction h, palm normal p."""
    mid = w + 0.085 * scale * h
    s = _unit(np.cross(h, p)) * side
    return np.stack([mid + 0.025 * scale * s, mid, mid - 0.035 * scale * s])


def racket_from_hand(joints: np.ndarray, hand: str = "r") -> Tuple[np.ndarray, np.ndarray]:
    """(blade centre, forehand-face normal = palm normal) from wrist + knuckles (the inverse of hand_points)."""
    side = 1.0 if hand == "r" else -1.0
    w = joints[J[f"{hand}_wri"]]
    i, m, k = joints[J[f"{hand}_index"]], joints[J[f"{hand}_middle"]], joints[J[f"{hand}_pinky"]]
    a = _unit(m - w)
    p = side * _unit(np.cross(_unit(i - k), a))
    return w + RACKET_C * a, p


# --- capsule body (MuJoCo) ----------------------------------------------------------------------
SEG_R = {("l_sho", "l_elb"): 0.045, ("l_elb", "l_wri"): 0.038, ("r_sho", "r_elb"): 0.045, ("r_elb", "r_wri"): 0.038,
         ("l_hip", "l_knee"): 0.07, ("l_knee", "l_ank"): 0.055, ("r_hip", "r_knee"): 0.07, ("r_knee", "r_ank"): 0.055,
         ("l_wri", "l_middle"): 0.03, ("r_wri", "r_middle"): 0.03}


def body_segments(joints: np.ndarray, hand: str = "r", skin=(0.8, 0.62, 0.5), shirt=(0.2, 0.3, 0.7),
                  shorts=(0.1, 0.1, 0.12), racket=True, racket_rgba=(0.7, 0.05, 0.05)) -> List[Tuple]:
    """The capsule body of one frame (table frame): [(name, kind, a, b, radius, rgba)], kind "capsule" (a -> b),
    "sphere" (a = centre) or "cylinder" (a -> b, the racket blade). The torso is a capsule pair between the
    shoulders and the hips; the head a sphere; the racket a thin cylinder on the hand. Non-finite joints: the
    segment is left out."""
    P = {n: joints[J[n]] for n in JOINTS}
    out = []

    def cap(a, b, r, rgba, name, kind="capsule"):
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) or np.linalg.norm(b - a) < 1e-4:
            return
        out.append((name, kind, np.asarray(a, float), np.asarray(b, float), float(r), tuple(rgba)))

    for (a, b), r in SEG_R.items():
        col = skin if ("elb" in b or "wri" in b or "middle" in b) and "sho" not in a else shirt
        if "hip" in a or "knee" in a:
            col = shorts if "hip" in a else skin
        cap(P[a], P[b], r, col, f"{a}_{b}")
    sh_c, hip_c = (P["l_sho"] + P["r_sho"]) / 2, (P["l_hip"] + P["r_hip"]) / 2
    for s in ("l", "r"):  # torso: two thick capsules shoulder -> hip
        cap(P[f"{s}_sho"] * 0.7 + sh_c * 0.3, P[f"{s}_hip"] * 0.7 + hip_c * 0.3, 0.09, shirt, f"torso_{s}")
    cap(P["l_sho"], P["r_sho"], 0.06, shirt, "shoulders")
    head = (P["l_ear"] + P["r_ear"]) / 2 if np.all(np.isfinite(P["l_ear"] + P["r_ear"])) else P["nose"]
    if np.all(np.isfinite(head)):
        cap(sh_c, sh_c * 0.4 + head * 0.6, 0.05, skin, "neck")
        out.append(("head", "sphere", np.asarray(head, float), np.asarray(head, float), 0.1, tuple(skin)))
    if racket:
        c, n = racket_from_hand(joints, hand)
        if np.all(np.isfinite(c)) and np.all(np.isfinite(n)):
            cap(c - n * 0.006, c + n * 0.006, BLADE_R, racket_rgba, "racket", "cylinder")
            w = joints[J[f"{hand}_wri"]]
            cap(w, c - _unit(c - w) * BLADE_R, 0.014, (0.55, 0.4, 0.25), "handle")
    return out


def body_xml(joints: np.ndarray, hand: str = "r", skin=(0.8, 0.62, 0.5), shirt=(0.2, 0.3, 0.7), shorts=(0.1, 0.1, 0.12),
             racket=True, prefix: str = "h_", racket_rgba=(0.7, 0.05, 0.05)) -> str:
    """Static geoms (MJCF worldbody) for one frame of joints (body_segments)."""
    g = []
    for name, kind, a, b, r, c in body_segments(joints, hand, skin, shirt, shorts, racket, racket_rgba):
        rgba = f'rgba="{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 1"'
        if kind == "sphere":
            g.append(f'<geom name="{prefix}{name}" type="sphere" pos="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f}" size="{r:.3f}" {rgba}/>')
        else:
            g.append(f'<geom name="{prefix}{name}" type="{kind}" fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} '
                     f'{b[2]:.4f}" size="{r:.3f}" {rgba}/>')
    return "\n".join(g)


def _quat_z_to(d: np.ndarray) -> np.ndarray:
    """(w, x, y, z): the rotation taking +z to the unit vector d."""
    d = _unit(d)
    z = np.array([0.0, 0.0, 1.0])
    c = float(z @ d)
    if c < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    ax = np.cross(z, d)
    q = np.array([1.0 + c, ax[0], ax[1], ax[2]])
    return q / np.linalg.norm(q)


class HumanMocap:
    """An animated capsule person in one MuJoCo model: one mocap body per segment, built from a clip's first
    valid frame (segment lengths fixed then: the clips' bones are fixed-length), posed per frame with
    `set(model, data, joints)`. Use `xml()` inside <worldbody>."""

    def __init__(self, clip: "Clip", prefix: str = "hm_", **colours):
        self.clip, self.prefix, self.colours = clip, prefix, colours
        k = clip.contact if clip.contact is not None else 0
        self.segs = body_segments(clip.joints[k], clip.hand, **colours)
        self.names = [s[0] for s in self.segs]

    def xml(self) -> str:
        out = []
        for name, kind, a, b, r, c in self.segs:
            rgba = f'rgba="{c[0]:.2f} {c[1]:.2f} {c[2]:.2f} 1"'
            half = 0.5 * float(np.linalg.norm(b - a))
            if kind == "sphere":
                geom = f'<geom type="sphere" size="{r:.3f}" {rgba}/>'
            else:
                geom = f'<geom type="{kind}" size="{r:.3f} {max(half, 1e-3):.4f}" {rgba}/>'
            out.append(f'<body name="{self.prefix}{name}" mocap="true" pos="9 9 -9">{geom}</body>')
        return "\n".join(out)

    def set(self, m, d, joints: np.ndarray) -> None:
        segs = {s[0]: s for s in body_segments(joints, self.clip.hand, **self.colours)}
        for name in self.names:
            mid = m.body_mocapid[m.body(self.prefix + name).id]
            s = segs.get(name)
            if s is None:
                d.mocap_pos[mid] = [9, 9, -9]
                continue
            _, kind, a, b, _, _ = s
            d.mocap_pos[mid] = (a + b) / 2
            d.mocap_quat[mid] = [1, 0, 0, 0] if kind == "sphere" else _quat_z_to(b - a)

    def set_time(self, m, d, t_rel: float) -> np.ndarray:
        """Pose at t_rel s from the clip's contact; returns the joints used."""
        jt = self.clip.at(t_rel)
        self.set(m, d, jt)
        return jt


def person_points(joints: np.ndarray) -> Dict[str, np.ndarray]:
    """Points a person watch would track (hands, head, elbows) from one frame."""
    out = {}
    for n in ("l_wri", "r_wri", "nose", "l_elb", "r_elb", "l_sho", "r_sho"):
        p = joints[J[n]]
        if np.all(np.isfinite(p)):
            out[n] = p
    return out


# --- procedural strokes -------------------------------------------------------------------------
@dataclass
class Style:
    """One player's way of hitting."""
    height: float = 1.75
    hand: str = "r"
    stance: float = 0.42  # m between the feet
    backswing: float = 1.0  # backswing length factor
    trunk: float = 1.0  # trunk rotation factor
    tempo: float = 1.0  # forward-swing duration factor
    disguise: float = 0.0  # rad sd of the late wrist turn (direction change in the last DISGUISE_S)
    back_off: float = 0.40  # m the body stands behind the contact point (x)

    @staticmethod
    def sample(rng: np.random.Generator, disguise: float = 0.05) -> "Style":
        return Style(height=float(rng.uniform(1.58, 1.92)), hand="r" if rng.random() < 0.88 else "l",
                     stance=float(rng.uniform(0.35, 0.6)), backswing=float(rng.uniform(0.7, 1.3)),
                     trunk=float(rng.uniform(0.6, 1.4)), tempo=float(rng.uniform(0.8, 1.25)),
                     disguise=float(abs(rng.normal(disguise, disguise / 2))), back_off=float(rng.uniform(0.3, 0.55)))


def _rot_z(v: np.ndarray, a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def _quintic(x0, v0, x1, v1, T, s):
    """Quintic x(s) (vector) with x(0)=x0, x'(0)=v0, x(T)=x1, x'(T)=v1, zero accelerations at both ends."""
    from roplay.rally.lowcap import quintic_coef

    C = quintic_coef(np.asarray(x0, float), np.asarray(v0, float), np.zeros(3), np.asarray(x1, float), np.asarray(v1, float), np.zeros(3), T)
    s = min(max(s, 0.0), T)
    return C[0] + s * (C[1] + s * (C[2] + s * (C[3] + s * (C[4] + s * C[5]))))


def _smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _two_link(S, W, a, b, pole):
    """Elbow for shoulder S, wrist W, upper arm a, forearm b, bending toward `pole` (W pulled in if too far)."""
    d = W - S
    L = float(np.linalg.norm(d))
    if L > a + b - 1e-3:
        W = S + d / L * (a + b - 1e-3)
        d, L = W - S, a + b - 1e-3
    L = max(L, abs(a - b) + 1e-3)
    u = d / L
    x = (a * a - b * b + L * L) / (2 * L)
    r = math.sqrt(max(a * a - x * x, 0.0))
    pp = pole - S
    perp = _unit(pp - (pp @ u) * u)
    return S + u * x + perp * r, W


def racket_motion(vel: np.ndarray, spin: Optional[np.ndarray], rng: np.random.Generator) -> Tuple[np.ndarray, float, np.ndarray]:
    """(racket path direction at contact, racket speed, face normal) that this ball would come off.
    A kinematic model, not an inverse impact: the path rises with topspin (low-to-high brush), falls for a
    push (backspin), sweeps sideways with sidespin; the racket moves ~0.6x the ball's speed plus the brush."""
    v = np.asarray(vel, float)
    sp = float(np.linalg.norm(v))
    d = v / sp
    hz = _unit(np.array([d[0], d[1], 0.0]))
    side_ax = np.cross([0.0, 0.0, 1.0], hz)  # topspin axis for this direction
    w = np.zeros(3) if spin is None else np.asarray(spin, float)
    top = float(w @ side_ax)  # > 0 topspin
    sidesp = float(w[2])
    phi = math.radians(8.0) + math.radians(0.17) * top + rng.normal(0, math.radians(3))  # path elevation over the ball's
    sweep = -math.radians(0.08) * sidesp + rng.normal(0, math.radians(2))  # sidespin: an across-the-ball path
    path = _rot_z(hz, sweep) * math.cos(math.atan2(d[2], 1.0) + phi) + np.array([0, 0, 1.0]) * math.sin(math.atan2(d[2], 1.0) + phi)
    path = _unit(path)
    speed = 0.6 * sp + 0.008 * abs(top) + 0.004 * abs(sidesp) + rng.normal(0, 0.15)
    # the face: between the ball's direction and the path (closed for topspin, open for a push)
    n = _unit(d - 0.5 * (path - d))
    return path, max(speed, 1.0), n


def synth_stroke(contact: np.ndarray, vel: np.ndarray, spin: Optional[np.ndarray], style: Style, rng: np.random.Generator,
                 fps: float = 120.0, t_before: float = 0.8, t_after: float = 0.4, true_dir: bool = True) -> Clip:
    """A full-body stroke whose racket centre is at `contact` (the ball's launch point, table frame, x > 0
    the person's end) at t = 0, moving so the ball leaves with `vel`, `spin`. Returns a Clip (fps, contact
    frame, joints in the table frame, outcome = the shot; source "synthetic", trainable)."""
    s = style.height / 1.75
    side = 1.0 if style.hand == "r" else -1.0
    fwd = np.array([-1.0, 0.0, 0.0])  # the person faces the robot
    right = np.array([0.0, 1.0, 0.0])  # their right is the table's +y
    c0 = np.asarray(contact, float)
    # the late wrist turn: the body shows a direction off by `dis`; the last DISGUISE_S turns it true
    dis = float(rng.normal(0.0, style.disguise)) if style.disguise > 0 else 0.0
    path_t, speed, n_t = racket_motion(vel, spin, rng)
    path_v, n_v = _rot_z(path_t, dis), _rot_z(n_t, dis)
    # forehand or backhand: the contact on the racket-hand side of where the body would stand
    stance_y = c0[1] - side * float(rng.uniform(0.15, 0.45)) if rng.random() < 0.65 else c0[1] + side * float(rng.uniform(0.0, 0.2))
    fh = (c0[1] - stance_y) * side > 0.05
    pel0 = np.array([c0[0] + style.back_off * s + 0.1 * (not fh), stance_y, FLOOR_Z + 0.53 * style.height - 0.06])
    # timing
    T_f = float(np.clip((0.30 - 0.018 * speed) * style.tempo, 0.10, 0.28))  # forward swing
    T_b = float(np.clip(rng.uniform(0.22, 0.36) * style.tempo, 0.18, 0.45))  # backswing
    T_ft = float(rng.uniform(0.22, 0.32))
    L = float(np.clip((0.18 + 0.045 * speed) * style.backswing, 0.12, 0.6))  # backswing length
    trunk = math.radians(float(np.clip(10 + 6 * speed, 15, 55))) * style.trunk * (1 if fh else 0.6)
    yaw_dir = math.atan2(vel[1], -vel[0]) * 0.5  # facing the shot a little (yaw about z; + turns toward +y)

    def stroke(path, n, t):
        """(racket centre, face normal, trunk yaw, pelvis shift) at time t for a stroke along `path`."""
        hz = _unit(np.array([path[0], path[1], 0.0]))
        c_b = c0 - L * path + side * right * 0.05 * fh - right * side * 0.08 * (not fh) + np.array([0, 0, -0.02])
        c_r = pel0 + np.array([-0.35 * s, side * 0.12, 0.28 * s])  # ready: in front of the body, waist high
        c_f = c0 + 0.32 * path * min(speed / 4, 1.3) + np.array([0, 0, 0.12]) - right * side * 0.18 * fh
        t_b, t_r = -T_f, -T_f - T_b
        u = path * speed
        if t <= t_r:
            c = c_r
        elif t <= t_b:
            c = c_r + _smooth((t - t_r) / T_b) * (c_b - c_r)
        elif t <= 0:
            c = _quintic(c_b, np.zeros(3), c0, u, T_f, t - t_b)
        elif t <= T_ft:
            c = _quintic(c0, u, c_f, np.zeros(3), T_ft, t)
        else:
            c = c_f
        # face: from the backswing's (turned with the trunk) to contact's, then on
        k = _smooth((t - t_b) / T_f) if t > t_b else 0.0
        n_b = _rot_z(n, side * trunk * 0.8 * (1 if fh else -1))
        nn = _unit((1 - k) * n_b + k * n)
        # trunk yaw (about z): back with the backswing, through contact, past it on the follow-through
        if t <= t_r:
            yaw = 0.0
        elif t <= t_b:
            yaw = _smooth((t - t_r) / T_b) * side * trunk * (1 if fh else -1)
        elif t <= 0:
            yaw = side * trunk * (1 if fh else -1) * (1 - _smooth((t - t_b) / T_f)) + yaw_dir * _smooth((t - t_b) / T_f)
        else:
            yaw = yaw_dir - _smooth(t / T_ft) * side * trunk * 0.6 * (1 if fh else -1)
        shift = (-0.06 * _smooth((t - t_b) / (T_f + 0.1)) if t > t_b else 0.0) * s
        return c, nn, yaw, shift

    n_frames = int(round((t_before + t_after) * fps)) + 1
    k_c = int(round(t_before * fps))
    out = np.full((n_frames, len(JOINTS), 3), np.nan)
    a_up, a_lo = 0.186 * style.height, 0.146 * style.height + 0.02  # upper arm, forearm (+ wrist to the grip)
    sh_w, hip_w = 0.20 * style.height / 2, 0.11 * style.height / 2
    feet = [pel0 + right * style.stance / 2 + fwd * 0.05 * side, pel0 - right * style.stance / 2 - fwd * 0.05 * side]
    for f in range(n_frames):
        t = (f - k_c) / fps
        c_v, n_vv, yaw, shift = stroke(path_v, n_v, t)
        if true_dir and t > -DISGUISE_S:
            c_tt, n_tt, _, _ = stroke(path_t, n_t, t)
            a = _smooth((t + DISGUISE_S) / DISGUISE_S)
            c, n = (1 - a) * c_v + a * c_tt, _unit((1 - a) * n_vv + a * n_tt)
        else:
            c, n = c_v, n_vv
        pel = pel0 + fwd * shift + np.array([0, 0, -0.03 * s * math.sin(min(max((t + T_f + T_b) / (T_f + T_b), 0), 1) * math.pi)])
        yaw_p = 0.5 * yaw
        r_t, r_p = _rot_z(right, yaw), _rot_z(right, yaw_p)
        f_t = _rot_z(fwd, yaw)
        spine = _unit(np.array([0, 0, 1.0]) + 0.15 * f_t)  # leaning forward
        neck = pel + spine * 0.29 * style.height
        P = {}
        P["l_hip"], P["r_hip"] = pel - r_p * hip_w, pel + r_p * hip_w
        P["l_sho"], P["r_sho"] = neck - r_t * sh_w, neck + r_t * sh_w
        head = neck + np.array([0, 0, 0.12 * style.height]) + f_t * 0.04
        P["nose"] = head + fwd * 0.09 * s
        for sd, sg in (("l", -1), ("r", 1)):
            P[f"{sd}_eye"] = head + fwd * 0.07 * s + r_t * sg * 0.032 * s + np.array([0, 0, 0.03 * s])
            P[f"{sd}_ear"] = head + r_t * sg * 0.075 * s
        # legs: ankles fixed, knees bent forward
        for sd, ft in (("r", feet[0]), ("l", feet[1])):
            ank = ft.copy()
            ank[2] = FLOOR_Z + 0.07 * s
            knee, _ = _two_link(P[f"{sd}_hip"], ank, 0.245 * style.height, 0.246 * style.height, P[f"{sd}_hip"] + fwd * 1.0 - np.array([0, 0, 0.5]))
            P[f"{sd}_ank"], P[f"{sd}_knee"] = ank, knee
        # racket arm: the handle points away from the shoulder in the face's plane
        rh = style.hand
        S = P[f"{rh}_sho"]
        v = c - S
        h = _unit(v - (v @ n) * n)
        Wr = c - RACKET_C * s * h
        pole = S + np.array([0, 0, -1.0]) + r_t * side * 0.6 - f_t * 0.3
        elb, Wr = _two_link(S, Wr, a_up, a_lo, pole)
        P[f"{rh}_elb"], P[f"{rh}_wri"] = elb, Wr
        palm = n if fh else -n
        ip, mp, pp = hand_points(Wr, h, palm, side, s)
        P[f"{rh}_index"], P[f"{rh}_middle"], P[f"{rh}_pinky"] = ip, mp, pp
        # the free arm: bent, hand in front of the chest, swinging against the trunk
        oh = "l" if rh == "r" else "r"
        So = P[f"{oh}_sho"]
        Wo = So + f_t * 0.32 * s - r_t * side * 0.05 + np.array([0, 0, -0.18 * s])
        elb_o, Wo = _two_link(So, Wo, a_up, a_lo, So + np.array([0, 0, -1.0]) - r_t * side * 0.5)
        P[f"{oh}_elb"], P[f"{oh}_wri"] = elb_o, Wo
        ho = _unit(f_t + np.array([0, 0, -0.3]))
        ip, mp, pp = hand_points(Wo, ho, -r_t * side, -side, s)
        P[f"{oh}_index"], P[f"{oh}_middle"], P[f"{oh}_pinky"] = ip, mp, pp
        for name, p in P.items():
            out[f, J[name]] = p
    outcome = {"vel": np.asarray(vel, float).tolist(), "spin": (np.zeros(3) if spin is None else np.asarray(spin, float)).tolist(),
               "speed": float(np.linalg.norm(vel)), "contact": c0.tolist(), "forehand": bool(fh), "disguise_rad": dis}
    return Clip(out, fps, k_c, style.hand, outcome, source="synthetic (roplay.rally.human.synth_stroke)",
                licence="own (generated)", eval_only=False,
                meta={"style": style.__dict__, "T_forward": T_f, "T_back": T_b, "racket_speed": speed})
