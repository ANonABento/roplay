"""Synthetic ball footage for the robot-side ball eye (stage 1 of the 12-05 overnight; detector:
roplay.rally.ball_net, eval: scripts/ball_eye_eval.py).

Frames are made at the detector's scale: the head stereo's 1920x1536 JPEG decoded at 1/2 (960x768),
fx ~550 px there (the assumed lens, `stereo_sim.SIM_K`: the real one is read on robot day). Two kinds
of background:

* **twin** -- the ping-pong scene rendered by MuJoCo from the G2's factory stereo mount at the rally
  stand (head pose jittered), with a random table colour + white lines, the twin paddle, a capsule
  stand-in for the robot's right arm reaching to it, a person stand-in, random lights; the floor and
  sky are replaced by crops of real head-camera photos. MuJoCo's depth gives occlusion (paddle / arm /
  net / person in front of the ball).
* **real** -- the G2's own head-colour frames (data/robot/**/head_color.jpg, data/pingpong/snap_1205)
  rescaled x1.8 (fx 305 -> 550, i.e. the same pixels per metre as the stereo at 1/2), with their
  registered head depth for occlusion (the robot's real arms / grippers / objects hide the ball).

The ball is drawn analytically (exact pinhole projection, shaded sphere, orange or white) at sub-frame
positions over the exposure (motion blur: 5-9 m/s at 0.5-16 ms is a 0.3-14 cm streak), composited with
the depth test, then the camera: gain / white balance, optics blur, read + shot noise, JPEG. Each sample
is a frame pair (t-1, t), 1/30 s apart; the label is the ball centre at mid-exposure of frame t (what a
blob centroid sees), its radius and visible fraction.

What it is not: the real lens / exposure / rolling shutter, real ball texture (logo), real light
spill, a real ping-pong room. The eval holds out snap_1205 and 3 more real frames.
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BALL_R = 0.020
DT = 1.0 / 30.0
W, H = 960, 768  # detector scale (stereo 1920x1536 at 1/2)
K_HALF = (550.0, 550.0, 479.5, 383.5)  # SIM_K at 1/2 (pixel centres on integers)
HEAD_K = (305.4989929199219, 305.4434814453125, 319.5977783203125, 200.595703125)  # head colour (GDK, 12-05)
REAL_SCALE = 1.8  # head colour 640x400 -> 1152x720: fx 550
TEST_REAL = ("data/pingpong/snap_1205/head_color.jpg", "data/robot/eyes/looks_1205/20261205_165715/head_color.jpg",
             "data/robot/props_1128/can_05_head_color.jpg", "data/robot/snap_1130_d50/head_color.jpg")
ORANGE = np.array([1.0, 0.42, 0.06])  # linear-ish albedo (ITTF orange; jittered)
WHITE = np.array([0.90, 0.90, 0.86])


# --- backgrounds ------------------------------------------------------------------------------
@dataclass
class Background:
    rgb: np.ndarray  # (h, w, 3) uint8
    depth: Optional[np.ndarray]  # (h, w) float32 m, inf = unknown / far
    K: Tuple[float, float, float, float]
    name: str
    replace: Optional[np.ndarray] = None  # (h, w) bool: pixels to fill with a real photo (twin sky / floor)


def real_paths(split: str = "train") -> List[str]:
    fs = sorted(glob.glob(str(ROOT / "data/robot/**/*head_color.jpg"), recursive=True))
    fs.append(str(ROOT / "data/pingpong/snap_1205/head_color.jpg"))
    test = {str(ROOT / t) for t in TEST_REAL}
    return [f for f in fs if (f in test) == (split == "test")]


def wrist_paths() -> List[str]:
    return sorted(glob.glob(str(ROOT / "data/robot/**/*wrist*color*.jpg"), recursive=True))


def load_real(path: str, scale: float = REAL_SCALE) -> Background:
    import cv2

    bgr = cv2.imread(path)
    h, w = bgr.shape[:2]
    W2, H2 = int(round(w * scale)), int(round(h * scale))
    rgb = cv2.resize(bgr, (W2, H2), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy()
    dp = path.replace("color.jpg", "depth.npy")
    depth = None
    if Path(dp).exists():
        d = np.load(dp).astype(np.float32) / 1000.0
        d[(d <= 0.05) | (d > 60)] = np.inf
        depth = cv2.resize(d, (W2, H2), interpolation=cv2.INTER_NEAREST)
    if "wrist" in path:  # a different lens: ~fx 485 at 1280 -> just scale the same way
        K = (485.0 * scale, 485.0 * scale, (w * scale - 1) / 2, (h * scale - 1) / 2)
    else:
        fx, fy, cx, cy = HEAD_K
        K = (fx * scale, fy * scale, (cx + 0.5) * scale - 0.5, (cy + 0.5) * scale - 0.5)
    return Background(rgb, depth, K, Path(path).parent.name + "/" + Path(path).name)


# --- the twin bank (MuJoCo renders) -----------------------------------------------------------
def twin_xml(rng: np.random.Generator, T_head_table: np.ndarray, rig, cam: str, size=(W, H),
             person_xml: Optional[str] = None, extra_xml: str = "") -> str:
    """The ping-pong scene with lines, an arm stand-in, a person, random lights; one camera.
    person_xml: worldbody geoms that replace the 4-capsule person (run 3: an articulated hitter from
    roplay.rally.human.body_xml); extra_xml: more worldbody geoms (people in the background). The rng
    draws are the same either way (the same seed: the same table, arm, lights)."""
    import mujoco
    from roplay.sim.ping_pong_scene import _mjcf

    from roplay.rally.stereo_sim import _R_MJ

    c = rig.left if cam == "left" else rig.right
    T = T_head_table @ c.T_head
    Rm = T[:3, :3] @ _R_MJ
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rm.flatten())
    w, h = size
    fx = c.fx * w / c.size[0]
    fovy = np.degrees(2 * np.arctan(h / 2 / fx))
    xml = _mjcf()
    # table colour: blue / green / dark grey / black, lines white
    tc = [(.05, .2, .45), (.04, .3, .18), (.12, .12, .14), (.03, .03, .05), (.1, .25, .5)][rng.integers(5)]
    tc = np.clip(np.array(tc) * rng.uniform(0.7, 1.4), 0, 1)
    xml = xml.replace('rgba=".05 .2 .45 1"', f'rgba="{tc[0]:.3f} {tc[1]:.3f} {tc[2]:.3f} 1"')
    lines = []
    lw = 0.01
    for x0, y0, sx, sy in ((0, 0.7525, 1.37, lw), (0, -0.7525, 1.37, lw), (1.36, 0, lw, 0.7625), (-1.36, 0, lw, 0.7625),
                           (0, 0, 1.37, 0.0015)):
        lines.append(f'<geom type="box" size="{sx} {sy} 0.0004" pos="{x0} {y0} 0.0004" rgba=".95 .95 .95 1"/>')
    # the robot's right arm (capsule chain: shoulder -> elbow -> wrist -> paddle), the paddle mocap
    shoulder = T_head_table[:3, 3] + np.array([0.05, -0.20, -0.35]) + rng.normal(0, 0.03, 3)
    pad = np.array([rng.uniform(-1.6, -1.15), rng.uniform(-0.5, 0.6), rng.uniform(0.05, 0.45)])
    elbow = shoulder + (pad - shoulder) * 0.5 + np.array([0, -0.15, -0.15]) + rng.normal(0, 0.05, 3)
    wrist = pad + np.array([-0.12, 0, 0]) + rng.normal(0, 0.03, 3)
    acol = [(.92, .92, .9), (.15, .15, .15), (.6, .6, .62)]
    arm = []
    for (a, b), r, col in zip(((shoulder, elbow), (elbow, wrist)), (0.055, 0.045), (acol[rng.integers(3)], acol[rng.integers(3)])):
        arm.append(f'<geom type="capsule" fromto="{a[0]} {a[1]} {a[2]} {b[0]} {b[1]} {b[2]}" size="{r}" rgba="{col[0]} {col[1]} {col[2]} 1"/>')
    arm.append(f'<geom type="sphere" pos="{elbow[0]} {elbow[1]} {elbow[2]}" size="0.06" rgba=".1 .1 .1 1"/>')
    qp = rng.normal(0, 1, 4)
    qp /= np.linalg.norm(qp)
    xml = xml.replace('<body name="paddle" mocap="true" pos="-1.6 0 0.3">',
                      f'<body name="paddle" mocap="true" pos="{pad[0]} {pad[1]} {pad[2]}" quat="{qp[0]} {qp[1]} {qp[2]} {qp[3]}">')
    pcol = [(.7, .05, .05), (.05, .05, .05)][rng.integers(2)]
    xml = xml.replace('rgba=".7 .05 .05 1"', f'rgba="{pcol[0]} {pcol[1]} {pcol[2]} 1"')
    skin = np.array([.87, .67, .55]) * rng.uniform(0.6, 1.1)
    shirt = rng.uniform(0, 1, 3)
    px, py = rng.uniform(1.8, 3.2), rng.uniform(-0.8, 0.8)
    hand = np.array([px - rng.uniform(0.2, 0.6), py + rng.uniform(-0.4, 0.4), rng.uniform(0.0, 0.6)])
    person = f"""<body name="person" pos="{px} {py} 0">
      <geom type="capsule" fromto="0 0 -0.76 0 0 0.25" size="0.12" rgba=".2 .2 .25 1"/>
      <geom type="capsule" fromto="0 0 0.25 0 0 0.7" size="0.18" rgba="{shirt[0]:.2f} {shirt[1]:.2f} {shirt[2]:.2f} 1"/>
      <geom type="sphere" pos="0 0 0.92" size="0.11" rgba="{skin[0]:.2f} {skin[1]:.2f} {skin[2]:.2f} 1"/>
      <geom type="capsule" fromto="0 -0.2 0.6 {hand[0] - px} {hand[1] - py} {hand[2]}" size="0.04" rgba="{skin[0]:.2f} {skin[1]:.2f} {skin[2]:.2f} 1"/>
    </body>"""
    if person_xml is not None:
        person = person_xml
    if extra_xml:
        person = person + "\n" + extra_xml
    ld = rng.normal(0, 1, 3)
    ld[2] = -abs(ld[2]) - 1.0
    ld /= np.linalg.norm(ld)
    light = (f'<light directional="true" pos="0 0 3" dir="{ld[0]} {ld[1]} {ld[2]}" '
             f'diffuse="{rng.uniform(.2, .7):.2f} {rng.uniform(.2, .7):.2f} {rng.uniform(.2, .7):.2f}"/>')
    camx = f'<camera name="cam" pos="{T[0, 3]} {T[1, 3]} {T[2, 3]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" fovy="{fovy}"/>'
    xml = xml.replace("  </worldbody>", "    " + "\n    ".join(lines + arm + [person, light, camx]) + "\n  </worldbody>")
    amb = rng.uniform(0.25, 0.55)
    dif = rng.uniform(0.3, 0.7)
    xml = xml.replace("<worldbody>", f'<visual><global offwidth="{w}" offheight="{h}"/>'
                                     f'<headlight ambient="{amb} {amb} {amb}" diffuse="{dif} {dif} {dif}"/></visual>\n  <worldbody>', 1)
    xml = xml.replace('<body name="ball" pos="0 0 1">', '<body name="ball" pos="0 0 -5">')  # drawn analytically
    return xml


def render_twin(rng: np.random.Generator, T_head_table: np.ndarray, rig, size=(W, H)) -> Background:
    """One twin view: rgb, depth (m), and the sky / floor mask to fill with a real photo."""
    import mujoco

    T = T_head_table.copy()
    # jitter the head: pitch / yaw +-0.08 rad, position +-4 cm (the real stand and head pitch differ)
    from roplay.rally.stereo import pose
    from scipy.spatial.transform import Rotation

    dR = Rotation.from_rotvec(rng.normal(0, 0.05, 3)).as_matrix()
    T = T @ pose(dR, np.zeros(3))
    T[:3, 3] += rng.normal(0, 0.04, 3)
    cam = "left" if rng.random() < 0.5 else "right"
    m = mujoco.MjModel.from_xml_string(twin_xml(rng, T, rig, cam, size))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w, h = size
    with mujoco.Renderer(m, h, w) as r:
        r.update_scene(d, camera="cam")
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera="cam")
        depth = r.render().copy().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="cam")
        seg = r.render()[:, :, 0].copy()
    floor = m.geom("floor").id
    replace = (seg == -1) | (seg == floor)
    depth[seg == -1] = np.inf
    c = rig.left if cam == "left" else rig.right
    fx = c.fx * w / c.size[0]
    return Background(rgb, depth, (fx, fx, (w - 1) / 2, (h - 1) / 2), f"twin_{cam}", replace)


# --- the ball ---------------------------------------------------------------------------------
def draw_ball(img: np.ndarray, depth: Optional[np.ndarray], K, P: np.ndarray, albedo: np.ndarray,
              light_dir: np.ndarray, amb: float, dif: float, spec: float) -> Tuple[float, np.ndarray, float]:
    """Composite a ball at sub-frame centres P (n, 3, camera frame, z forward) into img (float32 0..1,
    in place) with the depth test. Returns (visible fraction, mean centre uv, radius px at the mean)."""
    fx, fy, cx, cy = K
    h, w = img.shape[:2]
    n = len(P)
    uv = np.column_stack([fx * P[:, 0] / P[:, 2] + cx, fy * P[:, 1] / P[:, 2] + cy])
    rp = fx * BALL_R / P[:, 2]
    c_uv = uv.mean(0)
    r_mean = float(rp.mean())
    if np.any(P[:, 2] < 0.15):
        return 0.0, c_uv, r_mean
    u0 = int(np.floor((uv[:, 0] - rp).min())) - 2
    u1 = int(np.ceil((uv[:, 0] + rp).max())) + 3
    v0 = int(np.floor((uv[:, 1] - rp).min())) - 2
    v1 = int(np.ceil((uv[:, 1] + rp).max())) + 3
    full_area = float(np.pi * (rp ** 2).mean())
    U0, U1, V0, V1 = max(0, u0), min(w, u1), max(0, v0), min(h, v1)
    if U1 <= U0 or V1 <= V0:
        return 0.0, c_uv, r_mean
    vv, uu = np.mgrid[V0:V1, U0:U1].astype(np.float32)
    acc_c = np.zeros((V1 - V0, U1 - U0, 3), np.float32)
    acc_a = np.zeros((V1 - V0, U1 - U0), np.float32)
    vis = 0.0
    zb = depth[V0:V1, U0:U1] if depth is not None else None
    for k in range(n):
        dx, dy = (uu - uv[k, 0]) / rp[k], (vv - uv[k, 1]) / rp[k]
        dist = np.sqrt(dx * dx + dy * dy)
        a = np.clip((1.0 - dist) * rp[k] + 0.5, 0.0, 1.0)  # anti-aliased edge
        if zb is not None:
            a = a * (zb > P[k, 2] - BALL_R * 0.5)
        vis += float(a.sum())
        nz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.0, 1.0))
        ndl = np.clip(dx * light_dir[0] + dy * light_dir[1] + nz * light_dir[2], 0.0, 1.0)
        hl = light_dir + np.array([0.0, 0.0, 1.0])
        hl /= np.linalg.norm(hl)
        ndh = np.clip(dx * hl[0] + dy * hl[1] + nz * hl[2], 0.0, 1.0)
        shade = (amb + dif * ndl)[..., None] * albedo + (spec * ndh ** 24)[..., None]
        acc_c += a[..., None] * shade
        acc_a += a
    patch = img[V0:V1, U0:U1]
    img[V0:V1, U0:U1] = patch * (1.0 - acc_a[..., None] / n) + acc_c / n
    return vis / n / max(full_area, 1e-6), c_uv, r_mean


def draw_distractor(img: np.ndarray, rng: np.random.Generator, uv: np.ndarray, scale: float) -> None:
    """A non-ball blob: orange / skin / red / white ellipse, stripe or rectangle, shaded."""
    import cv2

    cols = [ORANGE * rng.uniform(0.6, 1.0), np.array([.87, .62, .5]) * rng.uniform(0.5, 1.1), np.array([.75, .1, .08]),
            WHITE * rng.uniform(0.7, 1.05), np.array([.95, .6, .2]), np.array([.9, .75, .35])]
    col = cols[rng.integers(len(cols))]
    kind = rng.integers(3)
    a = max(2, int(scale * rng.uniform(1.0, 6.0)))
    b = max(1, int(a * rng.uniform(0.15, 0.6)))
    c = (int(uv[0]), int(uv[1]))
    m = np.zeros(img.shape[:2], np.uint8)
    if kind == 0:
        cv2.ellipse(m, c, (a, b), float(rng.uniform(0, 180)), 0, 360, 255, -1, cv2.LINE_AA)
    elif kind == 1:
        ang = rng.uniform(0, np.pi)
        d = np.array([np.cos(ang), np.sin(ang)]) * a * 2
        cv2.line(m, tuple((np.array(c) - d).astype(int)), tuple((np.array(c) + d).astype(int)), 255, max(1, b // 2), cv2.LINE_AA)
    else:
        cv2.rectangle(m, (c[0] - a, c[1] - b), (c[0] + a, c[1] + b), 255, -1)
    al = (m.astype(np.float32) / 255.0)[..., None] * rng.uniform(0.6, 1.0)
    img[:] = img * (1 - al) + al * col * rng.uniform(0.5, 1.1)


# --- the camera -------------------------------------------------------------------------------
@dataclass
class CamFx:
    gain: float
    wb: np.ndarray
    blur: float
    read: float
    shot: float
    jpeg_q: int
    shift: Tuple[int, int]


def sample_camfx(rng) -> CamFx:
    return CamFx(gain=float(rng.uniform(0.6, 1.4)), wb=rng.uniform(0.9, 1.1, 3), blur=float(rng.uniform(0, 0.9)),
                 read=float(rng.uniform(0.004, 0.02)), shot=float(rng.uniform(0.0, 0.03)), jpeg_q=int(rng.integers(55, 96)),
                 shift=(0, 0))


def camera(img: np.ndarray, fx: CamFx, rng) -> np.ndarray:
    """float 0..1 -> uint8 through gain, white balance, optics blur, noise, JPEG."""
    import cv2

    x = np.clip(img * fx.gain * fx.wb, 0, 1)
    if fx.blur > 0.25:
        x = cv2.GaussianBlur(x, (0, 0), fx.blur)
    x = x + rng.normal(0, 1, x.shape).astype(np.float32) * (fx.read + fx.shot * np.sqrt(x))
    u8 = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", u8[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, fx.jpeg_q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


# --- samples ----------------------------------------------------------------------------------
@dataclass
class BallLabel:
    u: float  # frame-t pixel (detector scale), mid-exposure centre
    v: float
    r: float  # radius px
    vis: float  # visible fraction (0..1)
    z: float  # range along the optical axis, m
    speed: float  # m/s
    streak: float  # px travelled during the exposure
    white: bool
    p_cam: np.ndarray  # mid-exposure centre, camera frame (m)


def sample_ball(rng, K, size, z_range=(0.6, 5.5), speed_mix=True, static_p: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """(p_cam, v_cam) for a ball centred somewhere in a frame of `size` (with 15% outside margin)."""
    fx, fy, cx, cy = K
    w, h = size
    u, v = rng.uniform(-0.05 * w, 1.05 * w), rng.uniform(-0.05 * h, 1.05 * h)
    z = float(np.exp(rng.uniform(np.log(z_range[0]), np.log(z_range[1]))))
    p = np.array([(u - cx) / fx * z, (v - cy) / fy * z, z])
    r = rng.random()
    fast = 0.85 - static_p
    if not speed_mix or r < fast:  # static_p 0.15: 70% fast, 15% slow, 15% still (the v1 / v2 mix)
        s = rng.uniform(3.0, 10.0)
    elif r < fast + 0.15:
        s = rng.uniform(0.3, 3.0)
    else:
        s = 0.0  # held still / on a stand (robot-day eye noise step), or at a flight's apex seen end-on
    d = rng.normal(0, 1, 3)
    d /= np.linalg.norm(d)
    return p, d * s


def make_pair(bg: Background, rng: np.random.Generator, photos: Sequence[Background] = (), n_balls: Optional[int] = None,
              crop: Optional[Tuple[int, int]] = None, white_p: float = 0.35, exposure_ms: Optional[float] = None,
              distractors: Optional[int] = None, ball: Optional[Tuple[np.ndarray, np.ndarray]] = None,
              g_cam: Optional[np.ndarray] = None, center_ball: bool = True, far_p: float = 0.0,
              static_p: float = 0.15, bg_prev: Optional[Background] = None, crop_at: Optional[Tuple[float, float]] = None):
    """A frame pair (prev, cur) uint8 RGB and the labels of `cur`. crop=(w, h): a random window (a ball
    inside it when there is one); ball=(p_cam, v_cam): this ball instead of a random one. bg_prev: the scene
    1/30 s before (run 3: a moving hitter), else `bg` for both; crop_at=(u, v): the crop window holds this pixel."""
    import cv2

    rgb, depth, K = bg.rgb, bg.depth, bg.K
    h0, w0 = rgb.shape[:2]
    if crop is not None:
        cw, ch = crop
        x0, y0 = int(rng.integers(0, w0 - cw + 1)), int(rng.integers(0, h0 - ch + 1))
        if crop_at is not None:  # a window holding (u, v), at a random place in it
            x0 = int(np.clip(crop_at[0] - rng.uniform(0.1, 0.9) * cw, 0, w0 - cw))
            y0 = int(np.clip(crop_at[1] - rng.uniform(0.1, 0.9) * ch, 0, h0 - ch))
    else:
        cw, ch, x0, y0 = w0, h0, 0, 0
    img = rgb[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
    dep = depth[y0:y0 + ch, x0:x0 + cw] if depth is not None else None
    img_p, dep_p = None, dep
    if bg_prev is not None:
        img_p = bg_prev.rgb[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
        dep_p = bg_prev.depth[y0:y0 + ch, x0:x0 + cw] if bg_prev.depth is not None else None
    if bg.replace is not None and len(photos):
        ph = photos[rng.integers(len(photos))].rgb
        pr = cv2.resize(ph, (w0, h0))[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
        msk = bg.replace[y0:y0 + ch, x0:x0 + cw]
        img[msk] = pr[msk]
        if img_p is not None and bg_prev.replace is not None:
            mp = bg_prev.replace[y0:y0 + ch, x0:x0 + cw]
            img_p[mp] = pr[mp]
    Kc = (K[0], K[1], K[2] - x0, K[3] - y0)
    # scene light: the ball's light follows the frame's brightness (auto exposure), with spread
    lum = float(img.mean())
    if n_balls is None:
        n_balls = int(rng.choice([0, 1, 2], p=[0.2, 0.7, 0.1]))
    if ball is not None:
        n_balls = 1
    if distractors is None:
        distractors = int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))
    exp_s = (exposure_ms if exposure_ms is not None else float(np.exp(rng.uniform(np.log(0.5), np.log(16.0))))) / 1000.0
    g_cam = np.array([0.0, 9.81, 0.0]) if g_cam is None else g_cam
    prev, cur = (img.copy() if img_p is None else img_p), img.copy()
    # distractors: static (both frames) or moving
    for _ in range(distractors):
        uv = np.array([rng.uniform(0, cw), rng.uniform(0, ch)])
        sc = rng.uniform(2, 14)
        st = rng.integers(1 << 30)
        draw_distractor(cur, np.random.default_rng(st), uv, sc)
        mv = rng.normal(0, 8, 2) if rng.random() < 0.4 else np.zeros(2)
        draw_distractor(prev, np.random.default_rng(st), uv - mv, sc)
    labels: List[BallLabel] = []
    for i in range(n_balls):
        if ball is not None:
            p, v = ball
        else:
            far = rng.random() < far_p  # the person's end of the table: 2-5.5 m, a few px across
            p, v = sample_ball(rng, Kc, (cw, ch), z_range=(2.0, 5.5) if far else (0.6, 5.5), static_p=static_p)
            if i == 0 and center_ball and crop is not None:  # keep the crop's ball inside the crop
                u, vv = rng.uniform(0.05 * cw, 0.95 * cw), rng.uniform(0.05 * ch, 0.95 * ch)
                p = np.array([(u - Kc[2]) / Kc[0], (vv - Kc[3]) / Kc[1], 1.0]) * p[2]
            # mostly in front of what the pixel sees (a ball behind the table top is no sample);
            # 15% anywhere: hidden / half-hidden balls (behind the arm, the paddle, the net)
            pu, pv = int(Kc[0] * p[0] / p[2] + Kc[2]), int(Kc[1] * p[1] / p[2] + Kc[3])
            if dep is not None and 0 <= pu < cw and 0 <= pv < ch and rng.random() < 0.85:
                zmax = min(5.5, float(dep[pv, pu]) - 0.03)
                if zmax < p[2]:
                    zmin = min(0.5, zmax * 0.8)
                    if zmax > 0.3:
                        p = p / p[2] * float(np.exp(rng.uniform(np.log(zmin), np.log(zmax))))
        white = rng.random() < white_p
        alb = (WHITE if white else ORANGE) * rng.uniform(0.85, 1.1, 3)
        ld = rng.normal(0, 1, 3)
        ld[1] = -abs(ld[1])  # lit from above (image y is down) ...
        ld[2] = abs(ld[2]) + 0.2  # ... and mostly from the camera's side (z toward the viewer here)
        ld /= np.linalg.norm(ld)
        amb = float(np.clip(rng.uniform(0.25, 0.6) * (0.6 + lum), 0.1, 0.9))
        dif = float(rng.uniform(0.3, 0.8))
        spc = float(rng.uniform(0.0, 0.35))
        nsub = 1
        streak_m = float(np.linalg.norm(v)) * exp_s
        if streak_m > 0:
            nsub = int(np.clip(np.ceil(Kc[0] * streak_m / p[2] / 0.75), 1, 40))
        lab = None
        for which, frame in ((1, cur), (0, prev)):
            t_mid = 0.0 if which == 1 else -DT
            ts = t_mid + (np.arange(nsub) + 0.5) / nsub * exp_s - exp_s / 2
            P = p[None] + v[None] * ts[:, None] + 0.5 * g_cam[None] * ts[:, None] ** 2
            visf, c_uv, rpx = draw_ball(frame, dep if which == 1 else dep_p, Kc, P, alb, ld, amb, dif, spc)
            if which == 1:
                streak = float(np.linalg.norm(Kc[0] * (P[-1, :2] / P[-1, 2] - P[0, :2] / P[0, 2]))) if nsub > 1 else 0.0
                lab = BallLabel(float(c_uv[0]), float(c_uv[1]), rpx, float(np.clip(visf, 0, 1)), float(p[2]),
                                float(np.linalg.norm(v)), streak, bool(white), p.copy())
        labels.append(lab)
    fxp = sample_camfx(rng)
    fxc = CamFx(**{**fxp.__dict__})
    fxc.gain *= rng.uniform(0.97, 1.03)
    out_prev, out_cur = camera(prev, fxp, rng), camera(cur, fxc, rng)
    if rng.random() < 0.2:  # head shake / vibration: +-1 px between frames
        s = rng.integers(-1, 2, 2)
        out_prev = np.roll(out_prev, tuple(int(x) for x in s), axis=(0, 1))
    return out_prev, out_cur, labels
