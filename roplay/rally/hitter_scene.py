"""Twin render pairs with a moving hitter (run 3 stage 3) for the ball eye's training bank
(scripts/ball_eye_train.py hbank): the ping-pong scene of roplay.rally.ball_synth from the head stereo
(jittered, optionally pitched up), the procedural hitter (roplay.rally.human.synth_stroke) posed at t - 1/30 s
and t around their stroke, and in some pairs 2-4 more people moving behind them. Everything procedural / ours:
no third-party data (usable for a shipped detector).

    prev, cur, info = hitter_pair(rng, T_head_table, rig, size, pitch_up=0.1, crowd=True)
    # prev / cur: ball_synth.Background; info["racket_cam"]: the racket centre at t (camera frame, m)
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def _render(xml: str, size: Tuple[int, int]):
    import mujoco

    w, h = size
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, h, w) as r:
        r.update_scene(d, camera="cam")
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera="cam")
        dep = r.render().copy().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="cam")
        seg = r.render()[:, :, 0].copy()
    rep = (seg == -1) | (seg == m.geom("floor").id)
    dep[seg == -1] = np.inf
    return rgb, dep, rep


def hitter_pair(rng: np.random.Generator, T_head_table: np.ndarray, rig, size: Tuple[int, int], pitch_up: float = 0.0,
                crowd: bool = False, t_range: Tuple[float, float] = (-0.4, 0.4)):
    from scipy.spatial.transform import Rotation

    from roplay.rally import ball_physics as bp
    from roplay.rally import ball_synth as bs
    from roplay.rally.human import J, Style, body_xml, racket_from_hand, synth_stroke
    from roplay.rally.stereo import pose
    from roplay.rally.swing_read import synth_shots

    W, H = size
    prm = bp.BallParams()
    style = Style.sample(rng)
    start, vel, spin, _ = synth_shots(1, rng, prm)[0]
    clip = synth_stroke(start, vel, np.zeros(3) if spin is None else spin, style, rng)
    t = float(rng.uniform(*t_range))
    dR = Rotation.from_rotvec(rng.normal(0, 0.05, 3)).as_matrix()
    T = T_head_table @ pose(dR, np.zeros(3))
    T[:3, 3] += rng.normal(0, 0.04, 3)
    cam = "left" if rng.random() < 0.5 else "right"
    c = rig.left if cam == "left" else rig.right
    if pitch_up:
        cu, su = np.cos(pitch_up), np.sin(pitch_up)
        Rx = np.array([[1, 0, 0, 0], [0, cu, -su, 0], [0, su, cu, 0], [0, 0, 0, 1.0]])
        T = T @ c.T_head @ Rx @ np.linalg.inv(c.T_head)
    Tc = T @ c.T_head
    fx = c.fx * W / c.size[0]
    K = (fx, fx, (W - 1) / 2, (H - 1) / 2)
    skin = tuple(np.array([.87, .67, .55]) * rng.uniform(0.6, 1.1))
    shirt = tuple(rng.uniform(0, 1, 3))
    rk = tuple(((0.7, 0.05, 0.05), (0.05, 0.05, 0.05))[int(rng.random() < 0.4)])  # the red or the black side
    people = []
    if crowd:
        for k in range(int(rng.integers(2, 5))):
            st = Style.sample(rng)
            off = np.array([rng.uniform(1.4, 3.2), rng.uniform(-2.2, 2.2), 0.0])
            s2, v2, w2, _ = synth_shots(1, rng, prm)[0]
            people.append((synth_stroke(np.asarray(s2) + off, v2, w2, st, rng), float(rng.uniform(-0.6, 0.3)),
                           tuple(rng.uniform(0, 1, 3)), tuple(np.array([.87, .67, .55]) * rng.uniform(0.6, 1.1))))
    seed = int(rng.integers(1 << 30))
    out = []
    for tt in (t - bs.DT, t):
        px = body_xml(clip.at(tt), clip.hand, skin=skin, shirt=shirt, prefix="h_", racket_rgba=rk)
        ex = "\n".join(body_xml(cl.at(t0 + tt), cl.hand, skin=sk, shirt=sh, prefix=f"c{k}_")
                       for k, (cl, t0, sh, sk) in enumerate(people))
        xml = bs.twin_xml(np.random.default_rng(seed), T, rig, cam, size, person_xml=px, extra_xml=ex)
        rgb, dep, rep = _render(xml, size)
        out.append(bs.Background(rgb, dep, K, f"hitter_{cam}", rep))
    jt = clip.at(t)
    rc, _ = racket_from_hand(jt, clip.hand)
    to_cam = lambda P: (np.atleast_2d(P) - Tc[:3, 3]) @ Tc[:3, :3]
    info: Dict = {"t_rel": t, "racket_cam": to_cam(rc)[0], "hands_cam": to_cam(jt[[J["l_wri"], J["r_wri"]]]),
                  "crowd": crowd, "pitch_up": pitch_up}
    return out[0], out[1], info
