"""Run 3 stage 3: the ball eye with a hitter in frame. Twin footage from the robot's head stereo (factory mount,
the assumed lens; ball_synth's twin scene, held-out real photos for floor / sky) around the person's stroke:
the ball incoming to their racket, met, and leaving, with

  standin -- the old 4-capsule person (static, somewhere at their end): what the eye was trained / evaluated on;
  hitter  -- the procedural hitter (roplay.rally.human.synth_stroke for that very shot: the racket meets the
             ball at its launch point), posed at each frame (moving between the frame pair: the net's motion cue);
  crowd   -- the hitter + 2-4 more people behind them (other strokes / poses, moving).

Same ball (3-D path, exposure, colour, light), table, arm, lights and camera noise in all three. Scored like
ball_eye_eval d2: found if a detection lies within max(4 px, radius) of the mid-exposure centre (balls with
>= 35% visible), false positives per frame, and those within 40 px of the hitter's racket / hands.

    MUJOCO_GL=egl PYTHONPATH=. python scripts/simv2_hitter_eye.py --n 300
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

def main():
    import cv2
    import mujoco
    from scipy.spatial.transform import Rotation

    from roplay.rally import ball_physics as bp
    from roplay.rally import ball_synth as bs
    from roplay.rally.ball_net import NetBallDetector
    from roplay.rally.human import J, Style, body_xml, racket_from_hand, synth_stroke
    from roplay.rally.stereo import pose
    from roplay.rally.stereo_sim import sim_rig
    from roplay.rally.swing_read import synth_shots

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--weights", default=None, help="ball net weights (default: ball_net.DEFAULT_WEIGHTS, v3)")
    ap.add_argument("--thresh", type=float, default=0.35)
    ap.add_argument("--out", default="out/ping_pong/simv2/hitter_eye.json")
    ap.add_argument("--frames", default="out/ping_pong/simv2/hitter_eye_frames", help="a few example frames (PNG)")
    ap.add_argument("--save", type=int, default=6)
    ap.add_argument("--pitch-up", type=float, default=0.0,
                    help="rad: the head pitched up (0.18 = the swing reader's stereo_up; 0: ball_eye's T_head_table, the hitter mostly out of frame)")
    a = ap.parse_args()

    W, H, DT = bs.W, bs.H, bs.DT
    rig = sim_rig()
    T0 = np.load("out/ball_eye/T_head_table.npy")
    photos = [cv2.resize(bs.load_real(p).rgb, (W, H)) for p in bs.real_paths("test")]
    net = NetBallDetector(a.weights, thresh=a.thresh)
    prm = bp.BallParams()
    Path(a.frames).mkdir(parents=True, exist_ok=True)
    variants = ("standin", "hitter", "crowd")
    rows = {v: [] for v in variants}
    fps = {v: 0 for v in variants}
    fps_hit = {v: 0 for v in variants}
    t_start = time.time()

    def render(xml, cam_name="cam"):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        with mujoco.Renderer(m, H, W) as r:
            r.update_scene(d, camera=cam_name)
            rgb = r.render().copy()
            r.enable_depth_rendering()
            r.update_scene(d, camera=cam_name)
            dep = r.render().copy().astype(np.float32)
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            r.update_scene(d, camera=cam_name)
            seg = r.render()[:, :, 0].copy()
        rep = (seg == -1) | (seg == m.geom("floor").id)
        dep[seg == -1] = np.inf
        return rgb, dep, rep

    for i in range(a.n):
        rng = np.random.default_rng(a.seed * 1_000_003 + i)
        style = Style.sample(rng)
        start, vel, spin, kind = synth_shots(1, rng, prm)[0]
        spin = np.zeros(3) if spin is None else np.asarray(spin, float)
        clip = synth_stroke(start, vel, spin, style, rng)
        t_rel = float(rng.uniform(-0.25, 0.40))
        # the ball: incoming to the racket before contact (a gentle return from the robot: +x, slightly down),
        # the shot after; positions at sub-frame times (table frame)
        v_in = np.array([rng.uniform(3.5, 5.5), rng.uniform(-0.4, 0.4), rng.uniform(-1.0, 0.3)])
        ts, ps, *_ = bp.fly(np.asarray(start, float), np.asarray(vel, float), spin, 0.6, prm, dt=0.001, max_bounces=2)

        def ball_at(t):
            if t < 0:
                return np.asarray(start, float) + v_in * t + np.array([0, 0, -4.9 * t * t])
            return np.array([np.interp(t, ts, ps[:, k]) for k in range(3)])

        # camera: the head jittered as ball_synth.render_twin does, left or right
        dR = Rotation.from_rotvec(rng.normal(0, 0.05, 3)).as_matrix()
        T = T0 @ pose(dR, np.zeros(3))
        T[:3, 3] += rng.normal(0, 0.04, 3)
        cam = "left" if rng.random() < 0.5 else "right"
        c = rig.left if cam == "left" else rig.right
        if a.pitch_up:  # about the camera's own x axis (OpenCV: +rotation turns z toward -y, up)
            cu, su = np.cos(a.pitch_up), np.sin(a.pitch_up)
            Rx = np.array([[1, 0, 0, 0], [0, cu, -su, 0], [0, su, cu, 0], [0, 0, 0, 1.0]])
            T = T @ c.T_head @ Rx @ np.linalg.inv(c.T_head)
        Tc = T @ c.T_head  # camera (OpenCV axes) -> table
        fx = c.fx * W / c.size[0]
        K = (fx, fx, (W - 1) / 2, (H - 1) / 2)

        def to_cam(P):
            return (np.atleast_2d(P) - Tc[:3, 3]) @ Tc[:3, :3]

        def proj(P):
            q = to_cam(P)
            return np.column_stack([K[0] * q[:, 0] / q[:, 2] + K[2], K[1] * q[:, 1] / q[:, 2] + K[3]]), q[:, 2]

        scene_seed = int(rng.integers(1 << 30))
        photo = photos[int(rng.integers(len(photos)))]
        exp_s = float(np.exp(rng.uniform(np.log(0.5), np.log(16.0)))) / 1000.0
        white = rng.random() < 0.35
        alb = (bs.WHITE if white else bs.ORANGE) * rng.uniform(0.85, 1.1, 3)
        ld = rng.normal(0, 1, 3)
        ld[1] = -abs(ld[1])
        ld[2] = abs(ld[2]) + 0.2
        ld /= np.linalg.norm(ld)
        amb_k, dif, spc = float(rng.uniform(0.25, 0.6)), float(rng.uniform(0.3, 0.8)), float(rng.uniform(0.0, 0.35))
        fx_seed = int(rng.integers(1 << 30))
        skin = tuple(np.array([.87, .67, .55]) * rng.uniform(0.6, 1.1))
        shirt = tuple(rng.uniform(0, 1, 3))
        # the crowd: 2-4 people behind the hitter, each a stroke of their own at some phase
        crowd = []
        for k in range(int(rng.integers(2, 5))):
            st = Style.sample(rng)
            off = np.array([rng.uniform(1.4, 3.2), rng.uniform(-2.2, 2.2), 0.0])
            s2, v2, w2, _ = synth_shots(1, rng, prm)[0]
            cl = synth_stroke(np.asarray(s2) + off, v2, w2, st, rng)
            crowd.append((cl, float(rng.uniform(-0.6, 0.3)), tuple(rng.uniform(0, 1, 3)), tuple(np.array([.87, .67, .55]) * rng.uniform(0.6, 1.1))))

        frames = {}
        for v in variants:
            imgs = []
            lab = None
            for which, tt in ((0, t_rel - DT), (1, t_rel)):
                pxml, exml = None, ""
                if v != "standin":
                    pxml = body_xml(clip.at(tt), clip.hand, skin=skin, shirt=shirt, prefix="h_")
                if v == "crowd":
                    exml = "\n".join(body_xml(cl.at(t0 + tt), cl.hand, skin=sk, shirt=sh, prefix=f"c{k}_")
                                     for k, (cl, t0, sh, sk) in enumerate(crowd))
                xml = bs.twin_xml(np.random.default_rng(scene_seed), T, rig, cam, (W, H), person_xml=pxml, extra_xml=exml)
                rgb, dep, rep = render(xml)
                img = rgb.astype(np.float32) / 255.0
                img[rep] = photo[rep].astype(np.float32) / 255.0
                nsub = 1
                sp = float(np.linalg.norm(ball_at(tt + 0.0005) - ball_at(tt - 0.0005)) / 0.001)
                z = float(to_cam(ball_at(tt))[0, 2])
                if sp * exp_s > 0:
                    nsub = int(np.clip(np.ceil(K[0] * sp * exp_s / max(z, 0.2) / 0.75), 1, 40))
                sub = tt + (np.arange(nsub) + 0.5) / nsub * exp_s - exp_s / 2
                P = to_cam(np.array([ball_at(s) for s in sub]))
                lum = float(img.mean())
                amb = float(np.clip(amb_k * (0.6 + lum), 0.1, 0.9))
                visf, c_uv, rpx = bs.draw_ball(img, dep, K, P, alb, ld, amb, dif, spc)
                frng = np.random.default_rng(fx_seed + which)
                fxc = bs.sample_camfx(np.random.default_rng(fx_seed))
                imgs.append(bs.camera(img, fxc, frng))
                if which == 1:
                    lab = (float(c_uv[0]), float(c_uv[1]), float(rpx), float(np.clip(visf, 0, 1)), z, sp)
            prev, cur = imgs
            dets = net.detect([cur], [prev])[0]
            u, vv, r, vis, z, sp = lab
            inside = 0 <= u < W and 0 <= vv < H
            tol = max(4.0, r)
            hit = [k for k, d in enumerate(dets) if np.hypot(d[0] - u, d[1] - vv) <= tol]
            found = bool(hit) and inside
            others = [d for k, d in enumerate(dets) if k not in hit[:1]]
            # false positives on the hitter's racket / hands (where a ball-coloured, fast blob is)
            jt = clip.at(t_rel)
            rc, _ = racket_from_hand(jt, clip.hand)
            hot = np.vstack([rc[None], jt[[J["l_wri"], J["r_wri"]]]])
            huv, hz = proj(hot)
            near_h = sum(1 for d in others if np.min(np.hypot(huv[:, 0] - d[0], huv[:, 1] - d[1])) < 40)
            fps[v] += len(others)
            fps_hit[v] += near_h
            if inside and vis >= 0.35:
                rows[v].append({"t_rel": t_rel, "found": found, "vis": vis, "r_px": r, "z": z, "speed": sp, "white": white,
                                "err_px": float(np.hypot(dets[hit[0]][0] - u, dets[hit[0]][1] - vv)) if hit else None,
                                "ball_racket_px": float(np.hypot(*(huv[0] - [u, vv])))})
            frames[v] = (cur, dets, (u, vv, r))
        if i < a.save:
            tiles = []
            for v in variants:
                im = cv2.cvtColor(frames[v][0], cv2.COLOR_RGB2BGR)
                u, vv, r = frames[v][2]
                cv2.circle(im, (int(u), int(vv)), int(max(6, 3 * r)), (0, 255, 0), 1)
                for d in frames[v][1]:
                    cv2.circle(im, (int(d[0]), int(d[1])), int(max(5, 2 * d[2])), (0, 0, 255), 1)
                cv2.putText(im, f"{v}  t={t_rel:+.2f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                tiles.append(im)
            cv2.imwrite(str(Path(a.frames) / f"sample_{i:02d}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if (i + 1) % 25 == 0:
            print(i + 1, {v: round(np.mean([r["found"] for r in rows[v]]), 3) if rows[v] else None for v in variants},
                  round(time.time() - t_start), "s", flush=True)

    def summ(rs, nfp, nfph):
        out = {"balls": len(rs), "recall": float(np.mean([r["found"] for r in rs])) if rs else None,
               "fp_per_frame": nfp / a.n, "fp_on_hitter_per_frame": nfph / a.n}
        for name, lo, hi in (("before contact", -1, 0), ("0-100 ms after", 0, 0.1), ("100-400 ms after", 0.1, 1)):
            s = [r for r in rs if lo <= r["t_rel"] < hi]
            out[name] = {"n": len(s), "recall": float(np.mean([r["found"] for r in s])) if s else None}
        s = [r for r in rs if r["ball_racket_px"] < 30]
        out["ball within 30 px of the racket"] = {"n": len(s), "recall": float(np.mean([r["found"] for r in s])) if s else None}
        e = [r["err_px"] for r in rs if r["err_px"] is not None]
        out["err_px_med"] = float(np.median(e)) if e else None
        return out

    res = {"n_frames": a.n, "pitch_up": a.pitch_up, "weights": str(a.weights or "default (ballnet_v3)"), "thresh": a.thresh,
           "variants": {v: summ(rows[v], fps[v], fps_hit[v]) for v in variants}, "wall_s": round(time.time() - t_start, 1)}
    print(json.dumps(res["variants"], indent=1))
    Path(a.out).write_text(json.dumps({**res, "rows": rows}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
