"""Evaluate the robot-side ball eye: the colour blobs (roplay.rally.stereo.find_blobs, today's tracker)
vs the learned net (roplay.rally.ball_net), on held-out synthetic footage, then in 3-D through the real
StereoTracker, and the time per frame.

    PYTHONPATH=. .venv/bin/python scripts/ball_eye_eval.py d2 --n 600            # 2-D, detector scale
    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/ball_eye_eval.py d3 --n 240   # stereo 3-D
    PYTHONPATH=. .venv/bin/python scripts/ball_eye_eval.py latency
    PYTHONPATH=. .venv/bin/python scripts/ball_eye_eval.py replay <recording dir> [--truth marks.json]

d2: full frames at the detector's scale (960x720 real / 960x768 twin), backgrounds never seen in
training (snap_1205 + 3 real head frames; 60 held-out twin renders with held-out photos). A ball
counts as found if a detection lies within max(4 px, its radius) of its mid-exposure centre.
d3: the twin scene rendered at full resolution (1920x1536) from both factory stereo mounts, the ball
composited on both with the same 3-D motion, JPEG q85 like the robot's stream, decoded at 1/2 by the
tracker itself (its pairing / gating / covariance unchanged), error vs the true mid-exposure centre.
replay: a robot recording (GdkStereoSource, robot day): detection rate in flight, track residual of a
ballistic fit, bounce heights, and (with --truth) static-ball errors at taped marks -- no labels needed
for the first three (the protocol: docs/research/ping_pong_ball_eye.md).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

OUT = Path("out/ball_eye")
DETS3 = ("colour", "colour+ncc", "net", "net+ncc", "net+ncc+far", "robust", "robust+still")
# 12-06 (roplay.rally.ball_eye.RobustBallDetector, all with refine; see make_det): "robust" = full-res far crops
# where no pair passed the tracker's gates (the default); "robust+still" = + colour blobs after that.
# Files: eval_*_1206.json (first version: far crop every whole-frame search, colour fallback), 1206b (far as
# a fallback), seq 1206c/d (staged; in-flight fallbacks off), seq 1206e + d3 1206c (each fallback alone)
RANGE_BINS = [(0.0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 9.0)]
SPEED_BINS = [(0.0, 1.0), (1.0, 5.0), (5.0, 7.0), (7.0, 11.0)]


def _bin(x, bins):
    for lo, hi in bins:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}"
    return "?"


def make_det(name, net):
    """The detector behind a variant name (None: the colour blobs)."""
    if name.startswith("colour"):
        return None
    if "far" in name or name.startswith("robust"):
        from roplay.rally.ball_eye import RobustBallDetector

        variants = {  # name: (far, colour)
            "net+ncc+far": ("always", None),  # the far crop on every whole-frame search
            "robust": ("fallback", None),  # the default (far crops where the 1/2-res pass paired nothing)
            "robust+still": ("fallback", "fallback"),  # + colour blobs where still nothing paired
            "robust+always": ("fallback", "always"),  # + colour blobs every time
            "robust-colour": ("fallback", None),  # (12-06 ablation names: the far fallback alone ...)
            "robust-far": (False, "fallback"),  # (... the colour fallback alone)
        }
        far, colour = variants[name]
        return RobustBallDetector(net, far=far, colour=colour)
    return net


def colour_dets(img):
    from roplay.rally.stereo import find_blobs

    return [(b.u, b.v, b.r_px, 1.0) for b in find_blobs(img, 1)]


def match(labels, dets, vis_min=0.5):
    """-> per label (found, px error) for visible labels, and the number of unmatched detections."""
    used = set()
    res = []
    for lb in labels:
        if lb.vis < vis_min or not (0 <= lb.u < 1e4 and 0 <= lb.v < 1e4):
            continue
        tol = max(4.0, lb.r)
        best, bd = None, 1e9
        for i, d in enumerate(dets):
            e = np.hypot(d[0] - lb.u, d[1] - lb.v)
            if e < tol and e < bd and i not in used:
                best, bd = i, e
        if best is not None:
            used.add(best)
        res.append((lb, best is not None, bd if best is not None else np.nan))
    # a detection near a hidden / partly visible ball is neither right nor wrong
    near_hidden = 0
    for i, d in enumerate(dets):
        if i in used:
            continue
        if any(np.hypot(d[0] - lb.u, d[1] - lb.v) < max(6.0, 2 * lb.r) for lb in labels):
            near_hidden += 1
    return res, len(dets) - len(used) - near_hidden


def summarise(rows, fps, frames):
    """rows: (label, found, err) -> tables by range / speed / colour / exposure."""
    out = {"frames": frames, "fp_per_frame": fps / max(frames, 1)}
    groups = {"all": lambda r: "all", "range_m": lambda r: _bin(r[0].z, RANGE_BINS),
              "speed_ms": lambda r: _bin(r[0].speed, SPEED_BINS), "colour": lambda r: "white" if r[0].white else "orange",
              "streak_px": lambda r: _bin(r[0].streak, [(0, 2), (2, 10), (10, 30), (30, 1e4)]),
              "visible": lambda r: _bin(r[0].vis, [(0.5, 0.8), (0.8, 1.01)])}
    for g, key in groups.items():
        d = defaultdict(list)
        for r in rows:
            d[key(r)].append(r)
        out[g] = {k: {"n": len(v), "recall": float(np.mean([x[1] for x in v])),
                      "px_med": float(np.nanmedian([x[2] for x in v])) if any(x[1] for x in v) else None}
                  for k, v in sorted(d.items())}
    return out


def cmd_d2(a):
    from roplay.rally import ball_synth as bs
    from roplay.rally.ball_net import NetBallDetector

    net = NetBallDetector(a.weights, thresh=a.thresh)
    reals = [bs.load_real(p) for p in bs.real_paths("test")]
    bank = OUT / "bank_test"
    rgbs, deps, reps, Ks = (np.load(bank / f, mmap_mode="r") for f in ("rgb.npy", "depth.npy", "replace.npy", "K.npy"))
    rng = np.random.default_rng(a.seed)
    res = {}
    for src in ("real", "twin"):
        rows = {"colour": [], "net": []}
        fps = {"colour": 0, "net": 0}
        for i in range(a.n):
            if src == "real":
                bg = reals[i % len(reals)]
                bg = bs.Background(bg.rgb[:, 96:96 + 960], None if bg.depth is None else bg.depth[:, 96:96 + 960],
                                   (bg.K[0], bg.K[1], bg.K[2] - 96, bg.K[3]), bg.name)
            else:
                j = i % len(Ks)
                bg = bs.Background(np.asarray(rgbs[j]), np.asarray(deps[j], np.float32), tuple(Ks[j]), "twin", np.asarray(reps[j]))
            prev, cur, labels = bs.make_pair(bg, rng, photos=reals, n_balls=int(rng.choice([0, 1, 2], p=[.15, .75, .1])),
                                             center_ball=False)
            # orange-only colour detector: score it on orange balls (white ones are counted for the net only)
            dets = {"colour": colour_dets(cur), "net": net.detect([cur], [prev])[0]}
            for k, d in dets.items():
                labs = labels if k == "net" else [lb for lb in labels if not lb.white]
                r, fp = match(labs, d)
                rows[k] += r
                fps[k] += fp
        res[src] = {k: summarise(rows[k], fps[k], a.n) for k in rows}
        print(src, json.dumps({k: (v["all"], round(v["fp_per_frame"], 3)) for k, v in res[src].items()}))
    OUT.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


# --- 3-D ----------------------------------------------------------------------------------------
def stereo_scene(seed, T, rig, photo):
    """Both stereo views of one random twin scene at full resolution: [(rgb, depth, K)] left, right."""
    import mujoco

    from roplay.rally import ball_synth as bs

    out = []
    for cam in ("left", "right"):
        rng = np.random.default_rng(seed)
        size = tuple(rig.left.size)
        m = mujoco.MjModel.from_xml_string(bs.twin_xml(rng, T, rig, cam, size))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        w, h = size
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
        rgb[rep] = photo[rep]
        c = rig.left if cam == "left" else rig.right
        out.append((rgb, dep, (c.fx, c.fy, c.cx, c.cy)))
    return out


def cmd_d3(a):
    import cv2

    from roplay.rally import ball_synth as bs
    from roplay.rally.ball_net import NetBallDetector
    from roplay.rally.stereo import StereoTracker
    from roplay.rally.stereo_sim import sim_rig

    T = np.load(OUT / "T_head_table.npy")
    rig = sim_rig()
    net = NetBallDetector(a.weights, thresh=a.thresh)
    photos = [cv2.resize(bs.load_real(p).rgb, tuple(rig.left.size)) for p in bs.real_paths("test")]
    rng = np.random.default_rng(a.seed)
    T_cams = [T @ rig.left.T_head, T @ rig.right.T_head]
    rows = []
    per_scene = 12
    t0 = time.time()
    for s in range(a.n // per_scene):
        views = stereo_scene(1000 + s, T, rig, photos[s % len(photos)])
        for k in range(per_scene):
            # a ball over the table (table frame), flying mostly toward the robot (or back)
            p = np.array([rng.uniform(-1.45, 1.4), rng.uniform(-0.75, 0.75), rng.uniform(0.03, 0.55)])
            sp = rng.uniform(4.0, 9.0) if rng.random() < 0.8 else rng.uniform(0.0, 3.0)
            d = np.array([-1.0 if rng.random() < 0.75 else 1.0, rng.normal(0, 0.15), rng.normal(0, 0.15)])
            v = d / np.linalg.norm(d) * sp
            white = rng.random() < 0.5
            exp_ms = [1.0, 4.0, 8.0, 12.0][k % 4]
            seed = int(rng.integers(1 << 30))
            imgs = []
            for ci, (rgb, dep, K) in enumerate(views):
                Tc = np.linalg.inv(T_cams[ci])
                pc, vc = Tc[:3, :3] @ p + Tc[:3, 3], Tc[:3, :3] @ v
                gc = Tc[:3, :3] @ np.array([0, 0, -9.81])
                r2 = np.random.default_rng(seed)  # same light / exposure on both cameras
                bg = bs.Background(rgb, dep, K, "twin3d")
                prev, cur, labels = bs.make_pair(bg, r2, n_balls=1, distractors=0, ball=(pc, vc), g_cam=gc,
                                                 exposure_ms=exp_ms, white_p=1.0 if white else 0.0)
                q = 85
                imgs.append([cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes() for im in (prev, cur)])
                if ci == 0:
                    lab = labels[0]
            # mid-exposure truth (table frame)
            for name in DETS3:
                if name.startswith("colour") and white:
                    continue
                tr = StereoTracker(rig, T, detector=make_det(name, net), refine=name.endswith("+ncc") or "+ncc+" in name or name.startswith("robust"))
                tr.submit(-1 / 30, imgs[0][0], imgs[1][0])  # the frame before (the net's motion cue)
                tr.last = None  # no track: whole-frame search, as for a new ball
                t1 = time.perf_counter()
                r = tr.locate(0.0, imgs[0][1], imgs[1][1])
                ms = (time.perf_counter() - t1) * 1e3
                rng_m = float(np.linalg.norm(lab.p_cam))
                err = float(np.linalg.norm(r[0] - p)) if r is not None else np.nan
                rows.append(dict(det=name, white=white, exp_ms=exp_ms, speed=sp, range=rng_m, vis=lab.vis, err=err,
                                 found=r is not None, ms=ms))
        print(s, f"{time.time() - t0:.0f}s", flush=True)
    res = {}
    for name in DETS3:
        R = [r for r in rows if r["det"] == name and r["vis"] >= 0.5]
        tab = {}
        for key, f in (("all", lambda r: "all"), ("range_m", lambda r: _bin(r["range"], RANGE_BINS)),
                       ("exposure_ms", lambda r: str(r["exp_ms"])), ("colour", lambda r: "white" if r["white"] else "orange"),
                       ("speed", lambda r: _bin(r["speed"], SPEED_BINS))):
            d = defaultdict(list)
            for r in R:
                d[f(r)].append(r)
            tab[key] = {}
            for k, v in sorted(d.items()):
                e = np.array([x["err"] for x in v])
                ok = e[np.isfinite(e)]
                tab[key][k] = dict(n=len(v), fix=float(np.mean(np.isfinite(e))), good=float(np.mean(e < 0.10)) if len(e) else 0,
                                   wrong=float(np.mean(np.nan_to_num(e, nan=0) >= 0.10)),
                                   err_med_mm=float(np.median(ok) * 1e3) if len(ok) else None,
                                   err_p90_mm=float(np.percentile(ok[ok < 0.1], 90) * 1e3) if (ok < 0.1).sum() else None)
        tab["ms_med"] = float(np.median([r["ms"] for r in R])) if R else None
        res[name] = tab
        print(name, json.dumps(tab["all"]), json.dumps(tab["range_m"]))
    Path(a.out).write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    print("wrote", a.out)


SEQ_DETS = ("colour", "colour+ncc", "net+ncc", "net+ncc full", "net+ncc+far", "robust")


def cmd_seq(a):
    """Whole flights (DeepMind human hits, flown with the published physics) rendered at 30 Hz on both
    stereo views, through trackers that keep their track (the net then looks at a 256 px window around
    the prediction): per frame found / wrong / error vs range, and time per pair."""
    import cv2

    from roplay.rally import ball_physics as bp
    from roplay.rally import ball_synth as bs
    from roplay.rally.ball_net import NetBallDetector
    from roplay.rally.shot_data import load_dm_shots
    from roplay.rally.stereo import StereoTracker
    from roplay.rally.stereo_sim import sim_rig

    T = np.load(OUT / "T_head_table.npy")
    rig = sim_rig()
    net = NetBallDetector(a.weights, thresh=a.thresh)
    photos = [cv2.resize(bs.load_real(p).rgb, tuple(rig.left.size)) for p in bs.real_paths("test")]
    shots = load_dm_shots(bs.ROOT / "data/pingpong/rallies.json", limit=a.n, seed=a.seed)
    rng = np.random.default_rng(a.seed)
    T_cams = [T @ rig.left.T_head, T @ rig.right.T_head]
    Tinv = [np.linalg.inv(x) for x in T_cams]
    rows = []
    prm = bp.BallParams()
    t0 = time.time()
    for fi, sh in enumerate(shots):
        views = stereo_scene(5000 + fi, T, rig, photos[fi % len(photos)])
        ts, ps, vs, _, _ = bp.fly(sh.start, sh.vel, sh.spin, 1.4, prm, dt=0.002, max_bounces=2)
        white = rng.random() < 0.5
        exp_ms = float(rng.choice([2.0, 6.0, 10.0]))
        alb = (bs.WHITE if white else bs.ORANGE) * rng.uniform(0.9, 1.05, 3)
        ld = np.array([0.0, -0.6, 0.8])
        trs = {n: StereoTracker(rig, T, detector=make_det(n, net), refine="ncc" in n or n.startswith("robust"),
                                net_win=0 if n.endswith("full") else 256) for n in SEQ_DETS if not (white and n.startswith("colour"))}
        fx = [bs.sample_camfx(rng), bs.sample_camfx(rng)]
        for k, tk in enumerate(np.arange(rng.uniform(0, 1 / 30), ts[-1], 1 / 30)):
            i = int(np.searchsorted(ts, tk))
            i = min(i, len(ts) - 1)
            p, v = ps[i], vs[i]
            if p[0] < -2.3:
                break
            jpgs, vis = [], []
            for ci, (rgb, dep, K) in enumerate(views):
                img = rgb.astype(np.float32) / 255.0
                pc, vc = Tinv[ci][:3, :3] @ p + Tinv[ci][:3, 3], Tinv[ci][:3, :3] @ v
                nsub = int(np.clip(np.ceil(K[0] * np.linalg.norm(vc) * exp_ms / 1000 / max(pc[2], 0.2) / 0.75), 1, 40))
                tt = ((np.arange(nsub) + 0.5) / nsub - 0.5) * exp_ms / 1000
                vf, _, _ = bs.draw_ball(img, dep, K, pc[None] + vc[None] * tt[:, None], alb, ld, 0.45, 0.55, 0.15)
                vis.append(vf)
                jpgs.append(cv2.imencode(".jpg", bs.camera(img, fx[ci], rng)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
            rng_m = float(np.linalg.norm(p - T_cams[0][:3, 3]))
            for n, tr in trs.items():
                obs = tr.submit(float(tk), jpgs[0], jpgs[1])
                err = float(np.linalg.norm(obs.pos_table_m - p)) if obs is not None else np.nan
                rows.append(dict(det=n, flight=fi, k=k, white=white, exp_ms=exp_ms, range=rng_m, vis=min(vis), err=err,
                                 ms=tr.proc_ms[-1]))
        if fi % 5 == 0:
            print(fi, f"{time.time() - t0:.0f}s", flush=True)
    res = {}
    for n in SEQ_DETS:
        R = [r for r in rows if r["det"] == n]
        V = [r for r in R if r["vis"] >= 0.5]
        Hd = [r for r in R if r["vis"] < 0.1]
        tab = {"frames_visible": len(V), "frames_hidden_or_out": len(Hd)}
        for key, f in (("all", lambda r: "all"), ("range_m", lambda r: _bin(r["range"], RANGE_BINS)),
                       ("exposure_ms", lambda r: str(r["exp_ms"])), ("colour", lambda r: "white" if r["white"] else "orange")):
            d = defaultdict(list)
            for r in V:
                d[f(r)].append(r)
            tab[key] = {}
            for kk, vv in sorted(d.items()):
                e = np.array([x["err"] for x in vv])
                ok = e[np.isfinite(e) & (e < 0.1)]
                tab[key][kk] = dict(n=len(vv), found=float(np.mean(np.nan_to_num(e, nan=1) < 0.1)),
                                    wrong=float(np.mean(np.nan_to_num(e, nan=0) >= 0.1)),
                                    err_med_mm=float(np.median(ok) * 1e3) if len(ok) else None,
                                    err_p90_mm=float(np.percentile(ok, 90) * 1e3) if len(ok) else None)
        tab["false_fix_when_hidden"] = float(np.mean([np.isfinite(r["err"]) for r in Hd])) if Hd else None
        ms = [r["ms"] for r in R]
        tab["ms_med"], tab["ms_p90"] = float(np.median(ms)), float(np.percentile(ms, 90))
        res[n] = tab
        print(n, json.dumps(tab["all"]), "ms", round(tab["ms_med"], 1), round(tab["ms_p90"], 1))
    Path(a.out).write_text(json.dumps({"summary": res, "rows": rows}, indent=1))
    print("wrote", a.out)


def cmd_latency(a):
    """Per stereo pair on this machine: JPEG decode at 1/2 (both), the net (batch of 2, fp16), colour."""
    import cv2
    import torch

    from roplay.rally.ball_net import NetBallDetector
    from roplay.rally.stereo import find_blobs

    net = NetBallDetector(a.weights)
    from roplay.rally import ball_synth as bs

    img = cv2.resize(cv2.imread(str(bs.ROOT / bs.TEST_REAL[0])), (1920, 1536))  # snap_1205's head frame, upscaled
    jb = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
    tm = defaultdict(list)
    for i in range(a.reps + 20):
        t0 = time.perf_counter()
        L = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)[:, :, ::-1]
        R = cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)[:, :, ::-1]
        t1 = time.perf_counter()
        net.detect([L, R], [L, R])
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        find_blobs(L, 2), find_blobs(R, 2)
        t3 = time.perf_counter()
        net.find_roi(L, R, L, R, 2, (300, 200), (280, 200), 256)
        torch.cuda.synchronize()
        tm["net_roi256_pair"].append((time.perf_counter() - t3) * 1e3) if i >= 20 else None
        t4 = time.perf_counter()  # the far crop / far window's full-resolution decode (both views)
        cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR), cv2.imdecode(np.frombuffer(jb, np.uint8), cv2.IMREAD_COLOR)
        tm["decode_pair_full"].append((time.perf_counter() - t4) * 1e3) if i >= 20 else None
        if i >= 20:
            tm["decode_pair"].append((t1 - t0) * 1e3)
            tm["net_pair"].append((t2 - t1) * 1e3)
            tm["colour_pair"].append((t3 - t2) * 1e3)
    # the net alone, inputs already on the GPU (what TensorRT-style deployment would see)
    for nm, (hh, ww) in (("net_forward_only", (768, 960)), ("net_forward_only_roi256", (256, 256))):
        c = torch.rand(2, 3, hh, ww, device="cuda").half()
        with torch.inference_mode():
            for _ in range(20):
                net.net(c, c)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(a.reps):
                net.net(c, c)
            torch.cuda.synchronize()
            tm[nm] = [(time.perf_counter() - t0) / a.reps * 1e3]
    out = {k: dict(med=float(np.median(v)), p90=float(np.percentile(v, 90))) for k, v in tm.items()}
    from roplay.rally.ball_net import build

    n = build(net.net.s1[0][0].out_channels // 16)
    out["params"] = int(sum(p.numel() for p in n.parameters()))
    out["gmac_per_pair"] = _macs(n) * 2 / 1e9
    out["gpu"] = torch.cuda.get_device_name(0)
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))


def _macs(net, h=768, w=960):
    import torch

    tot = [0]

    def hook(m, i, o):
        if isinstance(m, torch.nn.Conv2d):
            tot[0] += o.numel() * m.in_channels // m.groups * m.kernel_size[0] * m.kernel_size[1]

    hs = [m.register_forward_hook(hook) for m in net.modules()]
    with torch.no_grad():
        net.eval()(torch.zeros(1, 3, h, w), torch.zeros(1, 3, h, w))
    for x in hs:
        x.remove()
    return tot[0]


def cmd_replay(a):
    """A robot recording through both detectors: what can be checked without hand labels."""
    from roplay.rally.ball_net import NetBallDetector
    from roplay.rally.stereo import StereoRig, StereoTracker
    from roplay.rally.stereo_robot import recorded_pairs

    from roplay.rally.geometry import TableFrame
    from roplay.rally.robot_rig import head_pose_table

    run = Path(a.dir)  # a play_rally_robot.py sensors run: table.json, joints.json, stereo/ (as `analyse`)
    cal = json.loads((Path(a.calib) if a.calib else sorted(run.parent.glob("*_check/stereo_calib.json"))[-1]).read_text())
    rig = StereoRig.from_robot(cal["intrinsics"], cal["extrinsics"])
    tb = json.loads((run / "table.json").read_text())
    T = head_pose_table(json.loads((run / "joints.json").read_text()), TableFrame(np.array(tb["R"]), np.array(tb["t"])))
    d = run / "stereo"
    res = {}
    net = NetBallDetector(a.weights)
    for name in ("colour", "net", "robust"):  # robust: roplay.rally.ball_eye (far crops + colour where nothing paired)
        tr = StereoTracker(rig, T, detector=make_det(name, net), refine=name == "robust")
        obs = [(s, tr.submit(s, lb, rb)) for s, lb, rb in recorded_pairs(str(d))]
        P = np.array([o.pos_table_m for _, o in obs if o is not None])
        ts = np.array([s for s, o in obs if o is not None])
        # flights: runs of fixes <= 0.1 s apart; per flight a drag-free parabola fit -> residual (mm)
        flights, cur = [], [0]
        for i in range(1, len(ts)):
            if ts[i] - ts[i - 1] <= 0.1:
                cur.append(i)
            else:
                flights.append(cur)
                cur = [i]
        flights.append(cur)
        resid, bounce_z = [], []
        for f in flights:
            if len(f) < 6:
                continue
            t, p = ts[f] - ts[f[0]], P[f]
            zmin = int(np.argmin(p[:, 2]))
            if 2 <= zmin <= len(f) - 3:
                bounce_z.append(float(p[zmin, 2]))
            seg = slice(0, zmin + 1) if zmin >= 5 else slice(zmin, len(f))
            if len(t[seg]) >= 5:
                A = np.column_stack([np.ones(len(t[seg])), t[seg], t[seg] ** 2])
                c, *_ = np.linalg.lstsq(A, p[seg], rcond=None)
                resid.append(float(np.sqrt(np.mean((A @ c - p[seg]) ** 2)) * 1e3))
        res[name] = dict(pairs=tr.frames, fixes=tr.found, flights=sum(len(f) >= 6 for f in flights),
                         fit_rms_mm_med=float(np.median(resid)) if resid else None,
                         bounce_z_mm_med=float(np.median(bounce_z) * 1e3) if bounce_z else None,
                         ms_med=float(np.median(tr.proc_ms)) if tr.proc_ms else None)
        if a.truth:  # static balls at taped marks: {"marks": [{"t0": s, "t1": s, "p": [x, y, z]}, ...]}
            marks = json.loads(Path(a.truth).read_text())["marks"]
            errs = []
            for mk in marks:
                sel = (ts >= mk["t0"]) & (ts <= mk["t1"])
                if sel.any():
                    q = P[sel]
                    errs.append(dict(p=mk["p"], n=int(sel.sum()), bias_mm=float(np.linalg.norm(q.mean(0) - mk["p"]) * 1e3),
                                     std_mm=(q.std(0) * 1e3).tolist()))
            res[name]["marks"] = errs
        print(name, json.dumps(res[name]))
    Path(a.out or run / "ball_eye_replay.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("d2", "d3", "seq", "latency", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--weights", default=None)
        p.add_argument("--thresh", type=float, default=0.35)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--n", type=int, default={"d2": 600, "seq": 40}.get(name, 240))
        p.add_argument("--reps", type=int, default=200)
        p.add_argument("--out", default=None if name == "replay" else str(OUT / f"eval_{name}.json"))
        p.add_argument("--dets", nargs="+", default=None, help="d3 / seq: only these variants")
        if name == "replay":
            p.add_argument("dir", help="a sensors run dir (play_rally_robot.py sensors / zone)")
            p.add_argument("--calib", default=None, help="stereo_calib.json (play_rally_robot.py check)")
            p.add_argument("--truth", default=None)
    a = ap.parse_args()
    if a.dets:
        global DETS3, SEQ_DETS
        DETS3 = SEQ_DETS = tuple(a.dets)
    {"d2": cmd_d2, "d3": cmd_d3, "seq": cmd_seq, "latency": cmd_latency, "replay": cmd_replay}[a.cmd](a)


if __name__ == "__main__":
    main()
