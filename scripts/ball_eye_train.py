"""Train the learned ball eye (roplay.rally.ball_net) on synthetic footage (roplay.rally.ball_synth).

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/ball_eye_train.py bank --n 400 --split train
    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python scripts/ball_eye_train.py bank --n 60 --split test --seed 999
    PYTHONPATH=. .venv/bin/python scripts/ball_eye_train.py train --steps 14000 --workers 10 --out models/ball_eye/ballnet_v1.pt
    PYTHONPATH=. .venv/bin/python scripts/ball_eye_train.py export      # ONNX (2 x 768 x 960) for TensorRT on the Thor

The twin bank: MuJoCo renders of the ping-pong scene from the G2's head-stereo mounts (rally stand, head
jittered; random table colour / lines / paddle / arm stand-in / person / lights), saved as memmaps under
out/ball_eye/bank_<split>/. Training draws 384x384 crops: half twin (sky / floor replaced by real head
photos), half real head frames (snap_1205 and 3 more held out for the eval) + wrist frames, the ball and
the camera made per sample in DataLoader workers.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

OUT = Path("out/ball_eye")


def cmd_bank(a):
    from roplay.rally import ball_synth as bs
    from roplay.rally.stereo_sim import sim_rig
    from roplay.rally.twin import RallyTwin

    tw = RallyTwin(seed=0, contact="published")
    T = tw.head_pose_table()
    rig = sim_rig()
    d = OUT / f"bank_{a.split}"
    d.mkdir(parents=True, exist_ok=True)
    n, W, H = a.n, bs.W, bs.H
    rgb = np.lib.format.open_memmap(d / "rgb.npy", "w+", np.uint8, (n, H, W, 3))
    dep = np.lib.format.open_memmap(d / "depth.npy", "w+", np.float16, (n, H, W))
    rep = np.lib.format.open_memmap(d / "replace.npy", "w+", np.bool_, (n, H, W))
    Ks = []
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for i in range(n):
        bg = bs.render_twin(rng, T, rig)
        rgb[i], rep[i] = bg.rgb, bg.replace
        dep[i] = np.minimum(bg.depth, 60000).astype(np.float16)
        Ks.append(bg.K)
        if i % 50 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    rgb.flush(), dep.flush(), rep.flush()
    np.save(d / "K.npy", np.array(Ks))
    np.save(OUT / "T_head_table.npy", T)
    print("bank", d, n)


def cmd_hbank(a):
    """Run 3: render pairs with a moving hitter (roplay.rally.hitter_scene), out/ball_eye/hbank_<split>/."""
    from roplay.rally import ball_synth as bs
    from roplay.rally.hitter_scene import hitter_pair
    from roplay.rally.stereo_sim import sim_rig

    T = np.load(OUT / "T_head_table.npy")
    rig = sim_rig()
    d = OUT / f"hbank_{a.split}"
    d.mkdir(parents=True, exist_ok=True)
    n, W, H = a.n, bs.W, bs.H
    mm = {k: np.lib.format.open_memmap(d / f"{k}.npy", "w+", dt, (n,) + sh) for k, dt, sh in
          (("rgb_prev", np.uint8, (H, W, 3)), ("rgb", np.uint8, (H, W, 3)), ("depth_prev", np.float16, (H, W)),
           ("depth", np.float16, (H, W)), ("replace_prev", np.bool_, (H, W)), ("replace", np.bool_, (H, W)))}
    Ks, rk = [], []
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    for i in range(n):
        pv, cu, info = hitter_pair(rng, T, rig, (W, H), pitch_up=float(rng.uniform(0.0, 0.22)), crowd=rng.random() < 0.4)
        mm["rgb_prev"][i], mm["rgb"][i] = pv.rgb, cu.rgb
        mm["depth_prev"][i], mm["depth"][i] = np.minimum(pv.depth, 60000).astype(np.float16), np.minimum(cu.depth, 60000).astype(np.float16)
        mm["replace_prev"][i], mm["replace"][i] = pv.replace, cu.replace
        Ks.append(cu.K)
        rk.append(info["racket_cam"])
        if i % 50 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    for v in mm.values():
        v.flush()
    np.save(d / "K.npy", np.array(Ks))
    np.save(d / "racket_cam.npy", np.array(rk))
    print("hbank", d, n)


class SynthSet:
    """An endless stream of (prev, cur, targets) crops, made in the worker that asks."""

    def __init__(self, split="train", crop=384, twin_frac=0.5, seed=0, wrist=True, far_p=0.0, static_p=0.15, plain_p=0.0,
                 hitter_frac=0.0):
        self.split, self.crop, self.twin_frac, self.seed, self.wrist = split, crop, twin_frac, seed, wrist
        self.hitter_frac = hitter_frac  # run 3: share of samples from the moving-hitter bank (hbank_<split>)
        self.far_p, self.static_p, self.plain_p = far_p, static_p, plain_p
        self._init = False

    def _setup(self, wid):
        from roplay.rally import ball_synth as bs

        self.bs = bs
        self.rng = np.random.default_rng(self.seed * 1000 + wid)
        paths = bs.real_paths(self.split)
        self.reals = [bs.load_real(p) for p in paths]
        self.photos = list(self.reals)
        if self.wrist and self.split == "train":
            self.photos += [bs.load_real(p, scale=0.9) for p in bs.wrist_paths()]
        d = OUT / f"bank_{self.split}"
        self.bank = None
        if d.exists():
            self.bank = (np.load(d / "rgb.npy", mmap_mode="r"), np.load(d / "depth.npy", mmap_mode="r"),
                         np.load(d / "replace.npy", mmap_mode="r"), np.load(d / "K.npy"))
        h = OUT / f"hbank_{self.split}"
        self.hbank = None
        if self.hitter_frac > 0 and h.exists():
            self.hbank = {k: np.load(h / f"{k}.npy", mmap_mode="r") for k in
                          ("rgb_prev", "rgb", "depth_prev", "depth", "replace_prev", "replace")}
            self.hbank["K"], self.hbank["racket_cam"] = np.load(h / "K.npy"), np.load(h / "racket_cam.npy")
        self._init = True

    def _hitter_sample(self):
        """A moving-hitter pair; half the time the ball near the racket (the hard case: a red / black blade and
        skin moving between the frames), else make_pair's own random ball."""
        bs, rng, hb = self.bs, self.rng, self.hbank
        i = int(rng.integers(len(hb["K"])))
        K = tuple(hb["K"][i])
        bg = bs.Background(np.asarray(hb["rgb"][i]), np.asarray(hb["depth"][i], np.float32), K, "hitter", np.asarray(hb["replace"][i]))
        bp_ = bs.Background(np.asarray(hb["rgb_prev"][i]), np.asarray(hb["depth_prev"][i], np.float32), K, "hitter",
                            np.asarray(hb["replace_prev"][i]))
        rc = np.asarray(hb["racket_cam"][i], float)
        ball, at = None, None
        if rng.random() < 0.5 and rc[2] > 0.3:
            off = rng.normal(0, 1, 3)
            off *= rng.uniform(0.02, 0.15) / np.linalg.norm(off)
            p = rc + off
            dv = rng.normal(0, 1, 3)
            ball = (p, dv / np.linalg.norm(dv) * rng.uniform(0.5, 8.0))
            u, v = K[0] * p[0] / p[2] + K[2], K[1] * p[1] / p[2] + K[3]
            if 0 <= u < bg.rgb.shape[1] and 0 <= v < bg.rgb.shape[0]:
                at = (u, v)
            else:
                ball = None
        return bs.make_pair(bg, rng, photos=self.reals, crop=(self.crop, self.crop), far_p=self.far_p, static_p=self.static_p,
                            bg_prev=bp_, ball=ball, crop_at=at, n_balls=None if ball is None else 1)

    def sample(self, wid=0):
        import torch

        from roplay.rally.ball_net import encode_targets

        if not self._init:
            self._setup(wid)
        bs, rng = self.bs, self.rng
        if self.hbank is not None and rng.random() < self.hitter_frac:
            prev, cur, labels = self._hitter_sample()
            hm, wt, reg, rm = encode_targets(labels, self.crop, self.crop)
            f = lambda im: torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)
            return f(prev), f(cur), torch.from_numpy(hm), torch.from_numpy(wt), torch.from_numpy(reg), torch.from_numpy(rm)
        if self.bank is not None and rng.random() < self.twin_frac:
            i = int(rng.integers(len(self.bank[3])))
            dep = np.asarray(self.bank[1][i], np.float32)
            rgb, rep = np.asarray(self.bank[0][i]), np.asarray(self.bank[2][i])
            if rng.random() < self.plain_p:  # the plain twin look: MuJoCo's own sky / floor, or a flat colour
                if rng.random() < 0.5:
                    rgb = rgb.copy()
                    sky = dep > 1e3
                    rgb[sky] = (rng.uniform(0, 255, 3) * rng.uniform(0.95, 1.05, (int(sky.sum()), 1))).clip(0, 255).astype(np.uint8)
                rep = None
            bg = bs.Background(rgb, dep, tuple(self.bank[3][i]), "twin", rep)
        else:
            bg = self.photos[int(rng.integers(len(self.photos)))]
        prev, cur, labels = bs.make_pair(bg, rng, photos=self.reals, crop=(self.crop, self.crop), far_p=self.far_p,
                                         static_p=self.static_p)
        hm, wt, reg, rm = encode_targets(labels, self.crop, self.crop)
        f = lambda im: torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)
        return f(prev), f(cur), torch.from_numpy(hm), torch.from_numpy(wt), torch.from_numpy(reg), torch.from_numpy(rm)


def _loader(ds, batch, workers):
    import torch

    class It(torch.utils.data.IterableDataset):
        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            while True:
                yield ds.sample(wid)

    return torch.utils.data.DataLoader(It(), batch_size=batch, num_workers=workers, persistent_workers=workers > 0,
                                       prefetch_factor=4 if workers else None, pin_memory=True)


def cmd_train(a):
    import torch

    from roplay.rally.ball_net import build, losses

    torch.manual_seed(a.seed)
    dev = "cuda"
    net = build(a.width).to(dev)
    if a.init:  # fine-tune from earlier weights
        net.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    print("params", sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    dl = _loader(SynthSet("train", a.crop, twin_frac=a.twin_frac, seed=a.seed, far_p=a.far_p,
                           static_p=a.static_p, plain_p=a.plain_p, hitter_frac=a.hitter_frac), a.batch, a.workers)
    log = []
    t0 = time.time()
    it = iter(dl)
    for step in range(a.steps):
        prev, cur, hm, wt, reg, rm = (x.to(dev, non_blocking=True) for x in next(it))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(cur.float() / 255.0, prev.float() / 255.0)
        l_hm, l_reg = losses(out.float(), hm, wt, reg, rm)
        loss = l_hm + a.reg_w * l_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == a.steps - 1:
            el = time.time() - t0
            rec = dict(step=step, l_hm=float(l_hm), l_reg=float(l_reg), s=round(el, 1))
            log.append(rec)
            print(json.dumps(rec), flush=True)
        if step and step % 2000 == 0:
            _save(net, a, log)
    _save(net, a, log)


def _save(net, a, log):
    import torch

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "width": a.width, "args": vars(a), "log": log}, out)
    print("saved", out, flush=True)


def cmd_export(a):
    """ONNX for the Thor (TensorRT: trtexec --onnx=... --fp16), fixed input size (h, w) at the detector scale."""
    import torch

    from roplay.rally.ball_net import build

    ck = torch.load(a.weights, map_location="cpu", weights_only=False)
    net = build(ck.get("width", 1))
    net.load_state_dict(ck["model"])
    net.eval()
    x = torch.zeros(2, 3, a.h, a.w)
    torch.onnx.export(net, (x, x), a.out, input_names=["cur", "prev"], output_names=["out"], opset_version=17,
                      dynamo=False)
    print("wrote", a.out, Path(a.out).stat().st_size, "bytes")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bank")
    b.add_argument("--n", type=int, default=400)
    b.add_argument("--split", default="train")
    b.add_argument("--seed", type=int, default=0)
    hb = sub.add_parser("hbank")
    hb.add_argument("--n", type=int, default=600)
    hb.add_argument("--split", default="train")
    hb.add_argument("--seed", type=int, default=77)
    t = sub.add_parser("train")
    t.add_argument("--steps", type=int, default=12000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--crop", type=int, default=384)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--reg-w", type=float, default=1.0)
    t.add_argument("--width", type=int, default=1)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", default="models/ball_eye/ballnet_v1.pt")
    t.add_argument("--init", default=None, help="fine-tune from these weights")
    t.add_argument("--twin-frac", type=float, default=0.5)
    t.add_argument("--far-p", type=float, default=0.0, help="share of balls placed 2-5.5 m away")
    t.add_argument("--static-p", type=float, default=0.15, help="share of still balls")
    t.add_argument("--hitter-frac", type=float, default=0.0, help="run 3: share of samples from the moving-hitter bank (hbank)")
    t.add_argument("--plain-p", type=float, default=0.0, help="share of twin crops without the real-photo sky / floor")
    e = sub.add_parser("export")
    e.add_argument("--weights", default="models/ball_eye/ballnet_v1.pt")
    e.add_argument("--h", type=int, default=768)
    e.add_argument("--w", type=int, default=960)
    e.add_argument("--out", default="out/ball_eye/ballnet_v1_768x960.onnx")
    a = ap.parse_args()
    {"bank": cmd_bank, "hbank": cmd_hbank, "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
