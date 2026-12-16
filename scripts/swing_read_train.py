"""Swing reader (run 3 stage 4): synthetic data, training, held-out evaluation.

Data (licence-clean): the procedural hitter (roplay.rally.human.synth_stroke) hitting shots from the twin person's
repertoire over a wider stance (roplay.rally.swing_read.synth_shots; DeepMind human-hit speed / spin, CC-BY 4.0,
for a third of them), seen by the robot's head stereo at the twin's rally stand (`stereo`: the twin's head pitch,
the hitter partly out of view) and pitched up 0.18 rad (`stereo_up`: the whole hitter in view), keypoints with
the measured-pose-model noise, 30 Hz, a random frame phase. Players are split: 400 train / 100 held out.

    PYTHONPATH=. python scripts/swing_read_train.py gen --n 24000 --out out/ping_pong/simv2/reader/data.npz
    PYTHONPATH=. python scripts/swing_read_train.py train --data out/ping_pong/simv2/reader/data.npz --view stereo_up
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

VIEWS = {"stereo": 0.0, "stereo_up": 0.18}
N_PLAYERS, N_TRAIN_PLAYERS = 500, 400
SAMPLES_PER_CLIP = 3


def _gen_chunk(args):
    seed, n, noise_kw = args
    from roplay.rally import ball_physics as bp
    from roplay.rally.human import Style, synth_stroke
    from roplay.rally.shot_data import load_dm_shots
    from roplay.rally.swing_read import KeypointNoise, default_view, features, landing, observe, pitched, spin_class, synth_shots

    rng = np.random.default_rng(seed)
    prm = bp.BallParams()
    dm = load_dm_shots(str(Path(__file__).resolve().parents[1] / "data/pingpong/rallies.json"))
    base = default_view("stereo")
    views = {k: pitched(base, v) for k, v in VIEWS.items()}
    noise = KeypointNoise(**noise_kw)
    shots = synth_shots(n, rng, prm, dm_rows=dm)
    rows = {k: [] for k in views}
    Y = []
    for start, vel, spin, kind in shots:
        player = int(rng.integers(N_PLAYERS))
        style = Style.sample(np.random.default_rng(10_000 + player))
        clip = synth_stroke(start, vel, spin, style, rng)
        land = landing(start, vel, spin, prm)
        if land is None:
            continue
        for _ in range(SAMPLES_PER_CLIP):
            t_last = float(rng.uniform(-0.10, 1.0 / 30))
            for k, v in views.items():
                uv = observe(clip, v, t_last, noise, np.random.default_rng(rng.integers(1 << 31)))
                rows[k].append(features(uv, v.size))
            Y.append([-t_last, *start, *vel, *land, spin_class(vel, spin), player, float(np.linalg.norm(vel)),
                      clip.outcome["forehand"], clip.outcome["disguise_rad"], ["gentle", "topspin_drive", "backspin_push", "sidespin", "fast_drive"].index(kind) if kind in ("gentle", "topspin_drive", "backspin_push", "sidespin", "fast_drive") else 5])
    return {k: np.array(v, np.float32) for k, v in rows.items()}, np.array(Y, np.float32)


YCOLS = ["tau", "cx", "cy", "cz", "vx", "vy", "vz", "lx", "ly", "spin_cls", "player", "speed", "forehand", "disguise", "kind"]


def gen(a):
    t0 = time.time()
    chunks = [(a.seed * 1000 + i, a.n // a.workers, {}) for i in range(a.workers)]
    with mp.Pool(a.workers) as pool:
        res = pool.map(_gen_chunk, chunks)
    out = {f"F_{k}": np.concatenate([r[0][k] for r in res]) for k in VIEWS}
    out["Y"] = np.concatenate([r[1] for r in res])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out, ycols=np.array(YCOLS))
    print({k: v.shape for k, v in out.items()}, f"{time.time() - t0:.0f} s")


def _metrics(reg, prob, Y):
    from roplay.rally.swing_read import REG

    yi = {c: i for i, c in enumerate(YCOLS)}
    ri = {c: i for i, c in enumerate(REG)}
    land_err = np.linalg.norm(reg[:, [ri["lx"], ri["ly"]]] - Y[:, [yi["lx"], yi["ly"]]], axis=1)
    v_true, v_pred = Y[:, [yi["vx"], yi["vy"], yi["vz"]]], reg[:, [ri["vx"], ri["vy"], ri["vz"]]]
    az_t = np.degrees(np.arctan2(v_true[:, 1], -v_true[:, 0]))
    az_p = np.degrees(np.arctan2(v_pred[:, 1], -v_pred[:, 0]))
    sp_t, sp_p = np.linalg.norm(v_true, axis=1), np.linalg.norm(v_pred, axis=1)
    c_err = np.linalg.norm(reg[:, [ri["cx"], ri["cy"], ri["cz"]]] - Y[:, [yi["cx"], yi["cy"], yi["cz"]]], axis=1)
    m = {"n": int(len(Y)), "land_cm_med": float(np.median(land_err) * 100), "land_cm_p90": float(np.percentile(land_err, 90) * 100),
         "land_y_cm_med": float(np.median(np.abs(reg[:, ri["ly"]] - Y[:, yi["ly"]])) * 100),
         "land_x_cm_med": float(np.median(np.abs(reg[:, ri["lx"]] - Y[:, yi["lx"]])) * 100),
         "azimuth_deg_med": float(np.median(np.abs(az_p - az_t))), "speed_ms_med": float(np.median(np.abs(sp_p - sp_t))),
         "contact_cm_med": float(np.median(c_err) * 100), "tau_ms_med": float(np.median(np.abs(reg[:, ri["tau"]] - Y[:, yi["tau"]])) * 1000)}
    if prob is not None:
        m["spin_acc"] = float((prob.argmax(1) == Y[:, yi["spin_cls"]].astype(int)).mean())
    return m


def train(a):
    import torch
    import torch.nn.functional as Fn

    from roplay.rally.swing_read import REG, SPIN_CLASSES, SwingReader

    d = np.load(a.data)
    F, Y = d[f"F_{a.view}"], d["Y"]
    yi = {c: i for i, c in enumerate(YCOLS)}
    tr = Y[:, yi["player"]] < N_TRAIN_PLAYERS
    te = ~tr
    reg_cols = [yi[c] for c in ("tau", "cx", "cy", "cz", "vx", "vy", "vz", "lx", "ly")]
    R = Y[:, reg_cols]
    mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-3
    ymu, ysd = R[tr].mean(0), R[tr].std(0) + 1e-6
    model = SwingReader(F.shape[1], mu, sd, ymu, ysd, meta={"view": a.view, "data": a.data, "train_players": N_TRAIN_PLAYERS})
    net = model.net.cuda()
    X = torch.from_numpy((F - mu) / sd).float().cuda()
    T = torch.from_numpy((R - ymu) / ysd).float().cuda()
    C = torch.from_numpy(Y[:, yi["spin_cls"]].astype(np.int64)).cuda()
    itr = torch.from_numpy(np.flatnonzero(tr)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=a.epochs * (len(itr) // 512 + 1))
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = itr[torch.randperm(len(itr), device="cuda")]
        for k in range(0, len(perm), 512):
            b = perm[k:k + 512]
            out = net(X[b])
            loss = Fn.smooth_l1_loss(out[:, :len(REG)], T[b], beta=0.5) + 0.3 * Fn.cross_entropy(out[:, len(REG):], C[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval().cpu()
    reg, prob = model.predict(F[te])
    m = _metrics(reg, prob, Y[te])
    # baselines: the training mean (no reading), and by decision time
    base = _metrics(np.repeat(ymu[None], te.sum(), 0), None, Y[te])
    by_t = {}
    tau = Y[te, yi["tau"]]
    for lo, hi, name in ((0.06, 0.11, "75-100 ms before"), (0.0, 0.06, "0-60 ms before"), (-0.04, 0.0, "after contact (<1 frame)")):
        s = (tau > lo) & (tau <= hi)
        if s.any():
            by_t[name] = _metrics(reg[s], prob[s], Y[te][s])
    kinds = {}
    for ki, kn in enumerate(["gentle", "topspin_drive", "backspin_push", "sidespin", "fast_drive", "dm"]):
        s = Y[te, yi["kind"]] == ki
        if s.sum() > 50:
            kinds[kn] = _metrics(reg[s], prob[s], Y[te][s])
    model.meta.update({"heldout": m, "baseline_mean": base, "by_time": by_t, "by_kind": kinds, "epochs": a.epochs})
    out = Path(a.out or f"models/swing_read/reader_{a.view}.pt")
    model.save(out)
    print(json.dumps({"view": a.view, "train_s": round(time.time() - t0), "heldout": m, "baseline_mean": base, "by_time": by_t}, indent=1))
    Path(str(out).replace(".pt", "_eval.json")).write_text(json.dumps(model.meta, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--n", type=int, default=24000)
    g.add_argument("--workers", type=int, default=12)
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--out", default="out/ping_pong/simv2/reader/data.npz")
    t = sub.add_parser("train")
    t.add_argument("--data", default="out/ping_pong/simv2/reader/data.npz")
    t.add_argument("--view", default="stereo_up", choices=list(VIEWS))
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--out", default=None)
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else train(a)


if __name__ == "__main__":
    main()
