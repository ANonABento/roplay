"""Train the candidate verifier (roplay.rally.ball_verify) on scripts/pp_verify_data.py's patches (12-18, pp-detect2).

The patches come from the training runs only (pp_detect_score.HOLDOUT is refused there); --val-run holds one of them out
for the threshold: the lowest score that keeps --keep of its balls (default 0.98: the verifier should cost recall
little; the tracker's pairing and gates still stand behind it). Augmentation: horizontal flips, +-2 px shifts,
brightness / contrast, and the frame before replaced by the current one (no motion cue: a still ball) 10 % of the time.

    python scripts/pp_verify_train.py data.npz --out models/ball_eye/verify_v1.pt [--val-run NAME] [--epochs 30]
Imports only roplay.rally.ball_verify from the repo (PYTHONPATH=.); CUDA when there.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-run", default="20261216_151328_sensors")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--keep", type=float, default=0.98)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", default="v2", help="roplay.rally.ball_verify.ARCHS")
    ap.add_argument("--patch", type=int, default=24, help="px: the middle of the data's 32 px patches (+- jitter)")
    a = ap.parse_args(argv)
    import torch
    import torch.nn.functional as F

    from roplay.rally.ball_verify import build

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    rng = np.random.default_rng(a.seed)
    z = np.load(a.data)
    X, y, run, names = z["X"], z["y"].astype(np.float32), z["run"], list(z["names"])
    vi = names.index(a.val_run) if a.val_run in names else -1
    va = run == vi
    tr = ~va
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = build(a.arch).to(dev)
    P0 = X.shape[1]
    c0 = (P0 - a.patch) // 2
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * int(np.ceil(tr.sum() / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    Xt = torch.from_numpy(X[tr]).to(dev)
    yt = torch.from_numpy(y[tr]).to(dev)
    pos_w = float((yt == 0).sum() / max((yt == 1).sum(), 1))
    print(f"train {int(tr.sum())} (ball {int(yt.sum())}), val {int(va.sum())} (ball {int(y[va].sum())}), "
          f"pos_weight {pos_w:.2f}, {dev}", flush=True)

    def batch_aug(xb):
        x = xb.permute(0, 3, 1, 2).float() / 255.0
        B = x.shape[0]
        flip = torch.rand(B, device=x.device) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
        dx, dy = rng.integers(-min(2, c0), min(2, c0) + 1, 2)  # the crop's jitter (a blob centroid is +-1-2 px)
        x = x[:, :, c0 + dy:c0 + dy + a.patch, c0 + dx:c0 + dx + a.patch]
        g = 0.75 + 0.5 * torch.rand(B, 1, 1, 1, device=x.device)
        o = 0.1 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5)
        x = (x * g + o).clamp(0, 1)
        still = torch.rand(B, device=x.device) < 0.1
        x[still, 3:] = x[still, :3]
        return x

    def scores(Xn):
        net.eval()
        out = []
        with torch.no_grad():
            for k in range(0, len(Xn), 2048):
                xb = torch.from_numpy(Xn[k:k + 2048, c0:c0 + a.patch, c0:c0 + a.patch]).to(dev).permute(0, 3, 1, 2).float() / 255.0
                out.append(torch.sigmoid(net(xb)).cpu().numpy())
        net.train()
        return np.concatenate(out) if out else np.zeros(0)

    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(yt), device=dev)
        tot = 0.0
        for k in range(0, len(perm), 256):
            idx = perm[k:k + 256]
            logit = net(batch_aug(Xt[idx]))
            loss = F.binary_cross_entropy_with_logits(logit, yt[idx], pos_weight=torch.tensor(pos_w, device=dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 4 or ep == a.epochs - 1:
            msg = f"epoch {ep + 1}: loss {tot / len(yt):.4f}"
            if va.any():
                s = scores(X[va])
                yv = y[va]
                for t in (0.1, 0.3, 0.5):
                    msg += f" | t {t}: ball kept {np.mean(s[yv == 1] >= t):.3f}, not-ball dropped {np.mean(s[yv == 0] < t):.3f}"
            print(msg + f" ({time.time() - t0:.0f} s)", flush=True)
    res = {}
    thresh = 0.5
    if va.any():
        s = scores(X[va])
        yv = y[va]
        sp = np.sort(s[yv == 1])
        thresh = float(sp[int(np.floor((1 - a.keep) * len(sp)))]) if len(sp) else 0.5
        thresh = min(thresh, 0.5)
        res = {"val_run": a.val_run, "val_balls": int(yv.sum()), "val_not": int((yv == 0).sum()),
               "thresh": thresh, "ball_kept": float(np.mean(s[yv == 1] >= thresh)),
               "not_ball_dropped": float(np.mean(s[yv == 0] < thresh))}
    print(json.dumps(res), flush=True)
    torch.save({"model": {k: v.cpu() for k, v in net.state_dict().items()}, "thresh": thresh, "val": res,
                "arch": a.arch, "patch": a.patch,
                "trained_on": [n for k, n in enumerate(names) if k != vi]}, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
