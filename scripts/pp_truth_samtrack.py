"""The truth's second pass (12-18, pp-detect2): SAM3 follows the ball beyond each first-pass flight piece, frame by
frame, in each view on its own -- forward until the ball is lost, and backward to the paddle hit / the toss. The
first pass's pieces were short (colour tracks fragment at bounces, hits and far, dim stretches) and its
"occluded" frames were mostly a fit extrapolated past a bounce or a hit while SAM saw the ball 20-200 px away.

Input: <run>/samtrack_jobs.json (scripts/pp_truth_label.py trackjobs): fronts = (seed observations [i, u, v] of one
view at one end of a piece, direction +1 / -1). Each step: the next frame's pixel predicted from the front's last
observations (image-space constant acceleration), a CROP x CROP native-pixel crop around it (GRID x GRID crops per
SAM3 input: the ball keeps its native 6-40 px), the SAM ball nearest the prediction inside the gate (score >= KEEP)
taken. A front stops after MAX_MISS frames without a ball, when it leaves the image, when it stands still
(STILL_FRAMES with less than STILL_PX of motion: a ball at rest / held is not followed) or after MAX_STEPS.

Runs in an env with torch + transformers (Sam3Model), local weights only (--weights: a local facebook/sam3 snapshot
dir; default the HF cache's), CUDA / MPS / CPU. Imports nothing from the repo.

    python scripts/pp_truth_samtrack.py [--weights DIR] [--stereo-root DIR] <PP_TRUTH>/<run> [...]
-> <run>/samtrack.json {"fronts": [{"k": front id, "obs": [[i, u, v, r, score], ...], "stop": why}], ...}
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

CROP = 336
GRID = 3
BATCH = 4  # SAM3 inputs per forward pass (GRID^2 crops each)
THRESH = 0.15
KEEP = 0.35  # a SAM ball at least this sure continues a front
PROMPT = "ping pong ball"
GATE_PX = 28.0  # + GATE_V x the predicted image speed (px / frame) + GATE_MISS per missed frame
GATE_V = 0.6
GATE_MISS = 18.0
MAX_MISS = 3
MAX_STEPS = 75
STILL_FRAMES, STILL_PX = 8, 12.0
IMG_W, IMG_H = 1920, 1536


def predict(obs, i_next):
    """Image-space constant-acceleration (>= 4 obs) / constant-velocity prediction at frame i_next from the front's
    last observations [i, u, v, ...]; also the speed (px / frame)."""
    P = np.array([o[:3] for o in obs[-5:]], float)
    t = P[:, 0] - P[-1, 0]
    k = i_next - P[-1, 0]
    if len(P) >= 4:
        A = np.c_[np.ones(len(t)), t, t * t]
        c = np.linalg.lstsq(A, P[:, 1:3], rcond=None)[0]
        uv = c[0] + c[1] * k + c[2] * k * k
        sp = float(np.hypot(*(c[1] + 2 * c[2] * k)))
    elif len(P) >= 2:
        vel = (P[-1, 1:3] - P[-2, 1:3]) / max(P[-1, 0] - P[-2, 0], 1e-6)
        uv = P[-1, 1:3] + vel * k
        sp = float(np.hypot(*vel))
    else:
        uv, sp = P[-1, 1:3], 30.0
    return uv, sp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--weights", default="facebook/sam3")
    ap.add_argument("--stereo-root", default=None, help="the recordings' parent dir here (else the jobs' stereo_dir)")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.bfloat16 if dev == "cuda" else (torch.float16 if dev == "mps" else torch.float32)
    proc = Sam3Processor.from_pretrained(a.weights, local_files_only=True)
    model = Sam3Model.from_pretrained(a.weights, local_files_only=True, torch_dtype=dt).to(dev).eval()

    def run_sam(imgs):
        inp = proc(images=imgs, text=[PROMPT] * len(imgs), return_tensors="pt").to(dev)
        inp = {k: (v.to(dt) if v.dtype == torch.float32 else v) for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_instance_segmentation(out, threshold=THRESH, mask_threshold=0.5,
                                                      target_sizes=[im.size[::-1] for im in imgs])
        alld = []
        for r in res:
            dets = []
            for s, m in zip(r["scores"], r["masks"]):
                m = m.float().cpu().numpy() > 0.5
                if not m.any():
                    continue
                ys, xs = np.nonzero(m)
                dets.append((float(s), float(xs.mean()), float(ys.mean()), float(np.sqrt(m.sum() / np.pi))))
            alld.append(dets)
        return alld

    for rd in a.runs:
        rd = Path(rd)
        jobs = json.loads((rd / "samtrack_jobs.json").read_text())
        stereo = Path(jobs["stereo_dir"])
        if a.stereo_root:
            stereo = Path(a.stereo_root) / stereo.parent.name / "stereo"
        n_frames = jobs["n"]
        names = jobs["names"]  # frame index -> file number
        cache = {}

        def img(i, side):
            key = (i, side)
            if key not in cache:
                if len(cache) > 256:
                    cache.clear()
                cache[key] = Image.open(stereo / f"{names[i]:06d}_{side}.jpg").convert("RGB")
            return cache[key]

        fronts = [{"k": f["k"], "side": f["side"], "dir": f["dir"], "obs": [list(o) + [0.0, 1.0] for o in f["seed"]],
                   "new": [], "miss": 0, "steps": 0, "stop": None,
                   "cur": int(max(o[0] for o in f["seed"]) if f["dir"] > 0 else min(o[0] for o in f["seed"]))}
                  for f in jobs["fronts"]]
        t0, calls = time.time(), 0
        while True:
            act = [f for f in fronts if f["stop"] is None]
            if not act:
                break
            reqs = []
            for f in act:
                i_next = f["cur"] + f["dir"]
                f["cur"] = i_next
                if not 0 <= i_next < n_frames or f["steps"] >= MAX_STEPS:
                    f["stop"] = "end"
                    continue
                hist = sorted(f["obs"] + f["new"], key=lambda o: o[0] * f["dir"])  # the front's own time order
                uv, sp = predict(hist, i_next)
                if not (-60 <= uv[0] < IMG_W + 60 and -60 <= uv[1] < IMG_H + 60):
                    f["stop"] = "left the image"
                    continue
                f["steps"] += 1
                gate = GATE_PX + GATE_V * sp + GATE_MISS * f["miss"]
                reqs.append((f, i_next, uv, gate))
            for b0 in range(0, len(reqs), GRID * GRID * BATCH):
                chunk = reqs[b0:b0 + GRID * GRID * BATCH]
                mos, org = [], []
                for m0 in range(0, len(chunk), GRID * GRID):
                    sub = chunk[m0:m0 + GRID * GRID]
                    M = Image.new("RGB", (CROP * GRID, CROP * GRID))
                    for b, (f, i, uv, gate) in enumerate(sub):
                        im = img(i, f["side"])
                        x0 = min(max(int(round(uv[0] - CROP / 2)), 0), im.size[0] - CROP)
                        y0 = min(max(int(round(uv[1] - CROP / 2)), 0), im.size[1] - CROP)
                        gx, gy = (b % GRID) * CROP, (b // GRID) * CROP
                        M.paste(im.crop((x0, y0, x0 + CROP, y0 + CROP)), (gx, gy))
                        org.append((len(mos), gx, gy, x0, y0))
                    mos.append(M)
                dets = run_sam(mos)
                calls += 1
                for (f, i, uv, gate), (mi, gx, gy, x0, y0) in zip(chunk, org):
                    best = None
                    for s, u, v, r in dets[mi]:
                        if not (gx <= u < gx + CROP and gy <= v < gy + CROP) or s < KEEP:
                            continue
                        U, V = u - gx + x0, v - gy + y0
                        d = math.hypot(U - uv[0], V - uv[1])
                        if d <= gate + r:
                            sc = s * math.exp(-(d / gate) ** 2)
                            if best is None or sc > best[0]:
                                best = (sc, U, V, r, s)
                    if best is None:
                        f["miss"] += 1
                        if f["miss"] > MAX_MISS:
                            f["stop"] = "lost"
                        continue
                    f["miss"] = 0
                    f["new"].append([i, round(best[1], 1), round(best[2], 1), round(best[3], 1), round(best[4], 3)])
                    nw = f["new"]
                    if len(nw) >= STILL_FRAMES and abs(nw[-1][0] - nw[-STILL_FRAMES][0]) <= STILL_FRAMES + 2 and \
                            math.hypot(nw[-1][1] - nw[-STILL_FRAMES][1], nw[-1][2] - nw[-STILL_FRAMES][2]) < STILL_PX:
                        f["stop"] = "still"
            print(f"{rd.name}: active {len(act)}, calls {calls}, {time.time() - t0:.0f} s", flush=True)
        out = {"fronts": [{"k": f["k"], "side": f["side"], "dir": f["dir"], "obs": f["new"], "stop": f["stop"]}
                          for f in fronts],
               "s_per_call": round((time.time() - t0) / max(calls, 1), 3), "device": dev}
        (rd / "samtrack.json").write_text(json.dumps(out))
        print(f"{rd.name}: {len(fronts)} fronts, {sum(len(f['new']) for f in fronts)} new balls, "
              f"{out['s_per_call']} s/call", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
