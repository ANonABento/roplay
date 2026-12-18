"""The truth labeler's heavy check (scripts/pp_truth_label.py, stage `sam`): SAM3 ("ping pong ball") on the jobs the
labeler wrote (<PP_TRUTH>/<run>/sam_jobs.json: crops around the fitted ball, and whole frames sampled across the run).
Runs in an env with torch + transformers (Sam3Model; ~/.venvs/roplay-sam3), local weights only (facebook/sam3 in the
HF cache), MPS when there. Imports nothing from the repo.

Crops: CROP x CROP full-res pixels around each job's pixel, GRID x GRID of them tiled into one SAM3 input (native
pixels: the ball is 6-40 px across; one call does GRID^2 frames). Whole frames: the image at 1/2 scale, 2 frames per
call (stacked; the ball is then 3-20 px: the check of balls the colour rule never saw, not a pixel measurement).

    ~/.venvs/roplay-sam3/bin/python scripts/pp_truth_sam.py ~/roplay_data/pp_truth/<run> [<run> ...]
-> <run>/sam.json {"crops": {job_id: [[score, u, v, r_px], ...]}, "frames": {job_id: [...]}, "ms_per_call": ...}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CROP = 336
GRID = 3
THRESH = 0.15  # keep weak answers too: the labeler weighs the score
PROMPT = "ping pong ball"


def main() -> int:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.float16 if dev == "mps" else torch.float32
    proc = Sam3Processor.from_pretrained("facebook/sam3", local_files_only=True)
    model = Sam3Model.from_pretrained("facebook/sam3", local_files_only=True, torch_dtype=dt).to(dev).eval()

    def run_sam(img: Image.Image):
        inp = proc(images=img, text=PROMPT, return_tensors="pt").to(dev)
        inp = {k: (v.to(dt) if v.dtype == torch.float32 else v) for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp)
        res = proc.post_process_instance_segmentation(out, threshold=THRESH, mask_threshold=0.5,
                                                      target_sizes=[img.size[::-1]])[0]
        dets = []
        for s, m in zip(res["scores"], res["masks"]):
            m = m.cpu().numpy().astype(bool)
            if not m.any():
                continue
            ys, xs = np.nonzero(m)
            dets.append((float(s), float(xs.mean()), float(ys.mean()), float(np.sqrt(m.sum() / np.pi))))
        return dets

    for rd in sys.argv[1:]:
        rd = Path(rd)
        jobs = json.loads((rd / "sam_jobs.json").read_text())
        outp = rd / "sam.json"
        done = json.loads(outp.read_text()) if outp.exists() else {"crops": {}, "frames": {}}
        stereo = Path(jobs["stereo_dir"])
        cache = {}

        def img(n, side):
            key = (n, side)
            if key not in cache:
                if len(cache) > 64:
                    cache.clear()
                cache[key] = Image.open(stereo / f"{n:06d}_{side}.jpg").convert("RGB")
            return cache[key]

        t_calls, n_calls = 0.0, 0
        todo = [j for j in jobs["crops"] if j["id"] not in done["crops"]]
        for k in range(0, len(todo), GRID * GRID):
            batch = todo[k:k + GRID * GRID]
            mos = Image.new("RGB", (CROP * GRID, CROP * GRID))
            org = []
            for b, j in enumerate(batch):
                im = img(j["n"], j["side"])
                x0 = int(round(j["u"] - CROP / 2))
                y0 = int(round(j["v"] - CROP / 2))
                x0 = min(max(x0, 0), im.size[0] - CROP)
                y0 = min(max(y0, 0), im.size[1] - CROP)
                gx, gy = (b % GRID) * CROP, (b // GRID) * CROP
                mos.paste(im.crop((x0, y0, x0 + CROP, y0 + CROP)), (gx, gy))
                org.append((gx, gy, x0, y0))
            t0 = time.time()
            dets = run_sam(mos)
            t_calls += time.time() - t0
            n_calls += 1
            for b, j in enumerate(batch):
                gx, gy, x0, y0 = org[b]
                done["crops"][j["id"]] = [[round(s, 3), round(u - gx + x0, 1), round(v - gy + y0, 1), round(r, 1)]
                                         for s, u, v, r in dets if gx <= u < gx + CROP and gy <= v < gy + CROP]
            if n_calls % 25 == 0:
                outp.write_text(json.dumps(done))
                print(f"{rd.name}: crops {k + len(batch)}/{len(todo)} ({t_calls / n_calls:.2f} s/call)", flush=True)
        todo = [j for j in jobs["frames"] if j["id"] not in done["frames"]]
        for k in range(0, len(todo), 2):
            batch = todo[k:k + 2]
            mos = Image.new("RGB", (960, 768 * 2))
            for b, j in enumerate(batch):
                mos.paste(img(j["n"], j["side"]).resize((960, 768)), (0, 768 * b))
            t0 = time.time()
            dets = run_sam(mos)
            t_calls += time.time() - t0
            n_calls += 1
            for b, j in enumerate(batch):
                done["frames"][j["id"]] = [[round(s, 3), round(2 * u, 1), round(2 * (v - 768 * b), 1), round(2 * r, 1)]
                                          for s, u, v, r in dets if 768 * b <= v < 768 * (b + 1)]
            if n_calls % 25 == 0:
                outp.write_text(json.dumps(done))
                print(f"{rd.name}: frames {k + len(batch)}/{len(todo)}", flush=True)
        done["ms_per_call"] = round(1e3 * t_calls / max(n_calls, 1), 1)
        outp.write_text(json.dumps(done))
        print(f"{rd.name}: done, {n_calls} calls, {done['ms_per_call']} ms/call", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
