"""ESTIMATED depth for the clip bench (roplay.social.near_bench depth): a public monocular metric depth model, run
locally (offline: the weights must be in the local HF cache; no token read; no frame leaves this Mac). Runs in an
environment with torch + transformers (~/.venvs/roplay-sam3); reads requests as JSON lines on stdin:

    {"frames": "<npz with rgb (N, h, w, 3) uint8>", "out": "<npz to write>", "repo": "<HF repo>", "grid": [gh, gw]}

and writes z (N, gh, gw) float16 metres (nearest-neighbour to the gate's grid), answering one JSON line per request.
Self-contained on purpose (imports nothing from roplay: that environment has no cv2).
"""

import json
import sys
import time

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

BATCH = 8  # frames per forward pass


def main() -> int:
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    models = {}
    print(json.dumps({"ready": True, "device": dev}), flush=True)
    for line in sys.stdin:
        r = json.loads(line)
        if r.get("quit"):
            break
        repo = r["repo"]
        if repo not in models:
            t0 = time.time()
            proc = AutoImageProcessor.from_pretrained(repo, local_files_only=True)
            model = AutoModelForDepthEstimation.from_pretrained(repo, local_files_only=True).to(dev).eval()
            models[repo] = (proc, model, time.time() - t0)
        proc, model, load_s = models[repo]
        rgb = np.load(r["frames"])["rgb"]
        gh, gw = (int(x) for x in r["grid"])
        out, t0 = [], time.time()
        for i in range(0, len(rgb), BATCH):
            inputs = proc(images=list(rgb[i:i + BATCH]), return_tensors="pt").to(dev)
            with torch.no_grad():
                pred = model(**inputs).predicted_depth  # (B, h', w') metres (the metric heads)
            pred = torch.nn.functional.interpolate(pred[:, None].float(), size=(gh, gw), mode="nearest")[:, 0]
            out.append(pred.cpu().numpy().astype(np.float16))
        z = np.concatenate(out) if out else np.zeros((0, gh, gw), np.float16)
        np.savez_compressed(r["out"], z=z)
        print(json.dumps({"done": r["out"], "n": int(len(rgb)), "s": round(time.time() - t0, 2),
                          "load_s": round(load_s, 2), "device": dev}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
