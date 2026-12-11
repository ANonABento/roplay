"""A long-running vision-language worker for the glance (roplay.social.glance): images + a prompt in, the model's
text out, one JSON line per request. MLX (mlx-vlm) on this Mac; local only, nothing leaves the machine.

Run by the environment that has mlx-vlm (the repo's .venv does not: ~/.venvs/roplay-eyes, the eyes' own). It imports
nothing from the repo. roplay.social.glance.MlxGlanceWorker starts it and speaks its protocol:

    in : one JSON line {"system": str, "prompt": str, "images": [paths of image files], "max_tokens": int}
    out: one JSON line {"text", "s" (wall time of the whole generate), "prompt_tokens", "gen_tokens",
         "prompt_tps", "gen_tps", "peak_gb"}
    a line {"quit": true} ends it. The first line out is {"ready": true, "load_s": ...}.

    ~/.venvs/roplay-eyes/bin/python scripts/social/glance_worker.py --repo lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="the MLX model (a local path or a public HF repo already cached)")
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_vlm import apply_chat_template, generate, load

    t0 = time.perf_counter()
    model, proc = load(a.repo)
    out = sys.stdout
    out.write(json.dumps({"ready": True, "load_s": round(time.perf_counter() - t0, 2)}) + "\n")
    out.flush()
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("quit"):
            return
        images = list(req.get("images") or [])
        messages = []
        if req.get("system"):
            messages.append({"role": "system", "content": req["system"]})
        messages.append({"role": "user", "content": req["prompt"]})
        prompt = apply_chat_template(proc, model.config, messages, num_images=len(images))
        t1 = time.perf_counter()
        r = generate(model, proc, prompt, image=images or None, max_tokens=int(req.get("max_tokens", 40)),
                     temperature=0.0, verbose=False)
        mx.clear_cache()  # this Mac is shared and has 24 GB: give the buffers back between glances
        out.write(json.dumps({"text": r.text, "s": round(time.perf_counter() - t1, 4),
                              "prompt_tokens": r.prompt_tokens, "gen_tokens": r.generation_tokens,
                              "prompt_tps": round(r.prompt_tps, 1), "gen_tps": round(r.generation_tps, 1),
                              "peak_gb": round(r.peak_memory, 2)}) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
