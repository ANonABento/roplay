"""What one more skill in the brain's offer costs at prefill (console plan console_redesign_1213 f8 / M6b: "speed above
all"; measure 4 / 12 / 25 clips before claiming numbers).

Two halves, because the prompt is built with the repo's own code (roplay: the social brain's system prompt and tool
schemas, exactly as a session offers them) and the timing needs a torch + transformers environment:

    .venv/bin/python scripts/brain_prefill_bench.py emit /tmp/prefill/prompts.json
    <torch venv>/bin/python scripts/brain_prefill_bench.py time /tmp/prefill/prompts.json --model <hf dir> [--runs 20]

`emit` writes one prompt per case: the social session's system prompt and its tools for 4 / 12 / 25 gestures (the
robot's registry names, then made-up `clip_<k>` names) with `act` alone and with the nav lane's three tools, plus one
person's line. `time` renders each through the model's chat template with its tools, counts the tokens and times the
prefill (one forward pass over the whole prompt, no cache, bf16, CUDA-synchronised; the median of `--runs` after
warm-up), then prints per case and the slopes: ms and tokens per extra gesture and per extra tool, and the Thor
estimate from the Thor's own measured prefill rate (THOR_MS_PER_TOKEN). Nothing here talks to a robot.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from typing import Any, Dict, List

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

CLIPS = (4, 12, 25)
# Thor prefill: Gemma 4 26B-A4B on TensorRT Edge-LLM, 284 tokens in 73.8 ms (docs/research/brain_skills_design.md:969)
THOR_MS_PER_TOKEN = 73.8 / 284
LINE = "Can you wave at my friend over there?"


def emit(path: str) -> None:
    from roplay.orchestrator.decider import Decision, ScriptedDecider
    from roplay.orchestrator.reflex import Ears
    from roplay.social.session_live import offer_gestures, social_brain
    from roplay.social.speech_sight import load_session_config
    from roplay.social.speech_sight_bench import StubSkills
    from roplay.runtime.navigation.nav_tools import nav_specs
    from roplay.runtime.navigation.places import PlaceMap

    cfg = load_session_config()
    real = ["wave", "nod", "thinking", "bow", "rest", "gangnam", "gangnam_full", "look_around_head", "shake_head"]
    cases: List[Dict[str, Any]] = []
    for nav in (False, True):
        for n in CLIPS:
            clips = (real + [f"clip_{k}" for k in range(n)])[:n]
            b = social_brain("default", StubSkills(), ScriptedDecider(lambda m: Decision("ok")), Ears(), cfg)
            offer_gestures(b, clips, cfg)
            if nav:
                places = PlaceMap("bench")
                b.tb.specs.update(nav_specs(places))
            cases.append({"clips": n, "tools": [s["function"]["name"] for s in b.tb.schemas()], "system": b.system,
                          "schemas": b.tb.schemas(), "line": LINE})
    with open(path, "w") as f:
        json.dump({"cases": cases}, f, indent=1)
    print(f"{len(cases)} prompts -> {path}")


def time_cases(path: str, model_dir: str, runs: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to("cuda").eval()
    cases = json.load(open(path))["cases"]
    rows = []
    with torch.inference_mode():
        for c in cases:
            msgs = [{"role": "system", "content": c["system"]}, {"role": "user", "content": c["line"]}]
            ids = tok.apply_chat_template(msgs, tools=c["schemas"], add_generation_prompt=True, return_tensors="pt",
                                          return_dict=True)["input_ids"].to("cuda")
            for _ in range(3):  # warm-up (kernels, allocator)
                model(ids, use_cache=False)
            torch.cuda.synchronize()
            ts = []
            for _ in range(runs):
                t0 = time.perf_counter()
                model(ids, use_cache=False)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000)
            rows.append({"clips": c["clips"], "tools": len(c["tools"]), "names": c["tools"], "tokens": int(ids.shape[1]),
                         "ms": statistics.median(ts), "ms_p90": sorted(ts)[int(0.9 * (len(ts) - 1))]})
    gpu = torch.cuda.get_device_name(0)
    print(f"model {model_dir}\nGPU {gpu}; median of {runs} prefills (bf16, no cache); Thor at {THOR_MS_PER_TOKEN:.3f} ms/token\n")
    print(f"{'clips':>5} {'tools':>5} {'tokens':>7} {'ms here':>8} {'p90':>7} {'Thor est ms':>11}")
    for r in rows:
        print(f"{r['clips']:>5} {r['tools']:>5} {r['tokens']:>7} {r['ms']:>8.2f} {r['ms_p90']:>7.2f} {r['tokens'] * THOR_MS_PER_TOKEN:>11.1f}")
    out = {"gpu": gpu, "model": model_dir, "runs": runs, "thor_ms_per_token": THOR_MS_PER_TOKEN, "rows": rows}
    for tools in sorted({r["tools"] for r in rows}):
        rs = sorted((r for r in rows if r["tools"] == tools), key=lambda r: r["clips"])
        a, z = rs[0], rs[-1]
        dt, dn = (z["tokens"] - a["tokens"]) / (z["clips"] - a["clips"]), (z["ms"] - a["ms"]) / (z["clips"] - a["clips"])
        print(f"\n{tools} tool(s): per extra gesture {dt:.1f} tokens, {dn:.3f} ms here, ~{dt * THOR_MS_PER_TOKEN:.2f} ms on the Thor")
        out[f"per_clip_{tools}_tools"] = {"tokens": dt, "ms_here": dn, "ms_thor_est": dt * THOR_MS_PER_TOKEN}
    by = {(r["clips"], r["tools"]): r for r in rows}
    t_lo, t_hi = min(r["tools"] for r in rows), max(r["tools"] for r in rows)
    for n in CLIPS:
        lo, hi = by.get((n, t_lo)), by.get((n, t_hi))
        if lo and hi and t_hi > t_lo:
            dt, dn = (hi["tokens"] - lo["tokens"]) / (t_hi - t_lo), (hi["ms"] - lo["ms"]) / (t_hi - t_lo)
            print(f"{n} clips: per extra tool {dt:.0f} tokens, {dn:.3f} ms here, ~{dt * THOR_MS_PER_TOKEN:.1f} ms on the Thor")
            out.setdefault("per_tool", {})[n] = {"tokens": dt, "ms_here": dn, "ms_thor_est": dt * THOR_MS_PER_TOKEN}
    print("\n" + json.dumps(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("out")
    t = sub.add_parser("time")
    t.add_argument("prompts")
    t.add_argument("--model", required=True)
    t.add_argument("--runs", type=int, default=20)
    a = ap.parse_args(argv)
    if a.cmd == "emit":
        emit(a.out)
    else:
        time_cases(a.prompts, a.model, a.runs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
