"""Run the decider bake-off against one model on any OpenAI-style server.

    .venv/bin/python scripts/bakeoff.py --model qwen3.5:4b                      # Ollama on the Mac
    .venv/bin/python scripts/bakeoff.py --url http://thor:8080/v1/chat/completions --model q30b --label thor-q30b
    .venv/bin/python scripts/bakeoff.py --model qwen3.5:9b --steps-only

Writes out/bakeoff/<label>.json (summary + every situation / episode) and prints the summary and
the wrong calls. Situations: roplay/orchestrator/bakeoff.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from roplay.orchestrator.bakeoff import score_episodes, score_steps, situations, summary
from roplay.orchestrator.decider import OpenAIDecider

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1/chat/completions")
    ap.add_argument("--model", default="qwen3.5:4b")
    ap.add_argument("--label", default=None)
    ap.add_argument("--extra", default='{"reasoning_effort": "none"}', help="extra JSON for the request body")
    ap.add_argument("--steps-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N situations only (smoke test)")
    ap.add_argument("--out", default="out/bakeoff")
    a = ap.parse_args()
    label = a.label or a.model.replace(":", "-").replace("/", "_")
    dec = OpenAIDecider(url=a.url, model=a.model, extra=json.loads(a.extra), timeout=120)

    sits = situations()
    if a.limit:
        sits = sits[:a.limit]

    def step_progress(i, r):
        mark = "ok " if r.call_ok else "BAD"
        print(f"[{i + 1:3d}/{len(sits)}] {mark} {r.latency_s:5.1f}s {r.id:38s} got {r.got}"
              + ("" if r.call_ok else f"   want {' | '.join(r.want)}") + (f"  ERR {r.error}" if r.error else ""),
              flush=True)

    steps = score_steps(dec, sits, step_progress)
    eps = []
    if not a.steps_only and not a.limit:
        eps = score_episodes(dec, progress=lambda e: print(
            f"episode {'ok ' if e.ok else 'BAD'} {e.name:30s} {e.steps} steps, {e.refused} refused, {e.seconds}s"
            + ("" if e.ok else "\n    " + "\n    ".join(e.calls)), flush=True))
    s = summary(steps, eps)
    s.update(model=a.model, url=a.url, extra=json.loads(a.extra))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps(
        {"summary": s, "steps": [asdict(r) for r in steps], "episodes": [asdict(e) for e in eps]}, indent=1))
    print(json.dumps(s, indent=1))
    sys.exit(0)
