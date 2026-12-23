"""Run the decider bake-off against one model on any OpenAI-style server.

    .venv/bin/python scripts/bakeoff.py --model qwen3.5:4b                      # Ollama on the Mac (the default URL)
    python scripts/bakeoff.py --url http://127.0.0.1:18090/v1/chat/completions --model local \
        --extra '{"cache_prompt": null, "chat_template_kwargs": {"enable_thinking": false}}' --label thor-x  # Edge-LLM (the robot's brain)
    .venv/bin/python scripts/bakeoff.py --url http://thor:8080/v1/chat/completions --model q30b --label thor-q30b
    .venv/bin/python scripts/bakeoff.py --model qwen3.5:9b --steps-only
    ... --dialect gemma4 --capture     # parse with a model's dialect; keep its raw replies (the dialect gate)

Writes out/bakeoff/<label>.json (summary + every situation / episode) and prints the summary and
the wrong calls. Situations: roplay/orchestrator/bakeoff.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.orchestrator.bakeoff import hard_episodes, score_episodes, score_steps, situations, summary, tidy_episodes
from roplay.orchestrator.jobbench import job_episodes, rush_episodes, tool_episodes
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
    ap.add_argument("--set", default="both", choices=("main", "hard", "both", "tidy", "jobs", "rush", "tools"),
                    help="main: 129 situations + 27 episodes; hard: 36 harder episodes; tidy: 6 tidy-up episodes; "
                         "jobs: the held-out jobs (roplay/orchestrator/jobbench.py, 108 + 108 messy-speech episodes); "
                         "rush: 30 harder fast-food episodes (long shifts, quantities, vague asks, many changes); "
                         "tools: 30 cafe episodes with 10 job actions (20 tools) and conditional rules")
    ap.add_argument("--stream", action="store_true", help="stream the replies (as the robot does) and time the first words")
    ap.add_argument("--dialect", default="auto", help="how the model writes replies (roplay/models/dialects.py)")
    ap.add_argument("--capture", action="store_true",
                    help="also write every raw reply to <out>/<label>.replies.jsonl (python -m roplay.models.dialect_check)")
    a = ap.parse_args()
    label = a.label or a.model.replace(":", "-").replace("/", "_")
    dec = OpenAIDecider(url=a.url, model=a.model, extra=json.loads(a.extra), timeout=120, dialect=a.dialect)
    if a.capture:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        replies = open(Path(a.out) / f"{label}.replies.jsonl", "w")
        dec.on_reply = lambda r: (replies.write(json.dumps(r) + "\n"), replies.flush())

    sits = situations() if a.set in ("main", "both") else []
    if a.limit:
        sits = sits[:a.limit]

    def step_progress(i, r):
        mark = "ok " if r.call_ok else "BAD"
        print(f"[{i + 1:3d}/{len(sits)}] {mark} {r.latency_s:5.1f}s" + (f" (words {r.first_say_s:.2f}s)" if r.first_say_s else "") + f" {r.id:38s} got {r.got}"
              + ("" if r.call_ok else f"   want {' | '.join(r.want)}") + (f"  ERR {r.error}" if r.error else ""),
              flush=True)

    steps = score_steps(dec, sits, step_progress, stream=a.stream)
    show = lambda e: print(
        f"episode {'ok ' if e.ok else 'BAD'} {e.name:30s} {e.steps} steps, {e.refused} refused, {e.seconds}s"
        + ("" if e.ok else "\n    " + "\n    ".join(e.calls) + "\n    said: " + " | ".join(e.said)), flush=True)
    eps, hard, extra = [], [], []
    if not a.steps_only and not a.limit:
        if a.set in ("main", "both"):
            eps = score_episodes(dec, progress=show)
        if a.set in ("hard", "both"):
            hard = score_episodes(dec, hard_episodes(), progress=show)
        if a.set == "tidy":
            extra = score_episodes(dec, tidy_episodes(), progress=show)
        if a.set == "jobs":
            extra = score_episodes(dec, job_episodes() + job_episodes(messy=True), progress=show)
        if a.set == "rush":
            extra = score_episodes(dec, rush_episodes(), progress=show)
        if a.set == "tools":
            extra = score_episodes(dec, tool_episodes(), progress=show)
    s = summary(steps, eps)
    if extra:  # names: <set>/<job>/<kind>/<persona> (jobs) or tidy/<what>/<persona>
        rate = lambda xs: round(sum(xs) / len(xs), 3) if xs else None
        group = lambda i: {k: f"{sum(v)}/{len(v)}" for k, v in sorted(
            {n: [e.ok for e in extra if e.name.split("/")[i] == n] for n in {e.name.split("/")[i] for e in extra}}.items())}
        s[f"{a.set}_episodes"] = len(extra)
        s[f"{a.set}_episode_ok"] = rate([e.ok for e in extra])
        s[f"{a.set}_seconds_mean"] = round(sum(e.seconds for e in extra) / len(extra), 1)
        if a.set == "jobs":
            s["jobs_clean_ok"] = rate([e.ok for e in extra if e.name.startswith("job/")])
            s["jobs_messy_ok"] = rate([e.ok for e in extra if e.name.startswith("messy/")])
        if a.set in ("jobs", "rush", "tools"):
            s[f"{a.set}_by_job"], s[f"{a.set}_by_kind"], s[f"{a.set}_by_persona"] = group(1), group(2), group(3)
    if hard:
        s["hard_episodes"] = len(hard)
        s["hard_episode_ok"] = round(sum(e.ok for e in hard) / len(hard), 3)
        kinds = {}
        for e in hard:
            kinds.setdefault(e.name.split("/")[1], []).append(e.ok)
        s["hard_by_kind"] = {k: f"{sum(v)}/{len(v)}" for k, v in kinds.items()}
        s["hard_seconds_mean"] = round(sum(e.seconds for e in hard) / len(hard), 1)
    s.update(model=a.model, url=a.url, extra=json.loads(a.extra), stream=a.stream, dialect=a.dialect)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps(
        {"summary": s, "steps": [asdict(r) for r in steps], "episodes": [asdict(e) for e in eps],
         "hard": [asdict(e) for e in hard], a.set if extra else "extra": [asdict(e) for e in extra]}, indent=1))
    print(json.dumps(s, indent=1))
    sys.exit(0)
