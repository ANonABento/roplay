"""Run the demo scene in the twin over seeds x personas and grade each run from the twin's state.

    .venv/bin/python scripts/grade_twin.py --seeds 0-4                      # scripted decisions
    .venv/bin/python scripts/grade_twin.py --seeds 0-4 --model qwen3.5:4b   # an LLM decides

Stage 2's bar: >= 80 % of runs pass. Writes out/grade/<label>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from roplay.orchestrator.decider import OpenAIDecider, ScriptedDecider
from roplay.orchestrator.demo_script import AFTER, CUSTOMER, plan
from roplay.orchestrator.session import twin_session
from roplay.sim.grader import Expect, TwinGrader


def seeds(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run(seed, persona, model=None, url=None):
    dec = OpenAIDecider(url=url, model=model, extra={"reasoning_effort": "none"}, timeout=120) if model \
        else ScriptedDecider(plan(persona))
    s = twin_session(seed, persona, CUSTOMER, dec)
    g = TwinGrader(s)
    t0 = time.time()
    try:
        s.run()
        err = ""
    except Exception as e:  # a crash is a failed run, not a crashed sweep
        err = f"{type(e).__name__}: {e}"
    keep = AFTER[persona][2] == "tray"
    res = g.grade(Expect(served={"soda", "burger"} if keep else {"soda"}, binned=set() if keep else {"burger"},
                         persona=persona, changes_to="soda", interruptions=1))
    calls = [f"{st.decision.tool}({st.decision.args}) -> {st.receipt.status if st.receipt else '-'}"
             for t in s.turns for st in t.steps if st.decision.tool]
    first = next((f"{r.tool}: {r.say}" for r in s.brain.tb.log
                  if r.status in ("failed", "refused") or (r.status == "stopped" and "customer" not in r.say)), "")
    return {"seed": seed, "persona": persona, "ok": res.ok and not err, "failed": res.failed(), "error": err,
            "first_problem": first[:240],
            "checks": {k: list(v) for k, v in res.checks.items()}, "calls": calls,
            "sim_s": round(s.robot.now(), 1), "wall_s": round(time.time() - t0, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--personas", default="hothead,rookie,slacker")
    ap.add_argument("--model", default=None)
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1/chat/completions")
    ap.add_argument("--label", default=None)
    a = ap.parse_args()
    out = []
    for sd in seeds(a.seeds):
        for p in a.personas.split(","):
            r = run(sd, p, a.model, a.url)
            out.append(r)
            print(f"seed {sd} {p:8s} {'PASS' if r['ok'] else 'FAIL'}  {r['sim_s']} s sim, {r['wall_s']} s wall"
                  + ("" if r["ok"] else f"  {r['failed']} {r['error']}\n      first problem: {r['first_problem']}"), flush=True)
    rate = sum(r["ok"] for r in out) / len(out)
    print(f"passed {sum(r['ok'] for r in out)}/{len(out)} = {rate:.0%} (bar: 80 %)")
    label = a.label or (a.model or "scripted").replace(":", "-")
    Path("out/grade").mkdir(parents=True, exist_ok=True)
    Path(f"out/grade/{label}.json").write_text(json.dumps({"rate": rate, "runs": out}, indent=1))
