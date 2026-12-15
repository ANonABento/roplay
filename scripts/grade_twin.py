"""Run the demo scene in the twin over seeds x personas and grade each run from the twin's state.

    .venv/bin/python scripts/grade_twin.py --seeds 0-4                      # scripted decisions
    .venv/bin/python scripts/grade_twin.py --seeds 0-4 --model qwen3.5:4b   # an LLM decides
    .venv/bin/python scripts/grade_twin.py --seeds 0-9 --scenario shelf     # the shelf drink (ginger ale)

Stage 2's bar: >= 80 % of runs pass. Writes out/grade/<label>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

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


CAUSES = [  # (bucket, what in a problem line marks it); a run's cause is its first non-recovered problem
    ("drive_blocked", "stayed in the way"),
    ("tray_full", "No free spot on tray"),
    ("tray_reach", "Can't reach the tray"),
    ("handover_reach", "tray only moved"),
    ("handover_reach", "Couldn't reach the tray's rim"),
    ("handover_riders", "fell off"),
    ("carry_drop", "slipped out on the way"),
    ("bin_miss", "missed the bin"),
    ("place_tipped", "tipped over"),
    ("no_grip", "no grip has a clear approach"),
    ("grasp_miss", "Missed "),
    ("pick_reach", "Couldn't reach the grasp point"),
    ("pick_plan", "Can't reach "),
]


def cause(r) -> str:
    if r["ok"]:
        return "pass"
    if r["error"]:
        return "crash"
    # a pick that failed but the fetch went on with another item isn't the cause: only count it when
    # its fetch failed too
    lines = [ln for ln in r["problems"] if not ln.startswith("pick ")]
    for ln in lines:
        for bucket, mark in CAUSES:
            if mark in ln:
                return bucket
    if "tipped" in r["failed"].get("nothing_dropped", ""):
        return "tipped_after"
    if "shelf" in r["failed"]:
        return "shelf_knocked" if "tipped on the shelf []" not in r["failed"]["shelf"] else "not_put_back"
    return "other: " + (lines[0][:60] if lines else ", ".join(r["failed"]))


def _jsonable(x):
    """Receipt data as plain JSON (numpy arrays / numbers to lists / floats; anything else to str)."""
    import json

    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def run(seed, persona, model=None, url=None, scenario="burger"):
    llm = OpenAIDecider(url=url, model=model, extra={"reasoning_effort": "none"}, timeout=120) if model else None
    if scenario == "shelf":
        from roplay.sim import shelf_drink as sd

        s = sd.shelf_session(seed, persona, sd.customer(seed), llm or ScriptedDecider(sd.plan(persona, seed)))
        ex = sd.expect(persona, seed)
    else:
        s = twin_session(seed, persona, CUSTOMER, llm or ScriptedDecider(plan(persona)))
        keep = AFTER[persona][2] == "tray"
        ex = Expect(served={"soda", "burger"} if keep else {"soda"}, binned=set() if keep else {"burger"},
                    persona=persona, changes_to="soda", interruptions=1)
    g = TwinGrader(s)
    t0 = time.time()
    try:
        s.run()
        err = ""
    except Exception as e:  # a crash is a failed run, not a crashed sweep
        err = f"{type(e).__name__}: {e}"
    res = g.grade(ex)
    calls = [f"{st.decision.tool}({st.decision.args}) -> {st.receipt.status if st.receipt else '-'}"
             for t in s.turns for st in t.steps if st.decision.tool]
    first = next((f"{r.tool}: {r.say}" for r in s.brain.tb.log
                  if r.status in ("failed", "refused") or (r.status == "stopped" and "customer" not in r.say)), "")
    problems = [f"{r.tool} [{r.status}/{r.stage or '-'}]: {r.say}"[:300] for r in s.brain.tb.log
                if r.status in ("failed", "refused") or (r.status == "stopped" and "customer" not in r.say)]
    # each failed step's numbers (reach misses, how far the tray slid, ...): a failure explains itself
    detail = [{"tool": r.tool, "status": r.status, "stage": r.stage, "data": _jsonable(getattr(r, "data", None))}
              for r in s.brain.tb.log
              if r.status in ("failed", "refused") or (r.status == "stopped" and "customer" not in r.say)]
    return {"seed": seed, "persona": persona, "scenario": scenario, "ok": res.ok and not err, "failed": res.failed(), "error": err,
            "first_problem": first[:240], "problems": problems, "detail": detail,
            "checks": {k: list(v) for k, v in res.checks.items()}, "calls": calls,
            "sim_s": round(s.robot.now(), 1), "wall_s": round(time.time() - t0, 1)}


def _run_job(args):
    r = run(*args)
    r["cause"] = cause(r)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-4")
    ap.add_argument("--personas", default="hothead,rookie,burnout")
    ap.add_argument("--model", default=None)
    ap.add_argument("--url", default="http://127.0.0.1:11434/v1/chat/completions")
    ap.add_argument("--label", default=None)
    ap.add_argument("--jobs", type=int, default=1, help="runs in parallel (processes)")
    ap.add_argument("--scenario", default="burger", choices=("burger", "shelf"),
                    help="burger: the burger -> soda order; shelf: the shelf drink (ginger ale -> sparkling water)")
    ap.add_argument("--props", default=None, help="props catalogue for a what-if (default configs/venues/props.yaml)")
    a = ap.parse_args()
    if a.props:
        import os

        os.environ["ROPLAY_PROPS"] = a.props
    jobs = [(sd, p) for sd in seeds(a.seeds) for p in a.personas.split(",")]
    if a.jobs > 1:  # one process per run (MuJoCo + the planner are single-threaded)
        from concurrent.futures import ProcessPoolExecutor

        ex = ProcessPoolExecutor(a.jobs)
        results = ex.map(_run_job, [(sd, p, a.model, a.url, a.scenario) for sd, p in jobs])
    else:
        results = (_run_job((sd, p, a.model, a.url, a.scenario)) for sd, p in jobs)
    out = []
    for r in results:  # in order, each printed as soon as it (and those before it) are done
        out.append(r)
        print(f"seed {r['seed']} {r['persona']:8s} {'PASS' if r['ok'] else 'FAIL'}  {r['sim_s']} s sim, "
              f"{r['wall_s']} s wall" + ("" if r["ok"] else f"  [{r['cause']}] {r['failed']} {r['error']}"), flush=True)
    rate = sum(r["ok"] for r in out) / len(out)
    print(f"passed {sum(r['ok'] for r in out)}/{len(out)} = {rate:.0%} (bar: 80 %)")
    from collections import Counter

    for c, k in Counter(r["cause"] for r in out if not r["ok"]).most_common():
        print(f"  {k:3d}  {c}")
    for p in a.personas.split(","):
        rs = [r for r in out if r["persona"] == p]
        print(f"  {p:8s} {sum(r['ok'] for r in rs)}/{len(rs)}")
    label = a.label or (a.model or "scripted").replace(":", "-") + ("" if a.scenario == "burger" else f"_{a.scenario}")
    Path("out/grade").mkdir(parents=True, exist_ok=True)
    Path(f"out/grade/{label}.json").write_text(json.dumps({"rate": rate, "props": a.props, "runs": out}, indent=1))
