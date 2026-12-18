"""The brain's input per scenario, pinned (a human picked it: today's path) vs auto (+ switch_scenario and the scenario
list): characters and tokens of the system message + the tool schemas the decider is sent, and the Thor's estimated
time to first token (docs/research/scenario_vs_tasks.md section 4). No robot, no LLM; the twin sessions are built.

    .venv/bin/python scripts/brain_input_size.py --out results/scenario_switch/brain_input_1217.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

WARM_FIRST_S = 0.160  # first token with the prefix cached (voice_models.md:285)
PREFILL_S_PER_TOKEN = 0.26e-3  # Edge-LLM published prefill (brain_skills_design.md:969-970)
USER_LINE_TOKENS = 20  # a spoken line


TOK_PY = os.path.expanduser("~/.venvs/roplay-eyes/bin/python")  # (the voice venv has no tokenizers: a helper venv)
TOK_JSON = "~/.cache/huggingface/hub/models--lmstudio-community--gemma-4-26B-A4B-it-QAT-MLX-4bit/snapshots/*/tokenizer.json"


def tokenizer():
    """texts -> token counts with the decider's Gemma 4 tokenizer (one helper subprocess per call); None: chars/4."""
    import subprocess

    files = glob.glob(os.path.expanduser(TOK_JSON))
    if not files or not os.path.exists(TOK_PY):
        return None
    code = ("import json,sys; from tokenizers import Tokenizer; t=Tokenizer.from_file(sys.argv[1]); "
            "print(json.dumps([len(t.encode(x).ids) for x in json.load(sys.stdin)]))")

    def count(texts):
        out = subprocess.run([TOK_PY, "-c", code, files[0]], input=json.dumps(texts), capture_output=True, text=True,
                             check=True)
        return json.loads(out.stdout)
    try:
        count(["hello"])
    except Exception as e:  # noqa: BLE001
        print(f"no tokenizer ({type(e).__name__}: {e}); chars/4", file=sys.stderr)
        return None
    return count


def measure(brain, tok):
    system = brain.system
    tools = json.dumps(brain.tb.schemas(exclude=brain._hidden(_turn())))
    ts, tt = tok([system, tools]) if tok is not None else (len(system) // 4, len(tools) // 4)
    total = ts + tt
    return {"system_chars": len(system), "tools_chars": len(tools), "system_tokens": ts, "tools_tokens": tt,
            "tokens": total, "n_tools": len(json.loads(tools)),
            "ttft_cold_s_est": round(WARM_FIRST_S + PREFILL_S_PER_TOKEN * total, 3),
            "ttft_warm_s_est": round(WARM_FIRST_S + PREFILL_S_PER_TOKEN * USER_LINE_TOKENS, 3)}


def _turn():
    from roplay.orchestrator.brain import Turn

    return Turn("hello")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    data = Path(tempfile.mkdtemp(prefix="brain_input_"))
    os.environ.update({"ROPLAY_DATA": str(data), "ROPLAY_NAV": "1", "ROPLAY_SIGHT": "0", "ROPLAY_SPEECH_SIGHT": "0",
                       "ROPLAY_READBACK": "0", "ROPLAY_IDLE": "0", "ROPLAY_NAV_DRIVER": "fake"})
    from rehearse_scenario_switch import make_build, rule_decider

    from roplay.switch import live as L
    from roplay.switch.registry import registry
    from roplay.switch.switcher import ScenarioSwitcher, Slot

    scene = data / "scene.yaml"
    scene.write_text((ROOT / "data/robot/a4/demo_table.yaml").read_text())
    build = make_build(rule_decider(), scene)
    reg = registry()
    tok = tokenizer()
    sw = ScenarioSwitcher(reg, build, measure_rss=False)
    rows = []
    slots = {}
    try:
        for spec in reg.specs.values():
            if spec.session_key not in slots:
                r, s = build(spec)
                slots[spec.session_key] = Slot(spec.session_key, r, s, 0.0)
                pinned = measure(s.brain, tok)  # exactly what its pinned start offers
                rows.append({"scenario": f"{spec.session} (pinned, today)", "mode": "pinned", **pinned})
            slot = slots[spec.session_key]
            sw.active = spec
            L.activate(sw, slot, spec, auto=False)
            rows.append({"scenario": spec.id, "mode": "specific", **measure(slot.session.brain, tok)})
            L.activate(sw, slot, spec, auto=True)
            rows.append({"scenario": spec.id, "mode": "auto", **measure(slot.session.brain, tok)})
    finally:
        sw.close()
        for s in slots.values():
            try:
                s.session.close(s.respond, 5.0)
            except Exception:  # noqa: BLE001
                pass
    out = {"tokenizer": "gemma-4 (decider's)" if tok is not None else "chars/4", "rows": rows,
           "ttft_model": {"warm_first_s": WARM_FIRST_S, "prefill_s_per_token": PREFILL_S_PER_TOKEN}}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print("| scenario | mode | tools | system tok | tools tok | total tok | TTFT cold (est.) | TTFT warm (est.) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['scenario']} | {r['mode']} | {r['n_tools']} | {r['system_tokens']} | {r['tools_tokens']} | "
              f"{r['tokens']} | {r['ttft_cold_s_est']:.3f} s | {r['ttft_warm_s_est']:.3f} s |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
