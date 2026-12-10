"""Where should sorting run: cheap rules on the first words, or the decider on the whole line? Measured on the
labelled lines in data/social/utterances.yaml (accuracy) and timed from speech onset (when the verdict is known).

    python -m roplay.orchestrator.next.sort_bench                      # rules only
    python -m roplay.orchestrator.next.sort_bench --llm qwen3.5:4b     # + a local LLM as the sorter (ollama on :11434)

Time to a verdict, from speech onset (the twin's speech model, roplay.orchestrator.reflex: WORD_S per word, STT_S
after the line; PARTIAL_LAG_S below):
- rules on partial words: the k-th word is known at k * WORD_S + PARTIAL_LAG_S (the streaming recogniser's partial
  trails the audio by its lookahead);
- the decider: the line's transcript is known at n * WORD_S + STT_S, then one decision.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml

from roplay.orchestrator.next.sorter import CHAT, KINDS, first_decisive, load_rules, words_of
from roplay.orchestrator.reflex import DETECT_S, STT_S, WORD_S

LINES = Path(__file__).resolve().parents[3] / "data" / "social" / "utterances.yaml"
# The Nemotron streaming recogniser's partial trails the audio by its ~0.56 s lookahead (docs/voice_models.md,
# 2026-12-01, measured on the Thor with the live voice loop)
PARTIAL_LAG_S = 0.56
# One decision of the brain's decider, Gemma 4 26B-A4B on the Thor, bake-off: median, p90 (docs/decider_review_brief.md)
DECIDER_S = (0.46, 0.94)
LLM_URL = "http://127.0.0.1:11434/v1/chat/completions"
LLM_PROMPT = ("A robot is busy picking things up when the person says the line below. Sort it into exactly one word:\n"
              "stop = they want the robot to halt right now;\n"
              "change = they want a different item or a different task;\n"
              "chat = small talk; the robot should keep working and answer.\n"
              "Reply with the one word only.")


def load_lines(path: Path = LINES) -> Dict:
    return yaml.safe_load(Path(path).read_text())


def rules_run(data: Dict) -> List[Dict]:
    rules = load_rules()
    out = []
    for ln in data["lines"]:
        w = words_of(ln["text"])
        v = first_decisive(w, data.get("menu", ()), rules)
        out.append({"text": ln["text"], "want": ln["want"], "got": v.kind, "tricky": bool(ln.get("tricky")),
                    "words": v.words, "of": len(w), "cue": v.cue,
                    # the k-th partial word, or the final transcript if that comes first (short lines)
                    "verdict_s": round(min(v.words * WORD_S + PARTIAL_LAG_S,
                                           len(w) * WORD_S + STT_S if v.words == len(w) else 1e9), 2)})
    return out


def llm_sort(text: str, model: str, url: str = LLM_URL, timeout: float = 60.0) -> Dict:
    body = {"model": model, "temperature": 0.0, "max_tokens": 8, "stream": False,
            "messages": [{"role": "system", "content": LLM_PROMPT}, {"role": "user", "content": text}],
            "reasoning_effort": "none"}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    dt = time.perf_counter() - t0
    said = (out["choices"][0]["message"].get("content") or "").strip().lower()
    got = next((k for k in KINDS if k in said), "unparsed")
    return {"got": got, "raw": said[:40], "s": dt}


def llm_run(data: Dict, model: str) -> List[Dict]:
    out = []
    llm_sort("Hello.", model)  # load the model once (not timed)
    for ln in data["lines"]:
        r = llm_sort(ln["text"], model)
        n = len(words_of(ln["text"]))
        out.append({"text": ln["text"], "want": ln["want"], "got": r["got"], "tricky": bool(ln.get("tricky")),
                    "raw": r["raw"], "llm_s": round(r["s"], 3),
                    "verdict_s_thor": [round(n * WORD_S + STT_S + d, 2) for d in DECIDER_S]})
    return out


def summary(rows: List[Dict]) -> Dict:
    ok = [r["got"] == r["want"] for r in rows]
    by = {k: f"{sum(1 for r in rows if r['want'] == k and r['got'] == k)}/{sum(1 for r in rows if r['want'] == k)}"
          for k in KINDS}
    tricky = [r for r in rows if r["tricky"]]
    conf = Counter(f"{r['want']}->{r['got']}" for r in rows if r["got"] != r["want"])
    # the costly mistakes: a stop heard as chat (the arm carries on) and chat heard as a stop/change (a needless halt)
    missed_stop = sum(1 for r in rows if r["want"] == "stop" and r["got"] == CHAT)
    out = {"n": len(rows), "correct": f"{sum(ok)}/{len(rows)}", "by_kind": by,
           "tricky": f"{sum(1 for r in tricky if r['got'] == r['want'])}/{len(tricky)}",
           "errors": dict(conf), "stop_heard_as_chat": missed_stop}
    if rows and "verdict_s" in rows[0]:
        vs = np.array([r["verdict_s"] for r in rows])
        out["verdict_s_from_onset"] = {"median": float(np.median(vs)), "p90": float(np.percentile(vs, 90))}
        stops = np.array([r["verdict_s"] for r in rows if r["want"] == "stop"])
        out["stop_verdict_s"] = {"median": float(np.median(stops)), "max": float(stops.max())}
    if rows and "llm_s" in rows[0]:
        ls = np.array([r["llm_s"] for r in rows])
        out["llm_s_mac"] = {"median": float(np.median(ls)), "p90": float(np.percentile(ls, 90))}
        th = np.array([r["verdict_s_thor"] for r in rows])
        out["verdict_s_from_onset_thor_estimate"] = {"median_decision": float(np.median(th[:, 0])),
                                                     "p90_decision": float(np.median(th[:, 1]))}
    out["vad_hold_s"] = DETECT_S
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--llm", default=None, help="a local model on ollama (:11434) to sort with as well")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    data = load_lines()
    res = {"rules": {"rows": rules_run(data)}}
    res["rules"]["summary"] = summary(res["rules"]["rows"])
    if a.llm:
        res["llm"] = {"model": a.llm, "rows": llm_run(data, a.llm)}
        res["llm"]["summary"] = summary(res["llm"]["rows"])
    for k, v in res.items():
        print(k, json.dumps(v["summary"], indent=1))
        for r in v["rows"]:
            if r["got"] != r["want"]:
                print(f"   wrong: {r['text']!r} want {r['want']} got {r['got']} {r.get('cue', r.get('raw', ''))!r}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
