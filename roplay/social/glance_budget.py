"""How often a glance would get in the way of a conversation reply on the shared GPU (an estimate, not a measurement).

The policy (configs/social/glance_policy.yaml) starts no glance while the person speaks, the brain decides or the
robot talks, so the only collision is a glance already running when someone starts to speak. The decider's request
for that line goes out when the line's transcript is known: n words x WORD_S + STT_S after the onset (the twin's
speech model, roplay.orchestrator.reflex), less the voice loop's prefetch (the request starts on the forked partial
~0.25 s before the final, docs/voice_models.md). A glance of length L started s before the onset still holds the
server for L - s; the reply waits max(0, L - s - D) (one request at a time: whether Edge-LLM interleaves two requests
is not known, so this is the worst case).

With glances every max(G, L) seconds while someone is in view, the onset falls at a uniform point of that cycle:
    P(wait > 0) = max(0, L - D) / max(G, L),   E[wait] = max(0, L - D)^2 / (2 max(G, L))

    python -m roplay.social.glance_budget --out results/social/glance_collision_1210.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import yaml

from roplay.orchestrator.reflex import STT_S, WORD_S
from roplay.orchestrator.next.sorter import words_of

REPO = Path(__file__).resolve().parents[2]
LINES = REPO / "data" / "social" / "utterances.yaml"
PREFETCH_S = 0.25  # the voice loop starts the decider's request on the forked partial this much early


def request_delays(path: Path = LINES) -> np.ndarray:
    """Speech onset -> the decider's request (s), per labelled line."""
    lines = yaml.safe_load(path.read_text())["lines"]
    return np.array([max(0.0, len(words_of(x["text"])) * WORD_S + STT_S - PREFETCH_S) for x in lines])


def collision(L: float, G: float, D: Sequence[float]) -> Dict:
    cyc = max(G, L)
    d = np.asarray(D, float)
    p = np.clip(L - d, 0.0, None) / cyc
    wait = np.clip(L - d, 0.0, None) ** 2 / (2 * cyc)
    worst = np.clip(L - d, 0.0, None)
    return {"glance_s": round(L, 3), "period_s": G, "p_reply_waits": round(float(np.mean(p)), 4),
            "mean_wait_s": round(float(np.mean(wait)), 4), "worst_wait_s": round(float(np.max(worst)), 3),
            "gpu_share_while_someone_in_view": round(L / cyc, 3)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--glance-s", type=float, nargs="*", default=None,
                    help="glance lengths to tabulate (default: the clip bench's Thor estimates, K=1 and K=3)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    from roplay.social.clip_bench import thor_latency

    D = request_delays()
    cases = {}
    if a.glance_s:
        for L in a.glance_s:
            cases[f"L{L:g}"] = L
    else:
        for k in (1, 3):
            for tokens, what in ((2, "nothing"), (4, "gesture"), (15, "say")):
                cases[f"thor_est_k{k}_{what}"] = thor_latency({"frames_t": [0.0] * k, "gen_tokens": tokens})
    out = {"request_delay_s": {"n_lines": int(len(D)), "min": round(float(D.min()), 2),
                               "median": round(float(np.median(D)), 2)},
           "cases": {name: [collision(L, G, D) for G in (1.0, 2.0)] for name, L in cases.items()}}
    text = json.dumps(out, indent=1)
    if a.out:
        a.out.write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
