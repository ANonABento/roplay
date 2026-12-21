"""Two scorecard runs (scripts/scorecard.py) compared on what the grip library's ranking should change: L2 rehearse
rate, rehearsal tries per pick, the first try passing, rehearse_s. Paired by case (look:item).

    $P scripts/learn/grip_library_score.py gl_base_9b88e22_op gl_head_<sha>_op_flagon
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "scorecard"


def picks(name: str):
    doc = json.loads((RESULTS / f"{name}.json").read_text())
    d = Path(doc["sets"]["capture_1211"]["dir"])
    out = {}
    for rj in sorted((d / "eyes").glob("*/rehearse.json")):
        st = json.loads((rj.parent / "stages.json").read_text())
        for p in json.loads(rj.read_text()).get("picks", []):
            out[f"{st['name']}:{p['item']}"] = p
    return doc, out


def stats(ps):
    ps = list(ps)
    ok = [p for p in ps if p["ok"]]
    tr = lambda p: len(p.get("tries") or []) or 1  # noqa: E731
    return {"picks": len(ps), "passed": len(ok), "rate": round(len(ok) / max(1, len(ps)), 3),
            "tries_per_pick": round(sum(tr(p) for p in ps) / max(1, len(ps)), 3),
            "tries_per_passed_pick": round(sum(tr(p) for p in ok) / max(1, len(ok)), 3),
            "first_try_passed": sum(bool((p.get("tries") or [{}])[0].get("ok")) for p in ps),
            "rehearse_s_median": round(statistics.median([p["secs"] for p in ps]), 2) if ps else None,
            "rehearse_s_mean": round(statistics.mean([p["secs"] for p in ps]), 2) if ps else None}


def main(argv) -> int:
    a, b = argv[:2]
    da, pa = picks(a)
    db, pb = picks(b)
    common = sorted(set(pa) & set(pb))
    out = {a: stats(pa[k] for k in common), b: stats(pb[k] for k in common)}
    tr = lambda p: len(p.get("tries") or []) or 1  # noqa: E731
    out["paired"] = {"cases": len(common),
                     "won": [k for k in common if pb[k]["ok"] and not pa[k]["ok"]],
                     "lost": [k for k in common if pa[k]["ok"] and not pb[k]["ok"]],
                     "fewer_tries": sum(tr(pb[k]) < tr(pa[k]) for k in common),
                     "more_tries": sum(tr(pb[k]) > tr(pa[k]) for k in common),
                     "first_grip_changed": sum((pa[k].get("tries") or [{}])[0].get("grip") !=
                                               (pb[k].get("tries") or [{}])[0].get("grip") for k in common)}
    for nm, d in ((a, da), (b, db)):
        g = d.get("grid") or {}
        out[nm]["grid"] = f"{sum(bool(r.get('ok')) for r in g.values())}/{len(g)}"
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
