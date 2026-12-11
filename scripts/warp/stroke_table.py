"""CPU-twin results table (the judge) for docs/research/stroke_learning_warp.md, from scripts/warp/stroke_eval.sh
outputs (`<name>_<shots>_c<cap>.json`): returns (any-bounce `metrics.ball_rows` rule, as in runs 4 / 5, and clean),
worst seed, faults, aborts, min table clear, contact / stroke U, residual usage.

    python3 scripts/warp/stroke_table.py out/strokes/eval > results/warp/stroke_cpu_table.md
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def main():
    d = Path(sys.argv[1])
    rows = []
    for f in sorted(glob.glob(str(d / "*_c*.json"))):
        name, shots, cap = Path(f).stem.rsplit("_", 2)
        s = json.load(open(f))["summary"]
        nat = (s.get("natural") or {}).get("median") or {}
        rs = s.get("residual_stats") or {}
        tot = sum(rs.values())
        # residual strokes that were built and passed check_plan (any plan, re-plan or candidate) / strokes played
        used = f"{rs.get('residual stroke', 0)} / {(s.get('natural') or {}).get('strokes', '?')}" if tot else "-"
        rows.append((float(cap[1:]), shots, name, s["balls"], s["return_rate"], s.get("return_rate_clean"),
                     min(s["per_seed"].values()), len(s["faults"]), sum(s["aborts"].values()),
                     s["min_table_clear_m"], nat.get("contact_U"), nat.get("stroke_U"), used))
    print("| cap | shots | policy | balls | returns | clean returns | worst seed | faults | aborts | min table clear (m) | contact U | stroke U | residual strokes passed / strokes played |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r[0], r[1], r[2] != "base", r[2])):
        cap, shots, name, n, ret, cl, worst, fa, ab, tc, cu, su, used = r
        f = lambda x, p="{:.2f}": "-" if x is None else p.format(x)
        print(f"| {cap} | {shots} | {name} | {n} | {ret:.1%} | {f(cl, '{:.1%}')} | {worst:.0%} | {fa} | {ab} | {tc:.3f} | {f(cu)} | {f(su)} | {used} |")


if __name__ == "__main__":
    main()
