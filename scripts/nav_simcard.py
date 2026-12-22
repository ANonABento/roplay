#!/usr/bin/env python3
"""Scorecard v2 for the nav sim bench (roplay.runtime.navigation.simcard): per-bucket metrics, hard / soft bars, the
95 % CI from repeats, and the merge gate (branch vs base: no bucket worse beyond noise).

    python scripts/nav_simcard.py card out/bench.json [more.json ...] --out results/nav_simbench/x/card.json
    python scripts/nav_simcard.py compare results/nav_simbench/sim2-infra/baseline_card.json new_card.json
    python scripts/nav_simcard.py show card.json [--all]

`card` takes nav_simbench.py outputs (their rows; several files are merged: e.g. a run per host) or cards already
built. `compare` exits 1 when any bucket is worse beyond noise or a hard bar fails (the gate), 0 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_card(p: str):
    from roplay.runtime.navigation import simcard

    d = json.loads(Path(p).read_text())
    if "buckets" in d:
        return d
    if "card" in d and "rows" not in d:
        return d["card"]
    return simcard.build(d.get("rows", []))


def main(argv=None) -> int:
    from roplay.runtime.navigation import simcard

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("card")
    c.add_argument("runs", nargs="+")
    c.add_argument("--out", default="")
    c.add_argument("--all", action="store_true", help="print every bucket (default: all / task / source)")
    k = sub.add_parser("compare")
    k.add_argument("base")
    k.add_argument("new")
    k.add_argument("--min-ran", type=int, default=3)
    k.add_argument("--out", default="")
    s = sub.add_parser("show")
    s.add_argument("card")
    s.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "card":
        rows = []
        for p in a.runs:
            rows += json.loads(Path(p).read_text()).get("rows", [])
        card = simcard.build(rows)
        card["from"] = list(a.runs)
        print(simcard.markdown(card, top=not a.all))
        print(f"hard bars: {'PASS' if card['hard_pass'] else 'FAIL'}; soft bars failed: {card['soft_fail'] or 'none'}")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(card, indent=1, default=str))
        return 0
    if a.cmd == "show":
        card = _load_card(a.card)
        print(simcard.markdown(card, top=not a.all))
        return 0
    base, new = _load_card(a.base), _load_card(a.new)
    rep = simcard.compare(base, new, min_ran=a.min_ran)
    worse = [r for r in rep["rows"] if r["worse"]]
    print(f"{len(rep['rows'])} bucket x metric comparisons; {len(worse)} worse beyond noise")
    for r in worse[:60]:
        print(f"  WORSE {r['bucket']:40s} {r['metric']:16s} {r['base']} -> {r['new']} (noise {r['noise']})")
    better = [r for r in rep["rows"] if not r["worse"] and abs(r["delta"]) > r["noise"] and r["metric"] in simcard.METRICS
              and (r["delta"] > 0) == simcard.METRICS[r["metric"]][0]]
    for r in better[:30]:
        print(f"  better {r['bucket']:40s} {r['metric']:16s} {r['base']} -> {r['new']}")
    print(f"gate: {'PASS' if rep['gate_pass'] else 'FAIL'} (hard bars {'pass' if new.get('hard_pass') else 'FAIL'})")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
    return 0 if rep["gate_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
