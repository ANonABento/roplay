"""Anticipation on / off in the physics twin, by difficulty class (12-18, pp-anticipate): two rally_eval outputs run on
the same seeds with --opponent pose (the base without ROPLAY_RALLY_ANTICIPATE, the candidate with it).

    python scripts/analysis/pp_anticipate_compare.py BASE.json CANDIDATE.json

Per class: balls, returns (base -> candidate); the old overall rate, the fair rate (without outplayed / over_rule), the
per-seed paired change of each with its SE; by the stroke's truth (sided / middle, honest / disguised); the
candidate's anticipation counters and why balls were not returned."""
from __future__ import annotations

import json
import math
import sys
from collections import Counter

CLASSES = ("easy", "medium", "hard", "outplayed", "over_rule")


def load(path):
    d = json.load(open(path))
    return d, {sd["seed"]: sd["balls"] for sd in d["seeds"]}


def rate(bs):
    return (sum(b["returned"] for b in bs) / len(bs)) if bs else float("nan")


def paired(base, cand, sel):
    diffs = []
    for s in sorted(set(base) & set(cand)):
        a, b = [x for x in base[s] if sel(x)], [x for x in cand[s] if sel(x)]
        if a and b:
            diffs.append(rate(b) - rate(a))
    n = len(diffs)
    if not n:
        return None, None, 0
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    return m, sd / math.sqrt(n), n


def main() -> int:
    (db, B), (dc, C) = load(sys.argv[1]), load(sys.argv[2])
    allb = [b for s in B.values() for b in s]
    allc = [b for s in C.values() for b in s]
    print(f"# anticipation: {sys.argv[1].split('/')[-1]} -> {sys.argv[2].split('/')[-1]}\n")
    print("| class | balls base / cand | returned base | returned cand |")
    print("|---|---|---|---|")
    for c in CLASSES:
        xb, xc = [b for b in allb if b.get("class") == c], [b for b in allc if b.get("class") == c]
        if xb or xc:
            print(f"| {c} | {len(xb)} / {len(xc)} | {100 * rate(xb):.1f} % | {100 * rate(xc):.1f} % |")
    fair = lambda b: b.get("class") not in ("outplayed", "over_rule")  # noqa: E731
    for name, sel in (("all", lambda b: True), ("fair", fair)):
        xb, xc = [b for b in allb if sel(b)], [b for b in allc if sel(b)]
        m, se, n = paired(B, C, sel)
        print(f"| **{name}** | {len(xb)} / {len(xc)} | {100 * rate(xb):.1f} % | {100 * rate(xc):.1f} % "
              f"(paired {100 * m:+.1f} +- {100 * se:.1f}, {n} seeds) |")
    print("\nBy the stroke's truth (fair balls):\n")
    print("| strokes | n base / cand | base | cand |")
    print("|---|---|---|---|")
    groups = {"sided": lambda b: (b.get("stroke") or {}).get("dir") not in (0, None),
              "middle": lambda b: (b.get("stroke") or {}).get("dir") == 0,
              "honest": lambda b: not (b.get("stroke") or {}).get("disguised", False),
              "disguised": lambda b: (b.get("stroke") or {}).get("disguised", False),
              "long": lambda b: (b.get("stroke") or {}).get("long") is True,
              "short": lambda b: (b.get("stroke") or {}).get("long") is False}
    for g, sel in groups.items():
        xb = [b for b in allb if fair(b) and sel(b)]
        xc = [b for b in allc if fair(b) and sel(b)]
        print(f"| {g} | {len(xb)} / {len(xc)} | {100 * rate(xb):.1f} % | {100 * rate(xc):.1f} % |")
    print("\nwhy not returned base:", dict(Counter(b.get("why") for b in allb if not b["returned"]).most_common()))
    print("why not returned cand:", dict(Counter(b.get("why") for b in allc if not b["returned"]).most_common()))
    print("anticipation counters:", dc["summary"].get("anticipate"))
    for k in ("faults", "aborts", "min_table_clear_m", "paddle_peak_in_play_ms"):
        print(f"{k}: base {db['summary'].get(k)} cand {dc['summary'].get(k)}")
    nb, nc = db["summary"].get("natural") or {}, dc["summary"].get("natural") or {}
    if nb or nc:
        print("natural base:", json.dumps(nb)[:400])
        print("natural cand:", json.dumps(nc)[:400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
