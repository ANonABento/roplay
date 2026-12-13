"""Ping pong scorecard table (docs/ping_pong_mvp_plan.md P0) from a rally_scorecard.sh output directory.

    python scripts/analysis/rally_scorecard.py out/ping_pong/scorecard/LABEL [--base out/ping_pong/scorecard/baseline]

Per cell (shots x cap): clean return rate, binomial SE, worst seed, share of rallies with >= 3 robot hits, longest
rally, faults / aborts, paddle lost (grip slip), why balls were not returned. With --base: the delta per cell and the
merge verdict (no cell drops by more than one SE of the base, the mean does not drop).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def cell(path: Path) -> dict:
    d = json.load(open(path))
    s = d["summary"]
    rallies = [r for sd in d["seeds"] for r in sd["rallies"]]
    rr = s.get("return_rate_clean", s["return_rate"])
    n = s["balls"]
    lost = sum(1 for sd in d["seeds"] if (((sd.get("grip_load") or {}).get("slip")) or {}).get("lost"))
    return {"rate": rr, "n": n, "se": math.sqrt(max(rr * (1 - rr), 1e-9) / max(n, 1)),
            "worst_seed": min(s["per_seed"].values()) if s.get("per_seed") else float("nan"),
            "rally3": sum(r["returns"] >= 3 for r in rallies) / max(len(rallies), 1),
            "longest": s.get("longest_rally", 0), "faults": len(s.get("faults") or []),
            "aborts": sum((s.get("aborts") or {}).values()), "lost": lost,
            "why": s.get("why_not_returned") or {}}


def load(dirpath: Path) -> dict:
    out = {}
    for f in sorted(dirpath.glob("Bsleeve_*_c*.json")):
        _, shots, cap = f.stem.split("_")
        out[(shots, cap[1:])] = cell(f)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--base")
    a = ap.parse_args()
    cur = load(Path(a.dir))
    base = load(Path(a.base)) if a.base else {}
    print(f"# Ping pong scorecard: {Path(a.dir).name}\n")
    hdr = "| shots | cap | clean returns | SE | worst seed | rallies 3+ | longest | faults / aborts | lost | top misses |"
    if base:
        hdr += " vs base |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    ok, deltas = True, []
    for k in sorted(cur, key=lambda k: (k[0], float(k[1]))):
        c = cur[k]
        why = ", ".join(f"{w} {v}" for w, v in sorted(c["why"].items(), key=lambda x: -x[1])[:3])
        row = (f"| {k[0]} | {k[1]} | {100 * c['rate']:.1f} % | {100 * c['se']:.1f} | {100 * c['worst_seed']:.1f} % | "
               f"{100 * c['rally3']:.1f} % | {c['longest']} | {c['faults']} / {c['aborts']} | {c['lost']} | {why} |")
        if k in base:
            d = c["rate"] - base[k]["rate"]
            deltas.append(d)
            bad = d < -base[k]["se"]
            ok &= not bad
            row += f" {100 * d:+.1f}{' DROP' if bad else ''} |"
        print(row)
    rates = [c["rate"] for c in cur.values()]
    if rates:
        print(f"\nMean clean returns: {100 * sum(rates) / len(rates):.1f} % over {len(rates)} cells")
    if deltas:
        mean_d = sum(deltas) / len(deltas)
        ok &= mean_d >= 0
        print(f"Mean change vs base: {100 * mean_d:+.1f} points -> merge rule: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
