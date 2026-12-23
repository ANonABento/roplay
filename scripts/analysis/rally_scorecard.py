"""Ping pong scorecard table (docs/ping_pong_mvp_plan.md P0) from a rally_scorecard.sh output directory.

    python scripts/analysis/rally_scorecard.py out/ping_pong/scorecard/LABEL [--base out/ping_pong/scorecard/baseline]

Per cell (shots x cap): clean return rate, binomial SE, worst seed, share of rallies with >= 3 robot hits, longest
rally, faults / aborts, paddle lost (grip slip), why balls were not returned. With --base: the delta per cell and the
merge verdict.

Merge rule (--gate paired, the default since 12-13, the user's call): the candidate and the base are compared seed by
seed on the seeds they share. Each seed's change is the mean over the shared cells of (candidate - base) clean return
rate; the candidate fails only if the mean of those per-seed changes drops by more than 2 SE (SE = their sd / sqrt(n
seeds)), or if any cell has more faults or more paddles lost than the base's. Per-cell paired changes are shown for
information. --gate cell is the older rule: no cell drops by more than one binomial SE of the base, and the mean does
not drop.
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
    per_seed = {}
    for sd in d["seeds"]:
        b = sd.get("balls") or []
        if b:
            per_seed[str(sd["seed"])] = sum(bool(x.get("returned_clean", x["returned"])) for x in b) / len(b)
    lost = sum(1 for sd in d["seeds"] if (((sd.get("grip_load") or {}).get("slip")) or {}).get("lost"))
    return {"rate": rr, "n": n, "se": math.sqrt(max(rr * (1 - rr), 1e-9) / max(n, 1)),
            "worst_seed": min(s["per_seed"].values()) if s.get("per_seed") else float("nan"),
            "rally3": sum(r["returns"] >= 3 for r in rallies) / max(len(rallies), 1),
            "longest": s.get("longest_rally", 0), "faults": len(s.get("faults") or []),
            "aborts": sum((s.get("aborts") or {}).values()), "lost": lost,
            "why": s.get("why_not_returned") or {}, "per_seed": per_seed, "by_class": s.get("by_class")}


def paired(cur: dict, base: dict):
    """Per-seed paired changes on the shared cells and seeds: ({cell: (mean, se)}, overall mean, overall se, n seeds)."""
    cells = [k for k in cur if k in base]
    seeds = sorted(set.intersection(*[set(cur[k]["per_seed"]) & set(base[k]["per_seed"]) for k in cells]) if cells else set(),
                   key=int)

    def ms(xs):
        n = len(xs)
        m = sum(xs) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
        return m, sd / math.sqrt(n)

    if not seeds:
        return {}, None, None, 0
    per_cell = {k: ms([cur[k]["per_seed"][s] - base[k]["per_seed"][s] for s in seeds]) for k in cells}
    per_seed = [sum(cur[k]["per_seed"][s] - base[k]["per_seed"][s] for k in cells) / len(cells) for s in seeds]
    m, se = ms(per_seed)
    return per_cell, m, se, len(seeds)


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
    ap.add_argument("--gate", choices=["paired", "cell"], default="paired", help="merge rule (see the module doc)")
    a = ap.parse_args()
    cur = load(Path(a.dir))
    base = load(Path(a.base)) if a.base else {}
    print(f"# Ping pong scorecard: {Path(a.dir).name}\n")
    hdr = "| shots | cap | clean returns | SE | worst seed | rallies 3+ | longest | faults / aborts | lost | top misses |"
    pc, pm, pse, ns = paired(cur, base) if base else ({}, None, None, 0)
    if base:
        hdr += " vs base |"
        if pc:
            hdr += " paired (SE) |"
    print(hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    ok, deltas, worse = True, [], []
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
            row += f" {100 * d:+.1f}{' DROP' if bad and a.gate == 'cell' else ''} |"
            if k in pc:
                row += f" {100 * pc[k][0]:+.1f} ({100 * pc[k][1]:.1f}) |"
            if c["faults"] > base[k]["faults"] or c["lost"] > base[k]["lost"]:
                worse.append(f"{k[0]} {k[1]}")
        print(row)
    rates = [c["rate"] for c in cur.values()]
    if rates:
        print(f"\nMean clean returns: {100 * sum(rates) / len(rates):.1f} % over {len(rates)} cells")
    classed = {k: c for k, c in cur.items() if c.get("by_class")}
    if classed:  # 12-18 (pp-anticipate): returns by difficulty class (roplay.rally.shot_class; the old rate stays above)
        print("\nReturns by difficulty class (fair = without outplayed / over_rule balls):\n")
        print(class_table(classed, base))
    if deltas:
        mean_d = sum(deltas) / len(deltas)
        if a.gate == "cell":
            ok &= mean_d >= 0
            print(f"Mean change vs base: {100 * mean_d:+.1f} points -> merge rule (cell, 1 SE): {'PASS' if ok else 'FAIL'}")
            return
        print(f"Mean change vs base: {100 * mean_d:+.1f} points")
        if pm is None:
            print("Paired merge rule: no seeds shared with the base -> no verdict (run the candidate on the base's seeds)")
            return
        drop = pm < -2 * pse if pse else pm < 0
        ok = not drop and not worse
        why = []
        if drop:
            why.append("drop beyond 2 SE")
        if worse:
            why.append("more faults / paddles lost in " + ", ".join(worse))
        print(f"Paired change over {ns} seeds x {len(pc)} cells: {100 * pm:+.1f} points (SE {100 * pse:.1f}, "
              f"{(pm / pse if pse else 0.0):+.1f} SE) -> merge rule (paired, 2 SE): "
              f"{'PASS' if ok else 'FAIL (' + '; '.join(why) + ')'}"
              + (f" [only {len(pc)} of the base's {len(base)} cells]" if len(pc) < len(base) else ""))


def class_table(classed: dict, base: dict) -> str:
    cols = ["easy", "medium", "hard", "outplayed", "over_rule", "fair", "all"]  # = roplay.rally.shot_class.CLASSES
    lines = ["| shots | cap | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for k in sorted(classed, key=lambda k: (k[0], float(k[1]))):
        bc = classed[k]["by_class"]
        cells = []
        for c in cols:
            s = bc.get(c)
            if not s:
                cells.append("-")
                continue
            txt = f"{100 * s['rate']:.0f} % ({s['n']})"
            bb = (base.get(k) or {}).get("by_class") or {}
            if c in bb and bb[c]["n"]:
                txt += f" {100 * (s['rate'] - bb[c]['rate']):+.0f}"
            cells.append(txt)
        lines.append(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
