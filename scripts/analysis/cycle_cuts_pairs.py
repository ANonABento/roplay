"""Cycle-time cuts 12-21: per-config paired comparison against its base on the same scenes (op vs op_*, near vs near_*).

    python scripts/analysis/cycle_cuts_pairs.py results/cycle_1221_cuts/runs

Per config: items in the bin and three-in-a-row per scene against the base, the later items' (2nd and 3rd of a run)
fetch -> in bin, and the 3-item run (words -> last in the bin) as paired medians of the difference."""

import json
import statistics
import sys
from pathlib import Path


def load(d: Path):
    out = {}
    for f in sorted(d.glob("*_after*.json")):
        r = json.loads(f.read_text())
        out[(r["table"], r["seed"])] = r
    return out


def items(r):
    tl, b = r.get("timeline") or {}, r.get("budget") or {}
    order = sorted(tl, key=lambda w: tl[w].get("fetch_t") or 1e9)
    return {w: (i, b.get(w, {}).get("fetch_to_in_bin_s")) for i, w in enumerate(order) if tl[w].get("in_bin_t") is not None}


def run_s(r):
    tl = r.get("timeline") or {}
    return max(t.get("in_bin_t") or 0 for t in tl.values()) if r.get("three") else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else None


def main(root: str) -> None:
    root = Path(root)
    runs = {p.name: load(p) for p in root.iterdir() if p.is_dir() and p.name != "scenes"}
    for cfg in sorted(runs):
        base = cfg.split("_")[0]
        if cfg == base or base not in runs:
            continue
        a, b = runs[base], runs[cfg]
        d_later, d_all, d_run, flips = [], [], [], []
        for k in sorted(set(a) & set(b)):
            ia, ib = items(a[k]), items(b[k])
            for w in set(ia) & set(ib):
                if ia[w][1] is not None and ib[w][1] is not None:
                    d_all.append(ib[w][1] - ia[w][1])
                    if ib[w][0] > 0:
                        d_later.append(ib[w][1] - ia[w][1])
            if run_s(a[k]) and run_s(b[k]):
                d_run.append(run_s(b[k]) - run_s(a[k]))
            if len(a[k]["in_bin"]) != len(b[k]["in_bin"]):
                flips.append(f"{k[0]}_{k[1]}: {len(a[k]['in_bin'])}->{len(b[k]['in_bin'])}")
        print(json.dumps({"cfg": cfg, "vs": base, "d_item_s_median": med(d_all), "d_later_item_s_median": med(d_later),
                          "d_run_s_median": med(d_run), "paired_runs": len(d_run), "in_bin_flips": flips}))


if __name__ == "__main__":
    main(sys.argv[1])
