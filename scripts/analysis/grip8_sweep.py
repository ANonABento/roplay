"""Run 8: the online friction sweep's table (rally_run8_matrix.sh's +mt cells next to the 1x cells), markdown.

    python scripts/analysis/grip8_sweep.py OUT/matrix
"""

import json
import sys
from pathlib import Path

BASE = {"A_hold": 0.002125, "B": 0.002125, "B_hold": 0.002125, "Btube_hold": 0.00425}  # each grip's 1x mu_t (m)


def row(root, cfg):
    out = []
    lost = seeds = 0
    for c in ("1.0", "1.5", "2.0"):
        for sh in ("gentle", "dm"):
            p = root / f"{cfg}_{sh}_c{c}.json"
            if not p.exists():
                out.append("-")
                continue
            s = json.loads(p.read_text())["summary"]
            out.append(f"{s['return_rate'] * 100:.1f}")
            sl = [x for x in s.get("grip_load", {}).get("slip_per_seed", []) if x]
            lost += sum(1 for x in sl if x.get("lost"))
            seeds += len(sl)
    vals = [float(v) for v in out if v != "-"]
    return out, (sum(vals) / len(vals) if vals else float("nan")), lost, seeds


def main():
    root = Path(sys.argv[1])
    print("| grip | friction (x the grip's 1x) | N*m about the pads' normal | gentle 1.0 | dm 1.0 | gentle 1.5 | dm 1.5 | gentle 2.0 | dm 2.0 | mean | lost (seed-runs) |")
    print("|" + "---|" * 11)
    for g, mt0 in BASE.items():
        for mt in (None, 2 * mt0, 4 * mt0):
            cfg = g if mt is None else f"{g}+mt{mt:g}"
            vals, mean, lost, seeds = row(root, cfg)
            x = 1 if mt is None else round(mt / mt0)
            print(f"| {g} | {x}x | {2 * (mt or mt0) * 25:.3f} | " + " | ".join(vals) + f" | {mean:.1f} | {lost} / {seeds} |")
        vals, mean, _, _ = row(root, f"{g}+noslip")
        if vals.count("-") < 6:
            print(f"| {g} | welded | - | " + " | ".join(vals) + f" | {mean:.1f} | - |")


if __name__ == "__main__":
    main()
