"""Run 5: the before / after table (returns, safety, naturalness) from rally_natural_matrix.sh's JSONs.

    python scripts/analysis/natural_table.py out/ping_pong/natural_1207 > out/ping_pong/natural_1207/table.md
"""

import json
import sys
from pathlib import Path

CONFIGS = ["before", "natural", "natural_reach", "natural_chain", "natural_waist"]


def row(name, s):
    nat = s.get("natural") or {}
    med = nat.get("median") or {}
    w = s.get("waist") or {}
    f = lambda k, d=2: "-" if med.get(k) is None else f"{med[k]:.{d}f}"  # noqa: E731
    return (f"| {name} | {s['return_rate'] * 100:.1f}% | {s.get('per_seed_min', 0) * 100:.0f}% | {len(s['faults'])} | "
            f"{sum(s['aborts'].values())} | {s['min_table_clear_m']:.3f} | {nat.get('ready_U', float('nan')):.2f} | "
            f"{f('contact_U')} | {f('stroke_U')} | {f('trunk_turn', 1)} | {f('backswing')} | {f('follow')} | "
            f"{f('chain_order')} | {w.get('shoulder_shift_max_m', '-')} |")


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/ping_pong/natural_1207")
    print("| config | returns | worst seed | faults | aborts | min table clear (m) | ready U | contact U | stroke U | "
          "trunk turn (deg) | backswing (m) | follow (m) | chain order | waist: shoulder shift (m) |")
    print("|---" * 14 + "|")
    for cap in ("1.0", "2.0"):
        for shots in ("gentle", "dm"):
            for c in CONFIGS:
                p = out / f"{c}_{shots}_c{cap}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                print(row(f"{c}, {shots}, {cap}", d.get("summary", d)))


if __name__ == "__main__":
    main()
