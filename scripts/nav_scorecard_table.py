"""The scorecard's comparison as a markdown table (docs/research/nav_scorecard.md's results):

    python scripts/nav_scorecard_table.py results/nav_scorecard/baseline_1217.json results/nav_scorecard/final_1218.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from roplay.runtime.navigation import nav_card as C

    a = argv if argv is not None else sys.argv[1:]
    base, new = (json.loads(Path(p).read_text()) for p in a[:2])
    rows = C.compare(base, new)

    def f(v):
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.3f}"
        if isinstance(v, list):
            return ", ".join(f(x) for x in v)
        return str(v)
    print("| metric | bar | baseline | final | pass | worse |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        p = "" if r["pass"] is None else ("PASS" if r["pass"] else "FAIL")
        print(f"| {r['key']} | {r['bar']} | {f(r['base'])} | {f(r['new'])} | {p} | {'WORSE' if r['worse'] else ''} |")
    ok, bad = C.gate(rows)
    print(f"\ngate: {'PASS' if ok else 'FAIL ' + ', '.join(bad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
