"""vendor-safety-match on the character controller: the session gestures' planned way in / stroke / hold / way out in
the twin at the class an operator-mode play rehearses at with the vendor interlock satisfied (vendor_limits) and not
(the session's envelope), chosen by gesture_player.class_for_use from a faked `use` (no robot here). The nod at its
default cycles (character.yaml `cycles`) and, for comparison, at every cycle (M1). Open scene, from the M0 start.

    python scripts/analysis/charctl_vsafety_durations.py --out results/charctl/vsafety_durations.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.analysis.charctl_m0_durations import GESTURES, _start  # noqa: E402
from scripts.analysis.charctl_m1_durations import one, rg_for  # noqa: E402

# the `use` an operator-mode play gets (gesture_player.use_for_play) with the interlock satisfied / not
USES = {"vendor (interlock on)": {"mode": "operator", "limits": "vendor"},
        "operator (interlock off)": {"mode": "operator"}}
WORLD = "open"


def main() -> int:
    from roplay.runtime.g2 import gesture_player as GP

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/charctl/vsafety_durations.json"))
    a = ap.parse_args()
    rest = _start()
    rg = rg_for(rest)
    every = rg_for(rest)
    every.char = {**every.char, "cycles": {}}  # (the nod at every cycle: M1)
    rows = []
    for label, use in USES.items():
        klass = GP.class_for_use(use)
        for name, r_g in [(n, rg) for n in GESTURES] + [("nod", every)]:
            r = one(r_g, name, klass, WORLD, rest)
            r["use"] = label
            r["cycles"] = (r_g.char.get("cycles") or {}).get(name, "all")
            rows.append(r)
            print(f"{label:24s} {klass:13s} {name:10s} cycles {r['cycles']!s:4s} {r['verdict']:8s} in {r['way_in_s']} "
                  f"stroke {r['stroke_s']} hold {r['hold_s']} out {r['way_out_s']} = {r['total_s']}"
                  + (f"  [{r['why'][:110]}]" if r.get("why") else ""), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "rest": "M0 start (demo crouch)",
                                       "scene": WORLD, "rows": rows}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
