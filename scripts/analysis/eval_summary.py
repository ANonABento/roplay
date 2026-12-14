"""One line per rally_eval / probe JSON: returned, per seed, faults, aborts, planner refusals of interest.

    python scripts/analysis/eval_summary.py out/ping_pong/simv2/*.json [--keys robot planned]
"""

import argparse
import json
from collections import Counter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--keys", nargs="*", default=["robot", "planned", "swing read"])
    a = ap.parse_args()
    for f in a.files:
        d = json.load(open(f))
        s = d.get("summary", d)
        if "returned" not in s:
            print(f, {k: v for k, v in s.items() if not isinstance(v, (list, dict)) or k in ("return_rate",)})
            continue
        stats = Counter()
        for seed in d.get("seeds", []):
            stats.update(seed.get("planner_stats", {}))
        cs = Counter()
        for seed in d.get("seeds", []):
            cs.update(seed.get("correct_stats", {}))
        sel = {k: v for k, v in stats.items() if any(x in k for x in a.keys)}
        print(f"{f}: {s['returned']}/{s['balls']} = {s['return_rate']}  seeds {s['per_seed']}  faults {len(s['faults'])}  "
              f"aborts {s.get('aborts')}  longest {s.get('longest_rally')}  {sel}  re-aim body refusals {cs.get('robot body', 0)}")


if __name__ == "__main__":
    main()
