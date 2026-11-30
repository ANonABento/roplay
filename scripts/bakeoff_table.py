#!/usr/bin/env python3
"""The bake-off scoreboard from the result files in results/bakeoff: one row per Thor run
(main set + its second hard pass), as a markdown table.
    scripts/bakeoff_table.py [--all]      (--all: also the Mac and smoke runs)
"""
import glob
import json
import os
import sys

D = os.path.join(os.path.dirname(__file__), "..", "results", "bakeoff")


def pct(x):
    return "-" if x is None else f"{100 * x:.1f}"


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(D, "*.json"))):
        label = os.path.basename(f)[:-5]
        if label.endswith("-hard2") or "/invalid/" in f or (not label.startswith("thor-") and "--all" not in sys.argv):
            continue
        s = json.load(open(f)).get("summary", {})
        if not s.get("situations"):
            continue
        h2 = os.path.join(D, label + "-hard2.json")
        hard2 = json.load(open(h2))["summary"].get("hard_episode_ok") if os.path.exists(h2) else None
        rows.append((label, pct(s.get("hard_episode_ok")), pct(hard2), pct(s.get("call_ok")), pct(s.get("episode_ok")),
                     s.get("latency_median_s"), s.get("latency_p90_s"), s.get("hit_token_cap"), s.get("errors")))
    print("| Run | Hard % | Hard pass 2 % | Calls % | Episodes % | Median s | p90 s | Token cap | Errors |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join("-" if v is None else str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
