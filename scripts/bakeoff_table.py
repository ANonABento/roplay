#!/usr/bin/env python3
"""The bake-off scoreboard from the result files in results/bakeoff: one row per Thor run
(main set + its second hard pass), as a markdown table.
    scripts/bakeoff_table.py [--all]      (--all: also the Mac and smoke runs)
    scripts/bakeoff_table.py --sets       the multi-job comparison: jobs / rush / tools, pass 1 and 2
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


def wrong_actions(episodes) -> int:
    """Failed episodes in which the robot *did* something: any call but a gesture (act) or none.
    A failed episode without one only talked (e.g. asked "did you mean cereal?") -- round 7's count."""
    return sum(1 for e in episodes if not e["ok"]
               and any(not c.startswith(("(no tool)", "act(")) for c in e["calls"]))


def sets():
    """thor-<set>-<model>-p<pass>.json -> one row per model: each set's pass 1 / pass 2, and for
    jobs also clean vs messy speech; then the wrong-action counts (wrong_actions)."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(D, "thor-*-p[12].json"))):
        label = os.path.basename(f)[5:-5]
        st, rest = label.split("-", 1)
        if st not in ("jobs", "rush", "tools"):
            continue
        model, ps = rest[:-3], rest[-1]
        d = json.load(open(f))
        s = d["summary"]
        r = rows.setdefault(model, {})
        r[(st, ps)] = s.get(f"{st}_episode_ok")
        r[("wrong", st, ps)] = wrong_actions(d.get(st, []))
        if st == "jobs":
            r[("clean", ps)], r[("messy", ps)] = s.get("jobs_clean_ok"), s.get("jobs_messy_ok")
        r[("sec", st, ps)] = s.get(f"{st}_seconds_mean")
    cols = [("jobs", "Jobs %"), ("clean", "Jobs clean %"), ("messy", "Jobs messy speech %"), ("rush", "Rush %"),
            ("tools", "Tools %")]
    print("| Model | " + " | ".join(c[1] + " (p1 / p2)" for c in cols) + " | s per episode (jobs) |")
    print("|---|" + "---|" * (len(cols) + 1))
    for m, r in rows.items():
        cells = [f"{pct(r.get((k, '1')))} / {pct(r.get((k, '2')))}" for k, _ in cols]
        print(f"| {m} | " + " | ".join(cells) + f" | {r.get(('sec', 'jobs', '1'), '-')} |")
    print()
    print("Wrong actions (failed episodes where the robot did something), pass 1 / pass 2:")
    print()
    print("| Model | Jobs (216) | Rush (30) | Tools (30) |")
    print("|---|---|---|---|")
    for m, r in rows.items():
        cell = lambda st: " / ".join(str(r.get(("wrong", st, p), "-")) for p in "12")
        print(f"| {m} | {cell('jobs')} | {cell('rush')} | {cell('tools')} |")


if __name__ == "__main__":
    sets() if "--sets" in sys.argv else main()
