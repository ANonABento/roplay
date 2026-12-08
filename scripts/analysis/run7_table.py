"""Run 7: one table from rally_run7_matrix.sh outputs (return rate per config x shots x cap, U, grip slip).

    python scripts/analysis/run7_table.py DIR [DIR ...] [--md]
Rows: config; columns: gentle / dm return rate at each cap (clean rule; the loose rate in brackets when the judge
was loose), mean over the four cells, ready U, contact U, and (with --grip-slip runs) the paddle's turn in the grip.
"""

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path


def load(dirs):
    rows = defaultdict(dict)
    for d in dirs:
        for p in sorted(glob.glob(str(Path(d) / "*.json"))):
            m = re.match(r"(.+)_(gentle|dm)_c([0-9.]+)\.json$", Path(p).name)
            if not m:
                continue
            s = json.loads(Path(p).read_text())["summary"]
            rows[m.group(1)][(m.group(2), m.group(3))] = s
    return rows


def slip_of(s):
    gl = s.get("grip_load") or {}
    seeds = [x for x in gl.get("slip_per_seed") or [] if x]
    if not seeds:
        return None
    tot = max(x["total_turn_deg"] for x in seeds)
    per = {}
    for k in seeds[0]["per_hit_abs_med_deg"]:
        per[k] = max(x["per_hit_abs_max_deg"].get(k, 0.0) for x in seeds)
    seated = any(a.get("seated") for x in seeds for a in x["axes"].values())
    return tot, per, seated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--caps", default="1.0,2.0")
    a = ap.parse_args()
    caps = a.caps.split(",")
    rows = load(a.dirs)
    head = "| config | " + " | ".join(f"gentle {c} | dm {c}" for c in caps) + " | mean | ready U | contact U (med) | grip turn, worst seed (deg) | per-hit max (deg) |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for cfg, cells in sorted(rows.items()):
        vals, out, uc, ur, sl = [], [], [], [], []
        for c in caps:
            for shots in ("gentle", "dm"):
                s = cells.get((shots, c))
                if s is None:
                    out.append("-")
                    continue
                r = s["return_rate"]
                vals.append(r)
                lo = s.get("return_rate_loose")
                out.append(f"{100 * r:.1f}" + (f" ({100 * lo:.1f})" if s.get("judge") == "loose" and lo is not None else ""))
                n = s.get("natural") or {}
                if n.get("ready_U") is not None:
                    ur.append(n["ready_U"])
                if (n.get("median") or {}).get("contact_U") is not None:
                    uc.append(n["median"]["contact_U"])
                x = slip_of(s)
                if x:
                    sl.append(x)
        mean = f"{100 * sum(vals) / len(vals):.1f}" if vals else "-"
        f2 = lambda v: f"{min(v):.2f}-{max(v):.2f}" if v else "-"  # noqa: E731
        turn = f"{max(x[0] for x in sl):.1f}" + (" (seated)" if any(x[2] for x in sl) else "") if sl else "-"
        per = " / ".join(f"{k} {max(x[1].get(k, 0) for x in sl):.2f}" for k in sl[0][1]) if sl else "-"
        print(f"| {cfg} | " + " | ".join(out) + f" | {mean} | {f2(ur)} | {f2(uc)} | {turn} | {per} |")


if __name__ == "__main__":
    main()
