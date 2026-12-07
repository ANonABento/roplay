"""Pool the CPU-twin judge runs over seed groups (scripts/warp/stroke_eval.sh output dirs) per cap x shot set:
planner (base) vs learned residual, returns and clean returns, difference and its standard error (unpaired: the
rallies diverge once a stroke changes). Seeds that only ran through scripts/warp/seed_hang_check.py can be added
as name:cap:shots:seed=returned/balls.

    python3 scripts/warp/stroke_pool.py out/strokes/eval out/strokes/eval_more out/strokes/eval_more3 \
        --extra ppo2:2.0:gentle:17=19/30 ppo2:2.0:gentle:19=22/30 --out results/warp/stroke_cpu_pooled.json
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # (cap, shots, name) -> seed -> (returned, clean or None, balls, contact_U)
    cell = defaultdict(dict)
    for d in a.dirs:
        for f in glob.glob(str(Path(d) / "*_c*.json")):
            name, shots, cap = Path(f).stem.rsplit("_", 2)
            js = json.load(open(f))
            for s in js["seeds"]:
                b = s["balls"]
                ret = sum(x["returned"] for x in b)
                clean = sum(x.get("returned_clean", False) for x in b) if b and "returned_clean" in b[0] else None
                cell[(cap[1:], shots, name)][s["seed"]] = (ret, clean, len(b))
    for e in a.extra:
        k, v = e.split("=")
        name, cap, shots, seed = k.split(":")
        r, n = map(int, v.split("/"))
        cell[(cap, shots, name)][int(seed)] = (r, None, n)
    out = {}
    for cap, shots in sorted({(c, s) for c, s, _ in cell}):
        b, l = cell.get((cap, shots, "base"), {}), cell.get((cap, shots, "ppo2"), {})
        seeds = sorted(set(b) & set(l))  # only seeds both policies finished
        row = {"seeds": seeds}
        for key, idx in (("returns", 0), ("clean", 1)):
            if any(b[s][idx] is None or l[s][idx] is None for s in seeds):
                ss = [s for s in seeds if b[s][idx] is not None and l[s][idx] is not None]
            else:
                ss = seeds
            if not ss:
                continue
            nb, nl = sum(b[s][2] for s in ss), sum(l[s][2] for s in ss)
            pb, pl = sum(b[s][idx] for s in ss) / nb, sum(l[s][idx] for s in ss) / nl
            se = math.sqrt(pb * (1 - pb) / nb + pl * (1 - pl) / nl)
            row[key] = {"seeds": ss, "balls": [nb, nl], "base": round(pb, 3), "learned": round(pl, 3), "diff": round(pl - pb, 3),
                        "se": round(se, 3), "z": round((pl - pb) / se, 2) if se else None}
        out[f"c{cap}_{shots}"] = row
        print(f"cap {cap} {shots}: " + json.dumps({k: v for k, v in row.items() if k != "seeds"}))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
