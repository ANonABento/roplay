"""Summarise dexycb_draft.py rows: keypoint error vs ground truth per item, with 95 % Wilson intervals.

    python scripts/vid2sim/summarize.py out/v2/rows_gt_gt.jsonl [out/v2/rows_mediapipe_sam3.jsonl ...]
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict

import numpy as np

EXPECT = {"025_mug": "mesh", "005_tomato_soup_can": "cylinder", "002_master_chef_can": "cylinder",
          "004_sugar_box": "box", "003_cracker_box": "box", "006_mustard_bottle": "box"}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / max(n, 1):.0f} % [{100 * lo:.0f}-{100 * hi:.0f}]"


def summarize(path: str) -> dict:
    rows = [json.loads(line) for line in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    out = {}
    print(f"\n== {path}")
    for item in sorted(by) + ["ALL"]:
        rs = rows if item == "ALL" else by[item]
        ok = [r for r in rs if "err_m" in r]
        errs = np.array([max(r["err_m"].values()) for r in ok]) if ok else np.zeros(0)  # the worse of the two contacts
        both = np.array([v for r in ok for v in r["err_m"].values()]) if ok else np.zeros(0)
        n = len(rs)
        k2 = int((errs <= 0.02).sum())
        k1 = int((errs <= 0.01).sum())
        upright = [r for r in rs if r.get("gt_tilt_deg") is not None and r["gt_tilt_deg"] < 20]
        prim = sum(r.get("primitive") == EXPECT.get(r["item"]) for r in upright)
        contract = sum(r.get("contract") == [] for r in rs if "contract" in r)
        res = {"clips": n, "drafts": sum("draft" in r for r in rs), "scored": len(ok),
               "median_contact_err_cm": round(100 * float(np.median(both)), 2) if len(both) else None,
               "worse_contact_le_2cm": fmt_rate(k2, n), "worse_contact_le_1cm": fmt_rate(k1, n),
               "shape_right_upright": fmt_rate(prim, len(upright)),
               "contract_ok": f"{contract}/{sum('contract' in r for r in rs)}",
               "errors": sum("error" in r for r in rs)}
        out[item] = res
        print(f"{item:22s} clips {n:3d}  drafts {res['drafts']:3d}  median contact err {res['median_contact_err_cm']} cm  "
              f"both <= 2 cm {res['worse_contact_le_2cm']}  <= 1 cm {res['worse_contact_le_1cm']}  "
              f"shape (upright items) {res['shape_right_upright']}  contract {res['contract_ok']}  crashes {res['errors']}")
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        summarize(p)
