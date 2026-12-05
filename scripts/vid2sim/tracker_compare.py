"""Hand trackers side by side on the same DexYCB clips (rows from dexycb_draft.py runs).

    python scripts/vid2sim/tracker_compare.py out/m2/rows_mediapipe_sam3_s3.jsonl out/m2/rows_sam3dbody_sam3_s3.jsonl ...
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.vid2sim.regress import wilson  # noqa: E402


def main(paths):
    runs = {}
    for p in paths:
        rows = {(r["seq"], r["serial"]): r for r in map(json.loads, open(p))}
        runs[Path(p).stem.replace("rows_", "")] = rows
    common = set.intersection(*(set(r) for r in runs.values()))
    print(f"{len(common)} clips in every run")
    for name, rows in runs.items():
        rs = [rows[k] for k in sorted(common)]
        worse = np.array([max(r["err_m"].values()) if "err_m" in r else np.inf for r in rs])
        both = [v for r in rs if "err_m" in r for v in r["err_m"].values()]
        tips = [r["hand_tip_err_m"] for r in rs if "hand_tip_err_m" in r]
        k = int((worse <= 0.02).sum())
        lo, hi = wilson(k, len(rs))
        ax = [r["pad_axis_err_deg"] for r in rs if "pad_axis_err_deg" in r]
        print(f"  {name:28s} both <= 2 cm {k}/{len(rs)} [{100 * lo:.0f}-{100 * hi:.0f} %]  median contact "
              f"{100 * np.median(both):.1f} cm  fingertips vs labels {100 * np.median(tips):.1f} cm  "
              f"pad axis {np.median(ax) if ax else float('nan'):.0f} deg  no draft {sum('err_m' not in r for r in rs)}")


if __name__ == "__main__":
    main(sys.argv[1:])
