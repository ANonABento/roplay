"""Summarise hot3d_draft.py rows (and the colour-only rows of hot3d_rgb.py): which parts of a draft survive.

    python scripts/vid2sim/hot3d_summary.py out/hot3d/rows_*.jsonl
"""

import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0])
from roplay.vid2sim.regress import wilson  # noqa: E402


def rate(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.0f}-{100 * hi:.0f} %]"


def main(paths):
    for p in paths:
        rows = [json.loads(line) for line in open(p)]
        picks = [r for r in rows if "error" not in r or not str(r["error"]).startswith("no pick")]
        drafts = [r for r in picks if "skill" in r]
        scored = [r for r in drafts if "err_m" in r]
        worse = np.array([max(r["err_m"].values()) for r in scored])
        both = np.array([v for r in scored for v in r["err_m"].values()])
        ax = [r["pad_axis_err_deg"] for r in scored if "pad_axis_err_deg" in r]
        ok = [r for r in drafts if r.get("contract") == []]
        upright = sum(any(c["kind"] == "upright" for st in r["skill"]["stages"] for c in st["constraints"]) for r in drafts)
        print(f"\n{p}\n  clips {len(rows)}, picks found {len(picks)}, drafts {len(drafts)}, contract ok {len(ok)}")
        if len(scored):
            print(f"  both contacts <= 2 cm: {rate(int((worse <= 0.02).sum()), len(scored))}; median contact error "
                  f"{100 * np.median(both):.1f} cm; pad axis vs the person's contact line: median {np.median(ax):.0f} deg, "
                  f"<= 20 deg {sum(a <= 20 for a in ax)}/{len(ax)}; upright rule {upright}/{len(drafts)}")
        for r in scored:
            print(f"   {r['clip']} {r.get('item', ''):22s} {r['primitive']:8s} err "
                  f"{ {k: round(v * 100, 1) for k, v in r['err_m'].items()} } axis {r.get('pad_axis_err_deg')} "
                  f"lift {r['evidence'].get('lift_m')} tilt {r['evidence'].get('max_tilt_deg')}")


if __name__ == "__main__":
    main(sys.argv[1:])
