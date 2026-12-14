"""Single takes vs a vote across takes of the same item, on the coarse what (part, side, pinch).

Rows from hot3d_rgb.py / hot3d_draft.py carry each draft's what and the person's what in the item's
own frame. For every item with >= 2 takes, the vote of the drafts of all its takes is compared with
the person's what in each take (leave-one-out: the vote is made without that take's draft, so it
is a prediction for a new take of a known item).

    python scripts/vid2sim/what_vote.py out/hot3d_rgb/rows_rgb_m3_fit.jsonl [more rows ...]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from roplay.vid2sim import what as W  # noqa: E402


def main(paths):
    rows = [r for p in paths for r in map(json.loads, open(p)) if "what_item_frame" in r]
    as_np = lambda w: {k: np.asarray(v, float) for k, v in w.items()}  # noqa: E731
    single = [r["what"] for r in rows]
    print(f"{len(rows)} takes with a draft")
    for key in ("part_ok", "approach_ok", "line_ok"):
        print(f"  single take  {key:12s} {sum(w[key] for w in single)}/{len(single)}")
    by = defaultdict(list)
    for r in rows:
        by[r["item"]].append(r)
    res = []
    for item, rs in by.items():
        if len(rs) < 2:
            continue
        for i, r in enumerate(rs):
            others = [as_np(o["what_item_frame"]) for j, o in enumerate(rs) if j != i]
            v = W.vote(others)
            pw = as_np(r["person_what_item_frame"])
            res.append(W.compare(v, pw))
    if res:
        print(f"leave-one-out vote over items with >= 2 takes ({len(res)} takes, "
              f"{sum(len(v) >= 2 for v in by.values())} items)")
        for key in ("part_ok", "approach_ok", "line_ok"):
            print(f"  vote         {key:12s} {sum(w[key] for w in res)}/{len(res)}")


if __name__ == "__main__":
    main(sys.argv[1:])
