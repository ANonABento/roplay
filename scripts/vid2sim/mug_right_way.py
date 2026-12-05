"""The "right way" check on DexYCB mug clips: did the draft find the handle, and does its grip sit
where the person's hand did relative to the handle?

The YCB mug's model frame has z up and the handle along +x. For each mug draft:
- handle found: the draft is a `mesh` (a part sticks out of the round body; its x points at it);
- handle direction error: the draft's x vs the model's +x, both laid on the table (degrees);
- grip axis vs handle: the angle of the gripper's pad line from the handle direction, in the draft,
  vs the angle of the person's thumb-finger line from +x in the model (ground truth), folded to
  0-90 deg (a pinch line has no sign). "Right way" = handle found and that angle within 30 deg.

    python scripts/vid2sim/mug_right_way.py out/v2h rows_gt_gt.jsonl
"""

import json
import math
import sys
from pathlib import Path

import numpy as np


def fold(deg: float) -> float:
    d = abs(deg) % 180.0
    return min(d, 180.0 - d)


def main(run_dir: str, rows_name: str) -> None:
    run = Path(run_dir)
    rows = [json.loads(line) for line in open(run / rows_name)]
    mugs = [r for r in rows if r["item"] == "025_mug" and "draft" in r]
    out = []
    for r in mugs:
        ev = json.loads((run / "drafts" / f"{r['draft']}.evidence.json").read_text())
        d = json.loads((run / "drafts" / f"{r['draft']}.json").read_text())
        gt = ev.get("gt") or {}
        if "P0" not in gt:
            continue
        T, P0 = np.array(ev["to_cam"]), np.array(gt["P0"])
        up = T[:3, 2]
        flat = lambda v: (v - (v @ up) * up) / np.linalg.norm(v - (v @ up) * up)  # noqa: E731
        hx_gt = flat(P0[:3, 0])
        found = d["object_abstraction"]["primitive_type"] == "mesh"
        kp = {k["name"]: np.array(k["pos_obj_frame"]) for k in d["keypoints"]}
        pad = kp["pad_b"] - kp["pad_a"]
        ang_draft = math.degrees(math.atan2(pad[1], pad[0]))  # from the draft's x (= handle when found)
        th, fi = np.array(gt["model_thumb"]), np.array(gt["model_finger"])
        ang_gt = math.degrees(math.atan2(fi[1] - th[1], fi[0] - th[0]))
        gt_on_handle = max(th[0], fi[0]) > 0.052  # the body's side is at x ~ +0.046; the handle reaches 0.067
        row = {"clip": f"{r['seq']}/{r['serial']}", "handle_found": found, "gt_grip_vs_handle_deg": round(fold(ang_gt), 1),
               "gt_on_handle": bool(gt_on_handle)}
        if found:
            hx_d = flat(T[:3, 0])
            row["handle_dir_err_deg"] = round(math.degrees(math.acos(float(np.clip(hx_d @ hx_gt, -1, 1)))), 1)
            row["draft_grip_vs_handle_deg"] = round(fold(ang_draft), 1)
            row["grip_angle_err_deg"] = round(abs(fold(ang_draft) - fold(ang_gt)), 1)
            row["right_way"] = row["handle_dir_err_deg"] < 30 and row["grip_angle_err_deg"] < 30
        else:
            row["right_way"] = False
        out.append(row)
    for row in out:
        print(json.dumps(row))
    n = len(out)
    f = [r for r in out if r["handle_found"]]
    print(f"\nmug clips {n}: handle found {len(f)}/{n}; right way {sum(r['right_way'] for r in out)}/{n}; "
          f"GT grip on the handle in {sum(r['gt_on_handle'] for r in out)}/{n}")
    if f:
        print(f"  handle direction error median {np.median([r['handle_dir_err_deg'] for r in f]):.0f} deg, "
              f"grip-vs-handle angle error median {np.median([r['grip_angle_err_deg'] for r in f]):.0f} deg "
              f"(GT grip-vs-handle median {np.median([r['gt_grip_vs_handle_deg'] for r in out]):.0f} deg)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
