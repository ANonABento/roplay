"""Which parts of a draft survive the colour-only path: hot3d_rgb.py rows vs hot3d_draft.py rows
(the Quest stand-in, exact hand tracks) on the same clips.

    python scripts/vid2sim/rgb_vs_quest.py out/hot3d_rgb/rows_rgb.jsonl out/hot3d/rows_noise0.000.jsonl
"""

import json
import math
import sys

import numpy as np


def approach(skill):
    g = skill["grasps"][0]
    a = np.array(g["approach_obj_frame"], float)
    return a, g["tilt_deg"]


def lift(skill):
    for st in skill["stages"]:
        if st["name"] == "lift":
            for c in st["constraints"]:
                if c["kind"] == "follow" and c["path"]:
                    return c["path"][-1]["pos"][2]
    return None


def upright(skill):
    return any(c["kind"] == "upright" for st in skill["stages"] for c in st["constraints"])


def main(rgb_path, quest_path):
    rgb = {r["clip"]: r for r in map(json.loads, open(rgb_path))}
    quest = {r["clip"]: r for r in map(json.loads, open(quest_path)) if "skill" in r}
    rows = []
    for clip, q in quest.items():
        r = rgb.get(clip)
        if r is None:
            continue
        row = {"clip": clip, "item": q["item"], "rgb_draft": "skill" in r, "why": r.get("error", "")[:40]}
        if "skill" in r:
            # approach heading in the table plane, relative to the pad line (frames differ between the two drafts)
            def rel(s):
                k = {x["name"]: np.array(x["pos_obj_frame"], float) for x in s["keypoints"]}
                pad = (k["pad_b"] - k["pad_a"])[:2]
                if not np.isfinite(pad).all():
                    return float("nan")
                a, _ = approach(s)
                return math.degrees(math.atan2(a[0] * pad[1] - a[1] * pad[0], a[:2] @ pad))
            row.update(contact_err_cm=round(100 * max(r["err_m"].values()), 1) if "err_m" in r else None,
                       quest_contact_err_cm=round(100 * max(q["err_m"].values()), 1) if "err_m" in q else None,
                       pad_axis_deg=r.get("pad_axis_err_deg"), quest_pad_axis_deg=q.get("pad_axis_err_deg"),
                       approach_vs_pads_diff_deg=round(abs((rel(r["skill"]) - rel(q["skill"]) + 180) % 360 - 180), 0),
                       tilt=(approach(r["skill"])[1], approach(q["skill"])[1]),
                       lift_m=(lift(r["skill"]), lift(q["skill"])), upright=(upright(r["skill"]), upright(q["skill"])),
                       shape=(r["skill"]["object_abstraction"]["primitive_type"], q["skill"]["object_abstraction"]["primitive_type"]),
                       hand_tip_err_cm=round(100 * r["hand_tip_err_m"], 1) if "hand_tip_err_m" in r else None,
                       depth_ratio=r.get("depth_ratio_vs_gt"), item_centre_err_cm=round(100 * r.get("item_centre_err_m", np.nan), 1))
        rows.append(row)
        print(json.dumps(row))
    d = [r for r in rows if r["rgb_draft"]]
    if not d:
        return
    ce = [r["contact_err_cm"] for r in d if r["contact_err_cm"] is not None]
    print(f"\nclips {len(rows)}, colour-only drafts {len(d)}")
    print(f"  contacts: both <= 2 cm {sum(c <= 2 for c in ce)}/{len(ce)}, median worse contact {np.median(ce):.1f} cm "
          f"(Quest stand-in {np.median([r['quest_contact_err_cm'] for r in d if r['quest_contact_err_cm'] is not None]):.1f})")
    pa = [r["pad_axis_deg"] for r in d if r["pad_axis_deg"] is not None]
    print(f"  pad line (which side): median {np.median(pa):.0f} deg off the person's, <= 30 deg {sum(p <= 30 for p in pa)}/{len(pa)}")
    ad = [r["approach_vs_pads_diff_deg"] for r in d if np.isfinite(r["approach_vs_pads_diff_deg"])]
    print(f"  approach heading vs the Quest draft's: median {np.median(ad):.0f} deg, <= 30 deg {sum(a <= 30 for a in ad)}/{len(ad)}")
    lifts = [(a, b) for a, b in (r["lift_m"] for r in d) if a is not None and b is not None]
    print(f"  lift height: median |diff| {100 * np.median([abs(a - b) for a, b in lifts]):.1f} cm")
    print(f"  upright rule agrees {sum(a == b for a, b in (r['upright'] for r in d))}/{len(d)}; "
          f"shape class agrees {sum(a == b for a, b in (r['shape'] for r in d))}/{len(d)}")
    print(f"  hand fingertips vs labels median {np.median([r['hand_tip_err_cm'] for r in d if r['hand_tip_err_cm'] is not None]):.1f} cm; "
          f"item depth ratio median {np.median([r['depth_ratio'] for r in d if r['depth_ratio']]):.2f}; "
          f"item centre error median {np.nanmedian([r['item_centre_err_cm'] for r in d]):.1f} cm")


if __name__ == "__main__":
    main(*sys.argv[1:3])
