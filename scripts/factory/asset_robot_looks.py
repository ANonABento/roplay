"""Item sizes from saved robot looks (head colour + registered depth), with the repo's segmenter for the masks.

    ~/.venvs/roplay-eyes/bin/python scripts/factory/asset_robot_looks.py LOOKS_DIR --out ~/roplay_data/asset_robot_looks_1130

LOOKS_DIR is a folder like data/robot/items_1130: `<look>_head_color.jpg`, `<look>_head_depth.npy` (uint16 mm,
registered to the colour image) and `answers.yaml` (per look: item name -> a pixel on it). For every item view the
item's mask comes from SAM 3 (the item's name as the phrase, the instance under the answer's pixel; a box + point
prompt around the pixel if no instance is there), the hand mask from the phrase "hand", and the size from
`roplay.factory.assets.robot_look.size_from_looks`.

There is no size truth for these looks (answers.yaml names items and where they are, nothing else). So the
report is repeatability (the same item across looks) and the difference to the twin kind's nominal size, not
accuracy. Everything stays on this machine; --out gets masks and rows.jsonl (not for the repo).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

POINT_BOX_PX = 45  # half-side of the box drawn around the answer's pixel when the phrase finds nothing there
MIN_SCORE = 0.3  # the segmenter's own default threshold


def head_K() -> list[float]:
    import yaml

    cfg = yaml.safe_load((REPO / "configs/robots/agibot_g2_omnipicker.yaml").read_text())
    return [float(x) for x in cfg["cameras"]["head_color"]["intrinsics"][:4]]  # the depth image is registered to colour


def item_mask(seg, enc, name: str, uv, shape) -> tuple[np.ndarray | None, str]:
    u, v = int(uv[0]), int(uv[1])
    for phrase in (name, name.split()[-1]):
        hits = [m for m in seg.text(enc, phrase, MIN_SCORE) if m.mask[v, u]]
        if hits:
            return hits[0].mask, f"phrase '{phrase}'"
    h, w = shape
    box = (max(0, u - POINT_BOX_PX), max(0, v - POINT_BOX_PX), min(w - 1, u + POINT_BOX_PX), min(h - 1, v + POINT_BOX_PX))
    m = seg.boxes(enc, [box], [[(u, v)]])[0]
    if m.mask.any() and m.mask[v, u]:
        return m.mask, "box + point"
    return None, "no mask under the pixel"


def main() -> None:
    import cv2
    import yaml

    from roplay.factory.assets import robot_look as RL
    from roplay.factory.sim_build import kind_of, sorted_dims_of
    from roplay.perception.eyes.segment import make_segmenter
    from roplay.sim.tabletop import KINDS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("looks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    looks, out = Path(a.looks).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    answers = yaml.safe_load((looks / "answers.yaml").read_text())["frames"]
    K, seg = head_K(), make_segmenter()
    obs_by_item: dict[str, list] = defaultdict(list)
    rows = []
    for look, ans in sorted(answers.items()):
        rgb = cv2.cvtColor(cv2.imread(str(looks / f"{look}_head_color.jpg")), cv2.COLOR_BGR2RGB)
        depth = np.load(looks / f"{look}_head_depth.npy").astype(np.float64) / 1000.0
        depth[(depth <= 0) | (depth > 5.0)] = np.nan  # 0 and 65535 are "no reading"
        enc = seg.encode(rgb)
        hand = np.zeros(depth.shape, dtype=bool)
        for m in seg.text(enc, "hand", MIN_SCORE):
            hand |= m.mask
        masks, how = {}, {}
        for name, uv in (ans.get("items") or {}).items():
            masks[name], how[name] = item_mask(seg, enc, name, uv, depth.shape)
        cv2.imwrite(str(out / f"{look}_hand.png"), hand.astype(np.uint8) * 255)
        for name, mask in masks.items():
            if mask is None:
                rows.append({"look": look, "item": name, "ok": False, "reason": how[name]})
                continue
            cv2.imwrite(str(out / f"{look}_{name.replace(' ', '_')}.png"), mask.astype(np.uint8) * 255)
            others = np.zeros_like(mask)
            for n2, m2 in masks.items():
                if n2 != name and m2 is not None:
                    others |= m2
            ob = RL.look_observation(depth, K, mask, others, hand, look)
            obs_by_item[name].append(ob)
            one = RL.size_from_looks([ob])
            rows.append({"look": look, "item": name, "mask": how[name], "mask_px": int(mask.sum()), "hands_note": ans.get("hands"),
                         **{k: one[k] for k in ("ok", "reason")}, **({"dims_mm": [round(x * 1000, 1) for x in one["dims_m"]]} if one["ok"] else
                                                                    {"rejected": list(one["looks_rejected"].values())})})
        print(look, {r["item"]: (r.get("dims_mm") or r.get("reason")) for r in rows if r["look"] == look}, flush=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    kinds = list(KINDS.keys())
    print("\n| item | views | looks used | size of all good looks mm | sigma mm | single looks: median mm | single-look spread (robust SD) mm | "
          "twin kind: nominal mm (measured - nominal) |\n|---|---|---|---|---|---|---|---|")
    fmt = lambda v: " x ".join(f"{x:.0f}" for x in v)  # noqa: E731
    for name, obs in sorted(obs_by_item.items()):
        allv = RL.size_from_looks(obs)
        single = np.array([r["dims_mm"] for r in rows if r["item"] == name and r.get("ok")])
        kind = kind_of(name, kinds)
        cat = ""
        if kind and allv["ok"]:
            nominal = sorted_dims_of(KINDS[kind][0], KINDS[kind][1])
            cat = f"{kind}: {fmt([x * 1000 for x in nominal])} ({', '.join(f'{(m - n) * 1000:+.0f}' for m, n in zip(allv['dims_m'], nominal))})"
        if not allv["ok"]:
            print(f"| {name} | {len(obs)} | 0 | none: {allv['reason']} | | | | {cat} |")
            continue
        sd = 1.4826 * np.median(np.abs(single - np.median(single, axis=0)), axis=0) if len(single) > 1 else np.zeros(3)
        print(f"| {name} | {len(obs)} | {len(allv['looks_used'])} | {fmt([x * 1000 for x in allv['dims_m']])} | {fmt([x * 1000 for x in allv['sigma_m']])} "
              f"| {fmt(np.median(single, axis=0))} | {fmt(sd)} | {cat} |")
    bad = [r for r in rows if not r.get("ok")]
    print(f"\n{len(rows)} item views in {len(answers)} looks; {len(rows) - len(bad)} gave a size; "
          f"{sum('no mask' in str(r.get('reason')) for r in bad)} had no mask; {len(bad) - sum('no mask' in str(r.get('reason')) for r in bad)} were rejected (hand on the item, cut off, too few points).")


if __name__ == "__main__":
    main()
