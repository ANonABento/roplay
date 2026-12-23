"""Side-by-side grids for the counterfactual grasps: real video | predicted with the real commands |
predicted with the gripper kept open | predicted with the hand 6 cm off, for the head camera and the
grasping hand's wrist camera.

    python compare_cf.py <cf_asset_root> <pred_root> <out_dir>

Also prints, per grasp, how far each counterfactual prediction moved away from the real-command
prediction after the close (PSNR, lower = more different), next to how far the real-command
prediction is from the real video. If "open" / "miss" stay as close to the real-command prediction as
two runs of the same thing would, the model ignored the failure.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_gesim import psnr, real_frames  # noqa: E402

W, H = 256, 192
VARIANTS = ("real", "open", "miss")


def pred(pdir, cam, k):
    return np.asarray(Image.open(pdir / "video" / cam / f"frame_{k:06d}.jpg").convert("RGB").resize((512, 384)))


def main():
    assets, preds, out = (Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(dict)
    for e in json.loads((assets / "manifest.json").read_text())["episodes"]:
        base, v = e["path"].rsplit("_", 1)
        groups[base][v] = e["path"]
    summary = []
    for base, vs in sorted(groups.items()):
        if not all(v in vs for v in VARIANTS):
            continue
        meta = json.loads((assets / vs["real"] / "metadata.json").read_text())
        n, c0 = meta["num_frames"], meta["close"]
        last = f"frame_{n - 1:06d}.jpg"
        if not all((preds / vs[v] / "video" / c / last).exists() for v in VARIANTS for c in ("top_head", f"hand_{meta['side']}")):
            continue  # a variant not (fully) predicted yet
        wrist = f"hand_{meta['side']}"
        ks = [0, c0, min(c0 + 30, n - 1), min(c0 + 60, n - 1), n - 1]
        real = real_frames(meta, ks)
        cams = ("top_head", wrist)
        rows, score = [], {}
        for j, k in enumerate(ks):
            tiles = []
            for c in cams:
                r = np.asarray(Image.fromarray(real[c][j]).resize((512, 384)))
                ps = {v: pred(preds / vs[v], c, k) for v in VARIANTS}
                if k > c0:
                    for v in VARIANTS:
                        score.setdefault(c, defaultdict(list))[f"{v} vs video"].append(psnr(ps[v], r))
                    for v in ("open", "miss"):
                        score[c][f"{v} vs real-cmd pred"].append(psnr(ps[v], ps["real"]))
                tiles += [r] + [ps[v] for v in VARIANTS]
            row = Image.new("RGB", (W * 8, H))
            for i, t in enumerate(tiles):
                row.paste(Image.fromarray(t).resize((W, H)), (W * i, 0))
            ImageDraw.Draw(row).text((4, 4), f"t={(k - c0) / 30:+.1f}s from close", fill=(255, 255, 0))
            rows.append(row)
        g = Image.new("RGB", (W * 8, H * len(rows) + 34))
        d = ImageDraw.Draw(g)
        d.text((4, 2), f"{base} ({meta['side']} hand): {meta['task'][:100]}", fill=(255, 255, 255))
        for i, lab in enumerate(["head REAL", "head pred: real cmds", "head pred: grip OPEN", "head pred: hand 6cm OFF",
                                 "wrist REAL", "wrist pred: real cmds", "wrist pred: grip OPEN", "wrist pred: 6cm OFF"]):
            d.text((W * i + 30, 18), lab, fill=(200, 200, 200))
        for i, r in enumerate(rows):
            g.paste(r, (0, 34 + H * i))
        g.save(out / f"{base.replace('/', '__')}.jpg", quality=85)
        summary.append(dict(grasp=base, side=meta["side"],
                            psnr={c: {k: round(float(np.mean(v)), 1) for k, v in s.items()} for c, s in score.items()}))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for s in summary:
        print(s["grasp"])
        for c, d in s["psnr"].items():
            print(f"  {c:10} " + "  ".join(f"{k}: {v}" for k, v in d.items()))


if __name__ == "__main__":
    main()
