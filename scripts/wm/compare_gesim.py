"""Real vs GE-Sim predicted video for every episode in a run: a grid per episode and a summary.

    python compare_gesim.py <asset_root> <pred_root> <out_dir>

Per episode: <out>/<task>__<episode>.jpg (rows: 0 / 1/3 / 2/3 / last frame; columns: real | predicted
for head, left wrist, right wrist) and PSNR per camera at each 1/4 of the clip. Also a baseline:
PSNR of the real first frame against each later real frame ("nothing moved"), so a prediction only
counts as good where it beats "the scene froze". Writes <out>/summary.json and prints a table.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g2_lerobot_to_gesim import CAMS, frame_at  # noqa: E402

W, H = 256, 192


def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(mse, 1e-6)))


def real_frames(meta, ks):
    info = json.loads((Path(meta["source"]) / "meta/info.json").read_text())
    from g2_lerobot_to_gesim import load_episode_rows

    _, _, _, vids = load_episode_rows(Path(meta["source"]), info, meta["episode"])
    out = {}
    for c, key in CAMS.items():
        vid, t0 = vids[key]
        out[c] = [frame_at(vid, t0 + (meta["start"] + k) / info["fps"]) for k in ks]
    return out


def main():
    assets, preds, out = (Path(x) for x in sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((assets / "manifest.json").read_text())["episodes"]
    summary = []
    for e in manifest:
        ep = assets / e["path"]
        meta = json.loads((ep / "metadata.json").read_text())
        pdir = preds / e["path"] / "video"
        if not (pdir / "top_head").exists():
            continue
        n = meta["num_frames"]
        ks = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        real = real_frames(meta, ks)
        rows, scores = [], {c: [] for c in CAMS}
        base = {c: [] for c in CAMS}
        for j, k in enumerate(ks):
            tiles = []
            for c in CAMS:
                r = np.asarray(Image.fromarray(real[c][j]).resize((512, 384)))
                p = np.asarray(Image.open(pdir / c / f"frame_{k:06d}.jpg").convert("RGB").resize((512, 384)))
                r0 = np.asarray(Image.fromarray(real[c][0]).resize((512, 384)))
                scores[c].append(round(psnr(r, p), 1))
                base[c].append(round(psnr(r, r0), 1))
                tiles += [Image.fromarray(r).resize((W, H)), Image.fromarray(p).resize((W, H))]
            row = Image.new("RGB", (W * 6, H))
            for i, t in enumerate(tiles):
                row.paste(t, (W * i, 0))
            ImageDraw.Draw(row).text((4, 4), f"t={k / 30:.1f}s", fill=(255, 255, 0))
            rows.append(row)
        g = Image.new("RGB", (W * 6, H * len(rows) + 34))
        d = ImageDraw.Draw(g)
        d.text((4, 2), f"{e['path']}: {meta['task'][:110]}", fill=(255, 255, 255))
        for i, lab in enumerate(["head REAL", "head PRED", "L wrist REAL", "L wrist PRED", "R wrist REAL", "R wrist PRED"]):
            d.text((W * i + 70, 18), lab, fill=(200, 200, 200))
        for i, r in enumerate(rows):
            g.paste(r, (0, 34 + H * i))
        g.save(out / f"{e['path'].replace('/', '__')}.jpg", quality=85)
        summary.append(dict(episode=e["path"], task=meta["task"], frames=n, psnr=scores, frozen_baseline=base))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{'episode':42} {'cam':10} PSNR pred vs real at 0..end  | 'scene froze' baseline")
    for s in summary:
        for c in CAMS:
            print(f"{s['episode'][:42]:42} {c:10} {s['psnr'][c]} | {s['frozen_baseline'][c]}")


if __name__ == "__main__":
    main()
