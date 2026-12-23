"""Object layer on saved head looks: SAM 3 masks from geometry prompts, lifted into 3-D, shapes,
the bin by name, and find(phrase). Mac: needs the eyes venv (mlx-vlm), see docs/vision_plan.md.

    ~/.venvs/roplay-eyes/bin/python scripts/see_objects.py data/robot/a1/live2 --find "red can" "the tallest one"

Writes <out>/<name>_objects.png (masks, ids, shape) and prints objects, timings and hits.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.perception.eyes.objects import find, look_objects, to_tabletop
from roplay.perception.eyes.scene import build_scene, load_head_frames

COLS = [(255, 60, 60), (60, 200, 255), (255, 200, 0), (0, 230, 120), (255, 0, 255), (255, 128, 0), (160, 90, 255),
        (255, 255, 255)]


def draw(ov, path):
    img = np.array(ov.scene.frames.color).copy()
    for i, o in enumerate(ov.objects):
        c = np.array(COLS[i % len(COLS)])
        img[o.mask] = (img[o.mask] * 0.45 + c * 0.55).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for i, o in enumerate(ov.objects):
        u0, v0, _, _ = (np.nonzero(o.mask)[1].min(), np.nonzero(o.mask)[0].min(), 0, 0)
        d.text((int(u0), max(0, int(v0) - 11)), f"{o.oid}{' BIN' if o.label == 'bin' else ''} {o.shape[:3]}",
               fill=COLS[i % len(COLS)])
    for rid in ov.unexplained:
        r = ov.scene.regions[rid]
        if not r.structure and r.touches_robot < 0.5:
            d.rectangle(r.box2d, outline=(128, 128, 128))
    im.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("looks", nargs="+")
    ap.add_argument("--find", nargs="*", default=[])
    ap.add_argument("--out", default="out/objects")
    args = ap.parse_args()
    from roplay.perception.eyes.segment import MlxSam3

    seg = MlxSam3()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for look in args.looks:
        view = build_scene(load_head_frames(look))
        ov = look_objects(view, seg)
        print(f"== {view.frames.name}: " + " ".join(f"{k} {s * 1e3:.0f} ms" for k, s in {**view.timings, **ov.timings}.items()))
        for o in ov.objects:
            x, y, z, yaw = o.pose
            print(f"  {o.oid:6s} {o.label or '':4s} {o.shape:8s} x={x:.3f} y={y:+.3f}  {o.extents[0] * 100:.1f} x {o.extents[1] * 100:.1f}"
                  f" x {o.extents[2] * 100:.1f} cm  yaw {np.degrees(yaw):+.0f}  rms {o.fit_rms * 1e3:.1f} mm  mask {o.score:.2f}"
                  f"  regions {o.regions}  rgb {o.colour}{'  FLAT' if o.flat else ''}")
        print(f"  unexplained regions (obstacles): {ov.unexplained}")
        for ph in args.find:
            hits = find(ov, seg, ph)
            print(f"  find {ph!r}: " + ("; ".join(f"{h.oid} {h.score:.2f} ({h.why})" for h in hits) or "nothing"))
        meas = to_tabletop(ov)
        print(f"  tabletop: table near {meas.table.near_x:.3f} h {meas.table.height:.3f}; bin {meas.bin.x:.2f},{meas.bin.y:.2f} "
              f"{[round(v, 2) for v in meas.bin.size]}; {len(meas.items)} items")
        draw(ov, out / f"{view.frames.name}_objects.png")
    print("pictures in", out)


if __name__ == "__main__":
    main()
