"""Scene layer on saved head looks: support surfaces + raised regions (geometry only, no names).

    .venv/bin/python scripts/see_scene.py data/robot/a1/live2 data/robot/items_1130/mix_04 [--out out/scene]

Prints each look's surfaces, regions and timings and writes <out>/<name>_scene.png
(green: the work surface's outline and near edge; boxes: raised regions, "x2" = two tops).
"""

import argparse
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout's roplay, not the venv's install

from roplay.perception.eyes.scene import build_scene, draw, load_head_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("looks", nargs="+")
    ap.add_argument("--out", default="out/scene")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for look in args.looks:
        v = build_scene(load_head_frames(look))
        print(f"== {v.frames.name}: {len(v.cloud)} pts, robot {v.robot_mask.mean() * 100:.0f} % of pixels; "
              + " ".join(f"{k} {s * 1e3:.0f} ms" for k, s in v.timings.items()))
        for i, s in enumerate(v.surfaces):
            tilt = float(abs(s.normal[:2]).max())
            print(f"  surface {i} ({s.label}): {s.height * 100:.1f} cm above floor, near edge x={s.near_x:.3f}, "
                  f"{s.n_points} pts, tilt {tilt * 57.3:.1f} deg")
        for r in v.regions:
            c = r.centre
            print(f"  #{r.rid}: {len(r.points):5d} pts  x={c[0]:.3f} y={c[1]:+.3f}  footprint {r.size[0] * 100:.1f} x "
                  f"{r.size[1] * 100:.1f} cm  height {r.height * 100:.1f} cm  front x={r.points[:, 0].min():.3f}"
                  + (f"  {len(r.peaks)} tops" if len(r.peaks) > 1 else "") + ("  STRUCTURE" if r.structure else "")
                  + (f"  robot edge {r.touches_robot:.0%}" if r.touches_robot > 0.3 else ""))
        print(f"  unexplained obstacles (all filled space for now): {len(v.map.obstacles_for_twin())}")
        draw(v, out / f"{v.frames.name}_scene.png")
    print("pictures in", out)


if __name__ == "__main__":
    main()
