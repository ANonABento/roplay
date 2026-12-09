"""What the clip estimator says about every item of every clip folder under a directory: one markdown row per
(clip, item). For looking at a batch of takes (e.g. the Ray-Ban takes) before or beside a factory job.

    python scripts/factory/asset_clip_report.py ~/roplay_data/asset_clips_rayban [--depth stored]

Needs the clips' points (scripts/factory/asset_points.py). Prints sizes only; no frames are read into the output.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from roplay.factory.assets import clip as CL  # noqa: E402
from roplay.factory.assets import provider as PV  # noqa: E402
from roplay.factory.evidence import clip_folders  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips")
    ap.add_argument("--depth", default="stored")
    a = ap.parse_args()
    fmt = lambda v: " x ".join(f"{x * 1000:.0f}" for x in v)  # noqa: E731
    print("| clip | item | frames with a mask | good frames | size mm | sigma mm | class (vote) | hidden side | views | why frames were left out |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    by_item = defaultdict(list)
    for folder in clip_folders(a.clips):
        src = PV.ClipFolder(folder)
        depth, cache = PV.make_depth(a.depth), {}
        for item in src.items():
            fits = [CL.observe_frame(o) for o in PV.observations(src, depth, item, cache)]
            est = CL.estimate_from_fits(fits)
            why = defaultdict(int)
            for reasons in est.frames_rejected.values():
                why[reasons[0].split(" (")[0]] += 1
            whys = "; ".join(f"{k}: {v}" for k, v in why.items())
            if est.ok:
                by_item[item].append(est.dims_m)
                print(f"| {folder.name[-8:]} | {item} | {len(fits)} | {len(est.frames_used)} | {fmt(est.dims_m)} | {fmt(est.dims_sigma_m)} "
                      f"| {est.shape_class} ({est.class_share:.0%}) | {est.hidden_side} | {'one side' if est.single_view else 'moving'} | {whys} |")
            else:
                print(f"| {folder.name[-8:]} | {item} | {len(fits)} | {len(fits) - len(est.frames_rejected)} | none | | | | | {whys} |")
    print("\n| item | clips with a size | median size mm | range over clips mm (min - max per side) |\n|---|---|---|---|")
    for item, dims in sorted(by_item.items()):
        d = np.array(dims)
        rng = " ; ".join(f"{lo * 1000:.0f}-{hi * 1000:.0f}" for lo, hi in zip(d.min(axis=0), d.max(axis=0)))
        print(f"| {item} | {len(d)} | {fmt(np.median(d, axis=0))} | {rng} |")


if __name__ == "__main__":
    main()
