"""A video take -> a clip folder for the factory's item sizes: frames, the items' masks and the hand mask from the
repo's segmenter (SAM 3 on the Mac). The Ray-Ban path's first step; it runs where the footage is and sends nothing
anywhere.

    HF_HUB_OFFLINE=1 ~/.venvs/roplay-eyes/bin/python scripts/factory/asset_clip_from_video.py TAKE.mp4 \\
        --spec docs/research/vid2sim_rayban_1208/specs/TAKE.json --out ~/roplay_data/asset_clips_rayban/TAKE
    HF_HUB_OFFLINE=1 ~/.venvs/roplay-factory-depth/bin/python scripts/factory/asset_points.py ~/roplay_data/asset_clips_rayban/TAKE
    # then a job with stage_options.evidence.clips = ["~/roplay_data/asset_clips_rayban"]

Items: --items "red can" "white cup" ..., and / or --spec (a Vid2Sim take spec: the items its steps name).
Frames: --frames N spread over the take (default 12); --start / --end in seconds to keep to a part of it.
No intrinsics are written unless --K fx fy cx cy is given (the depth model then guesses the field of view).

Privacy: full frames go into --out (keep it under ~/roplay_data, never in the repo); nothing leaves the machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def spec_items(path: str) -> list[str]:
    """The items a take spec's steps name, in the order they first appear."""
    d = json.loads(Path(path).read_text())
    steps = (d.get("take") or d).get("steps", [])
    out: list[str] = []
    for s in steps:
        it = " ".join(str(s.get("item", "")).lower().split())
        if it and it not in out:
            out.append(it)
    return out


def main() -> None:
    from roplay.factory.assets.provider import video_frames, write_clip_folder
    from roplay.perception.eyes.segment import make_segmenter

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--items", nargs="*", default=[])
    ap.add_argument("--spec", default=None)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--K", type=float, nargs=4, default=None)
    a = ap.parse_args()
    items = list(a.items) + [i for i in (spec_items(a.spec) if a.spec else []) if i not in a.items]
    if not items:
        raise SystemExit("no items: give --items or --spec")
    meta = write_clip_folder(video_frames(a.video, a.frames, a.start, a.end), items, make_segmenter(), a.out,
                             source=f"video:{Path(a.video).name}", K=tuple(a.K) if a.K else None)
    print(f"{len(meta['frames'])} frames -> {a.out}")
    for name, n in meta["mask_notes"].items():
        print(f"  {name}: found in {n['frames_found']} frames ({n['frames_with_several']} with several instances)")


if __name__ == "__main__":
    main()
