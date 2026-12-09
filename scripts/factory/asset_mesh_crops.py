"""Masked crops of one item from a clip folder: the only thing an image-to-3D generator on another machine is sent.

    python scripts/factory/asset_mesh_crops.py ~/roplay_data/asset_clips_rayban/TAKE --item "white toy" --out OUT_DIR

Writes OUT_DIR/<item>__<frame>.png (RGBA, square, the item centred): colour only under the item's mask, everything
else black and transparent, so nothing of the room, the table or a person leaves this machine. The frames are
the ones the size estimate would use (the item whole in the image, no hand on it), largest in the image first.

What comes back (a mesh per crop) goes into the shape step as a mesh file
(roplay.factory.assets.shapes.MeshFile: `<dir>/<item words joined by _>.obj` + `.json` with its confidence).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CROP_MARGIN = 0.15  # of the item's larger side, around it: scripts/factory/asset_bench.py's own margin for the generator
CROPS = 4  # per item: as many as the benchmark sent the generator per item (TRELLIS_PER_OBJECT)


def masked_crop(rgb: np.ndarray, mask: np.ndarray, margin: float = CROP_MARGIN) -> np.ndarray:
    """RGBA square around the mask; pixels outside the mask are zero in every channel."""
    ys, xs = np.nonzero(mask)
    side = int(max(ys.max() - ys.min(), xs.max() - xs.min())) + 1
    half = int(round(side * (0.5 + margin)))
    cy, cx = int(ys.min() + ys.max()) // 2, int(xs.min() + xs.max()) // 2
    out = np.zeros((2 * half, 2 * half, 4), np.uint8)
    y0, y1, x0, x1 = max(0, cy - half), min(mask.shape[0], cy + half), max(0, cx - half), min(mask.shape[1], cx + half)
    m = mask[y0:y1, x0:x1]
    patch = np.dstack([rgb[y0:y1, x0:x1] * m[..., None], m.astype(np.uint8) * 255])
    oy, ox = y0 - (cy - half), x0 - (cx - half)
    out[oy:oy + patch.shape[0], ox:ox + patch.shape[1]] = patch
    return out


def main() -> None:
    import cv2

    from roplay.factory.assets.clip import MAX_HAND_CONTACT, hand_contact, touches_border
    from roplay.factory.assets.provider import ClipFolder

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip")
    ap.add_argument("--item", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--crops", type=int, default=CROPS)
    a = ap.parse_args()
    src = ClipFolder(a.clip)
    good = []
    for f in src.frames():
        got = src.masks(f, a.item)
        if got is None:
            continue
        mask, _, hand = got
        contact = hand_contact(mask, hand)
        if touches_border(mask) or contact is None or contact > MAX_HAND_CONTACT:
            continue
        good.append((int(mask.sum()), f, mask))
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    stem = "_".join(a.item.lower().split())
    for _, f, mask in sorted(good, key=lambda g: -g[0])[: a.crops]:
        rgba = masked_crop(f.rgb(), mask)
        cv2.imwrite(str(out / f"{stem}__{f.frame_id}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    print(f"{min(len(good), a.crops)} of {len(good)} good frames -> {out}")


if __name__ == "__main__":
    main()
